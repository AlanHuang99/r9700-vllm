"""A vLLM mixed-precision kernel for 3-bit compressed-tensors checkpoints on the R9700 (kernels/w3a16.py).

vLLM 0.35's compressed-tensors scheme accepts 3-bit weights (uint3b4) and keeps them in the dense packed layout
(three 32-bit words per 32 values), but no ROCm kernel implements that type, so such a checkpoint fails to load.
This kernel takes exactly that case (symmetric 3-bit, groups of 32 to 128 or per channel, 16-bit activations). At
load it rewrites each weight, at the same size, into the gather-free layout of kernels/w3a16.repack (two words of low
bits and one word of high bits per 32 values); small batches run the plugin's Triton kernel on it, prompt reading
dequantizes to 16 bits for the regular matrix product. With R9700_W3_HIP=1, 1 to 8 rows of 16-bit bfloat activations
go to the HIP integer-dot kernel (kernels/w3_hip.hip) instead; R9700_W3_HIP=2 selects its second version (activations
held in LDS for the whole K), which falls back to the first when they do not fit. Registered at plugin start for ROCm; it declines every
other weight type, so nothing else changes.
"""
import os

import torch

from r9700_vllm.kernels import w3a16

HIP_VERSION = os.environ.get("R9700_W3_HIP", "")
HIP = HIP_VERSION in ("1", "2")
HIP_MAX_ROWS = 8


def uses_hip(m: int, x_dtype: torch.dtype, s_dtype: torch.dtype, enabled: bool | None = None) -> bool:
    """Whether a product of m rows goes to the HIP kernel: switched on, 1 to 8 rows, bfloat16 activations and scales."""
    on = HIP if enabled is None else enabled
    return on and 1 <= m <= HIP_MAX_ROWS and x_dtype == torch.bfloat16 and s_dtype == torch.bfloat16


@torch.library.custom_op("r9700::w3a16_linear", mutates_args=())
def w3a16_linear(x: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, group: int, layout: str) -> torch.Tensor:
    x = x if x.stride(1) == 1 else x.contiguous()
    if layout == "repacked" and uses_hip(x.shape[0], x.dtype, w_s.dtype):
        from r9700_vllm.kernels import w3_hip
        return w3_hip.linear2(x, w_q, w_s, group) if HIP_VERSION == "2" else w3_hip.linear(x, w_q, w_s, group)
    return w3a16.linear(x, w_q, w_s, group, layout=layout)


@w3a16_linear.register_fake
def _(x, w_q, w_s, group, layout):
    return x.new_empty((x.shape[0], w_q.shape[0]))


def install() -> None:
    from vllm.model_executor.kernels.linear import _POSSIBLE_KERNELS
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import MPLinearKernel
    import vllm.platforms as platforms
    from vllm.platforms import PlatformEnum
    from vllm.scalar_type import scalar_types

    class R9700W3A16LinearKernel(MPLinearKernel):
        @classmethod
        def get_min_capability(cls) -> int:
            return 0

        @classmethod
        def can_implement(cls, c) -> tuple[bool, str | None]:
            if not platforms.current_platform.is_rocm():
                return False, "R9700W3A16LinearKernel targets ROCm"
            if c.weight_type != scalar_types.uint3b4 or c.zero_points:
                return False, "symmetric 3-bit weights only"
            if c.act_type not in (torch.float16, torch.bfloat16):
                return False, "16-bit activations only"
            k = c.partition_weight_shape[0]
            g = k if c.group_size == -1 else c.group_size
            if k % 32 or g % 32 or k % g:
                return False, f"K={k} and the group of {g} must be multiples of 32"
            return True, None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            # compressed-tensors stores (N, K * 3 / 32) dense words and (N, K / group) scales.
            k = self.config.partition_weight_shape[0]
            self._transform_param(layer, self.w_q_name, lambda x: w3a16.repack(x.data.contiguous(), k))
            self._transform_param(layer, self.w_s_name, lambda x: x.data.contiguous())

        def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            params = self._get_weight_params(layer)  # (w_q, w_s, w_zp) in vLLM 0.35
            w_q, w_s = params[0], params[1]
            k = self.config.partition_weight_shape[0]
            group = k if self.config.group_size == -1 else self.config.group_size
            y = torch.ops.r9700.w3a16_linear(x.reshape(-1, x.shape[-1]), w_q, w_s, group, "repacked")
            if bias is not None:
                y = y + bias
            return y.reshape(*x.shape[:-1], w_q.shape[0])

    kernels = _POSSIBLE_KERNELS.setdefault(PlatformEnum.ROCM, [])
    if not any(getattr(k, "__name__", "") == "R9700W3A16LinearKernel" for k in kernels):
        kernels.insert(0, R9700W3A16LinearKernel)

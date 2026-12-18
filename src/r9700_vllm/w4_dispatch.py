"""Route small batches of vLLM's RDNA hybrid int4 layers to the plugin's int4 kernel (kernels/w4a16.py).

vLLM's RDNAHybridW4A16LinearKernel keeps compressed-tensors int4 weights in its skinny layout and dispatches inside
its custom op: the HIP skinny kernel for at most 5 rows (and only while K x rows stays small), Triton otherwise.
This module wraps that op: every product vLLM would hand to its Triton fallback, up to R9700_W4_MAX_ROWS rows
(default 64), goes to the plugin's kernel, which reads the same buffers and measured 2 to 3.3 times faster there at
Gemma 4 31B's shapes; vLLM keeps its HIP path (faster at 1 to 5 short rows) and prompt reading. The choice happens inside a custom op, so
torch.compile sees one call whatever the batch. Enabled by R9700_W4=1 at plugin registration.
"""
import os

import torch

from r9700_vllm.kernels import w4a16


_MAX_ROWS = int(os.environ.get("R9700_W4_MAX_ROWS", "64"))


def vllm_uses_hip(m: int, k: int) -> bool:
    """vLLM's own test for its HIP skinny kernel (rdna_hybrid_w4a16._rdna_hybrid_w4a16_apply_impl)."""
    from vllm.model_executor.kernels.linear.mixed_precision import rdna_hybrid_w4a16 as rh

    return rh._max_skinny_batch_size() >= m and (k * m <= rh.MEDIUM_SKINNY_LIMIT_ELEMENTS or rh._on_gfx115x())


def ours(m: int, k: int) -> bool:
    return m <= _MAX_ROWS and not vllm_uses_hip(m, k)


# R9700_W4_HIP=1: products of up to R9700_W4_HIP_MAX_ROWS rows (default 3) that vLLM would send to Triton go to the
# HIP integer-dot kernel (kernels/w4_hip.hip). Card comparison at Gemma 4 31B's shapes (December 17):
# vLLM's HIP kernel is fastest wherever it applies; the integer-dot kernel beats our Triton kernel at 2 and 3 rows of
# the deep products (down projection 128 against 144 us at 2 rows, global attention output 124 against 156 us at 3);
# from 4 rows on its arithmetic grows with the rows and Triton's matrix units win.
_HIP = os.environ.get("R9700_W4_HIP") == "1"
_HIP_MAX_ROWS = int(os.environ.get("R9700_W4_HIP_MAX_ROWS", "3"))


def hip(m: int, k: int) -> bool:
    return _HIP and m <= min(_HIP_MAX_ROWS, 8) and k % 32 == 0 and not vllm_uses_hip(m, k)


# R9700_W4_WMMA=1: products of R9700_W4_WMMA_MIN_ROWS (default 2) to 64 rows go to the matrix-unit kernel
# (kernels/w4_wmma.hip), which reads the same skinny buffers; it takes precedence over the two rules above.
_WMMA = os.environ.get("R9700_W4_WMMA") == "1"
_WMMA_MIN_ROWS = int(os.environ.get("R9700_W4_WMMA_MIN_ROWS", "2"))


def wmma(m: int, n: int, k: int, group: int) -> bool:
    from r9700_vllm.kernels import w4_wmma

    return _WMMA and m >= _WMMA_MIN_ROWS and w4_wmma.supports(m, n, k, group)


# R9700_W4_PREFILL=1: prompt products of at least R9700_W4_PREFILL_MIN_ROWS rows (default 1024) with groups of 32 run
# vLLM's own Triton W4A16 kernel with the tiles below instead of vLLM's gfx12 table, which was tuned on Llama-3.1-8B
# with groups of 128 (with groups of 32 its depth step is capped at 32 anyway). Card sweep at Gemma 4 31B's shapes and
# 2,048-row chunks, 230 W (December 18): attention input 81 to 96 TFLOPS, global attention
# output 43 to 74, feed-forward input 80 to 93, feed-forward output 55 to 83, sliding-window attention output 71 to 69;
# the same results bit for bit, about 20% less time for the model's products per chunk.
_PREFILL = os.environ.get("R9700_W4_PREFILL") == "1"
_PREFILL_MIN_ROWS = int(os.environ.get("R9700_W4_PREFILL_MIN_ROWS", "1024"))
PREFILL_TILES = {"BLOCK_M": 256, "BLOCK_N": 128, "num_warps": 8, "num_stages": 3}


def prefill(m: int, group: int) -> bool:
    return _PREFILL and m >= _PREFILL_MIN_ROWS and group == 32


def prefill_gemm(x_2d: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, group: int) -> torch.Tensor:
    """vLLM's `triton_w4a16_skinny_fmt_gemm` for a symmetric layer, launched with PREFILL_TILES."""
    from vllm.model_executor.kernels.linear.mixed_precision import rdna_hybrid_w4a16 as rh

    a = x_2d if x_2d.stride(1) == 1 else x_2d.contiguous()
    b_q = w_q.view(torch.int32)
    m, k = a.shape
    n = b_q.shape[0]
    c = torch.empty((m, n), dtype=a.dtype, device=a.device)
    t = PREFILL_TILES
    rh._triton_w4a16_skinny_fmt_kernel[((m + t["BLOCK_M"] - 1) // t["BLOCK_M"], (n + t["BLOCK_N"] - 1) // t["BLOCK_N"])](
        a, b_q, w_s, w_s, w_s, c, m, n, k, k // 8, k // group, w_s.stride(0), b_q.stride(0), a.stride(0),
        group_size=group, ZP_BIAS=8, HAS_ZP=False, PACKED_DEQUANT=False, HAS_SCALE_ZP_CARRIER=False,
        BLOCK_M=t["BLOCK_M"], BLOCK_N=t["BLOCK_N"], BLOCK_K=group, num_warps=t["num_warps"], num_stages=t["num_stages"])
    return c


@torch.library.custom_op("r9700::w4a16_apply", mutates_args=())
def w4a16_apply(x_2d: torch.Tensor, w_q: torch.Tensor, w_s: torch.Tensor, w_zp: torch.Tensor | None,
                bias: torch.Tensor | None, cu_count: int, group_size: int, dequant: torch.Tensor | None,
                carrier: torch.Tensor | None) -> torch.Tensor:
    m, k = x_2d.shape
    if (w_zp is None and bias is None and x_2d.dtype == torch.bfloat16 and w_s.dtype == torch.bfloat16
            and wmma(m, w_q.shape[0], k, group_size)):
        from r9700_vllm.kernels import w4_wmma

        return w4_wmma.linear(x_2d, w_q.view(torch.int32), w_s, group_size)
    if w_zp is None and bias is None and group_size == 32 and x_2d.dtype == torch.bfloat16 and hip(m, k):
        from r9700_vllm.kernels import w4_hip

        return w4_hip.linear(x_2d if x_2d.stride(1) == 1 else x_2d.contiguous(), w_q.view(torch.int32), w_s, group_size)
    if w_zp is None and bias is None and ours(m, k):
        return w4a16.linear(x_2d if x_2d.stride(1) == 1 else x_2d.contiguous(), w_q.view(torch.int32), w_s, group_size)
    if w_zp is None and bias is None and dequant is None and w_s.stride(1) == 1 and prefill(m, group_size):
        return prefill_gemm(x_2d, w_q, w_s, group_size)
    return torch.ops.vllm.rdna_hybrid_w4a16_apply(x_2d, w_q, w_s, w_zp, bias, cu_count, group_size, dequant, carrier)


@w4a16_apply.register_fake
def _(x_2d, w_q, w_s, w_zp, bias, cu_count, group_size, dequant, carrier):
    return x_2d.new_empty((x_2d.shape[0], w_q.shape[0]))


def install() -> None:
    from vllm.model_executor.kernels.linear.mixed_precision.rdna_hybrid_w4a16 import RDNAHybridW4A16LinearKernel

    if getattr(RDNAHybridW4A16LinearKernel.apply_weights, "_r9700", False):
        return

    def apply_weights(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        from vllm.utils.platform_utils import num_compute_units

        c = self.config
        w_q, w_s, w_zp = self._get_weight_params(layer)
        x_2d = x.reshape(-1, x.shape[-1])
        out_shape = x.shape[:-1] + (w_q.shape[0],)
        out = torch.ops.r9700.w4a16_apply(x_2d, w_q, w_s, w_zp, bias, num_compute_units(), c.group_size,
                                          getattr(layer, self.DEQUANT_WEIGHT_NAME, None),
                                          getattr(layer, "_hybrid_w_scale_zp_carrier", None))
        return out.reshape(out_shape)

    apply_weights._r9700 = True
    RDNAHybridW4A16LinearKernel.apply_weights = apply_weights

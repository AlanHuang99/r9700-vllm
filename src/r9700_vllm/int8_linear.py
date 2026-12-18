"""The "r9700_int8" quantization method: int8 weight-only linear layers for the R9700.

Online quantization of a 16-bit checkpoint: weights load as usual, then each linear layer
keeps int8 weights with one float32 scale per output channel; the output head adds an int8
copy for the logits and keeps its 16-bit weight for a tied input embedding. Decode steps run the Triton
kernel in kernels/w8a16.py; activations stay in 16 bits, so no activation quantization runs.
Use with LLM(..., quantization="r9700_int8") or `vllm serve --quantization r9700_int8`.
"""
import os
from typing import Any

import torch
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead, UnquantizedEmbeddingMethod

from r9700_vllm.kernels import w8a16


@torch.library.custom_op("r9700::w8a16_linear", mutates_args=())
def w8a16_linear(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return w8a16.linear(x, q, scale, bias)


@w8a16_linear.register_fake
def _(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], q.shape[0]))


class R9700Int8LinearMethod(UnquantizedLinearMethod):
    """Loads 16-bit weights like the unquantized method, then keeps int8 weights and scales."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        q, scale = w8a16.quantize_per_channel(layer.weight.data)
        layer.weight = torch.nn.Parameter(q, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return torch.ops.r9700.w8a16_linear(x, layer.weight, layer.weight_scale, bias)


class R9700Int8HeadMethod(UnquantizedEmbeddingMethod):
    """Output head: keeps the 16-bit weight (it may be tied to the input embedding) and adds an
    int8 copy with per-row scales for the logits, which a decode step reads in full."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        q, scale = w8a16.quantize_per_channel(layer.weight.data)
        layer.weight_q = torch.nn.Parameter(q, requires_grad=False)
        layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        return torch.ops.r9700.w8a16_linear(x, layer.weight_q, layer.weight_scale, bias)


@register_quantization_config("r9700_int8")
class R9700Int8Config(QuantizationConfig):
    def get_name(self) -> str:
        return "r9700_int8"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "R9700Int8Config":
        return cls()

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        if isinstance(layer, LinearBase):
            return R9700Int8LinearMethod()
        if isinstance(layer, ParallelLMHead) and os.environ.get("R9700_INT8_HEAD", "1") == "1":
            return R9700Int8HeadMethod()
        return None


def patch_unquantized_heads() -> None:
    """Give an output head that a compressed-tensors checkpoint leaves unquantized the int8 head method (or, with
    R9700_HEAD_SCREEN=1, the screened 16-bit head of screen_head.py).

    Checkpoints quantized elsewhere usually keep the head in 16 bits (Gemma 4 31B: 2.8 GB of its 19.3 GB), and every
    decode step reads it in full. Enabled by R9700_INT8_HEAD_ANY=1 at plugin registration.
    """
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

    original = CompressedTensorsConfig.get_quant_method
    if getattr(original, "_r9700_head", False):
        return

    def get_quant_method(self, layer: torch.nn.Module, prefix: str):
        method = original(self, layer, prefix)
        if method is None and isinstance(layer, ParallelLMHead):
            if os.environ.get("R9700_HEAD_SCREEN") == "1":
                from r9700_vllm.screen_head import R9700ScreenHeadMethod

                return R9700ScreenHeadMethod()
            return R9700Int8HeadMethod()
        return method

    get_quant_method._r9700_head = True
    CompressedTensorsConfig.get_quant_method = get_quant_method

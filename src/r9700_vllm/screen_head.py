"""Screened output head for vLLM (R9700_HEAD_SCREEN=1), for greedy decoding with large vocabularies.

For up to R9700_HEAD_SCREEN_MAX_ROWS token rows (default 16: decode steps and drafter verification), a 1-bit copy of
the head (sign words and one magnitude per row, kernels/head_screen.py) ranks the vocabulary, and the
R9700_HEAD_SCREEN_CANDIDATES best words (default 1,024) get their scores from the unquantized head itself; every other
word gets -inf. Greedy decoding then picks the same token as the full head whenever that token is a candidate.
Larger batches and prompt reading use vLLM's own product. The head stays in 16 bits (tied embeddings keep working);
the screen adds 1/16 of its size. Sampling above temperature zero would see a truncated distribution.
"""
import os

import torch
from vllm.model_executor.layers.vocab_parallel_embedding import UnquantizedEmbeddingMethod

from r9700_vllm.kernels import head_screen

CANDIDATES = int(os.environ.get("R9700_HEAD_SCREEN_CANDIDATES", "1024"))
MAX_ROWS = int(os.environ.get("R9700_HEAD_SCREEN_MAX_ROWS", "16"))


@torch.library.custom_op("r9700::screened_head", mutates_args=())
def screened_head(x: torch.Tensor, weight: torch.Tensor, signs: torch.Tensor, mag: torch.Tensor,
                  candidates: int) -> torch.Tensor:
    return head_screen.screened_logits(x, weight, None, signs, mag, candidates).to(x.dtype)


@screened_head.register_fake
def _(x, weight, signs, mag, candidates):
    return x.new_empty((x.shape[0], weight.shape[0]))


class R9700ScreenHeadMethod(UnquantizedEmbeddingMethod):
    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        super().process_weights_after_loading(layer)
        w = layer.weight.data
        layer.register_buffer("screen_signs", head_screen.pack_signs(w), persistent=False)
        layer.register_buffer("screen_mag", head_screen.row_magnitudes(w), persistent=False)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if x.dim() != 2 or x.shape[0] > MAX_ROWS or not hasattr(layer, "screen_signs"):
            return super().apply(layer, x, bias)
        y = torch.ops.r9700.screened_head(x, layer.weight, layer.screen_signs, layer.screen_mag, CANDIDATES)
        return y if bias is None else y + bias

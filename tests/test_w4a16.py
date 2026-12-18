"""Processor-only checks of the small-batch int4 kernel (vLLM's skinny layout) in Triton's interpreter.

The layout is the one vLLM's RDNA hybrid kernel keeps after loading a compressed-tensors checkpoint: int32 words of
eight 4-bit values in ExLlama order [0, 2, 4, 6, 1, 3, 5, 7], values stored with an offset of 8 (uint4b8), one
16-bit scale per row and group of columns. The interpreter has no bfloat16, so these use float32 and float16.
"""
import os

os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from r9700_vllm.kernels import w4a16


def make(n, k, group, seed=0, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    values = torch.randint(0, 16, (n, k), generator=g, dtype=torch.int32)
    scales = (torch.rand(n, k // group, generator=g) * 0.02 + 0.001).to(dtype)
    return values, w4a16.pack_skinny(values), scales


def reference(x, values, scales, group):
    w = (values.double() - 8.0).reshape(values.shape[0], -1, group) * scales.double()[:, :, None]
    return x.double() @ w.reshape(values.shape[0], -1).T


def test_pack_skinny_uses_exllama_order():
    values = torch.arange(16, dtype=torch.int32).reshape(1, 16) % 16
    packed = w4a16.pack_skinny(values)
    assert packed.dtype == torch.int32 and packed.shape == (1, 2)
    word = int(packed[0, 0]) & 0xFFFFFFFF
    assert [(word >> s) & 0xF for s in (0, 16, 4, 20, 8, 24, 12, 28)] == list(range(8))


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("m", [1, 2, 3, 5, 8, 16])
@pytest.mark.parametrize("n,k,group", [(64, 256, 32), (48, 512, 64), (40, 768, 128)])
def test_small_batch_matches_reference(m, n, k, group, whole):
    values, packed, scales = make(n, k, group, seed=m)
    x = torch.randn(m, k, generator=torch.Generator().manual_seed(100 + m))
    y = w4a16.linear(x, packed, scales, group, whole=whole)
    assert y.shape == (m, n) and y.dtype == x.dtype
    assert torch.allclose(y.double(), reference(x, values, scales, group), rtol=2e-4, atol=2e-4)


@pytest.mark.parametrize("split", [2, 3, 4])
def test_split_k_matches_reference(split):
    n, k, group = 32, 1024, 32
    values, packed, scales = make(n, k, group, seed=split)
    x = torch.randn(3, k, generator=torch.Generator().manual_seed(7))
    y = w4a16.linear(x, packed, scales, group, split_k=split, block_k=128)
    assert torch.allclose(y.double(), reference(x, values, scales, group), rtol=2e-4, atol=2e-4)


def test_float16_activations():
    n, k, group = 32, 256, 32
    values, packed, scales = make(n, k, group, dtype=torch.float16)
    x = torch.randn(4, k).to(torch.float16)
    y = w4a16.linear(x, packed, scales, group)
    assert y.dtype == torch.float16
    assert torch.allclose(y.double(), reference(x, values, scales, group), rtol=1e-2, atol=1e-2)


def test_config_splits_deep_k_only():
    assert w4a16.small_config(3, 5376, 21504)["split_k"] > 1
    assert w4a16.small_config(3, 43008, 5376)["split_k"] == 1

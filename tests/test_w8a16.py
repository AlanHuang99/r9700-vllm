"""Processor-only checks of the int8 weight-only linear kernel in Triton's interpreter.

The interpreter has no bfloat16, so these use float16 and float32 activations;
the card run (tests/gpu_w8a16.py) repeats them in bfloat16 and times them.
"""
import os

os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest
import torch

from r9700_vllm.kernels import w8a16


def reference(x, q, scale, bias=None):
    y = x.double() @ (q.double() * scale.double()[:, None]).T
    if bias is not None:
        y = y + bias.double()
    return y


@pytest.mark.parametrize("n,k", [(64, 128), (100, 300), (37, 1000)])
def test_quantize_per_channel_roundtrip(n, k):
    torch.manual_seed(0)
    w = torch.randn(n, k, dtype=torch.float32) * torch.linspace(0.01, 3.0, n)[:, None]
    q, scale = w8a16.quantize_per_channel(w)
    assert q.dtype == torch.int8 and scale.dtype == torch.float32 and scale.shape == (n,)
    assert int(q.abs().max()) <= 127
    err = (q.float() * scale[:, None] - w).abs()
    assert bool((err <= scale[:, None] / 2 + 1e-7).all())


@pytest.mark.parametrize("m", [1, 3, 8, 16])
@pytest.mark.parametrize("n,k", [(64, 256), (100, 300)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("with_bias", [False, True])
def test_linear_matches_reference(m, n, k, dtype, with_bias):
    torch.manual_seed(m * 1000 + n + k)
    w = torch.randn(n, k) * 0.05
    q, scale = w8a16.quantize_per_channel(w)
    x = torch.randn(m, k).to(dtype)
    bias = (torch.randn(n) * 0.1).to(dtype) if with_bias else None
    y = w8a16.linear(x, q, scale, bias)
    assert y.shape == (m, n) and y.dtype == dtype
    ref = reference(x, q, scale, bias)
    tol = 2e-2 if dtype == torch.float16 else 1e-4
    torch.testing.assert_close(y.double(), ref, rtol=tol, atol=tol)


def test_large_batch_uses_the_dequantized_path():
    torch.manual_seed(1)
    w = torch.randn(48, 64) * 0.05
    q, scale = w8a16.quantize_per_channel(w)
    x = torch.randn(40, 64)
    torch.testing.assert_close(w8a16.linear(x, q, scale).double(), reference(x, q, scale), rtol=1e-4, atol=1e-4)
    assert w8a16.GEMV_MAX_M < 40


@pytest.mark.parametrize("m", [3, 9, 33])
@pytest.mark.parametrize("n,k", [(96, 256), (100, 300)])
def test_dot_path_matches_reference(m, n, k):
    torch.manual_seed(7 * m + n)
    w = torch.randn(n, k) * 0.05
    q, scale = w8a16.quantize_per_channel(w)
    x = torch.randn(m, k).to(torch.float16)
    y = w8a16.linear(x, q, scale)
    torch.testing.assert_close(y.double(), reference(x, q, scale), rtol=2e-2, atol=2e-2)


def test_kernel_choice_by_batch():
    assert [w8a16.kernel_for(m) for m in (1, 2, 3, 4)] == ["rows"] * 4
    assert w8a16.kernel_for(w8a16.ROWS_MAX_M + 1) == "dot" and w8a16.kernel_for(w8a16.DOT_MAX_M) == "dot"
    assert w8a16.kernel_for(w8a16.DOT_MAX_M + 1) == "gemm" and w8a16.kernel_for(w8a16.GEMM_MAX_M) == "gemm"
    assert w8a16.kernel_for(w8a16.GEMM_MAX_M + 1) == "dequant"


@pytest.mark.parametrize("n,k", [(37, 100), (64, 1024)])
def test_fused_dequantize_matches_reference(n, k):
    torch.manual_seed(n + k)
    q, scale = w8a16.quantize_per_channel(torch.randn(n, k))
    w = w8a16.dequantize(q, scale, torch.float16)
    assert w.dtype == torch.float16 and w.shape == (n, k)
    torch.testing.assert_close(w.double(), (q.double() * scale.double()[:, None]), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("m", [1, 2, 5, 8])
def test_rows_kernel_matches_reference(m):
    torch.manual_seed(11 * m)
    w = torch.randn(72, 2000) * 0.05
    q, scale = w8a16.quantize_per_channel(w)
    x = torch.randn(m, 2000)
    y = w8a16._rows(x, q, scale, None, block_n=8, block_k=512)
    torch.testing.assert_close(y.double(), reference(x, q, scale), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("m,split", [(9, 2), (33, 4), (64, 3)])
def test_split_k_dot_matches_reference(m, split):
    torch.manual_seed(13 * m + split)
    w = torch.randn(48, 1000) * 0.05
    q, scale = w8a16.quantize_per_channel(w)
    x = torch.randn(m, 1000).to(torch.float16)
    bias = (torch.randn(48) * 0.1).to(torch.float16)
    y = w8a16._dot(x, q, scale, bias, split_k=split)
    torch.testing.assert_close(y.double(), reference(x, q, scale, bias), rtol=2e-2, atol=2e-2)


def test_large_tile_gemm_matches_reference():
    torch.manual_seed(21)
    w = torch.randn(160, 192) * 0.05
    q, scale = w8a16.quantize_per_channel(w)
    x = torch.randn(130, 192).to(torch.float16)
    y = w8a16._gemm(x, q, scale, None, block_m=64, block_n=64, block_k=64, num_warps=4)
    torch.testing.assert_close(y.double(), reference(x, q, scale), rtol=2e-2, atol=2e-2)


def test_quantize_per_channel_in_row_chunks_is_identical():
    torch.manual_seed(3)
    w = (torch.randn(1000, 96) * torch.linspace(0.1, 4.0, 1000)[:, None]).to(torch.float16)
    q_full, s_full = w8a16.quantize_per_channel(w)
    q_chunk, s_chunk = w8a16.quantize_per_channel(w, rows_per_chunk=37)
    assert torch.equal(q_full, q_chunk) and torch.equal(s_full, s_chunk)


def test_prompt_path_switches_to_w8a8(monkeypatch):
    monkeypatch.setattr(w8a16, "_W8A8_MIN_M", 600)
    assert w8a16.kernel_for(1000) == "w8a8"
    assert w8a16.kernel_for(512) == "gemm"
    monkeypatch.setattr(w8a16, "_W8A8_MIN_M", 0)
    assert w8a16.kernel_for(1000) == "dequant"


def test_w8a8_prompt_path_matches_integer_reference(monkeypatch):
    from r9700_vllm.kernels import w8a8
    monkeypatch.setattr(w8a16, "_W8A8_MIN_M", 600)
    torch.manual_seed(5)
    x = torch.randn(640, 64)
    q, s = w8a16.quantize_per_channel(torch.randn(48, 64))
    xq, xs = w8a8.quantize_rows(x)
    exact = (xq.double() @ q.double().T) * xs.double()[:, None] * s.double()[None, :]
    y = w8a16.linear(x, q, s)
    assert torch.allclose(y.double(), exact, rtol=1e-5, atol=1e-5)

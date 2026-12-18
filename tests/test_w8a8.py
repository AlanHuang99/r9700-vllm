"""Processor checks of the 8-bit prompt-reading kernel: activations quantized per row to int8, int8 weights with one
scale per output row, int32 products on the matrix units, then both scales."""
import pytest
import torch

from r9700_vllm.kernels import w8a8, w8a16


def test_quantize_rows_roundtrip():
    torch.manual_seed(0)
    x = torch.randn(37, 300) * torch.linspace(0.1, 5.0, 37)[:, None]
    q, s = w8a8.quantize_rows(x)
    assert q.dtype == torch.int8 and s.dtype == torch.float32 and s.shape == (37,)
    assert int(q.abs().max()) <= 127
    assert ((q.float() * s[:, None] - x).abs() <= s[:, None] * 0.5 + 1e-6).all()


@pytest.mark.parametrize("m,n,k", [(16, 32, 64), (40, 48, 256), (130, 64, 512)])
def test_w8a8_matches_integer_reference(m, n, k):
    torch.manual_seed(m)
    x = torch.randn(m, k)
    w = torch.randn(n, k)
    wq, ws = w8a16.quantize_per_channel(w)
    xq, xs = w8a8.quantize_rows(x)
    exact = (xq.double() @ wq.double().T) * xs.double()[:, None] * ws.double()[None, :]
    y = w8a8.linear(x, wq, ws)
    assert y.shape == (m, n) and y.dtype == x.dtype
    assert torch.allclose(y.double(), exact, rtol=1e-5, atol=1e-5)

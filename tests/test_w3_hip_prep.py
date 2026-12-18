"""Processor checks of the 3-bit HIP kernel's arithmetic (kernels/w3_hip.py): 16-bit integer activations in natural
byte order, and the kernel's integer dot products on the repacked weight layout against a floating-point product."""
import torch

from r9700_vllm.kernels import w3_hip, w3a16
from test_w3a16 import pack_dense


def test_activations_are_16_bit_integers_in_natural_order():
    g = torch.Generator().manual_seed(3)
    x = torch.randn(2, 128, generator=g)
    hi, lo, gsum, xs = w3_hip.prepare_activations(x, 32)
    b_hi = w3_hip.bytes_of(hi, signed=True).reshape(2, 128)
    b_lo = w3_hip.bytes_of(lo, signed=False).reshape(2, 128)
    q = 256 * b_hi + b_lo
    assert torch.equal(q.reshape(2, 4, 32).sum(dim=2), gsum.to(torch.int64))
    back = (q.reshape(2, 4, 32).double() * xs.double()[:, :, None]).reshape(2, 128)
    assert torch.allclose(back, x.double(), atol=float(xs.max()) * 0.5 + 1e-12)


def test_integer_dot_products_match_the_float_product():
    g = torch.Generator().manual_seed(4)
    n, k, group = 24, 256, 64
    q = torch.randint(-4, 4, (n, k), dtype=torch.int8, generator=g)
    words = w3a16.repack(pack_dense(q), k)
    scales = torch.rand(n, k // group, generator=g) * 0.05 + 0.001
    x = torch.randn(3, k, generator=g)
    hi, lo, gsum, xs = w3_hip.prepare_activations(x, 32)
    dots = w3_hip.reference_from_prepared(words, hi, lo, gsum)          # (M, N, K / 32) of (codes - 4) . x_int
    w_scale = scales.double().repeat_interleave(group // 32, dim=1)      # (N, K / 32)
    y = (dots.double() * xs.double()[:, None, :] * w_scale[None, :, :]).sum(dim=2)
    ref = x.double() @ (q.double().reshape(n, -1, group) * scales.double()[:, :, None]).reshape(n, k).T
    assert torch.allclose(y, ref, rtol=1e-4, atol=1e-4)


def test_version_2_takes_products_whose_activations_fit_in_64_kb():
    # 2 bytes per activation (high and low planes) plus 8 bytes per group of 32 (sum and scale).
    assert w3_hip.fits_lds(1, 21504)       # one row of the down projection: 43,008 + 5,376 bytes
    assert w3_hip.fits_lds(5, 5376)        # five rows of the attention and gate/up inputs
    assert not w3_hip.fits_lds(5, 8192)
    assert not w3_hip.fits_lds(2, 21504)

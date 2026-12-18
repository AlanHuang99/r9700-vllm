"""Processor checks of the 3-bit kernel (kernels/w3a16.py) on compressed-tensors' dense layout: every group of 32 values
occupies three 32-bit words, value i at bits 3i..3i+2 of the group's 96 bits, stored with an offset of 4."""
import pytest
import torch

from r9700_vllm.kernels import w3a16


def pack_dense(q: torch.Tensor, bits: int = 3) -> torch.Tensor:
    """The packing of compressed_tensors.compressors.pack_quantized.helpers.pack_to_int32 (offset 2**(bits-1))."""
    rows, cols = q.shape
    v = (q.to(torch.int64) + (1 << (bits - 1))).reshape(rows, cols // 32, 32)
    words = torch.zeros(rows, cols // 32, bits, dtype=torch.int64)
    for i in range(32):
        start = i * bits
        w, off = divmod(start, 32)
        words[:, :, w] |= (v[:, :, i] << off) & 0xFFFFFFFF
        if off + bits > 32:
            words[:, :, w + 1] |= v[:, :, i] >> (32 - off)
    words = words.reshape(rows, cols // 32 * bits)
    return torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)


def test_unpack_reverses_dense_packing():
    q = torch.randint(-4, 4, (5, 128), dtype=torch.int8)
    assert torch.equal(w3a16.unpack(pack_dense(q), 128), q)


@pytest.mark.parametrize("m", [1, 3, 8, 20, 40])
@pytest.mark.parametrize("n,k,group", [(64, 256, 64), (48, 512, 32), (40, 512, 128)])
def test_small_batch_matches_reference(m, n, k, group):
    g = torch.Generator().manual_seed(m + n)
    q = torch.randint(-4, 4, (n, k), dtype=torch.int8, generator=g)
    scales = torch.rand(n, k // group, generator=g) * 0.05 + 0.001
    x = torch.randn(m, k, generator=g)
    ref = x.double() @ (q.double().reshape(n, -1, group) * scales.double()[:, :, None]).reshape(n, k).T
    y = w3a16.linear(x, pack_dense(q), scales, group)
    assert y.shape == (m, n)
    assert torch.allclose(y.double(), ref, rtol=2e-4, atol=2e-4)


def test_dequantize_matches_reference():
    g = torch.Generator().manual_seed(9)
    q = torch.randint(-4, 4, (24, 256), dtype=torch.int8, generator=g)
    scales = torch.rand(24, 4, generator=g) * 0.05
    w = w3a16.dequantize(pack_dense(q), scales, 64, torch.float32)
    assert torch.allclose(w.double(), (q.double().reshape(24, 4, 64) * scales.double()[:, :, None]).reshape(24, 256), atol=1e-6)


def test_repacked_layout_matches_reference():
    g = torch.Generator().manual_seed(11)
    n, k, group = 40, 512, 64
    q = torch.randint(-4, 4, (n, k), dtype=torch.int8, generator=g)
    dense = pack_dense(q)
    nat = w3a16.repack(dense, k, rows_per_chunk=7)
    assert nat.shape == dense.shape and nat.dtype == torch.int32
    assert torch.equal(w3a16.unpack_repacked(nat, k), q)
    scales = torch.rand(n, k // group, generator=g) * 0.05 + 0.001
    x = torch.randn(3, k, generator=g)
    ref = x.double() @ (q.double().reshape(n, -1, group) * scales.double()[:, :, None]).reshape(n, k).T
    y = w3a16.linear(x, nat, scales, group, layout="repacked")
    assert torch.allclose(y.double(), ref, rtol=2e-4, atol=2e-4)


def test_repacked_layout_puts_dot_product_bytes_eight_bits_apart():
    """Value v = 4d + e of a 32-value block: its low two bits at bit 8e + 2(d mod 4) of word 0 (d < 4) or word 1
    (d >= 4), its third bit at bit 8e + d of word 2, so the four values of one 4-byte dot product come out with two
    shifts and masks."""
    g = torch.Generator().manual_seed(13)
    q = torch.randint(-4, 4, (3, 64), dtype=torch.int8, generator=g)
    nat = w3a16.repack(pack_dense(q), 64).to(torch.int64) & 0xFFFFFFFF
    codes = (q.to(torch.int64) + 4).reshape(3, 2, 32)
    words = nat.reshape(3, 2, 3)
    for d in range(8):
        lo = (words[:, :, 0 if d < 4 else 1] >> (2 * (d % 4))) & 0x03030303
        hi = (words[:, :, 2] >> d) & 0x01010101
        sel = lo | (hi << 2)
        for e in range(4):
            assert torch.equal((sel >> (8 * e)) & 0xFF, codes[:, :, 4 * d + e])


def test_hip_route_takes_one_to_eight_bfloat16_rows_when_enabled():
    from r9700_vllm import w3_kernel
    bf, half = torch.bfloat16, torch.float16
    assert w3_kernel.uses_hip(1, bf, bf, enabled=True)
    assert w3_kernel.uses_hip(8, bf, bf, enabled=True)
    assert not w3_kernel.uses_hip(9, bf, bf, enabled=True)
    assert not w3_kernel.uses_hip(1, half, half, enabled=True)
    assert not w3_kernel.uses_hip(1, bf, bf, enabled=False)

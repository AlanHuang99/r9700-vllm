"""Small-batch 3-bit products with integer dot products (HIP), for 1 to 8 token rows, on the repacked 3-bit layout of
kernels/w3a16.py.

Activations become 16-bit integers with one scale per row and group of 32 columns (as in w4_hip), split into a signed
high byte and an unsigned low byte, in natural column order. The weights' layout puts the low two bits of the four
values of one 4-byte dot product 8 bits apart in word 0 or 1 of each 32-value block and their third bits 8 bits apart
in word 2, so each group of four weight bytes (codes 0..7) costs two shifts, two masks and one merge, and
`v_dot4_i32_iu8` multiplies them by four activation bytes: per 32 weights, 8 dot products with the high bytes and 8 with
the low ones, shared by all of a lane's rows. Per group of 32 the kernel adds 256 times the high part and the low part,
subtracts 4 times the group sum (the codes carry an offset of 4) and multiplies by the activation scale and by the
weight scale of the group (groups of 32 to 128 columns). This file holds the activation preparation and a processor
reference of the integer arithmetic; the kernel is w3_hip.hip.
"""
import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import torch


def _pack_bytes(b: torch.Tensor) -> torch.Tensor:
    """[..., 4] bytes (0..255) to int32 words, little-endian."""
    b = b.to(torch.int64)
    w = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)
    return torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)


def bytes_of(w: torch.Tensor, signed: bool) -> torch.Tensor:
    """int32 words (..., W) to their bytes (..., W, 4), little-endian, signed or unsigned."""
    w = w.to(torch.int64) & 0xFFFFFFFF
    b = torch.stack([(w >> (8 * i)) & 0xFF for i in range(4)], dim=-1)
    return torch.where(b >= 128, b - 256, b) if signed else b


def prepare_activations(x: torch.Tensor, group: int = 32) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """x (M, K) to (hi, lo) words (M, K // 4) int32 in natural column order, group sums (M, K // group) int32 and group
    scales (M, K // group) float32: x ~= (256 * hi + lo) * scale per group, hi signed, lo unsigned."""
    m, k = x.shape
    xg = x.float().reshape(m, k // group, group)
    xs = xg.abs().amax(dim=2) / 32767.0
    xs = torch.where(xs > 0, xs, torch.ones_like(xs))
    xq = torch.round(xg / xs[:, :, None]).clamp_(-32767, 32767).to(torch.int32).reshape(m, k)
    gsum = xq.reshape(m, k // group, group).sum(dim=2).to(torch.int32)
    hi = _pack_bytes(((xq >> 8) & 0xFF).reshape(m, k // 4, 4))
    lo = _pack_bytes((xq & 0xFF).reshape(m, k // 4, 4))
    return hi, lo, gsum, xs.contiguous()


def weight_bytes(words: torch.Tensor) -> torch.Tensor:
    """Repacked words (N, K // 32 * 3) to the kernel's weight bytes (N, K // 4, 4): codes 0..7, built with the kernel's
    shifts and masks."""
    n = words.shape[0]
    w = (words.to(torch.int64) & 0xFFFFFFFF).reshape(n, -1, 3)
    sels = []
    for d in range(8):
        low = w[:, :, 0 if d < 4 else 1]
        sels.append(((low >> (2 * (d % 4))) & 0x03030303) | (((w[:, :, 2] >> d) & 0x01010101) << 2))
    sel = torch.stack(sels, dim=2).reshape(n, -1)                       # (N, K / 4) words of 4 codes
    return bytes_of(sel, signed=False)


def reference_from_prepared(words: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor, gsum: torch.Tensor) -> torch.Tensor:
    """Per group of 32 columns, the integer dot product of (codes - 4) with the 16-bit activations, computed the way
    the kernel does: (M, N, K // 32) int64."""
    m = hi.shape[0]
    wb = weight_bytes(words)                                             # (N, K/4, 4)
    h = bytes_of(hi, signed=True)                                        # (M, K/4, 4)
    l = bytes_of(lo, signed=False)
    d_hi = torch.einsum("nkb,mkb->mnk", wb, h)
    d_lo = torch.einsum("nkb,mkb->mnk", wb, l)
    per4 = 256 * d_hi + d_lo                                             # (M, N, K/4)
    per_group = per4.reshape(m, wb.shape[0], -1, 8).sum(dim=3)
    return per_group - 4 * gsum.to(torch.int64)[:, None, :]


# ---------------------------------------------------------------------------------------------------------------------
# The HIP kernel (w3_hip.hip): built with hipcc on first use and called through ctypes on the current stream.
HIPCC = os.environ.get("HIPCC", "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel/bin/hipcc")
SOURCE = Path(__file__).with_name("w3_hip.hip")
FLAGS = ["-O3", "--offload-arch=gfx1201", "-shared", "-fPIC"]
_LIB = None


def library() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        key = hashlib.sha256((SOURCE.read_text() + " ".join(FLAGS)).encode()).hexdigest()[:16]
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "r9700-w3"
        cache.mkdir(parents=True, exist_ok=True)
        lib = cache / f"w3_hip_{key}.so"
        if not lib.exists():
            tmp = lib.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run([HIPCC, *FLAGS, "-o", str(tmp), str(SOURCE)], check=True)
            tmp.rename(lib)
        so = ctypes.CDLL(str(lib))
        p = ctypes.c_void_p
        i = ctypes.c_int
        so.w3_linear.argtypes = [i, i, i, p, i, p, i, p, i, i, p, p, p, p, p, i, p, p]
        so.w3_linear.restype = i
        so.w3_linear2.argtypes = [i, i, i, p, i, p, i, p, i, i, p, p, p, p, p, p]
        so.w3_linear2.restype = i
        _LIB = so
    return _LIB


def fits_lds(m: int, k: int) -> bool:
    """Whether version 2 can hold all m rows of prepared activations in 64 KB of LDS: two byte planes per value plus a
    sum and a scale per group of 32 (the rule of w3_linear2)."""
    return 2 * m * k + 8 * m * (k // 32) <= 64 * 1024


def split_for(n: int, k: int) -> int:
    """Split K until there are about four blocks of 32 rows per compute unit, with at least two 1,024-column steps each."""
    blocks = -(-n // 32)
    split = 1
    while blocks * split < 4 * 64 and k // (split * 2) >= 2048:
        split *= 2
    return split


def linear(x: torch.Tensor, words: torch.Tensor, scales: torch.Tensor, group: int, split: int | None = None) -> torch.Tensor:
    """y = x @ dequant(words, scales)^T for x (M <= 8, K) bfloat16, words (N, K // 32 * 3) int32 in the repacked layout
    of kernels/w3a16.py (row stride may exceed K // 32 * 3), scales (N, K // group) bfloat16, group a multiple of 32."""
    assert x.dtype == torch.bfloat16 and scales.dtype == torch.bfloat16 and group % 32 == 0
    m, k = x.shape
    n = words.shape[0]
    assert 1 <= m <= 8 and k % group == 0
    split = split or split_for(n, k)
    dev = x.device
    hi = torch.empty((m, k // 4), dtype=torch.int32, device=dev)
    lo = torch.empty_like(hi)
    gsum = torch.empty((m, k // 32), dtype=torch.int32, device=dev)
    xs = torch.empty((m, k // 32), dtype=torch.float32, device=dev)
    part = torch.empty((split, m, n), dtype=torch.float32, device=dev) if split > 1 else None
    y = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    stream = torch.cuda.current_stream().cuda_stream
    rc = library().w3_linear(m, n, k, x.data_ptr(), x.stride(0), words.data_ptr(), words.stride(0), scales.data_ptr(),
                             scales.stride(0), group, hi.data_ptr(), lo.data_ptr(), gsum.data_ptr(), xs.data_ptr(),
                             part.data_ptr() if part is not None else None, split, y.data_ptr(), stream)
    if rc != 0:
        raise RuntimeError(f"w3_linear failed with code {rc}")
    return y


def linear2(x: torch.Tensor, words: torch.Tensor, scales: torch.Tensor, group: int) -> torch.Tensor:
    """Version 2 (activations held in LDS for the whole K, no split): same contract as `linear`, which it falls back to
    when the activations do not fit (`fits_lds`)."""
    assert x.dtype == torch.bfloat16 and scales.dtype == torch.bfloat16 and group % 32 == 0
    m, k = x.shape
    if not fits_lds(m, k):
        return linear(x, words, scales, group)
    n = words.shape[0]
    dev = x.device
    hi = torch.empty((m, k // 4), dtype=torch.int32, device=dev)
    lo = torch.empty_like(hi)
    gsum = torch.empty((m, k // 32), dtype=torch.int32, device=dev)
    xs = torch.empty((m, k // 32), dtype=torch.float32, device=dev)
    y = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    stream = torch.cuda.current_stream().cuda_stream
    rc = library().w3_linear2(m, n, k, x.data_ptr(), x.stride(0), words.data_ptr(), words.stride(0), scales.data_ptr(),
                              scales.stride(0), group, hi.data_ptr(), lo.data_ptr(), gsum.data_ptr(), xs.data_ptr(),
                              y.data_ptr(), stream)
    if rc != 0:
        raise RuntimeError(f"w3_linear2 failed with code {rc}")
    return y

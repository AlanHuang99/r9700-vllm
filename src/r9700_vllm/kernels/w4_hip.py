"""Small-batch int4 products on vLLM's skinny int4 layout with integer dot products (HIP), for 1 to 8 token rows.

Activations become 16-bit integers with one scale per row and group of 32 columns (practically exact), split into a
signed high byte and an unsigned low byte. The 4-bit weights are unpacked with two masks per word into bytes, so
`v_dot4_i32_iu8` multiplies 4 weights by 4 activation bytes per instruction: per word of 8 weights, two dot products
for the high bytes and two for the low ones, shared by all of a lane's rows. Per group the kernel adds 256 times the
high part and the low part, subtracts 8 times the group sum (the weights are stored with an offset of 8), and
multiplies by the two scales. This file holds the activation preparation and a processor reference of that integer
arithmetic; the kernel is w4_hip.hip.
"""
import torch

# Bytes of an ExLlama word: (k0, k2) (k4, k6) (k1, k3) (k5, k7) as (low, high) nibbles; the low nibbles of the four
# bytes are k0, k4, k1, k5 and the high ones k2, k6, k3, k7.
ORDER = [0, 4, 1, 5, 2, 6, 3, 7]


def _pack_bytes(b: torch.Tensor) -> torch.Tensor:
    """[..., 4] bytes (0..255) to int32 words, little-endian."""
    b = b.to(torch.int64)
    w = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)
    return torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)


def prepare_activations(x: torch.Tensor, group: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """x (M, K) to (hi, lo) words (M, K // 4) int32, group sums (M, K // group) int32 and group scales (M, K // group)
    float32: x ~= (256 * hi + lo) * scale per group, hi signed, lo unsigned."""
    m, k = x.shape
    xg = x.float().reshape(m, k // group, group)
    xs = xg.abs().amax(dim=2) / 32767.0
    xs = torch.where(xs > 0, xs, torch.ones_like(xs))
    xq = torch.round(xg / xs[:, :, None]).clamp_(-32767, 32767).to(torch.int32).reshape(m, k)
    gsum = xq.reshape(m, k // group, group).sum(dim=2).to(torch.int32)
    hi = (xq >> 8) & 0xFF
    lo = xq & 0xFF
    order = torch.tensor(ORDER, device=x.device)
    hi = _pack_bytes(hi.reshape(m, k // 8, 8)[:, :, order].reshape(m, k // 8, 2, 4)).reshape(m, k // 4)
    lo = _pack_bytes(lo.reshape(m, k // 8, 8)[:, :, order].reshape(m, k // 8, 2, 4)).reshape(m, k // 4)
    return hi, lo, gsum, xs.contiguous()


def _bytes(w: torch.Tensor, signed: bool) -> torch.Tensor:
    w = w.to(torch.int64) & 0xFFFFFFFF
    b = torch.stack([(w >> (8 * i)) & 0xFF for i in range(4)], dim=-1)
    return torch.where(b >= 128, b - 256, b) if signed else b


def reference_from_prepared(words: torch.Tensor, hi: torch.Tensor, lo: torch.Tensor, gsum: torch.Tensor,
                            group: int) -> torch.Tensor:
    """Per-group integer dot products of (weights - 8) with the 16-bit activations, computed exactly the way the kernel
    does: (M, N, K // group) int64."""
    n, k8 = words.shape
    m = hi.shape[0]
    w = words.to(torch.int64) & 0xFFFFFFFF
    lo_nib = _bytes(w & 0x0F0F0F0F, False)          # (N, K/8, 4): k0, k4, k1, k5
    hi_nib = _bytes((w >> 4) & 0x0F0F0F0F, False)   # (N, K/8, 4): k2, k6, k3, k7
    h = _bytes(hi.reshape(m, k8, 2), True)           # (M, K/8, 2, 4)
    l = _bytes(lo.reshape(m, k8, 2), False)
    def dot(a, b):                                   # (N, K/8, 4) x (M, K/8, 4) -> (M, N, K/8)
        return torch.einsum("nkb,mkb->mnk", a, b)
    d_hi = dot(lo_nib, h[:, :, 0]) + dot(hi_nib, h[:, :, 1])
    d_lo = dot(lo_nib, l[:, :, 0]) + dot(hi_nib, l[:, :, 1])
    per8 = 256 * d_hi + d_lo                         # sum of k * x over each 8 columns
    per_group = per8.reshape(m, n, -1, group // 8).sum(dim=3)
    return per_group - 8 * gsum.to(torch.int64)[:, None, :]


# ---------------------------------------------------------------------------------------------------------------------
# The HIP kernel (w4_hip.hip): built with hipcc on first use and called through ctypes on the current stream.
import ctypes  # noqa: E402
import hashlib  # noqa: E402
import os  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

HIPCC = os.environ.get("HIPCC", "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel/bin/hipcc")
SOURCE = Path(__file__).with_name("w4_hip.hip")
_LIB = None


def library() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        flags = ["-O3", "--offload-arch=gfx1201", "-shared", "-fPIC"]
        key = hashlib.sha256((SOURCE.read_text() + " ".join(flags)).encode()).hexdigest()[:16]
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "r9700-w4"
        cache.mkdir(parents=True, exist_ok=True)
        lib = cache / f"w4_hip_{key}.so"
        if not lib.exists():
            tmp = lib.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run([HIPCC, *flags, "-o", str(tmp), str(SOURCE)], check=True)
            tmp.rename(lib)
        so = ctypes.CDLL(str(lib))
        p = ctypes.c_void_p
        i = ctypes.c_int
        so.w4_linear.argtypes = [i, i, i, p, i, p, i, p, i, p, p, p, p, p, i, p, p]
        so.w4_linear.restype = i
        _LIB = so
    return _LIB


def split_for(n: int, k: int) -> int:
    """Split K until there are about four blocks of 32 rows per compute unit, with at least two 1,024-column steps each."""
    blocks = -(-n // 32)
    split = 1
    while blocks * split < 4 * 64 and k // (split * 2) >= 2048:
        split *= 2
    return split


def linear(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, group: int = 32, split: int | None = None) -> torch.Tensor:
    """y = x @ dequant(packed, scales)^T for x (M <= 8, K) bfloat16, packed (N, K // 8) int32 ExLlama words (row stride
    may exceed K // 8), scales (N, K // 32) bfloat16."""
    assert group == GROUP_SIZE and x.dtype == torch.bfloat16 and scales.dtype == torch.bfloat16
    m, k = x.shape
    n = packed.shape[0]
    split = split or split_for(n, k)
    dev = x.device
    hi = torch.empty((m, k // 4), dtype=torch.int32, device=dev)
    lo = torch.empty_like(hi)
    gsum = torch.empty((m, k // group), dtype=torch.int32, device=dev)
    xs = torch.empty((m, k // group), dtype=torch.float32, device=dev)
    part = torch.empty((split, m, n), dtype=torch.float32, device=dev) if split > 1 else None
    y = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
    stream = torch.cuda.current_stream().cuda_stream
    rc = library().w4_linear(m, n, k, x.data_ptr(), x.stride(0), packed.data_ptr(), packed.stride(0), scales.data_ptr(),
                             scales.stride(0), hi.data_ptr(), lo.data_ptr(), gsum.data_ptr(), xs.data_ptr(),
                             part.data_ptr() if part is not None else None, split, y.data_ptr(), stream)
    if rc != 0:
        raise RuntimeError(f"w4_linear failed with code {rc}")
    return y


GROUP_SIZE = 32

"""Small-batch 4-bit products on the R9700's matrix units (w4_wmma.hip), for 1 to 64 token rows on vLLM's skinny int4
layout (kernels/w4a16.py describes it): bfloat16 activations and output, one bfloat16 scale per row and group of 32.

The HIP source is built with hipcc on first use and called through ctypes on the current stream. R9700_W4_WMMA_DEFINES
adds build-time switches (for example -DR9700_W2_NO_XFIRST) so that an engine run can compare kernel variants. `reference` is the
processor version of the kernel's arithmetic (codes as 128 + c, minus 136 times the activation sum, per group).
"""
import ctypes
import hashlib
import os
import subprocess
from pathlib import Path

import torch

HIPCC = os.environ.get("HIPCC", "/usr/local/lib/python3.14/dist-packages/_rocm_sdk_devel/bin/hipcc")
SOURCE = Path(__file__).with_name("w4_wmma.hip")
FLAGS = ["-O3", "--offload-arch=gfx1201", "-shared", "-fPIC"]
MAX_ROWS = 64
ENTRIES = ("w4_wmma_linear", "w4_wmma_linear_v1")
_LIB = None


def codes(words: torch.Tensor) -> torch.Tensor:
    """Skinny int32 words (N, K // 8) to their 4-bit codes (N, K) in natural column order (ExLlama order undone)."""
    w = words.to(torch.int64) & 0xFFFFFFFF
    shifts = torch.tensor([(j // 2) * 4 + (j % 2) * 16 for j in range(8)], dtype=torch.int64, device=words.device)
    return ((w[..., None] >> shifts) & 0xF).reshape(words.shape[0], -1)


def bf16_pairs(word: int) -> list[int]:
    """The kernel's four 32-bit registers for one word: pairs of bfloat16 128 + c in natural order."""
    return [((word >> s) & 0x000F000F) | 0x43004300 for s in (0, 4, 8, 12)]


def reference(x: torch.Tensor, words: torch.Tensor, scales: torch.Tensor, group: int = 32) -> torch.Tensor:
    """y = x . ((codes - 8) * scale)^T computed the kernel's way per group, in float64."""
    m, k = x.shape
    c = codes(words).double() + 128.0                                       # (N, K) values 128 + c
    xg = x.double().reshape(m, k // group, group)
    d = torch.einsum("mgk,ngk->mng", xg, c.reshape(c.shape[0], k // group, group))
    e = xg.sum(dim=2)[:, None, :]                                           # (M, 1, G) activation sums
    return ((d - 136.0 * e) * scales.double()[None, :, :]).sum(dim=2)


def library() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        flags = FLAGS + os.environ.get("R9700_W4_WMMA_DEFINES", "").split()
        key = hashlib.sha256((SOURCE.read_text() + " ".join(flags)).encode()).hexdigest()[:16]
        cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "r9700-w4wmma"
        cache.mkdir(parents=True, exist_ok=True)
        lib = cache / f"w4_wmma_{key}.so"
        if not lib.exists():
            tmp = lib.with_suffix(f".{os.getpid()}.tmp")
            subprocess.run([HIPCC, *flags, "-o", str(tmp), str(SOURCE)], check=True)
            tmp.rename(lib)
        so = ctypes.CDLL(str(lib))
        p, i = ctypes.c_void_p, ctypes.c_int
        for entry in ENTRIES:
            getattr(so, entry).argtypes = [i, i, i, p, i, p, i, p, i, p, i, p]
            getattr(so, entry).restype = i
        _LIB = so
    return _LIB


def supports(m: int, n: int, k: int, group: int) -> bool:
    """Shapes the block kernel takes: it reads 256 input values (8 groups) per step and 16 output columns per tile."""
    return 1 <= m <= MAX_ROWS and n % 16 == 0 and k % 256 == 0 and group == 32


def linear(x: torch.Tensor, words: torch.Tensor, scales: torch.Tensor, group: int = 32, *,
           entry: str = "w4_wmma_linear") -> torch.Tensor:
    """y = x @ dequant(words, scales)^T for x (M <= 64, K) bfloat16, words (N, K // 8) int32 skinny, scales (N, K // 32).
    `entry` "w4_wmma_linear_v1" selects the first kernel (per-row loads), kept for comparison."""
    assert x.dtype == torch.bfloat16 and scales.dtype == torch.bfloat16 and group == 32 and entry in ENTRIES
    m, k = x.shape
    n = words.shape[0]
    assert supports(m, n, k, group) and words.stride(0) % 4 == 0 and scales.stride(0) % 8 == 0
    if x.stride(1) != 1 or x.stride(0) % 8 or x.data_ptr() % 16:
        x = x.contiguous()
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = getattr(library(), entry)(m, n, k, x.data_ptr(), x.stride(0), words.data_ptr(), words.stride(0),
                                  scales.data_ptr(), scales.stride(0), y.data_ptr(), y.stride(0),
                                  torch.cuda.current_stream().cuda_stream)
    if rc != 0:
        raise RuntimeError(f"{entry} failed with code {rc}")
    return y

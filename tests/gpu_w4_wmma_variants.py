"""Card experiment on the matrix-unit int4 kernel (kernels/w4_wmma.hip, block version): build-time variants (waves per
workgroup, staggered starting blocks, shared memory reused for the partial sums; the diagnostics R9700_W2_NOX and
R9700_W2_NOE give wrong results on purpose and can be added to VARIANTS), timed at Gemma 4 31B's layer shapes for the
row counts of speculative verification passes and short prompts, to find what limits the kernel. Blocks of 16 groups (256 bytes per row per load) were
tried on December 18 and were slower on every shape (167 registers against 90). Errors are reported for the variants that should be exact.
Use: python3 tests/gpu_w4_wmma_variants.py (in the pinned vLLM image, on the card). Timing as in gpu_w4_hip.py.
"""
import ctypes
import json
import os
import subprocess
from pathlib import Path

import torch

from r9700_vllm.kernels import w4_wmma, w4a16
from gpu_w4_hip import GROUP, SHAPES, STREAM_BYTES, timed

ROWS = (1, 5, 8, 16, 20)
VARIANTS = {
    "default": [],                                       # 8 waves up to 16 rows, 4 above; staggered start
    "xfirst": ["-DR9700_W2_XFIRST"],                     # up to 16 rows: activation loads before the weight prefetch
    "xfirst_w4": ["-DR9700_W2_XFIRST", "-DR9700_W2_WAVES=4"],
}
EXACT = set(VARIANTS)


def build(name, flags):
    cache = Path(os.environ.get("XDG_CACHE_HOME", "/tmp")) / "r9700-w4wmma-variants"
    cache.mkdir(parents=True, exist_ok=True)
    lib = cache / f"w4_wmma_{name}.so"
    subprocess.run([w4_wmma.HIPCC, *w4_wmma.FLAGS, *flags, "-o", str(lib), str(w4_wmma.SOURCE)], check=True)
    so = ctypes.CDLL(str(lib))
    p, i = ctypes.c_void_p, ctypes.c_int
    so.w4_wmma_linear.argtypes = [i, i, i, p, i, p, i, p, i, p, i, p]
    so.w4_wmma_linear.restype = i
    return so


def call(so, x, words, scales):
    m, k = x.shape
    n = words.shape[0]
    y = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    rc = so.w4_wmma_linear(m, n, k, x.data_ptr(), x.stride(0), words.data_ptr(), words.stride(0), scales.data_ptr(),
                           scales.stride(0), y.data_ptr(), y.stride(0), torch.cuda.current_stream().cuda_stream)
    assert rc == 0, rc
    return y


def main():
    libs = {name: build(name, flags) for name, flags in VARIANTS.items()}
    for name, (n, k) in SHAPES.items():
        values = torch.randint(0, 16, (n, k), dtype=torch.int32, device="cuda")
        packed = w4a16.pack_skinny(values)
        scales = (torch.rand(n, k // GROUP, device="cuda") * 0.02 + 0.001).to(torch.bfloat16)
        dense = ((values.float() - 8).reshape(n, -1, GROUP) * scales.float()[:, :, None]).reshape(n, k)
        del values
        nbytes = n * k // 2 + scales.numel() * 2
        copies = max(2, -(-STREAM_BYTES // nbytes))
        ws = [packed] + [packed.clone() for _ in range(copies - 1)]
        ss = [scales] + [scales.clone() for _ in range(copies - 1)]
        for m in ROWS:
            x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
            ref = x.float() @ dense.T
            scale = ref.abs().max().item()
            rec = {"shape": name, "rows": m}
            for v, so in libs.items():
                if v in EXACT:
                    rec[f"err_{v}"] = round((call(so, x, packed, scales).float() - ref).abs().max().item() / scale, 5)
                t = timed(lambda i: call(so, x, ws[i], ss[i]), copies)
                rec[f"gb_s_{v}"] = round(nbytes / t / 1e3, 1)
            print(json.dumps(rec), flush=True)
        del ws, ss, dense, packed, scales
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

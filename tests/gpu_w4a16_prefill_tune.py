"""Card sweep of tile shapes for vLLM's Triton W4A16 prompt kernel (`_triton_w4a16_skinny_fmt_kernel`, the path vLLM
0.35's RDNA hybrid op takes for prompts) at Gemma 4 31B's layer shapes and 2,048-row chunks. vLLM's gfx12 tile table
was tuned on Llama-3.1-8B with groups of 128; with Gemma 4 31B's groups of 32 every tile's depth step is capped at 32.
For each shape: vLLM's own choice and each candidate (block rows, block columns, warps, pipeline stages), with TFLOPS
and the result's largest difference from vLLM's choice. Use: python3 tests/gpu_w4a16_prefill_tune.py (pinned vLLM
image, on the card). Synthetic weights and activations.
"""
import itertools
import json

import torch

from r9700_vllm.kernels import w4a16
from gpu_w4_hip import GROUP, SHAPES
from gpu_w8a8 import timed

M = 2048
TILES = [(128, 128), (128, 256), (256, 128), (256, 64), (64, 256), (256, 256)]
WARPS = (4, 8)
STAGES = (None, 3)


def launch(rh, a, b_q, scales, bm, bn, warps, stages):
    m, k = a.shape
    n = b_q.shape[0]
    c = torch.empty((m, n), dtype=a.dtype, device=a.device)
    extra = {} if stages is None else {"num_stages": stages}
    rh._triton_w4a16_skinny_fmt_kernel[((m + bm - 1) // bm, (n + bn - 1) // bn)](
        a, b_q, scales, scales, scales, c, m, n, k, k // 8, k // GROUP, scales.stride(0), b_q.stride(0), a.stride(0),
        group_size=GROUP, ZP_BIAS=8, HAS_ZP=False, PACKED_DEQUANT=False, HAS_SCALE_ZP_CARRIER=False,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=GROUP, num_warps=warps, **extra)
    return c


def main():
    from vllm.model_executor.kernels.linear.mixed_precision import rdna_hybrid_w4a16 as rh

    for name, (n, k) in SHAPES.items():
        values = torch.randint(0, 16, (n, k), dtype=torch.int32, device="cuda")
        b_q = w4a16.pack_skinny(values)
        del values
        scales = (torch.rand(n, k // GROUP, device="cuda") * 0.02 + 0.001).to(torch.bfloat16)
        a = (torch.randn(M, k, device="cuda") * 0.5).to(torch.bfloat16)
        flops = 2 * M * n * k
        ref = rh.triton_w4a16_skinny_fmt_gemm(a, b_q, scales, GROUP)
        rec = {"shape": name, "rows": M,
               "vllm": round(flops / timed(lambda: rh.triton_w4a16_skinny_fmt_gemm(a, b_q, scales, GROUP)) / 1e6, 1)}
        best = None
        for (bm, bn), warps, stages in itertools.product(TILES, WARPS, STAGES):
            label = f"{bm}x{bn}w{warps}s{stages or 'd'}"
            try:
                diff = (launch(rh, a, b_q, scales, bm, bn, warps, stages).float() - ref.float()).abs().max().item()
                tf = round(flops / timed(lambda: launch(rh, a, b_q, scales, bm, bn, warps, stages)) / 1e6, 1)
            except Exception as e:                      # out of shared memory or registers for this tile
                rec[label] = str(e)[:60]
                continue
            rec[label] = tf
            rec[label + "_diff"] = round(diff, 4)
            if best is None or tf > best[1]:
                best = (label, tf)
        rec["best"] = best
        print(json.dumps(rec), flush=True)
        del b_q, scales, a, ref
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

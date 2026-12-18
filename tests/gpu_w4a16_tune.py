"""Card sweep of the small-batch int4 kernel's tiles at Gemma 4 31B's layer shapes, to find where it can reach the
bandwidth of vLLM's HIP kernel (600+ GB/s) and to set kernels/w4a16.small_config.

For each shape and row count: every configuration (rows per program, columns per step, warps, split of K, one dot per
group or one per tile) timed with weights cycled past the 64 MB last-level cache inside captured graphs; one JSON line
per configuration and the best per case at the end.
Use: python3 tests/gpu_w4a16_tune.py [--rows 1 3 8] [--shapes down qkv ...] (in the pinned vLLM image, on the card).
"""
import argparse
import itertools
import json

import torch

from r9700_vllm.kernels import w4a16

SHAPES = {"qkv": (16384, 5376), "o_sliding": (5376, 8192), "o_global": (5376, 16384), "gate_up": (43008, 5376),
          "down": (5376, 21504)}
GROUP = 32
STREAM_BYTES = 256 << 20


def timed(fn, copies, reps=20):
    fn(0)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(reps):
            fn(i % copies)
    graph.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(3):
        e0.record()
        graph.replay()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1000 / reps)
    return sorted(times)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 8])
    ap.add_argument("--shapes", nargs="*", default=list(SHAPES))
    args = ap.parse_args()
    best = {}
    for name in args.shapes:
        n, k = SHAPES[name]
        packed = w4a16.pack_skinny(torch.randint(0, 16, (n, k), dtype=torch.int32, device="cuda"))
        scales = (torch.rand(n, k // GROUP, device="cuda") * 0.02 + 0.001).to(torch.bfloat16)
        nbytes = n * k // 2 + scales.numel() * 2
        copies = max(2, -(-STREAM_BYTES // nbytes))
        ws = [packed] + [packed.clone() for _ in range(copies - 1)]
        ss = [scales] + [scales.clone() for _ in range(copies - 1)]
        for m in args.rows:
            x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
            ref = w4a16.linear(x, packed, scales, GROUP).float()
            for bn, bk, nw, split, whole in itertools.product((32, 64, 128), (128, 256, 512), (4, 8), (1, 2, 4, 8), (False, True)):
                if k // split < 1024 or (n // bn) * split > 4096:
                    continue
                try:
                    out = w4a16.linear(x, packed, scales, GROUP, split_k=split, block_k=bk, block_n=bn, num_warps=nw, whole=whole)
                    err = ((out.float() - ref).abs().max() / ref.abs().max()).item()
                    us = timed(lambda i: w4a16.linear(x, ws[i], ss[i], GROUP, split_k=split, block_k=bk, block_n=bn,
                                                      num_warps=nw, whole=whole), copies)
                    rec = {"shape": name, "rows": m, "bn": bn, "bk": bk, "nw": nw, "split": split, "whole": whole,
                           "us": round(us, 1), "gb_s": round(nbytes / us / 1e3, 1), "err": round(err, 4)}
                except Exception as e:  # a configuration that does not compile or run is recorded and skipped
                    rec = {"shape": name, "rows": m, "bn": bn, "bk": bk, "nw": nw, "split": split, "whole": whole,
                           "error": type(e).__name__}
                print(json.dumps(rec), flush=True)
                key = f"{name}:{m}"
                if "us" in rec and rec["err"] < 0.02 and (key not in best or rec["us"] < best[key]["us"]):
                    best[key] = rec
        del ws, ss, packed, scales
        torch.cuda.empty_cache()
    print(json.dumps({"best": best}), flush=True)


if __name__ == "__main__":
    main()

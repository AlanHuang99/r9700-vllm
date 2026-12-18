"""Per-shape tuning of the decode lab's fused kernels on the card.

For every weight product of one decode step (QKV, attention output, gate-up, down, output head), times each tile
configuration (rows per program, columns per loop step, warps) with the weights cycled through enough copies to
defeat the 64 MB last-level cache, the launches captured in a graph as in the real step. Prints one JSON line per
configuration and a final line with the best configuration per shape.
Use: python -m r9700_vllm.lab.tune MODEL_DIR [--shapes qkv,o,gu,down,head] [--out FILE] (on the card, in the vLLM image).
"""
import argparse
import json

import torch
import triton

from r9700_vllm.lab import kernels as K
from r9700_vllm.lab import qwen3_ref as ref

STREAM_BYTES = 256 << 20
REPS = 64


def shapes(cfg: ref.Qwen3Config) -> dict:
    hd = cfg.head_dim
    return {
        "qkv": ("norm", (cfg.heads + 2 * cfg.kv_heads) * hd, cfg.hidden),
        "o": ("res", cfg.hidden, cfg.heads * hd),
        "gu": ("norm", 2 * cfg.intermediate, cfg.hidden),
        "down": ("silu", cfg.hidden, cfg.intermediate),
        "head": ("norm", cfg.vocab, cfg.hidden),
    }


def configs(k: int):
    for bn in (1, 2, 4, 8, 16):
        for bk in (256, 512, 1024, 2048):
            if bk > max(k, 256) or bn * bk > 16384:
                continue
            for nw in (1, 2, 4, 8):
                yield bn, bk, nw


def time_shape(kind: str, n: int, k: int, dev="cuda", only=None):
    copies = max(2, -(-STREAM_BYTES // (n * k)))
    ws = [torch.randint(-127, 128, (n, k), dtype=torch.int8, device=dev) for _ in range(copies)]
    s = torch.rand(n, device=dev) * 0.01
    x = torch.randn(k, device=dev).to(torch.bfloat16)
    g = torch.rand(k, device=dev).to(torch.bfloat16)
    a = torch.randn(2 * k, device=dev).to(torch.bfloat16)
    y = torch.zeros(n, dtype=torch.bfloat16, device=dev)
    r = torch.zeros(n, dtype=torch.bfloat16, device=dev)
    out = []
    for bn, bk, nw in (only or configs(k)):
        grid = (triton.cdiv(n, bn),)

        def launch(w):
            if kind == "norm":
                K.norm_w8_kernel[grid](x, g, w, s, y, n, k, 1e-6, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw)
            else:
                K.w8_residual_kernel[grid](a, w, s, r, n, k, SILU_GATE=kind == "silu", BLOCK_N=bn, BLOCK_K=bk, num_warps=nw)

        try:
            launch(ws[0])
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for i in range(REPS):
                    launch(ws[i % copies])
            graph.replay()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            times = []
            for _ in range(5):
                e0.record()
                graph.replay()
                e1.record()
                e1.synchronize()
                times.append(e0.elapsed_time(e1) * 1000 / REPS)
            us = sorted(times)[2]
            out.append({"bn": bn, "bk": bk, "nw": nw, "us": round(us, 2), "gb_s": round(n * k / us / 1e3, 1)})
        except Exception as e:  # a configuration that does not compile or run is recorded and skipped
            out.append({"bn": bn, "bk": bk, "nw": nw, "error": type(e).__name__})
        finally:
            torch.cuda.synchronize()
    del ws
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--shapes", default="qkv,o,gu,down,head")
    ap.add_argument("--out")
    args = ap.parse_args()
    cfg = ref.Qwen3Config.from_hf(json.load(open(f"{args.model_dir}/config.json")))
    best = {}
    for name in args.shapes.split(","):
        kind, n, k = shapes(cfg)[name]
        rows = time_shape(kind, n, k)
        for row in rows:
            print(json.dumps({"shape": name, "n": n, "k": k, **row}), flush=True)
        ok = [row for row in rows if "us" in row]
        b = min(ok, key=lambda row: row["us"])
        best[name] = {"kind": kind, "n": n, "k": k, **b}
    print(json.dumps({"best": best}), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(best, f, indent=1)


if __name__ == "__main__":
    main()

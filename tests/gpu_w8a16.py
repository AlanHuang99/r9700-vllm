"""Card check of the int8 weight-only kernel (run inside the pinned vLLM image on the R9700).

Correctness in bfloat16 against a float64 reference, then timing at Qwen3-0.6B's layer shapes
for 1 to 16 tokens: our kernel against the 16-bit products vLLM uses (its ROCm small-batch
kernel where available, else torch's matrix product). Each timing replays a HIP graph of 50
calls, so launch overhead from Python is excluded. Prints one JSON line per measurement.
"""
import json
import sys

import torch

from r9700_vllm.kernels import w8a16

import os

# Layer shapes (N, K) and layer counts per model; R9700_SHAPES selects the set.
SHAPE_SETS = {
    "qwen3-0.6b": ({"qkv_proj": (4096, 1024), "o_proj": (1024, 2048), "gate_up_proj": (6144, 1024),
                    "down_proj": (1024, 3072), "lm_head": (151936, 1024)}, 28),
    "gemma4-e2b": ({"qkv_proj": (2560, 1536), "o_proj": (1536, 2048), "gate_up_proj": (12288, 1536),
                    "down_proj": (1536, 6144), "lm_head": (262144, 1536)}, 35),
}
SHAPES, LAYERS = SHAPE_SETS[os.environ.get("R9700_SHAPES", "qwen3-0.6b")]


def out(**rec):
    print(json.dumps(rec), flush=True)


def graph_time(fn, calls=50, reps=5):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(calls):
            fn()
    times = []
    for _ in range(reps):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / calls)
    return sorted(times)[len(times) // 2]


def bf16_impl():
    try:
        from vllm.model_executor.layers.utils import dispatch_unquantized_gemm
        impl = dispatch_unquantized_gemm("auto")
        layer = torch.nn.Module()
        return "vllm", lambda x, w: impl(layer, x, w, None)
    except Exception as exc:  # noqa: BLE001
        out(note="vLLM dispatch unavailable: " + type(exc).__name__)
        return "torch", lambda x, w: torch.nn.functional.linear(x, w)


def main():
    dev = "cuda"
    torch.manual_seed(0)
    worst = 0.0
    for name, (n, k) in SHAPES.items():
        w = (torch.randn(n, k, device=dev) * 0.02).to(torch.bfloat16)
        q, scale = w8a16.quantize_per_channel(w)
        for m in (1, 2, 3, 8, 16, 33, 64, 100):
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            y = w8a16.linear(x, q, scale).double()
            ref = x.double() @ (q.double() * scale.double()[:, None]).T
            err = float(((y - ref).abs().max() / ref.abs().max()).item())
            worst = max(worst, err)
    out(test="correctness", max_relative_error=worst, passed=worst < 2e-2)
    label, bf16 = bf16_impl()
    for name, (n, k) in SHAPES.items():
        # Enough distinct weight copies to stream from memory, as in a real step, not from the 64 MB cache.
        copies = max(1, -(-512 * 2**20 // (2 * n * k)))
        ws = [(torch.randn(n, k, device=dev) * 0.02).to(torch.bfloat16) for _ in range(copies)]
        qs = [w8a16.quantize_per_channel(w) for w in ws]
        for m in (1, 2, 4, 8, 16, 32, 64):
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)

            def run_int8():
                for q, scale in qs:
                    w8a16.linear(x, q, scale)

            def run_bf16():
                for w in ws:
                    bf16(x, w)
            t_int8 = graph_time(run_int8, calls=4) / copies
            t_bf16 = graph_time(run_bf16, calls=4) / copies
            out(test="timing", layer=name, n=n, k=k, m=m, kernel=w8a16.kernel_for(m), copies=copies, int8_us=round(t_int8, 2), bf16_us=round(t_bf16, 2), bf16_impl=label,
                speedup=round(t_bf16 / t_int8, 2), int8_gbs=round(n * k / t_int8 / 1e3, 1), bf16_gbs=round(2 * n * k / t_bf16 / 1e3, 1))
    return 0 if worst < 2e-2 else 1


def sweep():
    """Time launch settings per layer shape, streaming weights from memory; print the best per kernel."""
    dev = "cuda"
    torch.manual_seed(0)
    grids = {
        "gemv": [dict(block_n=bn, block_k=bk, num_warps=nw) for bn in (4, 8, 16, 32) for bk in (128, 256, 512, 1024) for nw in (2, 4, 8)],
        "rows": [dict(block_n=bn, block_k=bk, num_warps=nw) for bn in (2, 4, 8, 16) for bk in (256, 512, 1024) for nw in (2, 4, 8)],
        "dot": [dict(block_n=bn, block_k=bk, num_warps=nw, split_k=sk) for bn in (16, 32) for bk in (64, 128, 256)
                for nw in (2, 4) for sk in (1, 2, 4)],
    }
    which = sys.argv[2:] or ["rows:1", "rows:8", "dot:16", "dot:32"]
    fns = {"gemv": w8a16._gemv, "rows": w8a16._rows, "dot": w8a16._dot}
    for kind, m, fn in ((w.split(":")[0], int(w.split(":")[1]), fns[w.split(":")[0]]) for w in which):
        totals = {}
        for name, (n, k) in SHAPES.items():
            copies = max(1, -(-512 * 2**20 // (2 * n * k)))
            qs = [w8a16.quantize_per_channel((torch.randn(n, k, device=dev) * 0.02).to(torch.bfloat16)) for _ in range(copies)]
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            for i, cfg in enumerate(grids[kind]):
                if cfg["block_k"] > max(k, 256):
                    continue
                try:
                    t = graph_time(lambda: [fn(x, q, s, None, **cfg) for q, s in qs], calls=2, reps=3) / copies
                except Exception as exc:  # noqa: BLE001  some settings exceed register or shared-memory limits
                    out(test="sweep", kernel=kind, layer=name, config=cfg, error=type(exc).__name__)
                    continue
                totals.setdefault(i, {})[name] = t
                out(test="sweep", kernel=kind, m=m, layer=name, config=cfg, us=round(t, 2), gbs=round(n * k / t / 1e3, 1))
        # Weight per layer shape as in one Qwen3-0.6B step: 28 of each projection and one output head.
        weights = {name: (1 if name == "lm_head" else LAYERS) for name in SHAPES}
        best = min((i for i in totals if len(totals[i]) == len(SHAPES)),
                   key=lambda i: sum(weights[nm] * totals[i][nm] for nm in SHAPES))
        out(test="sweep_best", kernel=kind, m=m, config=grids[kind][best],
            step_us=round(sum(weights[nm] * totals[best][nm] for nm in SHAPES), 1))


def prefill():
    """Prompt reading: dequantize-then-matmul against the large-tile int8 kernel against 16-bit, per layer shape."""
    dev = "cuda"
    torch.manual_seed(0)
    configs = [dict(block_m=bm, block_n=bn, block_k=bk, num_warps=nw) for bm, bn in ((64, 64), (128, 64), (64, 128), (128, 128))
               for bk in (32, 64) for nw in (4, 8)]
    for name, (n, k) in SHAPES.items():
        if name == "lm_head":
            continue
        w = (torch.randn(n, k, device=dev) * 0.02).to(torch.bfloat16)
        q, scale = w8a16.quantize_per_channel(w)
        for m in (128, 512, 4096):
            x = torch.randn(m, k, device=dev, dtype=torch.bfloat16)
            t_bf16 = graph_time(lambda: torch.nn.functional.linear(x, w), calls=10)
            t_deq = graph_time(lambda: torch.nn.functional.linear(x, (q.to(torch.float32) * scale[:, None]).to(x.dtype)), calls=10)
            best = None
            for cfg in configs:
                try:
                    t = graph_time(lambda: w8a16._gemm(x, q, scale, None, **cfg), calls=10)
                except Exception as exc:  # noqa: BLE001
                    out(test="prefill_error", layer=name, m=m, config=cfg, error=type(exc).__name__)
                    continue
                if best is None or t < best[0]:
                    best = (t, cfg)
            out(test="prefill", layer=name, m=m, bf16_us=round(t_bf16, 1), dequant_us=round(t_deq, 1),
                gemm_us=round(best[0], 1) if best else None, gemm_config=best[1] if best else None)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--prefill"]:
        sys.exit(prefill())
    sys.exit(sweep() if sys.argv[1:2] == ["--sweep"] else main())

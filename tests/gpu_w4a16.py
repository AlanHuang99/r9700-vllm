"""Card check of the small-batch int4 kernel against vLLM's RDNA hybrid int4 dispatch at Gemma 4 31B's layer shapes.

For each shape and row count: our layout equals vLLM's packing; outputs of both kernels against a 16-bit reference;
time per product with weights cycled through enough copies to defeat the 64 MB last-level cache, launches captured
in a graph; GB/s counts the int4 weights and their bfloat16 scales.
Use: python3 tests/gpu_w4a16.py [--rows 1 2 3 ...] (in the pinned vLLM image, on the card).
"""
import argparse
import json

import torch

from r9700_vllm.kernels import w4a16

SHAPES = {"qkv": (16384, 5376), "o_sliding": (5376, 8192), "o_global": (5376, 16384), "gate_up": (43008, 5376),
          "down": (5376, 21504)}
GROUP = 32
STREAM_BYTES = 256 << 20
REPS = 20


def timed(fn, copies, reps=REPS):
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
    for _ in range(5):
        e0.record()
        graph.replay()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1000 / reps)
    return sorted(times)[2]


def main():
    from vllm.model_executor.kernels.linear.mixed_precision import rdna_hybrid_w4a16 as rh
    from vllm.utils.platform_utils import num_compute_units

    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 2, 3, 4, 5, 8, 16])
    ap.add_argument("--shapes", nargs="*", default=list(SHAPES))
    args = ap.parse_args()
    cu = num_compute_units()
    dev = "cuda"
    for name in args.shapes:
        n, k = SHAPES[name]
        values = torch.randint(0, 16, (n, k), dtype=torch.int32, device=dev)
        packed = w4a16.pack_skinny(values)
        assert torch.equal(packed, rh.pack_int4_exllama_shuffle(values)), "layout differs from vLLM's"
        scales = (torch.rand(n, k // GROUP, device=dev) * 0.02 + 0.001).to(torch.bfloat16)
        nbytes = n * k // 2 + scales.numel() * 2
        copies = max(2, -(-STREAM_BYTES // nbytes))
        ws = [packed] + [packed.clone() for _ in range(copies - 1)]
        ss = [scales] + [scales.clone() for _ in range(copies - 1)]
        w8 = [w.view(torch.int8) for w in ws]
        dense = ((values.float() - 8).reshape(n, -1, GROUP) * scales.float()[:, :, None]).reshape(n, k).to(torch.bfloat16)
        del values
        for m in args.rows:
            x = (torch.randn(m, k, device=dev) * 0.5).to(torch.bfloat16)
            ref = (x.float() @ dense.float().T)
            ours = w4a16.linear(x, packed, scales, GROUP)
            theirs = torch.ops.vllm.rdna_hybrid_w4a16_apply(x, w8[0], scales, None, None, cu, GROUP, None, None)
            scale = ref.abs().max().item()
            rec = {"shape": name, "n": n, "k": k, "rows": m, "copies": copies,
                   "err_ours": round((ours.float() - ref).abs().max().item() / scale, 5),
                   "err_vllm": round((theirs.float() - ref).abs().max().item() / scale, 5)}
            t_ours = timed(lambda i: w4a16.linear(x, ws[i], ss[i], GROUP), copies)
            t_vllm = timed(lambda i: torch.ops.vllm.rdna_hybrid_w4a16_apply(x, w8[i], ss[i], None, None, cu, GROUP, None, None), copies)
            rec.update({"us_ours": round(t_ours, 1), "us_vllm": round(t_vllm, 1), "gb_s_ours": round(nbytes / t_ours / 1e3, 1),
                        "gb_s_vllm": round(nbytes / t_vllm / 1e3, 1), "speedup": round(t_vllm / t_ours, 2),
                        "config": w4a16.small_config(m, n, k)})
            print(json.dumps(rec), flush=True)
        del ws, ss, w8, dense, packed, scales
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

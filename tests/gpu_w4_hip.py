"""Card check of the HIP int4 kernel (kernels/w4_hip) against the Triton int4 kernel and vLLM's RDNA hybrid int4 op
at Gemma 4 31B's layer shapes for 1 to 8 rows: errors against a 16-bit reference, time per product with weights cycled
past the 64 MB last-level cache inside captured graphs, GB/s over the int4 weights and their scales.
Use: python3 tests/gpu_w4_hip.py (in the pinned vLLM image, on the card).
"""
import json

import torch

from r9700_vllm.kernels import w4_hip, w4a16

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
    for _ in range(5):
        e0.record()
        graph.replay()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1000 / reps)
    return sorted(times)[2]


def main():
    from vllm.model_executor.kernels.linear.mixed_precision import rdna_hybrid_w4a16  # noqa: F401  registers the op
    from vllm.utils.platform_utils import num_compute_units

    cu = num_compute_units()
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
        for m in (1, 2, 3, 4, 5, 8):
            x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
            ref = x.float() @ dense.T
            scale = ref.abs().max().item()
            y_hip = w4_hip.linear(x, packed, scales)
            y_tri = w4a16.linear(x, packed, scales, GROUP)
            rec = {"shape": name, "rows": m, "err_hip": round((y_hip.float() - ref).abs().max().item() / scale, 5),
                   "err_triton": round((y_tri.float() - ref).abs().max().item() / scale, 5),
                   "split_hip": w4_hip.split_for(n, k)}
            t_hip = timed(lambda i: w4_hip.linear(x, ws[i], ss[i]), copies)
            t_tri = timed(lambda i: w4a16.linear(x, ws[i], ss[i], GROUP), copies)
            t_vllm = timed(lambda i: torch.ops.vllm.rdna_hybrid_w4a16_apply(x, ws[i].view(torch.int8), ss[i], None, None, cu, GROUP,
                                                                           None, None), copies)
            rec.update({"us_hip": round(t_hip, 1), "us_triton": round(t_tri, 1), "us_vllm": round(t_vllm, 1),
                        "gb_s_hip": round(nbytes / t_hip / 1e3, 1), "gb_s_triton": round(nbytes / t_tri / 1e3, 1),
                        "gb_s_vllm": round(nbytes / t_vllm / 1e3, 1)})
            print(json.dumps(rec), flush=True)
        del ws, ss, dense, packed, scales
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

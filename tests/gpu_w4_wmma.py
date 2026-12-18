"""Card check of the matrix-unit int4 kernel (kernels/w4_wmma; its block version and the first, per-row version) against the Triton int4 kernel and vLLM's RDNA hybrid
int4 op at Gemma 4 31B's layer shapes for 1 to 64 rows: errors against a 16-bit reference, time per product with
weights cycled past the 64 MB last-level cache inside captured graphs, GB/s over the int4 weights and their scales.
Use: python3 tests/gpu_w4_wmma.py (in the pinned vLLM image, on the card). The timing method is gpu_w4_hip.py's.
"""
import json

import torch

from r9700_vllm.kernels import w4_wmma, w4a16
from gpu_w4_hip import GROUP, SHAPES, STREAM_BYTES, timed

ROWS = (1, 2, 3, 4, 5, 8, 12, 16, 20, 24, 32, 48, 64)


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
        for m in ROWS:
            x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
            ref = x.float() @ dense.T
            scale = ref.abs().max().item()
            y_mx = w4_wmma.linear(x, packed, scales)
            y_v1 = w4_wmma.linear(x, packed, scales, entry="w4_wmma_linear_v1")
            y_tri = w4a16.linear(x, packed, scales, GROUP)
            rec = {"shape": name, "rows": m, "err_wmma": round((y_mx.float() - ref).abs().max().item() / scale, 5),
                   "err_wmma_v1": round((y_v1.float() - ref).abs().max().item() / scale, 5),
                   "err_triton": round((y_tri.float() - ref).abs().max().item() / scale, 5)}
            t_mx = timed(lambda i: w4_wmma.linear(x, ws[i], ss[i]), copies)
            t_v1 = timed(lambda i: w4_wmma.linear(x, ws[i], ss[i], entry="w4_wmma_linear_v1"), copies)
            t_tri = timed(lambda i: w4a16.linear(x, ws[i], ss[i], GROUP), copies)
            rec.update({"us_wmma": round(t_mx, 1), "us_wmma_v1": round(t_v1, 1), "us_triton": round(t_tri, 1),
                        "gb_s_wmma": round(nbytes / t_mx / 1e3, 1), "gb_s_wmma_v1": round(nbytes / t_v1 / 1e3, 1),
                        "gb_s_triton": round(nbytes / t_tri / 1e3, 1)})
            if m <= 8:
                t_vllm = timed(lambda i: torch.ops.vllm.rdna_hybrid_w4a16_apply(x, ws[i].view(torch.int8), ss[i], None, None,
                                                                               cu, GROUP, None, None), copies)
                rec.update({"us_vllm": round(t_vllm, 1), "gb_s_vllm": round(nbytes / t_vllm / 1e3, 1)})
            print(json.dumps(rec), flush=True)
        del ws, ss, dense, packed, scales
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""Card check of prompt-reading products at Gemma 4 31B's layer shapes: vLLM's Triton W4A16 kernel (the path its RDNA
hybrid op takes for prompts, which reads the int4 weights and unpacks them inside the product), the 16-bit product
on an unpacked copy (hipBLASLt through torch; the copy would not fit for the whole model), and the plugin's 8-bit
product (kernels/w8a8.py: int8 weights per output row, activations quantized per row, timed with the quantization;
the quantization's own time is reported too). TFLOPS per shape and prompt chunk length, and the relative error of
each against the 16-bit product.
Use: python3 tests/gpu_prefill_31b.py (in the pinned vLLM image, on the card). Synthetic weights and activations.
"""
import json

import torch

from r9700_vllm.kernels import w4a16, w8a8, w8a16
from gpu_w4_hip import GROUP, SHAPES
from gpu_w8a8 import timed

ROWS = (512, 2048)


def main():
    from vllm.model_executor.kernels.linear.mixed_precision import rdna_hybrid_w4a16  # noqa: F401  registers the op
    from vllm.utils.platform_utils import num_compute_units

    cu = num_compute_units()
    for name, (n, k) in SHAPES.items():
        values = torch.randint(0, 16, (n, k), dtype=torch.int32, device="cuda")
        packed = w4a16.pack_skinny(values)
        scales = (torch.rand(n, k // GROUP, device="cuda") * 0.02 + 0.001).to(torch.bfloat16)
        dense = ((values.float() - 8).reshape(n, -1, GROUP) * scales.float()[:, :, None]).reshape(n, k).to(torch.bfloat16)
        del values
        q, s = w8a16.quantize_per_channel(dense)
        for m in ROWS:
            x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
            flops = 2 * m * n * k
            ref = x.float() @ dense.float().T
            scale = ref.abs().max().item()

            def vllm_w4():
                return torch.ops.vllm.rdna_hybrid_w4a16_apply(x, packed.view(torch.int8), scales, None, None, cu,
                                                             GROUP, None, None)

            rec = {"shape": name, "rows": m,
                   "err_vllm_w4": round((vllm_w4().float() - ref).abs().max().item() / scale, 5),
                   "err_w8a8": round((w8a8.linear(x, q, s).float() - ref).abs().max().item() / scale, 5)}
            for label, fn in (("vllm_w4", vllm_w4), ("bf16", lambda: x @ dense.T), ("w8a8", lambda: w8a8.linear(x, q, s))):
                rec[f"tflops_{label}"] = round(flops / timed(fn) / 1e6, 1)
            rec["us_quantize_rows"] = round(timed(lambda: w8a8.quantize_rows(x)), 1)   # part of the w8a8 time
            print(json.dumps(rec), flush=True)
        del packed, scales, dense, q, s
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

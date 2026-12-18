"""Card check of 8-bit prompt reading (kernels/w8a8.py) at Qwen3-0.6B's layer shapes against the 16-bit product
(hipBLASLt through torch) and the plugin's int8-weight paths.

For each shape and prompt length: TFLOPS of the 16-bit product, of int8 weights converted once and multiplied in
16 bits, of the W8A16 matrix-unit kernel, and of W8A8 (with and without its activation quantization); the error of
W8A8 against the 16-bit product; whether Triton emitted 8-bit matrix instructions.
Use: python3 tests/gpu_w8a8.py (in the pinned vLLM image, on the card).
"""
import json

import torch

from r9700_vllm.kernels import w8a8, w8a16

SHAPES = {"qkv": (4096, 1024), "o": (1024, 2048), "gate_up": (6144, 1024), "down": (1024, 3072)}


def timed(fn, reps=20):
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(5):
        e0.record()
        for _ in range(reps):
            fn()
        e1.record()
        e1.synchronize()
        times.append(e0.elapsed_time(e1) * 1000 / reps)
    return sorted(times)[2]


def main():
    for name, (n, k) in SHAPES.items():
        w = (torch.randn(n, k, device="cuda") * 0.02).to(torch.bfloat16)
        q, s = w8a16.quantize_per_channel(w)
        wd = w8a16.dequantize(q, s, torch.bfloat16)
        for m in (512, 2048, 4096):
            x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
            flops = 2 * m * n * k
            ref = x.float() @ wd.float().T
            y = w8a8.linear(x, q, s)
            err = ((y.float() - ref).abs().max() / ref.abs().max()).item()
            xq, xs = w8a8.quantize_rows(x)
            yy = torch.empty((m, n), dtype=torch.bfloat16, device="cuda")
            t = {
                "bf16": timed(lambda: torch.nn.functional.linear(x, w)),
                "w8_dequant": timed(lambda: torch.nn.functional.linear(x, w8a16.dequantize(q, s, torch.bfloat16))),
                "w8a16_gemm": timed(lambda: w8a16._gemm(x, q, s, None, 128, 128, 64, 8)),
                "w8a8": timed(lambda: w8a8.linear(x, q, s)),
                "w8a8_product_only": timed(lambda: w8a8._w8a8_kernel[(-(-n // 128), -(-m // 128))](
                    xq, q, xs, s, yy, m, n, k, xq.stride(0), q.stride(0), yy.stride(0), BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, num_warps=8)),
            }
            rec = {"shape": name, "m": m, "n": n, "k": k, "err_w8a8": round(err, 4)}
            rec.update({f"tflops_{key}": round(flops / us / 1e6, 1) for key, us in t.items()})
            print(json.dumps(rec), flush=True)
    # Instructions Triton emitted for the product kernel (a launch returns the compiled kernel).
    xq, xs = w8a8.quantize_rows(x)
    compiled = w8a8._w8a8_kernel[(1, 1)](xq, q, xs, s, yy, m, n, k, xq.stride(0), q.stride(0), yy.stride(0),
                                         BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, num_warps=8)
    asm = compiled.asm.get("amdgcn", "") if hasattr(compiled, "asm") else ""
    print(json.dumps({"int8_matrix_instructions": sum(1 for line in asm.splitlines() if "v_wmma_i32" in line),
                      "bf16_matrix_instructions": sum(1 for line in asm.splitlines() if "v_wmma_f32" in line)}), flush=True)


if __name__ == "__main__":
    main()

"""Card check of the 3-bit kernel (kernels/w3a16.py) at Gemma 4 31B's layer shapes for 1 to 16 rows: error against a
16-bit reference, time per product with weights cycled past the 64 MB last-level cache inside captured graphs, GB/s
over the 3-bit words and the 16-bit scales (groups of 64), for the dense compressed-tensors layout and the repacked
gather-free layout, the HIP integer-dot kernel on the repacked layout (1 to 8 rows), and the same product's time with
the 4-bit Triton kernel.
Use: python3 tests/gpu_w3a16.py (in the pinned vLLM image, on the card).
"""
import json

import torch

from r9700_vllm.kernels import w3_hip, w3a16, w4a16

SHAPES = {"qkv": (16384, 5376), "o_sliding": (5376, 8192), "o_global": (5376, 16384), "gate_up": (43008, 5376),
          "down": (5376, 21504)}
GROUP = 64
STREAM_BYTES = 256 << 20


def pack_dense(q: torch.Tensor) -> torch.Tensor:
    rows, cols = q.shape
    v = (q.to(torch.int64) + 4).reshape(rows, cols // 32, 32)
    words = torch.zeros(rows, cols // 32, 3, dtype=torch.int64, device=q.device)
    for i in range(32):
        w, off = divmod(3 * i, 32)
        words[:, :, w] |= (v[:, :, i] << off) & 0xFFFFFFFF
        if off + 3 > 32:
            words[:, :, w + 1] |= v[:, :, i] >> (32 - off)
    words = words.reshape(rows, cols // 32 * 3)
    return torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)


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
    for name, (n, k) in SHAPES.items():
        q = torch.randint(-4, 4, (n, k), dtype=torch.int8, device="cuda")
        words = pack_dense(q)
        scales = (torch.rand(n, k // GROUP, device="cuda") * 0.02 + 0.001).to(torch.bfloat16)
        dense = (q.float().reshape(n, -1, GROUP) * scales.float()[:, :, None]).reshape(n, k)
        del q
        nbytes = words.numel() * 4 + scales.numel() * 2
        copies = max(2, -(-STREAM_BYTES // nbytes))
        ws = [words] + [words.clone() for _ in range(copies - 1)]
        rep = w3a16.repack(words, k)
        rs = [rep] + [rep.clone() for _ in range(copies - 1)]
        ss = [scales] + [scales.clone() for _ in range(copies - 1)]
        p4 = w4a16.pack_skinny(torch.randint(0, 16, (n, k), dtype=torch.int32, device="cuda"))
        s4 = (torch.rand(n, k // 32, device="cuda") * 0.02).to(torch.bfloat16)
        n4 = n * k // 2 + s4.numel() * 2
        c4 = max(2, -(-STREAM_BYTES // n4))
        w4s = [p4] + [p4.clone() for _ in range(c4 - 1)]
        s4s = [s4] + [s4.clone() for _ in range(c4 - 1)]
        for m in (1, 3, 5, 8, 16):  # 5 rows: verification of 4 drafted tokens
            x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
            ref = x.float() @ dense.T
            y = w3a16.linear(x, words, scales, GROUP)
            err = ((y.float() - ref).abs().max() / ref.abs().max()).item()
            yr = w3a16.linear(x, rep, scales, GROUP, layout="repacked")
            err_r = ((yr.float() - ref).abs().max() / ref.abs().max()).item()
            t3 = timed(lambda i: w3a16.linear(x, ws[i], ss[i], GROUP), copies)
            t3r = timed(lambda i: w3a16.linear(x, rs[i], ss[i], GROUP, layout="repacked"), copies)
            t4 = timed(lambda i: w4a16.linear(x, w4s[i], s4s[i], 32), c4)
            hip = {}
            if m <= 8:
                yh = w3_hip.linear(x, rep, scales, GROUP)
                th = timed(lambda i: w3_hip.linear(x, rs[i], ss[i], GROUP), copies)
                hip = {"err_hip": round(((yh.float() - ref).abs().max() / ref.abs().max()).item(), 5), "us_3bit_hip": round(th, 1),
                       "gb_s_3bit_hip": round(nbytes / th / 1e3, 1), "split_hip": w3_hip.split_for(n, k)}
                if w3_hip.fits_lds(m, k):
                    y2 = w3_hip.linear2(x, rep, scales, GROUP)
                    t2 = timed(lambda i: w3_hip.linear2(x, rs[i], ss[i], GROUP), copies)
                    hip.update({"err_hip2": round(((y2.float() - ref).abs().max() / ref.abs().max()).item(), 5),
                                "us_3bit_hip2": round(t2, 1), "gb_s_3bit_hip2": round(nbytes / t2 / 1e3, 1)})
            print(json.dumps({"shape": name, "rows": m, **hip, "err": round(err, 5), "err_repacked": round(err_r, 5),
                              "us_3bit": round(t3, 1), "us_3bit_repacked": round(t3r, 1), "us_4bit_triton": round(t4, 1),
                              "gb_s_3bit": round(nbytes / t3 / 1e3, 1), "gb_s_3bit_repacked": round(nbytes / t3r / 1e3, 1),
                              "mb_3bit": round(nbytes / 1e6, 1), "mb_4bit": round(n4 / 1e6, 1)}), flush=True)
        # Tiles (rows, values per step, waves) around the default, for decoding (1 row) and 4-draft verification (5 rows).
        for m in (1, 5):
            x = (torch.randn(m, k, device="cuda") * 0.5).to(torch.bfloat16)
            for layout, bufs in (("repacked", rs), ("dense", ws)):
                for bn, bk, nw in ((128, 32, 4), (128, 64, 4), (64, 128, 4), (128, 128, 8), (64, 256, 4)):
                    t = timed(lambda i: w3a16.linear(x, bufs[i], ss[i], GROUP, block_n=bn, block_k=bk, num_warps=nw, layout=layout), copies)
                    print(json.dumps({"shape": name, "rows": m, "layout": layout, "block_n": bn, "block_k": bk, "warps": nw,
                                      "us": round(t, 1), "gb_s": round(nbytes / t / 1e3, 1)}), flush=True)
        del ws, rs, ss, w4s, s4s, dense
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""Small-batch int4 weight-only products for the R9700, on vLLM's skinny int4 layout.

vLLM's RDNA hybrid kernel keeps a compressed-tensors int4 checkpoint as int32 words of eight 4-bit values in ExLlama
order [0, 2, 4, 6, 1, 3, 5, 7] (offset 8, "uint4b8"), with one 16-bit scale per row and group of columns. Its fast
HIP path serves at most 5 token rows, and only while K x rows stays under about 39,000, so the deep products of a
large model (Gemma 4 31B's down projection, K = 21,504) fall to a Triton kernel that streams 1 KB per loop step.
This kernel serves 1 to 64 rows from the same buffers: each program streams BLOCK_N rows by BLOCK_K columns per
step, multiplies one group at a time on the matrix units (the 4-bit values minus 8 are exact in 16 bits) and applies
that group's scales to the float32 partial product; deep products split K over several programs.
"""
import torch
import triton
import triton.language as tl


def pack_skinny(values: torch.Tensor) -> torch.Tensor:
    """[N, K] 4-bit values (0..15, int32) to [N, K // 8] int32 words in ExLlama order, as vLLM stores them."""
    n, k = values.shape
    g = values.to(torch.int64).reshape(n, k // 8, 8)
    word = (g[..., 0] | (g[..., 2] << 4) | (g[..., 4] << 8) | (g[..., 6] << 12)
            | (g[..., 1] << 16) | (g[..., 3] << 20) | (g[..., 5] << 24) | (g[..., 7] << 28))
    return torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)


@triton.jit
def _w4_kernel(x_ptr, w_ptr, s_ptr, out_ptr, M, N, K, K_PER, stride_xm, stride_wn, stride_sn, stride_om,
               GROUP: tl.constexpr, PARTIAL: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
               BLOCK_K: tl.constexpr, WHOLE: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_s = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_ok = rm < M
    n_ok = rn < N
    # Position j of a word holds the value at shift (j // 2) * 4 + (j % 2) * 16 (ExLlama order).
    j = tl.arange(0, GROUP) % 8
    shifts = (j // 2) * 4 + (j % 2) * 16
    k_start = pid_s * K_PER
    k_end = tl.minimum(k_start + K_PER, K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if WHOLE:
        # One dot per step: the whole tile is dequantized with its groups' scales first (16-bit weights, as vLLM).
        jj = tl.arange(0, BLOCK_K) % 8
        shifts_k = (jj // 2) * 4 + (jj % 2) * 16
        for k0 in range(k_start, k_end, BLOCK_K):
            rk = k0 + tl.arange(0, BLOCK_K)
            k_ok = rk < k_end
            x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0.0)
            rw = k0 // 8 + tl.arange(0, BLOCK_K // 8)
            words = tl.load(w_ptr + rn[:, None] * stride_wn + rw[None, :], mask=n_ok[:, None] & (rw < k_end // 8)[None, :], other=0)
            words = tl.interleave(words, words)
            words = tl.interleave(words, words)
            words = tl.interleave(words, words)
            q = (((words >> shifts_k[None, :]) & 0xF) - 8).to(tl.float32)
            rg = k0 // GROUP + tl.arange(0, BLOCK_K // GROUP)
            s = tl.load(s_ptr + rn[:, None] * stride_sn + rg[None, :], mask=n_ok[:, None] & (rg < (k_end + GROUP - 1) // GROUP)[None, :], other=0.0).to(tl.float32)
            w = tl.reshape(tl.reshape(q, (BLOCK_N, BLOCK_K // GROUP, GROUP)) * s[:, :, None], (BLOCK_N, BLOCK_K))
            w = tl.where(k_ok[None, :], w, 0.0)
            acc += tl.dot(x, tl.trans(w.to(x.dtype)), out_dtype=tl.float32)
    else:
        for k0 in range(k_start, k_end, BLOCK_K):
            for g in tl.static_range(BLOCK_K // GROUP):
                kg = k0 + g * GROUP
                rk = kg + tl.arange(0, GROUP)
                k_ok = rk < k_end
                x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0.0)
                rw = kg // 8 + tl.arange(0, GROUP // 8)
                words = tl.load(w_ptr + rn[:, None] * stride_wn + rw[None, :], mask=n_ok[:, None] & (rw < k_end // 8)[None, :], other=0)
                words = tl.interleave(words, words)
                words = tl.interleave(words, words)
                words = tl.interleave(words, words)
                q = ((words >> shifts[None, :]) & 0xF) - 8
                q = tl.where(k_ok[None, :], q, 0)
                part = tl.dot(x, tl.trans(q.to(x.dtype)), out_dtype=tl.float32)
                s = tl.load(s_ptr + rn * stride_sn + kg // GROUP, mask=n_ok & ((rn * 0 + kg) < k_end), other=0.0).to(tl.float32)
                acc += part * s[None, :]
    if PARTIAL:
        tl.store(out_ptr + (pid_s * M + rm[:, None]) * N + rn[None, :], acc, mask=m_ok[:, None] & n_ok[None, :])
    else:
        tl.store(out_ptr + rm[:, None] * stride_om + rn[None, :], acc.to(out_ptr.dtype.element_ty),
                 mask=m_ok[:, None] & n_ok[None, :])


@triton.jit
def _sum_partials_kernel(p_ptr, y_ptr, M, N, SPLIT, stride_ym, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    ok = offs < M * N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, SPLIT):
        acc += tl.load(p_ptr + s * M * N + offs, mask=ok, other=0.0)
    tl.store(y_ptr + (offs // N) * stride_ym + offs % N, acc.to(y_ptr.dtype.element_ty), mask=ok)


CUS = 64


def small_config(m: int, n: int, k: int) -> dict:
    """Tiles for 1 to 64 rows, from the card sweep at Gemma 4 31B's shapes (December 17):
    deep K splits eight ways; medium K with few rows uses 128-row tiles and 8 warps; very wide products dequantize a
    whole 128-column tile per step; the rest splits until there are about four programs per compute unit."""
    if k >= 20000:
        return {"block_n": 64, "block_k": 256, "num_warps": 4, "split_k": 8, "whole": False}
    if k >= 8192 and n <= 8192:
        return {"block_n": 128, "block_k": 256, "num_warps": 8, "split_k": 2, "whole": False}
    if n >= 32768:
        return {"block_n": 64, "block_k": 128, "num_warps": 4, "split_k": 1, "whole": True}
    block_n, block_k = 64, 256
    programs = triton.cdiv(n, block_n)
    split = 1
    while programs * split < 4 * CUS and k // (split * 2) >= 1024:
        split *= 2
    return {"block_n": block_n, "block_k": block_k, "num_warps": 4, "split_k": split, "whole": False}


def linear(x: torch.Tensor, packed: torch.Tensor, scales: torch.Tensor, group: int, split_k: int | None = None,
           block_k: int | None = None, block_n: int | None = None, num_warps: int | None = None,
           whole: bool | None = None) -> torch.Tensor:
    """y = x @ dequant(packed, scales)^T for x (M, K), packed (N, K // 8) int32 words, scales (N, K // group)."""
    m, k = x.shape
    n = packed.shape[0]
    cfg = small_config(m, n, k)
    block_n = block_n or cfg["block_n"]
    block_k = max(group, block_k or cfg["block_k"])
    num_warps = num_warps or cfg["num_warps"]
    split = split_k or cfg["split_k"]
    whole = cfg["whole"] if whole is None else whole
    block_m = 16 if m <= 16 else 32 if m <= 32 else 64
    k_per = triton.cdiv(triton.cdiv(k, split), block_k) * block_k
    split = triton.cdiv(k, k_per)
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(n, block_n), triton.cdiv(m, block_m), split)
    if split == 1:
        _w4_kernel[grid](x, packed, scales, y, m, n, k, k_per, x.stride(0), packed.stride(0), scales.stride(0), y.stride(0),
                         GROUP=group, PARTIAL=False, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, WHOLE=whole, num_warps=num_warps)
        return y
    partials = torch.empty((split, m, n), dtype=torch.float32, device=x.device)
    _w4_kernel[grid](x, packed, scales, partials, m, n, k, k_per, x.stride(0), packed.stride(0), scales.stride(0), 0,
                     GROUP=group, PARTIAL=True, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, WHOLE=whole, num_warps=num_warps)
    block = 1024
    _sum_partials_kernel[(triton.cdiv(m * n, block),)](partials, y, m, n, split, y.stride(0), BLOCK=block)
    return y

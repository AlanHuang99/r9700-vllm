"""3-bit weight-only products on compressed-tensors' dense layout (the format llm-compressor writes for num_bits=3).

Every group of 32 values of a row occupies three 32-bit words: value i sits at bits 3i..3i+2 of the group's 96 bits
(values 10 and 21 straddle two words), stored with an offset of 4; one 16-bit scale covers `group` values of a row.
Small batches (up to 64 rows) run a Triton kernel that unpacks each 32-value block in registers and multiplies on
the matrix units, block by block, applying the block's scale to the float32 partial product; prompt reading
dequantizes the weight to 16 bits and uses the regular matrix product.
"""
import torch
import triton
import triton.language as tl


def unpack(words: torch.Tensor, k: int) -> torch.Tensor:
    """(N, K // 32 * 3) int32 dense 3-bit words to (N, K) int8 values in -4..3 (reference, any device)."""
    n = words.shape[0]
    w = (words.to(torch.int64) & 0xFFFFFFFF).reshape(n, k // 32, 3)
    out = torch.empty((n, k // 32, 32), dtype=torch.int64, device=words.device)
    for i in range(32):
        idx, off = divmod(3 * i, 32)
        v = w[:, :, idx] >> off
        if off > 29:  # values 10 and 21 continue in the next word
            v = v | (w[:, :, idx + 1] << (32 - off))
        out[:, :, i] = v & 7
    return (out - 4).reshape(n, k).to(torch.int8)


def _repacked_shifts(device) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit positions of value v = 4d + e of a block: low two bits at 8e + 2(d mod 4) (word 0 for d < 4, word 1 after),
    third bit at 8e + d (word 2)."""
    v = torch.arange(32, device=device)
    d, e = v // 4, v % 4
    return 8 * e + 2 * (d % 4), 8 * e + d


def repack(words: torch.Tensor, k: int, rows_per_chunk: int = 2048) -> torch.Tensor:
    """Dense compressed-tensors words to the kernels' gather-free layout, same size. For every 32-value block, value
    v = 4d + e (codes 0..7, the offset of 4 kept) has its low two bits at bit 8e + 2(d mod 4) of word 0 (d < 4) or
    word 1 (d >= 4) and its third bit at bit 8e + d of word 2; so the four codes of one 4-byte dot product (d fixed)
    come out as bytes with two shifts and two masks: ((word >> 2(d mod 4)) & 0x03030303) | (((w2 >> d) & 0x01010101) << 2)."""
    n = words.shape[0]
    out = torch.empty_like(words)
    lo_shift, hi_shift = _repacked_shifts(words.device)
    for r0 in range(0, n, rows_per_chunk):
        q = unpack(words[r0:r0 + rows_per_chunk], k).to(torch.int64) + 4  # 0..7
        rows = q.shape[0]
        q = q.reshape(rows, k // 32, 32)
        lo = (q & 3) << lo_shift
        hi = ((q >> 2) & 1) << hi_shift
        w0 = lo[:, :, :16].sum(dim=2)
        w1 = lo[:, :, 16:].sum(dim=2)
        w2 = hi.sum(dim=2)
        blk = torch.stack([w0, w1, w2], dim=2).reshape(rows, k // 32 * 3)
        out[r0:r0 + rows_per_chunk] = torch.where(blk >= 2 ** 31, blk - 2 ** 32, blk).to(torch.int32)
    return out


def unpack_repacked(words: torch.Tensor, k: int) -> torch.Tensor:
    """The repacked layout back to (N, K) int8 values in -4..3 (reference)."""
    n = words.shape[0]
    w = (words.to(torch.int64) & 0xFFFFFFFF).reshape(n, k // 32, 3)
    v = torch.arange(32, device=words.device)
    lo_shift, hi_shift = _repacked_shifts(words.device)
    lo_word = torch.where(v < 16, w[:, :, 0:1], w[:, :, 1:2])
    q = ((lo_word >> lo_shift) & 3) | (((w[:, :, 2:3] >> hi_shift) & 1) << 2)
    return (q - 4).reshape(n, k).to(torch.int8)


@triton.jit
def _block_values_repacked(w_ptr, rn, n_ok, stride_wn, blk):
    """[BLOCK_N, 32] int32 values (0..7) of block `blk` in the repacked layout: three loads per row, no gathers."""
    v = tl.arange(0, 32)
    d = v // 4
    e = v % 4
    base = w_ptr + rn * stride_wn + blk * 3
    w0 = tl.load(base, mask=n_ok, other=0).to(tl.uint32, bitcast=True)
    w1 = tl.load(base + 1, mask=n_ok, other=0).to(tl.uint32, bitcast=True)
    w2 = tl.load(base + 2, mask=n_ok, other=0).to(tl.uint32, bitcast=True)
    lo_word = tl.where((v < 16)[None, :], w0[:, None], w1[:, None])
    lo = (lo_word >> (8 * e + 2 * (d % 4))[None, :].to(tl.uint32)) & 3
    hi = (w2[:, None] >> (8 * e + d)[None, :].to(tl.uint32)) & 1
    return (lo | (hi << 2)).to(tl.int32)


@triton.jit
def _block_values(w_ptr, rn, n_ok, stride_wn, blk):
    """[BLOCK_N, 32] int32 values (0..7) of 32-value block `blk` of rows rn."""
    i = tl.arange(0, 32)
    start = 3 * i
    idx = start >> 5
    off = start & 31
    base = w_ptr + rn[:, None] * stride_wn + blk * 3
    wa = tl.load(base + idx[None, :], mask=n_ok[:, None], other=0).to(tl.uint32, bitcast=True)
    wb = tl.load(base + tl.minimum(idx + 1, 2)[None, :], mask=n_ok[:, None], other=0).to(tl.uint32, bitcast=True)
    lo = wa >> off[None, :].to(tl.uint32)
    spill = (off > 29)[None, :]
    hi = tl.where(spill, wb << tl.where(spill, 32 - off[None, :], 0).to(tl.uint32), 0)
    return ((lo | hi) & 7).to(tl.int32)


@triton.jit
def _w3_kernel(x_ptr, w_ptr, s_ptr, out_ptr, M, N, K, K_PER, stride_xm, stride_wn, stride_sn, stride_om,
               GROUP: tl.constexpr, PARTIAL: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
               BLOCK_K: tl.constexpr, REPACKED: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_s = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_ok = rm < M
    n_ok = rn < N
    k_start = pid_s * K_PER
    k_end = tl.minimum(k_start + K_PER, K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        for b in tl.static_range(BLOCK_K // 32):
            kb = k0 + b * 32
            rk = kb + tl.arange(0, 32)
            k_ok = rk < k_end
            x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0.0)
            if REPACKED:
                q = _block_values_repacked(w_ptr, rn, n_ok & ((rn * 0 + kb) < k_end), stride_wn, kb // 32) - 4
            else:
                q = _block_values(w_ptr, rn, n_ok & ((rn * 0 + kb) < k_end), stride_wn, kb // 32) - 4
            q = tl.where(k_ok[None, :], q, 0)
            part = tl.dot(x, tl.trans(q.to(x.dtype)), out_dtype=tl.float32)
            s = tl.load(s_ptr + rn * stride_sn + kb // GROUP, mask=n_ok & ((rn * 0 + kb) < k_end), other=0.0).to(tl.float32)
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


@triton.jit
def _dequant_kernel(w_ptr, s_ptr, out_ptr, N, K, stride_wn, stride_sn, GROUP: tl.constexpr, BLOCK_N: tl.constexpr,
                    REPACKED: tl.constexpr):
    pid_n = tl.program_id(0)
    blk = tl.program_id(1)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = rn < N
    if REPACKED:
        q = _block_values_repacked(w_ptr, rn, n_ok, stride_wn, blk) - 4
    else:
        q = _block_values(w_ptr, rn, n_ok, stride_wn, blk) - 4
    rk = blk * 32 + tl.arange(0, 32)
    s = tl.load(s_ptr + rn * stride_sn + (blk * 32) // GROUP, mask=n_ok, other=0.0).to(tl.float32)
    tl.store(out_ptr + rn[:, None] * K + rk[None, :], (q.to(tl.float32) * s[:, None]).to(out_ptr.dtype.element_ty),
             mask=n_ok[:, None])


def dequantize(words: torch.Tensor, scales: torch.Tensor, group: int, dtype: torch.dtype, layout: str = "dense") -> torch.Tensor:
    n = words.shape[0]
    k = words.shape[1] // 3 * 32
    out = torch.empty((n, k), dtype=dtype, device=words.device)
    block_n = 64
    _dequant_kernel[(triton.cdiv(n, block_n), k // 32)](words, scales, out, n, k, words.stride(0), scales.stride(0),
                                                        GROUP=group, BLOCK_N=block_n, REPACKED=layout == "repacked")
    return out


SMALL_MAX_M = 64


def linear(x: torch.Tensor, words: torch.Tensor, scales: torch.Tensor, group: int, split_k: int | None = None,
           block_k: int = 32, block_n: int = 128, num_warps: int = 4, layout: str = "dense") -> torch.Tensor:
    """y = x @ dequant(words, scales)^T for x (M, K); words (N, K // 32 * 3) int32 in the dense compressed-tensors
    layout or the repacked one (`repack`); scales (N, K // group).

    Default tiles from gfx1201 code compiled without the card (December 17): 128 rows, 32 values per step and 4 waves
    keep both layouts free of register spills for 16 to 64 activation rows; 256 values per step spilled in both
    (680 bytes of scratch per thread for the dense layout, 2,528 for the repacked one)."""
    m, k = x.shape
    n = words.shape[0]
    rep = layout == "repacked"
    if m > SMALL_MAX_M:
        return x @ dequantize(words, scales, group, x.dtype, layout).T
    if split_k is None:
        programs = triton.cdiv(n, block_n)
        split_k = 1
        while programs * split_k < 256 and k // (split_k * 2) >= 1024:
            split_k *= 2
    block_m = 16 if m <= 16 else 32 if m <= 32 else 64
    k_per = triton.cdiv(triton.cdiv(k, split_k), block_k) * block_k
    split = triton.cdiv(k, k_per)
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(n, block_n), triton.cdiv(m, block_m), split)
    if split == 1:
        _w3_kernel[grid](x, words, scales, y, m, n, k, k_per, x.stride(0), words.stride(0), scales.stride(0), y.stride(0),
                         GROUP=group, PARTIAL=False, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, REPACKED=rep,
                         num_warps=num_warps)
        return y
    partials = torch.empty((split, m, n), dtype=torch.float32, device=x.device)
    _w3_kernel[grid](x, words, scales, partials, m, n, k, k_per, x.stride(0), words.stride(0), scales.stride(0), 0,
                     GROUP=group, PARTIAL=True, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, REPACKED=rep,
                     num_warps=num_warps)
    block = 1024
    _sum_partials_kernel[(triton.cdiv(m * n, block),)](partials, y, m, n, split, y.stride(0), BLOCK=block)
    return y

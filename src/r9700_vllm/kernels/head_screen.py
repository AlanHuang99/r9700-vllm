"""Screened output head for greedy decoding: a 1-bit copy of the head ranks the vocabulary, and exact int8 scores are
computed only for the best-ranked candidates.

The output head is read in full at every step (Gemma 4: 262,144 words x 5,376, 2.8 GB in 16 bits, 1.4 GB in int8).
The screen keeps one sign bit per weight and one magnitude per row (176 MB for Gemma 4 31B): a row's screen score is
mag * hs * sum(sign * q(x)), with q(x) the int8 activation and hs its scale, computed from the activation's eight
bit-planes with population counts. The top `candidates` rows by screen score get their exact int8 scores; every
other word gets -inf, so greedy decoding picks the same token as the full int8 head whenever that token is among the
candidates. Sampling at a temperature above zero would see a truncated distribution: use for greedy serving only.
"""
import os

import torch
import triton
import triton.language as tl

_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"


def pack_signs(w: torch.Tensor, rows_per_chunk: int = 4096) -> torch.Tensor:
    """[V, H] head (int8 or floating) to [V, H // 32] int32 sign words: bit b of word i is 1 when w[v, i * 32 + b] > 0.
    Works through the rows in chunks, so a 262,144-word head never needs a large temporary."""
    v, h = w.shape
    out = torch.empty((v, h // 32), dtype=torch.int32, device=w.device)
    shifts = torch.arange(32, device=w.device)
    for r0 in range(0, v, rows_per_chunk):
        bits = (w[r0:r0 + rows_per_chunk] > 0).to(torch.int64).reshape(-1, h // 32, 32)
        words = (bits << shifts).sum(dim=2)
        out[r0:r0 + rows_per_chunk] = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    return out


def row_magnitudes(w: torch.Tensor, rows_per_chunk: int = 4096) -> torch.Tensor:
    """Mean absolute value of every row, float32, in row chunks."""
    out = torch.empty(w.shape[0], dtype=torch.float32, device=w.device)
    for r0 in range(0, w.shape[0], rows_per_chunk):
        out[r0:r0 + rows_per_chunk] = w[r0:r0 + rows_per_chunk].float().abs().mean(dim=1)
    return out


def quantize_activation(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row symmetric int8 (as int32 values) and scale: x ~= xq * hs[:, None]."""
    hs = x.float().abs().amax(dim=1).clamp(min=1e-20) / 127.0
    xq = torch.round(x.float() / hs[:, None]).clamp_(-127, 127).to(torch.int32)
    return xq, hs


def _planes(xq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[M, H] int8 values to [M, 8, H // 32] int32 bit-plane words (two's complement, bit 7 weighs -128) and the
    row sums."""
    m, h = xq.shape
    u = (xq.to(torch.int64) & 0xFF).reshape(m, h // 32, 32)
    shifts = torch.arange(32, device=xq.device)
    planes = torch.stack([(((u >> p) & 1) << shifts).sum(dim=2) for p in range(8)], dim=1)
    planes = torch.where(planes >= 2 ** 31, planes - 2 ** 32, planes).to(torch.int32).contiguous()
    return planes, xq.sum(dim=1).to(torch.int32)


@triton.jit
def _popc(x, USE_ASM: tl.constexpr):
    if USE_ASM:
        return tl.inline_asm_elementwise("v_bcnt_u32_b32 $0, $1, 0", "=v,v", [x], dtype=tl.int32, is_pure=True, pack=1)
    else:
        x = x - ((x >> 1) & 0x55555555)
        x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
        x = (x + (x >> 4)) & 0x0F0F0F0F
        return ((x * 0x01010101) >> 24) & 0xFF


@triton.jit
def _screen_kernel(sign_ptr, mag_ptr, planes_ptr, hsum_ptr, hs_ptr, out_ptr, V, W, stride_om,
                   M: tl.constexpr, BLOCK_V: tl.constexpr, BLOCK_W: tl.constexpr, USE_ASM: tl.constexpr):
    pid = tl.program_id(0)
    rv = pid * BLOCK_V + tl.arange(0, BLOCK_V)
    v_ok = rv < V
    mag = tl.load(mag_ptr + rv, mask=v_ok, other=0.0)
    for m in tl.static_range(M):
        wh = tl.zeros((BLOCK_V,), dtype=tl.int32)
        for w0 in range(0, W, BLOCK_W):
            rw = w0 + tl.arange(0, BLOCK_W)
            w_ok = rw < W
            s = tl.load(sign_ptr + rv[:, None] * W + rw[None, :], mask=v_ok[:, None] & w_ok[None, :], other=0)
            for p in tl.static_range(8):
                pl = tl.load(planes_ptr + (m * 8 + p) * W + rw, mask=w_ok, other=0)
                c = tl.sum(_popc(s & pl[None, :], USE_ASM), axis=1)
                if p == 7:
                    wh -= c * 128
                else:
                    wh += c * (1 << p)
        hsum = tl.load(hsum_ptr + m)
        hs = tl.load(hs_ptr + m)
        tl.store(out_ptr + m * stride_om + rv, mag * hs * (2 * wh - hsum).to(tl.float32), mask=v_ok)


def screen_scores(signs: torch.Tensor, mag: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Screen score of every row for each activation row: [M, V] float32."""
    m = x.shape[0]
    v, w = signs.shape
    xq, hs = quantize_activation(x)
    planes, hsum = _planes(xq)
    out = torch.empty((m, v), dtype=torch.float32, device=x.device)
    block_v, block_w = 64, 32
    _screen_kernel[(triton.cdiv(v, block_v),)](signs, mag, planes, hsum, hs.float().contiguous(), out, v, w, out.stride(0),
                                               M=m, BLOCK_V=block_v, BLOCK_W=block_w, USE_ASM=not _INTERPRET)
    return out


@triton.jit
def _candidate_kernel(x_ptr, q_ptr, s_ptr, idx_ptr, out_ptr, H, C, stride_xm,
                      HAS_SCALE: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_H: tl.constexpr):
    m = tl.program_id(0)
    pc = tl.program_id(1)
    rc = pc * BLOCK_C + tl.arange(0, BLOCK_C)
    c_ok = rc < C
    rows = tl.load(idx_ptr + m * C + rc, mask=c_ok, other=0)
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        rh = h0 + tl.arange(0, BLOCK_H)
        h_ok = rh < H
        xv = tl.load(x_ptr + m * stride_xm + rh, mask=h_ok, other=0.0).to(tl.float32)
        wv = tl.load(q_ptr + rows[:, None].to(tl.int64) * H + rh[None, :], mask=c_ok[:, None] & h_ok[None, :], other=0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    if HAS_SCALE:
        acc = acc * tl.load(s_ptr + rows, mask=c_ok, other=0.0)
    tl.store(out_ptr + m * C + rc, acc, mask=c_ok)


def screened_logits(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor | None, signs: torch.Tensor, mag: torch.Tensor,
                    candidates: int = 1024) -> torch.Tensor:
    """[M, V] float32 logits: exact scores for each row's `candidates` best screen scores, -inf elsewhere. `q` is
    the head itself: int8 rows with `scale`, or 16-bit rows with scale None (then the candidates' scores are those
    of the unquantized head)."""
    scores = screen_scores(signs, mag, x)
    m, v = scores.shape
    c = min(candidates, v)
    idx = scores.topk(c, dim=1).indices.to(torch.int32).contiguous()
    exact = torch.empty((m, c), dtype=torch.float32, device=x.device)
    xc = x if x.stride(1) == 1 else x.contiguous()
    block_c, block_h = 32, 256
    _candidate_kernel[(m, triton.cdiv(c, block_c))](xc, q, scale if scale is not None else mag, idx, exact, q.shape[1], c,
                                                     xc.stride(0), HAS_SCALE=scale is not None, BLOCK_C=block_c, BLOCK_H=block_h)
    logits = torch.full((m, v), float("-inf"), dtype=torch.float32, device=x.device)
    logits.scatter_(1, idx.long(), exact)
    return logits

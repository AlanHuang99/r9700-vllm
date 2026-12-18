"""Fused Triton kernels for one decode step at batch 1 (int8 weights, one scale per output row).

Each kernel folds the small steps around a weight product into the product itself, so a transformer
layer runs as six launches instead of about eleven: RMSNorm into the following product, the residual
add into the product's epilogue, SiLU-times-up into the down product's input, and the per-head
normalisation, rotary embedding and KV-cache write into one kernel. The step's position lives in
device memory, so a captured graph replays without host synchronisation.
"""
import triton
import triton.language as tl


@triton.jit
def norm_w8_kernel(x_ptr, g_ptr, w_ptr, s_ptr, y_ptr, N, K, eps, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """y = W @ (rmsnorm(x) * g), W int8 (N, K) with row scales s; every program recomputes the norm."""
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = rn < N
    sq = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        xv = tl.load(x_ptr + rk, mask=rk < K, other=0.0).to(tl.float32)
        sq += xv * xv
    rstd = 1.0 / tl.sqrt(tl.sum(sq, axis=0) / K + eps)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        k_ok = rk < K
        xv = tl.load(x_ptr + rk, mask=k_ok, other=0.0).to(tl.float32) * rstd * tl.load(g_ptr + rk, mask=k_ok, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + rn[:, None] * K + rk[None, :], mask=n_ok[:, None] & k_ok[None, :], other=0).to(tl.float32)
        acc += tl.sum(wv * xv[None, :], axis=1)
    acc = acc * tl.load(s_ptr + rn, mask=n_ok, other=0.0)
    tl.store(y_ptr + rn, acc.to(y_ptr.dtype.element_ty), mask=n_ok)


@triton.jit
def w8_residual_kernel(a_ptr, w_ptr, s_ptr, r_ptr, N, K, SILU_GATE: tl.constexpr,
                       BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    """r += W @ a. With SILU_GATE, a is silu(gu[:K]) * gu[K:2K] computed while loading (gu = a_ptr)."""
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = rn < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        k_ok = rk < K
        if SILU_GATE:
            gv = tl.load(a_ptr + rk, mask=k_ok, other=0.0).to(tl.float32)
            uv = tl.load(a_ptr + K + rk, mask=k_ok, other=0.0).to(tl.float32)
            av = gv / (1.0 + tl.exp(-gv)) * uv
        else:
            av = tl.load(a_ptr + rk, mask=k_ok, other=0.0).to(tl.float32)
        wv = tl.load(w_ptr + rn[:, None] * K + rk[None, :], mask=n_ok[:, None] & k_ok[None, :], other=0).to(tl.float32)
        acc += tl.sum(wv * av[None, :], axis=1)
    acc = acc * tl.load(s_ptr + rn, mask=n_ok, other=0.0)
    old = tl.load(r_ptr + rn, mask=n_ok, other=0.0).to(tl.float32)
    tl.store(r_ptr + rn, (old + acc).to(r_ptr.dtype.element_ty), mask=n_ok)


@triton.jit
def qkv_post_kernel(qkv_ptr, qn_ptr, kn_ptr, cos_ptr, sin_ptr, pos_ptr, q_ptr, kc_ptr, vc_ptr,
                    HEADS: tl.constexpr, KV_HEADS: tl.constexpr, HD: tl.constexpr, MAX_LEN, eps):
    """Per head: RMSNorm with the head weight, rotary embedding at the step's position; K and V go to the cache."""
    h = tl.program_id(0)
    pos = tl.load(pos_ptr)
    half: tl.constexpr = HD // 2
    r = tl.arange(0, half)
    cos = tl.load(cos_ptr + pos * half + r)
    sin = tl.load(sin_ptr + pos * half + r)
    if h < HEADS:
        x1 = tl.load(qkv_ptr + h * HD + r).to(tl.float32)
        x2 = tl.load(qkv_ptr + h * HD + half + r).to(tl.float32)
        rstd = 1.0 / tl.sqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / HD + eps)
        x1 = x1 * rstd * tl.load(qn_ptr + r).to(tl.float32)
        x2 = x2 * rstd * tl.load(qn_ptr + half + r).to(tl.float32)
        tl.store(q_ptr + h * HD + r, (x1 * cos - x2 * sin).to(q_ptr.dtype.element_ty))
        tl.store(q_ptr + h * HD + half + r, (x2 * cos + x1 * sin).to(q_ptr.dtype.element_ty))
    elif h < HEADS + KV_HEADS:
        kh = h - HEADS
        x1 = tl.load(qkv_ptr + h * HD + r).to(tl.float32)
        x2 = tl.load(qkv_ptr + h * HD + half + r).to(tl.float32)
        rstd = 1.0 / tl.sqrt((tl.sum(x1 * x1, axis=0) + tl.sum(x2 * x2, axis=0)) / HD + eps)
        x1 = x1 * rstd * tl.load(kn_ptr + r).to(tl.float32)
        x2 = x2 * rstd * tl.load(kn_ptr + half + r).to(tl.float32)
        dst = kc_ptr + (kh * MAX_LEN + pos) * HD
        tl.store(dst + r, (x1 * cos - x2 * sin).to(kc_ptr.dtype.element_ty))
        tl.store(dst + half + r, (x2 * cos + x1 * sin).to(kc_ptr.dtype.element_ty))
    else:
        vh = h - HEADS - KV_HEADS
        rr = tl.arange(0, HD)
        v = tl.load(qkv_ptr + (HEADS + KV_HEADS + vh) * HD + rr)
        tl.store(vc_ptr + (vh * MAX_LEN + pos) * HD + rr, v.to(vc_ptr.dtype.element_ty))


@triton.jit
def decode_attn_kernel(q_ptr, kc_ptr, vc_ptr, pos_ptr, o_ptr, MAX_LEN, scale,
                       GROUP: tl.constexpr, HD: tl.constexpr, BLOCK_T: tl.constexpr):
    """One query head over cached positions 0..pos with an online softmax; GQA via GROUP query heads per KV head."""
    h = tl.program_id(0)
    kh = h // GROUP
    pos = tl.load(pos_ptr)
    d = tl.arange(0, HD)
    q = tl.load(q_ptr + h * HD + d).to(tl.float32) * scale
    m = tl.full([], -float("inf"), tl.float32)
    l = tl.full([], 0.0, tl.float32)
    acc = tl.zeros((HD,), dtype=tl.float32)
    for t0 in range(0, pos + 1, BLOCK_T):
        t = t0 + tl.arange(0, BLOCK_T)
        t_ok = t <= pos
        kv = tl.load(kc_ptr + (kh * MAX_LEN + t[:, None]) * HD + d[None, :], mask=t_ok[:, None], other=0.0).to(tl.float32)
        sc = tl.sum(kv * q[None, :], axis=1)
        sc = tl.where(t_ok, sc, -float("inf"))
        m_new = tl.maximum(m, tl.max(sc, axis=0))
        p = tl.exp(sc - m_new)
        alpha = tl.exp(m - m_new)
        vv = tl.load(vc_ptr + (kh * MAX_LEN + t[:, None]) * HD + d[None, :], mask=t_ok[:, None], other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * vv, axis=0)
        l = l * alpha + tl.sum(p, axis=0)
        m = m_new
    tl.store(o_ptr + h * HD + d, (acc / l).to(o_ptr.dtype.element_ty))

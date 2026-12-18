"""Int8 weight-only linear layers: int8 weights with one scale per output channel, 16-bit activations.

For up to ROWS_MAX_M tokens a Triton kernel multiplies and adds in registers, using each loaded
weight tile for every row; for up to DOT_MAX_M tokens a second kernel converts each int8 weight
tile to 16 bits in registers and uses the matrix units (tl.dot); up to GEMM_MAX_M tokens the same
kernel runs with large tiles. Both read each int8 weight once per step, half the bytes of a 16-bit
weight. Longer prompts convert the weight to 16 bits in one pass and use the regular matrix
product, whose cost is dominated by the arithmetic.
"""
import os

import torch
import triton
import triton.language as tl

GEMV_MAX_M = 2
ROWS_MAX_M = 4
DOT_MAX_M = 64
GEMM_MAX_M = 512


def quantize_per_channel(weight: torch.Tensor, rows_per_chunk: int = 16384) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 per output channel: weight ~= q * scale[:, None], |q| <= 127.

    Works through the rows in chunks, so a large output head (Gemma 4: 262,144 x 5,376) never needs a float32 copy
    of the whole matrix on the card."""
    n = weight.shape[0]
    q = torch.empty(weight.shape, dtype=torch.int8, device=weight.device)
    scale = torch.empty(n, dtype=torch.float32, device=weight.device)
    for r0 in range(0, n, rows_per_chunk):
        w = weight[r0:r0 + rows_per_chunk].float()
        s = w.abs().amax(dim=1).clamp(min=1e-12) / 127.0
        q[r0:r0 + rows_per_chunk] = torch.round(w / s[:, None]).clamp_(-127, 127).to(torch.int8)
        scale[r0:r0 + rows_per_chunk] = s
    return q, scale


@triton.jit
def _w8a16_kernel(x_ptr, w_ptr, s_ptr, b_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
                  HAS_BIAS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = tl.arange(0, BLOCK_M)
    n_ok = rn < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        k_ok = rk < K
        w = tl.load(w_ptr + rn[:, None] * stride_wn + rk[None, :], mask=n_ok[:, None] & k_ok[None, :], other=0).to(tl.float32)
        x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :], mask=(rm[:, None] < M) & k_ok[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(x[:, None, :] * w[None, :, :], axis=2)
    acc = acc * tl.load(s_ptr + rn, mask=n_ok, other=0.0)[None, :]
    if HAS_BIAS:
        acc += tl.load(b_ptr + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :], acc.to(y_ptr.dtype.element_ty),
             mask=(rm[:, None] < M) & n_ok[None, :])


# Launch settings, chosen on the card by tests/gpu_w8a16.py --sweep (December 17, one hardware queue,
# weights streamed from memory, Qwen3-0.6B shapes): narrow outputs (N <= 2048) want more programs,
# hence two output rows per program in the row kernel and a K split in the matrix-unit kernel.
GEMV_CONFIG = {"block_n": 8, "block_k": 1024, "num_warps": 4}


def rows_config(m: int, n: int) -> dict:
    block_n = 2 if n <= 2048 or n >= 65536 else 8
    return {"block_n": block_n, "block_k": 1024, "num_warps": 2 if block_n == 2 or m > 2 else 4}


def dot_config(m: int, n: int) -> dict:
    # Gemma 4 E2B and Qwen3-0.6B sweeps: from 5 tokens the matrix-unit kernel beats the row kernel.
    split_k = 4 if n <= 2560 else 2 if n <= 8192 else 1
    return {"block_n": 32, "block_k": 256 if split_k == 1 else 128, "num_warps": 2, "split_k": split_k}

def _gemv(x, q, scale, bias, block_n=None, block_k=None, num_warps=None):
    m, k = x.shape
    n = q.shape[0]
    block_n = block_n or GEMV_CONFIG["block_n"]
    block_k = block_k or GEMV_CONFIG["block_k"]
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _w8a16_kernel[(triton.cdiv(n, block_n),)](
        x, q, scale, bias if bias is not None else scale, y, m, n, k, x.stride(0), q.stride(0), y.stride(0),
        HAS_BIAS=bias is not None, BLOCK_M=max(1, triton.next_power_of_2(m)), BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=num_warps or GEMV_CONFIG["num_warps"])
    return y


@triton.jit
def _w8a16_rows_kernel(x_ptr, w_ptr, s_ptr, b_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
                       HAS_BIAS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # One weight tile per loop step serves every row; rows are reduced one at a time so only
    # a (BLOCK_N, BLOCK_K) product is live, not (BLOCK_M, BLOCK_N, BLOCK_K).
    pid = tl.program_id(0)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rm = tl.arange(0, BLOCK_M)
    n_ok = rn < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        k_ok = rk < K
        w = tl.load(w_ptr + rn[:, None] * stride_wn + rk[None, :], mask=n_ok[:, None] & k_ok[None, :], other=0).to(tl.float32)
        for i in tl.static_range(BLOCK_M):
            x = tl.load(x_ptr + i * stride_xm + rk, mask=k_ok & ((rk * 0 + i) < M), other=0.0).to(tl.float32)
            part = tl.sum(w * x[None, :], axis=1)
            acc = tl.where(rm[:, None] == i, acc + part[None, :], acc)
    acc = acc * tl.load(s_ptr + rn, mask=n_ok, other=0.0)[None, :]
    if HAS_BIAS:
        acc += tl.load(b_ptr + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :], acc.to(y_ptr.dtype.element_ty),
             mask=(rm[:, None] < M) & n_ok[None, :])


@triton.jit
def _w8a16_dot_kernel(x_ptr, w_ptr, s_ptr, b_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
                      HAS_BIAS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_ok = rm < M
    n_ok = rn < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        k_ok = rk < K
        x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0.0)
        w = tl.load(w_ptr + rn[None, :] * stride_wn + rk[:, None], mask=n_ok[None, :] & k_ok[:, None], other=0)
        acc += tl.dot(x, w.to(x.dtype), out_dtype=tl.float32)
    acc = acc * tl.load(s_ptr + rn, mask=n_ok, other=0.0)[None, :]
    if HAS_BIAS:
        acc += tl.load(b_ptr + rn, mask=n_ok, other=0.0).to(tl.float32)[None, :]
    tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :], acc.to(y_ptr.dtype.element_ty), mask=m_ok[:, None] & n_ok[None, :])


@triton.jit
def _w8a16_dot_partial_kernel(x_ptr, w_ptr, p_ptr, M, N, K, K_PER, stride_xm, stride_wn,
                              BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Split-K: program (n, m, s) sums its K slice into partials[s, m, n], unscaled.
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_s = tl.program_id(2)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_ok = rm < M
    n_ok = rn < N
    k_start = pid_s * K_PER
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(k_start, k_start + K_PER, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        k_ok = (rk < K) & (rk < k_start + K_PER)
        x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0.0)
        w = tl.load(w_ptr + rn[None, :] * stride_wn + rk[:, None], mask=n_ok[None, :] & k_ok[:, None], other=0)
        acc += tl.dot(x, w.to(x.dtype), out_dtype=tl.float32)
    tl.store(p_ptr + (pid_s * M + rm[:, None]) * N + rn[None, :], acc, mask=m_ok[:, None] & n_ok[None, :])


@triton.jit
def _split_k_finish_kernel(p_ptr, s_ptr, b_ptr, y_ptr, M, N, SPLIT, stride_ym,
                           HAS_BIAS: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    ok = offs < M * N
    m = offs // N
    n = offs % N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(0, SPLIT):
        acc += tl.load(p_ptr + s * M * N + offs, mask=ok, other=0.0)
    acc = acc * tl.load(s_ptr + n, mask=ok, other=0.0)
    if HAS_BIAS:
        acc += tl.load(b_ptr + n, mask=ok, other=0.0).to(tl.float32)
    tl.store(y_ptr + m * stride_ym + n, acc.to(y_ptr.dtype.element_ty), mask=ok)


def _dot(x, q, scale, bias, block_n=None, block_k=None, num_warps=None, split_k=None):
    m, k = x.shape
    n = q.shape[0]
    block_m = 16 if m <= 16 else 32 if m <= 32 else 64
    cfg = dot_config(m, n)
    block_n = block_n or cfg["block_n"]
    block_k = block_k or cfg["block_k"]
    num_warps = num_warps or cfg["num_warps"]
    split_k = split_k or cfg["split_k"]
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if split_k <= 1:
        _w8a16_dot_kernel[(triton.cdiv(n, block_n), triton.cdiv(m, block_m))](
            x, q, scale, bias if bias is not None else scale, y, m, n, k, x.stride(0), q.stride(0), y.stride(0),
            HAS_BIAS=bias is not None, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=num_warps)
        return y
    k_per = triton.cdiv(triton.cdiv(k, split_k), block_k) * block_k
    split_k = triton.cdiv(k, k_per)
    partials = torch.empty((split_k, m, n), dtype=torch.float32, device=x.device)
    _w8a16_dot_partial_kernel[(triton.cdiv(n, block_n), triton.cdiv(m, block_m), split_k)](
        x, q, partials, m, n, k, k_per, x.stride(0), q.stride(0),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=num_warps)
    block = 1024
    _split_k_finish_kernel[(triton.cdiv(m * n, block),)](
        partials, scale, bias if bias is not None else scale, y, m, n, split_k, y.stride(0),
        HAS_BIAS=bias is not None, BLOCK=block)
    return y


def _rows(x, q, scale, bias, block_n=None, block_k=None, num_warps=None):
    m, k = x.shape
    n = q.shape[0]
    cfg = rows_config(m, n)
    block_n = block_n or cfg["block_n"]
    block_k = block_k or cfg["block_k"]
    num_warps = num_warps or cfg["num_warps"]
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _w8a16_rows_kernel[(triton.cdiv(n, block_n),)](
        x, q, scale, bias if bias is not None else scale, y, m, n, k, x.stride(0), q.stride(0), y.stride(0),
        HAS_BIAS=bias is not None, BLOCK_M=max(1, triton.next_power_of_2(m)), BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=num_warps)
    return y


# R9700_INT8_KERNEL=gemv|rows|dot forces one kernel up to DOT_MAX_M tokens, for comparisons on the card.
_FORCED = os.environ.get("R9700_INT8_KERNEL")


@triton.jit
def _dequant_kernel(q_ptr, s_ptr, w_ptr, N, K, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    ok = col < K
    v = tl.load(q_ptr + row * K + col, mask=ok, other=0).to(tl.float32) * tl.load(s_ptr + row)
    tl.store(w_ptr + row * K + col, v.to(w_ptr.dtype.element_ty), mask=ok)


def dequantize(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """One pass from int8 and per-row scales to a 16-bit weight (reads 1 byte, writes 2 per weight)."""
    n, k = q.shape
    w = torch.empty((n, k), dtype=dtype, device=q.device)
    block_k = 1024
    _dequant_kernel[(n, triton.cdiv(k, block_k))](q, scale, w, n, k, BLOCK_K=block_k)
    return w


def _gemm(x, q, scale, bias, block_m=128, block_n=128, block_k=64, num_warps=8):
    """Prompt reading: the matrix-unit kernel with large tiles, int8 tiles converted in registers."""
    m, k = x.shape
    n = q.shape[0]
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    _w8a16_dot_kernel[(triton.cdiv(n, block_n), triton.cdiv(m, block_m))](
        x, q, scale, bias if bias is not None else scale, y, m, n, k, x.stride(0), q.stride(0), y.stride(0),
        HAS_BIAS=bias is not None, BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=num_warps)
    return y


# R9700_W8A8_PROMPT=N: prompt products of N or more tokens quantize the activations to int8 per row and multiply on
# the 8-bit matrix units (kernels/w8a8.py): 1.3 to 1.5 times the 16-bit product at 2,048 to 4,096 tokens on the card,
# with about 1% error from the 8-bit activations. 0 (default) keeps the 16-bit path.
_W8A8_MIN_M = int(os.environ.get("R9700_W8A8_PROMPT", "0"))


def kernel_for(m: int) -> str:
    if _FORCED and m <= DOT_MAX_M:
        return _FORCED
    if m <= ROWS_MAX_M:
        return "rows"
    if _W8A8_MIN_M and m >= _W8A8_MIN_M:
        return "w8a8"
    return "dot" if m <= DOT_MAX_M else "gemm" if m <= GEMM_MAX_M else "dequant"


def linear(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """y = x @ (q * scale)^T + bias for x of shape (..., K), q (N, K) int8, scale (N,) float32."""
    shape = x.shape
    x2 = x.reshape(-1, shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    kind = kernel_for(x2.shape[0])
    if kind == "rows":
        y = _rows(x2, q, scale, bias)
    elif kind == "gemv":
        y = _gemv(x2, q, scale, bias)
    elif kind == "dot":
        y = _dot(x2, q, scale, bias)
    elif kind == "w8a8":
        from r9700_vllm.kernels import w8a8

        y = w8a8.linear(x2, q, scale)
        if bias is not None:
            y = y + bias
    elif kind == "gemm":
        cfg = (64, 64, 64, 8) if x2.shape[0] <= 128 else (64, 128, 64, 8)
        y = _gemm(x2, q, scale, bias, *cfg)
    else:
        # Long prompts are compute-bound: the 16-bit matrix product wins once the weight is converted.
        y = torch.nn.functional.linear(x2, dequantize(q, scale, x.dtype), bias)
    return y.reshape(*shape[:-1], q.shape[0])

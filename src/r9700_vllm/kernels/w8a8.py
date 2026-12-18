"""8-bit prompt reading for the R9700: int8 activations times int8 weights on the matrix units.

Prompt reading is bound by arithmetic. On gfx1201 an 8-bit matrix instruction takes 8 cycles where a 16-bit one
takes 16, so keeping both operands in int8 doubles the peak of the layer products. Activations are quantized per row
(one float32 scale per token), weights are the plugin's int8 rows with one scale per output row; the int32 products
are scaled by both at the end.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_rows_kernel(x_ptr, q_ptr, s_ptr, K, stride_xm, BLOCK_K: tl.constexpr):
    row = tl.program_id(0)
    amax = tl.zeros((BLOCK_K,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        v = tl.load(x_ptr + row * stride_xm + rk, mask=rk < K, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.abs(v))
    s = tl.maximum(tl.max(amax, axis=0), 1e-12) / 127.0
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        v = tl.load(x_ptr + row * stride_xm + rk, mask=rk < K, other=0.0).to(tl.float32)
        q = tl.floor(v / s + 0.5)
        tl.store(q_ptr + row * K + rk, tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8), mask=rk < K)
    tl.store(s_ptr + row, s)


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric int8 per row: x ~= q * s[:, None], |q| <= 127 (rounding half up)."""
    m, k = x.shape
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    s = torch.empty(m, dtype=torch.float32, device=x.device)
    _quantize_rows_kernel[(m,)](x, q, s, k, x.stride(0), BLOCK_K=1024)
    return q, s


@triton.jit
def _w8a8_kernel(xq_ptr, wq_ptr, xs_ptr, ws_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_ok = rm < M
    n_ok = rn < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        k_ok = rk < K
        x = tl.load(xq_ptr + rm[:, None] * stride_xm + rk[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0)
        w = tl.load(wq_ptr + rn[None, :] * stride_wn + rk[:, None], mask=n_ok[None, :] & k_ok[:, None], other=0)
        acc += tl.dot(x, w, out_dtype=tl.int32)
    y = acc.to(tl.float32) * tl.load(xs_ptr + rm, mask=m_ok, other=0.0)[:, None] * tl.load(ws_ptr + rn, mask=n_ok, other=0.0)[None, :]
    tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :], y.to(y_ptr.dtype.element_ty), mask=m_ok[:, None] & n_ok[None, :])


def linear(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor, block_m: int = 128, block_n: int = 128,
           block_k: int = 64, num_warps: int = 8) -> torch.Tensor:
    """y = x @ (q * scale)^T with x quantized to int8 per row first; x (M, K), q (N, K) int8, scale (N,) float32."""
    m, k = x.shape
    n = q.shape[0]
    xq, xs = quantize_rows(x if x.stride(1) == 1 else x.contiguous())
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    bm = min(block_m, max(16, triton.next_power_of_2(m)))
    _w8a8_kernel[(triton.cdiv(n, block_n), triton.cdiv(m, bm))](
        xq, q, xs, scale, y, m, n, k, xq.stride(0), q.stride(0), y.stride(0),
        BLOCK_M=bm, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=num_warps)
    return y

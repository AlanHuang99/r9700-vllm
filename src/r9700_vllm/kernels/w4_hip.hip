// Small-batch int4 products on vLLM's skinny int4 layout with integer dot products, for 1 to 8 token rows (gfx1201).
//
// w4_prep: activations (M, K) bfloat16 to 16-bit integers with one scale per row and group of 32 columns, split into
// a signed high byte and an unsigned low byte packed in the order of vLLM's ExLlama nibbles, plus group sums.
// w4_rows<M>: a block of 8 waves streams 8 * R weight rows over a range of K in steps of 1,024 columns; the step's
// activations sit in LDS, each lane owns one group of 32 columns and multiplies its 16 weight bytes with
// v_dot4_i32_iu8 (masks turn two nibbles of a byte into two bytes), adds 256 x high + low, subtracts 8 x the group sum
// and applies both scales; the lanes' sums are reduced at the end. Split K writes float32 partials that w4_sum adds.
// The processor reference of the integer arithmetic is r9700_vllm.kernels.w4_hip.reference_from_prepared.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define GROUP 32
#define STEP 1024
#define WAVES 8
#define THREADS (WAVES * 32)

__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float(((uint32_t)b) << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// One block per row of x and 256 columns: one wave per group of 32.
extern "C" __global__ void __launch_bounds__(THREADS) w4_prep(const uint16_t* __restrict__ x, int ldx, int K,
                                                             uint8_t* __restrict__ hi, uint8_t* __restrict__ lo,
                                                             int32_t* __restrict__ gsum, float* __restrict__ xs) {
    const int m = blockIdx.y;
    const int c = blockIdx.x * THREADS + threadIdx.x;
    const int lane = threadIdx.x & 31;
    const float v = c < K ? bf2f(x[(size_t)m * ldx + c]) : 0.f;
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
    const float s = amax > 0.f ? amax / 32767.f : 1.f;
    const int q = (int)fminf(fmaxf(rintf(v / s), -32767.f), 32767.f);
    int sum = q;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
    if (c >= K) return;
    const int g = c / GROUP;
    if (lane == 0) {
        gsum[(size_t)m * (K / GROUP) + g] = sum;
        xs[(size_t)m * (K / GROUP) + g] = s;
    }
    // Byte slot of column t within its 8-column block: the slots hold columns 0, 4, 1, 5 | 2, 6, 3, 7 (the order of
    // the low and then high nibbles of an ExLlama word), so column t sits in slot inv[t].
    const int inv[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    const size_t byte = (size_t)m * (K / 4) * 4 + (size_t)(c >> 3) * 8 + inv[c & 7];
    hi[byte] = (uint8_t)((q >> 8) & 0xFF);
    lo[byte] = (uint8_t)(q & 0xFF);
}

template <int M, int R>
__global__ void __launch_bounds__(THREADS) w4_rows(const int32_t* __restrict__ W, int ldw, const uint16_t* __restrict__ WS, int ldws,
                                                   const int32_t* __restrict__ HI, const int32_t* __restrict__ LO,
                                                   const int32_t* __restrict__ GS, const float* __restrict__ XS,
                                                   int N, int K, int k_per, float* __restrict__ part, uint16_t* __restrict__ y) {
    __shared__ int32_t s_hi[M][STEP / 4];
    __shared__ int32_t s_lo[M][STEP / 4];
    __shared__ int32_t s_gs[M][STEP / GROUP];
    __shared__ float s_xs[M][STEP / GROUP];
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int r0 = (blockIdx.x * WAVES + wv) * R;
    const int k_begin = blockIdx.y * k_per;
    const int k_end = min(K, k_begin + k_per);
    const int G = K / GROUP;
    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.f;
    int4 w[R];
    uint16_t sc[R];
    const bool first_active = k_begin + lane * GROUP < k_end;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(r0 + r, N - 1);
        w[r] = first_active ? *(const int4*)(W + (size_t)row * ldw + k_begin / 8 + lane * 4) : make_int4(0, 0, 0, 0);
        sc[r] = first_active ? WS[(size_t)row * ldws + k_begin / GROUP + lane] : (uint16_t)0;
    }
#pragma unroll 1
    for (int k0 = k_begin; k0 < k_end; k0 += STEP) {
        __syncthreads();
        const int cols = min(STEP, k_end - k0);  // a multiple of GROUP; the last step may be partial
        for (int i = threadIdx.x; i < M * (STEP / 4); i += THREADS) {
            const int m = i / (STEP / 4), j = i % (STEP / 4);
            if (j < cols / 4) {
                s_hi[m][j] = HI[(size_t)m * (K / 4) + k0 / 4 + j];
                s_lo[m][j] = LO[(size_t)m * (K / 4) + k0 / 4 + j];
            }
        }
        for (int i = threadIdx.x; i < M * (STEP / GROUP); i += THREADS) {
            const int m = i / (STEP / GROUP), j = i % (STEP / GROUP);
            if (j < cols / GROUP) {
                s_gs[m][j] = GS[(size_t)m * G + k0 / GROUP + j];
                s_xs[m][j] = XS[(size_t)m * G + k0 / GROUP + j];
            }
        }
        __syncthreads();
        // Next step's weights, loaded before this step's arithmetic.
        int4 wn[R];
        uint16_t scn[R];
        const bool more = k0 + STEP < k_end;
        const bool next_active = more && k0 + STEP + lane * GROUP < k_end;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(r0 + r, N - 1);
            if (next_active) {
                wn[r] = *(const int4*)(W + (size_t)row * ldw + (k0 + STEP) / 8 + lane * 4);
                scn[r] = WS[(size_t)row * ldws + (k0 + STEP) / GROUP + lane];
            } else {
                wn[r] = make_int4(0, 0, 0, 0);
                scn[r] = 0;
            }
        }
        const bool active = k0 + lane * GROUP < k_end;
        int lo_n[R][4], hi_n[R][4];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int ww[4] = {w[r].x, w[r].y, w[r].z, w[r].w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                lo_n[r][q] = ww[q] & 0x0F0F0F0F;
                hi_n[r][q] = (ww[q] >> 4) & 0x0F0F0F0F;
            }
        }
#pragma unroll
        for (int m = 0; m < M && active; ++m) {
            int h[8], l[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) { h[q] = s_hi[m][lane * 8 + q]; l[q] = s_lo[m][lane * 8 + q]; }
            const float xsc = s_xs[m][lane];
            const int gs = s_gs[m][lane];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                int dh = 0, dl = 0;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    dh = __builtin_amdgcn_sudot4(false, lo_n[r][q], true, h[2 * q], dh, false);
                    dh = __builtin_amdgcn_sudot4(false, hi_n[r][q], true, h[2 * q + 1], dh, false);
                    dl = __builtin_amdgcn_sudot4(false, lo_n[r][q], false, l[2 * q], dl, false);
                    dl = __builtin_amdgcn_sudot4(false, hi_n[r][q], false, l[2 * q + 1], dl, false);
                }
                const int dot = dh * 256 + dl - 8 * gs;
                acc[r][m] += (float)dot * xsc * bf2f(sc[r]);
            }
        }
        if (more) {
#pragma unroll
            for (int r = 0; r < R; ++r) { w[r] = wn[r]; sc[r] = scn[r]; }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float v = acc[r][m];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
            const int row = r0 + r;
            if (lane == 0 && row < N) {
                if (part) part[((size_t)blockIdx.y * M + m) * N + row] = v;
                else y[(size_t)m * N + row] = f2bf(v);
            }
        }
    }
}

extern "C" __global__ void w4_sum(const float* __restrict__ part, int split, int MN, uint16_t* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN) return;
    float v = 0.f;
    for (int s = 0; s < split; ++s) v += part[(size_t)s * MN + i];
    y[i] = f2bf(v);
}

#define R_ROWS 4

template <int M>
static int launch_rows(const int32_t* W, int ldw, const uint16_t* WS, int ldws, const int32_t* HI, const int32_t* LO,
                       const int32_t* GS, const float* XS, int N, int K, int split, float* part, uint16_t* y, hipStream_t st) {
    const int k_per = ((K / split + STEP - 1) / STEP) * STEP;  // each split starts on a step boundary
    dim3 grid((N + WAVES * R_ROWS - 1) / (WAVES * R_ROWS), (K + k_per - 1) / k_per);
    hipLaunchKernelGGL((w4_rows<M, R_ROWS>), grid, dim3(THREADS), 0, st, W, ldw, WS, ldws, HI, LO, GS, XS, N, K, k_per,
                       split > 1 ? part : nullptr, y);
    return (int)hipGetLastError();
}

// y (M, N) bfloat16 = x (M, K) bfloat16 times the int4 weight; scratch: hi and lo (M * K bytes each), gsum and xs
// (M * K / 32 each), part (split * M * N floats when split > 1).
extern "C" int w4_linear(int M, int N, int K, const uint16_t* x, int ldx, const int32_t* W, int ldw, const uint16_t* WS,
                         int ldws, int32_t* hi, int32_t* lo, int32_t* gsum, float* xs, float* part, int split, uint16_t* y,
                         hipStream_t st) {
    if (M < 1 || M > 8 || K % GROUP != 0) return -100;
    hipLaunchKernelGGL(w4_prep, dim3((K + THREADS - 1) / THREADS, M), dim3(THREADS), 0, st, x, ldx, K, (uint8_t*)hi,
                       (uint8_t*)lo, gsum, xs);
    int rc;
    switch (M) {
        case 1: rc = launch_rows<1>(W, ldw, WS, ldws, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        case 2: rc = launch_rows<2>(W, ldw, WS, ldws, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        case 3: rc = launch_rows<3>(W, ldw, WS, ldws, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        case 4: rc = launch_rows<4>(W, ldw, WS, ldws, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        case 5: rc = launch_rows<5>(W, ldw, WS, ldws, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        case 6: rc = launch_rows<6>(W, ldw, WS, ldws, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        case 7: rc = launch_rows<7>(W, ldw, WS, ldws, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        default: rc = launch_rows<8>(W, ldw, WS, ldws, hi, lo, gsum, xs, N, K, split, part, y, st); break;
    }
    if (rc) return rc;
    if (split > 1) {
        const int mn = M * N;
        hipLaunchKernelGGL(w4_sum, dim3((mn + 255) / 256), dim3(256), 0, st, part, split, mn, y);
    }
    return (int)hipGetLastError();
}

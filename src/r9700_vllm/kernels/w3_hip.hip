// Small-batch 3-bit products with integer dot products, for 1 to 8 token rows (gfx1201), on the repacked 3-bit layout
// of kernels/w3a16.py (three 32-bit words per 32 values of a row).
//
// w3_prep: activations (M, K) bfloat16 to 16-bit integers with one scale per row and group of 32 columns, split into
// a signed high byte and an unsigned low byte in natural column order, plus group sums.
// w3_rows<M>: a block of 8 waves streams 8 * R weight rows over a range of K in steps of 1,024 columns; the step's
// activations sit in LDS; each lane owns one group of 32 columns and turns its three weight words into eight words of
// four codes (0..7) with two shifts, two masks and one merge each, multiplies them with v_dot4_i32_iu8, adds
// 256 x high + low, subtracts 4 x the group sum and applies the activation scale and the weight scale of its group
// (groups of 32 to 128 columns); the lanes' sums are reduced at the end. Split K writes float32 partials that w3_sum adds.
// The processor reference of the integer arithmetic is r9700_vllm.kernels.w3_hip.reference_from_prepared.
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
extern "C" __global__ void __launch_bounds__(THREADS) w3_prep(const uint16_t* __restrict__ x, int ldx, int K,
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
    if (lane == 0) {
        gsum[(size_t)m * (K / GROUP) + c / GROUP] = sum;
        xs[(size_t)m * (K / GROUP) + c / GROUP] = s;
    }
    hi[(size_t)m * K + c] = (uint8_t)((q >> 8) & 0xFF);
    lo[(size_t)m * K + c] = (uint8_t)(q & 0xFF);
}

// A lane's three weight words of one 32-value block, read as one 12-byte load.
struct __attribute__((packed, aligned(4))) Words3 { uint32_t a, b, c; };

// Four codes of dot word d (values 4d..4d+3 of a 32-value block) as bytes: low two bits from word 0 (d < 4) or 1,
// shifted by 2 (d mod 4); third bit from word 2, shifted by d.
#define SEL(L, H, d) ((((L) >> (2 * ((d) & 3))) & 0x03030303u) | ((((H) >> (d)) & 0x01010101u) << 2))

template <int M, int R>
__global__ void __launch_bounds__(THREADS) w3_rows(const uint32_t* __restrict__ W, int ldw, const uint16_t* __restrict__ WS, int ldws,
                                                   int gw, const int32_t* __restrict__ HI, const int32_t* __restrict__ LO,
                                                   const int32_t* __restrict__ GS, const float* __restrict__ XS,
                                                   int N, int K, int k_per, float* __restrict__ part, uint16_t* __restrict__ y) {
    __shared__ int32_t s_hi[M][STEP / 4];
    __shared__ int32_t s_lo[M][STEP / 4];
    __shared__ int32_t s_gs[M][STEP / GROUP];
    __shared__ float s_xs[M][STEP / GROUP];
    const int lane = threadIdx.x & 31;
    const int wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);  // uniform per wave: row bases stay scalar
    const int r0 = (blockIdx.x * WAVES + wv) * R;
    const int k_begin = blockIdx.y * k_per;
    const int k_end = min(K, k_begin + k_per);
    const int G = K / GROUP;
    float acc[R][M];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.f;
    uint32_t w0[R], w1[R], w2[R];
    uint16_t sc[R];
    const uint32_t* wrow[R];
    const uint16_t* srow[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = min(r0 + r, N - 1);
        wrow[r] = W + (size_t)row * ldw;
        srow[r] = WS + (size_t)row * ldws;
    }
    const bool first_active = k_begin + lane * GROUP < k_end;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const Words3 t = first_active ? *(const Words3*)(wrow[r] + (uint32_t)(k_begin / GROUP + lane) * 3u) : Words3{0u, 0u, 0u};
        w0[r] = t.a;
        w1[r] = t.b;
        w2[r] = t.c;
        sc[r] = first_active ? srow[r][(uint32_t)(k_begin + lane * GROUP) / (uint32_t)gw] : (uint16_t)0;
    }
#pragma unroll 1
    for (int k0 = k_begin; k0 < k_end; k0 += STEP) {
        __syncthreads();
        const int cols = min(STEP, k_end - k0);  // a multiple of GROUP; the last step may be partial
        // STEP / 4 == THREADS: each thread copies one activation word per row; one wave per row stages the group sums
        // and scales (M <= WAVES).
        static_assert(STEP / 4 == THREADS && STEP / GROUP == 32, "one word per thread, one group per lane");
        if ((int)threadIdx.x < cols / 4) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                s_hi[m][threadIdx.x] = (HI + (size_t)m * (K / 4) + k0 / 4)[threadIdx.x];
                s_lo[m][threadIdx.x] = (LO + (size_t)m * (K / 4) + k0 / 4)[threadIdx.x];
            }
        }
        if (wv < M && lane < cols / GROUP) {
            s_gs[wv][lane] = (GS + (size_t)wv * G + k0 / GROUP)[lane];
            s_xs[wv][lane] = (XS + (size_t)wv * G + k0 / GROUP)[lane];
        }
        __syncthreads();
        // Next step's weights, loaded before this step's arithmetic.
        uint32_t n0[R], n1[R], n2[R];
        uint16_t scn[R];
        const bool more = k0 + STEP < k_end;
        const bool next_active = more && k0 + STEP + lane * GROUP < k_end;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (next_active) {
                const Words3 t = *(const Words3*)(wrow[r] + (uint32_t)((k0 + STEP) / GROUP + lane) * 3u);
                n0[r] = t.a;
                n1[r] = t.b;
                n2[r] = t.c;
                scn[r] = srow[r][(uint32_t)(k0 + STEP + lane * GROUP) / (uint32_t)gw];
            } else {
                n0[r] = n1[r] = n2[r] = 0u;
                scn[r] = 0;
            }
        }
        const bool active = k0 + lane * GROUP < k_end;
        int sel[R][8];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            sel[r][0] = (int)SEL(w0[r], w2[r], 0);
            sel[r][1] = (int)SEL(w0[r], w2[r], 1);
            sel[r][2] = (int)SEL(w0[r], w2[r], 2);
            sel[r][3] = (int)SEL(w0[r], w2[r], 3);
            sel[r][4] = (int)SEL(w1[r], w2[r], 4);
            sel[r][5] = (int)SEL(w1[r], w2[r], 5);
            sel[r][6] = (int)SEL(w1[r], w2[r], 6);
            sel[r][7] = (int)SEL(w1[r], w2[r], 7);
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
                for (int q = 0; q < 8; ++q) {
                    dh = __builtin_amdgcn_sudot4(false, sel[r][q], true, h[q], dh, false);
                    dl = __builtin_amdgcn_sudot4(false, sel[r][q], false, l[q], dl, false);
                }
                const int dot = dh * 256 + dl - 4 * gs;
                acc[r][m] += (float)dot * xsc * bf2f(sc[r]);
            }
        }
        if (more) {
#pragma unroll
            for (int r = 0; r < R; ++r) { w0[r] = n0[r]; w1[r] = n1[r]; w2[r] = n2[r]; sc[r] = scn[r]; }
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

extern "C" __global__ void w3_sum(const float* __restrict__ part, int split, int MN, uint16_t* __restrict__ y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN) return;
    float v = 0.f;
    for (int s = 0; s < split; ++s) v += part[(size_t)s * MN + i];
    y[i] = f2bf(v);
}

// Version 2, after vLLM's wave-split-K int4 kernel: all M rows of the prepared activations (16-bit integers as high and
// low byte planes, group sums and scales) are copied into LDS once, behind a single barrier; then each wave walks the
// whole K for R2 weight rows with U 32-column groups per lane in flight (12-byte non-temporal loads), and reduces
// across lanes at the end. No split K and no partial sums. Needs 2 * M * K + 8 * M * K / 32 bytes of LDS (<= 64 KB).
#define R2 4
#define U2 4
template <int M>
__global__ void __launch_bounds__(THREADS) w3_rows2(const uint32_t* __restrict__ W, int ldw, const uint16_t* __restrict__ WS,
                                                    int ldws, int gw, const int32_t* __restrict__ HI, const int32_t* __restrict__ LO,
                                                    const int32_t* __restrict__ GS, const float* __restrict__ XS, int N, int K,
                                                    uint16_t* __restrict__ y) {
    extern __shared__ int32_t lds[];
    int32_t* s_hi = lds;                        // M * K / 4 words
    int32_t* s_lo = s_hi + M * (K / 4);         // M * K / 4 words
    int32_t* s_gs = s_lo + M * (K / 4);         // M * K / 32
    float* s_xs = (float*)(s_gs + M * (K / GROUP));
    for (int i = threadIdx.x; i < M * (K / 4); i += THREADS) { s_hi[i] = HI[i]; s_lo[i] = LO[i]; }
    for (int i = threadIdx.x; i < M * (K / GROUP); i += THREADS) { s_gs[i] = GS[i]; s_xs[i] = XS[i]; }
    __syncthreads();
    const int lane = threadIdx.x & 31;
    const int wv = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int G = K / GROUP;
    for (int r0 = (blockIdx.x * WAVES + wv) * R2; r0 < N; r0 += gridDim.x * WAVES * R2) {
        const uint32_t* wrow[R2];
        const uint16_t* srow[R2];
#pragma unroll
        for (int r = 0; r < R2; ++r) {
            const int row = min(r0 + r, N - 1);
            wrow[r] = W + (size_t)row * ldw;
            srow[r] = WS + (size_t)row * ldws;
        }
        float acc[R2][M];
#pragma unroll
        for (int r = 0; r < R2; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m) acc[r][m] = 0.f;
        for (int g0 = 0; g0 < G; g0 += 32 * U2) {
            uint32_t w0[U2][R2], w1[U2][R2], w2[U2][R2];
            uint16_t sc[U2][R2];
#pragma unroll
            for (int u = 0; u < U2; ++u) {
                const int g = g0 + u * 32 + lane;
#pragma unroll
                for (int r = 0; r < R2; ++r) {
                    if (g < G) {
                        const uint32_t* p = wrow[r] + (uint32_t)g * 3u;
                        w0[u][r] = __builtin_nontemporal_load(p);
                        w1[u][r] = __builtin_nontemporal_load(p + 1);
                        w2[u][r] = __builtin_nontemporal_load(p + 2);
                        sc[u][r] = srow[r][(uint32_t)g * GROUP / (uint32_t)gw];
                    } else {
                        w0[u][r] = w1[u][r] = w2[u][r] = 0u;
                        sc[u][r] = 0;
                    }
                }
            }
#pragma unroll
            for (int u = 0; u < U2; ++u) {
                const int g = g0 + u * 32 + lane;
                if (g >= G) continue;
                int sel[R2][8];
#pragma unroll
                for (int r = 0; r < R2; ++r)
#pragma unroll
                    for (int q = 0; q < 8; ++q) sel[r][q] = (int)SEL(q < 4 ? w0[u][r] : w1[u][r], w2[u][r], q);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    int h[8], l[8];
#pragma unroll
                    for (int q = 0; q < 8; ++q) { h[q] = s_hi[m * (K / 4) + g * 8 + q]; l[q] = s_lo[m * (K / 4) + g * 8 + q]; }
                    const float xsc = s_xs[m * G + g];
                    const int gs = s_gs[m * G + g];
#pragma unroll
                    for (int r = 0; r < R2; ++r) {
                        int dh = 0, dl = 0;
#pragma unroll
                        for (int q = 0; q < 8; ++q) {
                            dh = __builtin_amdgcn_sudot4(false, sel[r][q], true, h[q], dh, false);
                            dl = __builtin_amdgcn_sudot4(false, sel[r][q], false, l[q], dl, false);
                        }
                        acc[r][m] += (float)(dh * 256 + dl - 4 * gs) * xsc * bf2f(sc[u][r]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R2; ++r) {
#pragma unroll
            for (int m = 0; m < M; ++m) {
                float v = acc[r][m];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
                if (lane == 0 && r0 + r < N) y[(size_t)m * N + r0 + r] = f2bf(v);
            }
        }
    }
}

template <int M>
static int launch_rows2(const uint32_t* W, int ldw, const uint16_t* WS, int ldws, int gw, const int32_t* HI, const int32_t* LO,
                        const int32_t* GS, const float* XS, int N, int K, uint16_t* y, hipStream_t st) {
    const size_t lds = (size_t)M * K * 2 + (size_t)M * (K / GROUP) * 8;
    if (lds > 64 * 1024) return -101;
    const int tiles = (N + WAVES * R2 - 1) / (WAVES * R2);
    hipLaunchKernelGGL((w3_rows2<M>), dim3(tiles), dim3(THREADS), lds, st, W, ldw, WS, ldws, gw, HI, LO, GS, XS, N, K, y);
    return (int)hipGetLastError();
}

// Version 2 entry: same arguments as w3_linear without the split; returns -101 when the activations do not fit in LDS.
extern "C" int w3_linear2(int M, int N, int K, const uint16_t* x, int ldx, const uint32_t* W, int ldw, const uint16_t* WS,
                          int ldws, int gw, int32_t* hi, int32_t* lo, int32_t* gsum, float* xs, uint16_t* y, hipStream_t st) {
    if (M < 1 || M > 8 || K % GROUP != 0 || gw % GROUP != 0 || K % gw != 0) return -100;
    if ((size_t)M * K * 2 + (size_t)M * (K / GROUP) * 8 > 64 * 1024) return -101;
    hipLaunchKernelGGL(w3_prep, dim3((K + THREADS - 1) / THREADS, M), dim3(THREADS), 0, st, x, ldx, K, (uint8_t*)hi,
                       (uint8_t*)lo, gsum, xs);
    switch (M) {
        case 1: return launch_rows2<1>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, y, st);
        case 2: return launch_rows2<2>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, y, st);
        case 3: return launch_rows2<3>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, y, st);
        case 4: return launch_rows2<4>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, y, st);
        case 5: return launch_rows2<5>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, y, st);
        case 6: return launch_rows2<6>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, y, st);
        case 7: return launch_rows2<7>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, y, st);
        default: return launch_rows2<8>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, y, st);
    }
}

#define R_ROWS 4

template <int M>
static int launch_rows(const uint32_t* W, int ldw, const uint16_t* WS, int ldws, int gw, const int32_t* HI, const int32_t* LO,
                       const int32_t* GS, const float* XS, int N, int K, int split, float* part, uint16_t* y, hipStream_t st) {
    const int k_per = ((K / split + STEP - 1) / STEP) * STEP;  // each split starts on a step boundary
    dim3 grid((N + WAVES * R_ROWS - 1) / (WAVES * R_ROWS), (K + k_per - 1) / k_per);
    hipLaunchKernelGGL((w3_rows<M, R_ROWS>), grid, dim3(THREADS), 0, st, W, ldw, WS, ldws, gw, HI, LO, GS, XS, N, K, k_per,
                       split > 1 ? part : nullptr, y);
    return (int)hipGetLastError();
}

// y (M, N) bfloat16 = x (M, K) bfloat16 times the 3-bit weight; gw is the weight scales' group (a multiple of 32);
// scratch: hi and lo (M * K bytes each), gsum and xs (M * K / 32 each), part (split * M * N floats when split > 1).
extern "C" int w3_linear(int M, int N, int K, const uint16_t* x, int ldx, const uint32_t* W, int ldw, const uint16_t* WS,
                         int ldws, int gw, int32_t* hi, int32_t* lo, int32_t* gsum, float* xs, float* part, int split,
                         uint16_t* y, hipStream_t st) {
    if (M < 1 || M > 8 || K % GROUP != 0 || gw % GROUP != 0 || K % gw != 0) return -100;
    hipLaunchKernelGGL(w3_prep, dim3((K + THREADS - 1) / THREADS, M), dim3(THREADS), 0, st, x, ldx, K, (uint8_t*)hi,
                       (uint8_t*)lo, gsum, xs);
    int rc;
    switch (M) {
        case 1: rc = launch_rows<1>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        case 2: rc = launch_rows<2>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        case 3: rc = launch_rows<3>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        case 4: rc = launch_rows<4>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        case 5: rc = launch_rows<5>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        case 6: rc = launch_rows<6>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        case 7: rc = launch_rows<7>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, split, part, y, st); break;
        default: rc = launch_rows<8>(W, ldw, WS, ldws, gw, hi, lo, gsum, xs, N, K, split, part, y, st); break;
    }
    if (rc) return rc;
    if (split > 1) {
        const int mn = M * N;
        hipLaunchKernelGGL(w3_sum, dim3((mn + 255) / 256), dim3(256), 0, st, part, split, mn, y);
    }
    return (int)hipGetLastError();
}

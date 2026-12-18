// Small-batch 4-bit weight products on the R9700's matrix units (gfx1201, wave32), on vLLM's skinny int4 layout.
//
// Weights: int32 words of eight 4-bit codes in ExLlama order (value j of a word at bit (j / 2) * 4 + (j % 2) * 16),
// offset 8, rows of K / 8 words; one bfloat16 scale per row and group of 32 columns. Activations x (M x K) and the
// output y (M x N) are bfloat16. y = x . ((codes - 8) * scale)^T, accumulated in float32.
//
// A workgroup of 8 waves owns 16 output columns and splits K over its waves; the partial sums meet in shared memory.
// Per group of 32 columns each lane loads the group's four weight words of its column (16 bytes; the two half-waves
// read the same bytes) and uses two of them, one per 16-deep step of v_wmma_f32_16x16x16_bf16: a code c becomes the
// exact bfloat16 128 + c with one AND-OR per pair (ExLlama order puts the pairs 16 bits apart), so
// sum((128 + c) x) - 136 sum(x) = sum((c - 8) x); sum(x) comes from a second product with a matrix of ones in the same
// register layout. Each group's float32 result is scaled by the group's scale, so groups never mix. Register layout
// (confirmed on the card, kernels/wmma-probe): lane l holds row or column l % 16 at depth 8 * (l / 16) + 0..7, and
// results for column l % 16, rows 8 * (l / 16) + 0..7.
#include <hip/hip_runtime.h>
#include <stdint.h>

typedef short v8s __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));
typedef unsigned int v4u __attribute__((ext_vector_type(4)));

constexpr int WAVES = 8;
constexpr int THREADS = WAVES * 32;

__device__ inline float bf2f(uint16_t v) { return __uint_as_float(((uint32_t)v) << 16); }
__device__ inline uint16_t f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);   // round to nearest even (no NaN inputs here)
}

// Eight codes of one ExLlama word to eight bfloat16 values 128 + c in natural order.
__device__ inline v8s codes_bf16(uint32_t w) {
    v4u p;
    p.x = (w & 0x000F000Fu) | 0x43004300u;
    p.y = ((w >> 4) & 0x000F000Fu) | 0x43004300u;
    p.z = ((w >> 8) & 0x000F000Fu) | 0x43004300u;
    p.w = ((w >> 12) & 0x000F000Fu) | 0x43004300u;
    return __builtin_bit_cast(v8s, p);
}

template <int MT>
__global__ void __launch_bounds__(THREADS) w4_wmma(const uint16_t* __restrict__ x, int ldx, int M,
                                                     const uint32_t* __restrict__ W, int ldw,
                                                     const uint16_t* __restrict__ S, int lds,
                                                     int N, int K, uint16_t* __restrict__ y, int ldy) {
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int col = lane & 15;
    const int half = lane >> 4;
    const int n0 = blockIdx.x * 16;
    const int groups = K >> 5;
    const int per = (groups + WAVES - 1) / WAVES;
    const int g0 = wave * per;
    const int g1 = min(groups, g0 + per);

    const uint32_t* wrow = W + (size_t)(n0 + col) * ldw;
    const uint16_t* srow = S + (size_t)(n0 + col) * lds;
    const v4u ones_bits = {0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u};
    const v8s ones = __builtin_bit_cast(v8s, ones_bits);

    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) acc[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};

    // Rows past M read row M - 1 (valid memory) and are zeroed after the load, so the loads need no branch; each
    // iteration issues the next group's loads before its own matrix products (one group of prefetch).
    int xrow[MT];
    bool live[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) {
        const int m = 16 * t + col;
        live[t] = m < M;
        xrow[t] = min(m, M - 1);
    }
    v4u words;
    uint16_t sbits;
    v8s a0[MT], a1[MT];
    auto fetch = [&](int g, v4u& w, uint16_t& sb, v8s* f0, v8s* f1) {
        w = *reinterpret_cast<const v4u*>(wrow + 4 * g);
        sb = srow[g];
#pragma unroll
        for (int t = 0; t < MT; t++) {
            const uint16_t* xr = x + (size_t)xrow[t] * ldx + 32 * g + 8 * half;
            f0[t] = *reinterpret_cast<const v8s*>(xr);
            f1[t] = *reinterpret_cast<const v8s*>(xr + 16);
        }
    };
    if (g0 < g1) fetch(g0, words, sbits, a0, a1);
    for (int g = g0; g < g1; g++) {
        v4u nwords;
        uint16_t nsbits;
        v8s n0f[MT], n1f[MT];
        fetch(min(g + 1, g1 - 1), nwords, nsbits, n0f, n1f);
        const float s = bf2f(sbits);
        const v8s b0 = codes_bf16(half ? words.y : words.x);   // depth 0..15: words 0 and 1
        const v8s b1 = codes_bf16(half ? words.w : words.z);   // depth 16..31: words 2 and 3
        const v8s zero = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int t = 0; t < MT; t++) {
            const v8s x0 = live[t] ? a0[t] : zero;
            const v8s x1 = live[t] ? a1[t] : zero;
            v8f d = {0, 0, 0, 0, 0, 0, 0, 0}, e = d;
            d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x0, b0, d);
            d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x1, b1, d);
            e = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x0, ones, e);
            e = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x1, ones, e);
#pragma unroll
            for (int i = 0; i < 8; i++) acc[t][i] += (d[i] - 136.0f * e[i]) * s;
        }
        words = nwords;
        sbits = nsbits;
#pragma unroll
        for (int t = 0; t < MT; t++) {
            a0[t] = n0f[t];
            a1[t] = n1f[t];
        }
    }

    // Sum the waves' partial results in shared memory; wave 0 writes the tile.
    __shared__ float part[WAVES][MT][8][32];
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
        for (int i = 0; i < 8; i++) part[wave][t][i][lane] = acc[t][i];
    __syncthreads();
    if (wave == 0) {
#pragma unroll
        for (int t = 0; t < MT; t++)
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < WAVES; w++) v += part[w][t][i][lane];
                const int m = 16 * t + 8 * half + i;
                if (m < M) y[(size_t)m * ldy + n0 + col] = f2bf(v);
            }
    }
}

// Version 2: the same arithmetic with coalesced weight loads. Version 1 read 16 bytes per lane from 16 different rows
// per instruction and ran at 65 to 400 GB/s on the card (time grew with K, not with bytes), so here each wave copies
// blocks of 16 rows x 8 groups (128 bytes per row) with loads in which 8 consecutive lanes read one row's 128 bytes,
// into its own shared-memory tile (rows padded to 144 bytes), and builds the matrix fragments from there; the next
// block's loads are in flight while the current block is multiplied. The waves of a workgroup split K; scales come 8
// at a time. Each workgroup starts its waves' ranges at a different block and wraps around, so that neighbouring
// workgroups do not read the same part of their rows at once: rows of 4 and 8 KB (the attention outputs) otherwise
// ran at 270 to 350 GB/s. Card variants at Gemma 4 31B's shapes (December 18): 8 waves and the
// staggered start read 470 to 584 GB/s at 5 rows against 268 to 551 with 4 waves in order; from 17 rows 4 waves did
// as well or slightly better, so the launch uses 8 waves up to 16 rows and 4 above.
// Build-time switches for experiments (tests/gpu_w4_wmma_variants.py; in vLLM through R9700_W4_WMMA_DEFINES):
// R9700_W2_NO_XFIRST (plugin 0.2.0's loop order), R9700_W2_WAVES (one wave count for every launch), R9700_W2_NO_STAGGER, R9700_W2_ALIAS (partial sums in the tiles' shared memory), R9700_W2_NOX and
// R9700_W2_NOE (diagnostics with wrong results: no activation loads; no activation sums).
#ifndef R9700_W2_BG
#define R9700_W2_BG 8
#endif
constexpr int BG = R9700_W2_BG;            // groups per block
static_assert(BG == 8, "the block loads give each of 8 lanes per row one group's 16 bytes");
constexpr int PITCH = BG * 16 + 16;        // shared-memory bytes per row of a block

template <int MT, int W2_WAVES>
__global__ void __launch_bounds__(W2_WAVES * 32) w4_wmma2(const uint16_t* __restrict__ x, int ldx, int M,
                                                        const uint32_t* __restrict__ W, int ldw,
                                                        const uint16_t* __restrict__ S, int lds,
                                                        int N, int K, uint16_t* __restrict__ y, int ldy) {
    // XF, the activation-first loop, for up to 16 rows (one row tile); see the note at the loop.
#ifdef R9700_W2_NO_XFIRST
    constexpr bool XF = false;
#else
    constexpr bool XF = MT == 1;
#endif
    const int lane = threadIdx.x & 31;
    // With XF the wave index is a scalar: ranges and block counts become uniform, so the loop needs no per-lane
    // branches (after a per-lane branch the compiler waits for every load in flight).
    int wave = threadIdx.x >> 5;
    if constexpr (XF) wave = __builtin_amdgcn_readfirstlane(wave);
    const int col = lane & 15;
    const int half = lane >> 4;
    const int n0 = blockIdx.x * 16;
    const int groups = K >> 5;
    const int per = ((groups + W2_WAVES - 1) / W2_WAVES + BG - 1) / BG * BG;
    const int g0 = wave * per;
    const int g1 = min(groups, g0 + per);

#ifdef R9700_W2_ALIAS
    // One shared buffer: the waves' weight tiles during the loop, then the partial sums (fewer bytes per workgroup,
    // so more workgroups fit on a compute unit).
    constexpr int TILE_BYTES = W2_WAVES * 16 * PITCH, PART_BYTES = W2_WAVES * MT * 8 * 32 * 4;
    __shared__ __attribute__((aligned(16))) unsigned char smem[TILE_BYTES > PART_BYTES ? TILE_BYTES : PART_BYTES];
    unsigned char* my = smem + wave * 16 * PITCH;
#else
    __shared__ __attribute__((aligned(16))) unsigned char tile[W2_WAVES][16 * PITCH];
    unsigned char* my = tile[wave];
#endif
    const v4u ones_bits = {0x3F803F80u, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u};
    const v8s ones = __builtin_bit_cast(v8s, ones_bits);
    const v8s zero = {0, 0, 0, 0, 0, 0, 0, 0};

    // Block loads: load j covers rows 4j + lane / 8, the lane's 16 bytes are group lane % 8 of the block.
    const int lrow = lane >> 3, lchunk = lane & 7;
    v4u buf[4];
    auto gload = [&](int gb) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            const int g = gb + lchunk;
            if constexpr (XF)   // no branch around the loads (blocks are whole when K % 256 == 0)
                buf[j] = *reinterpret_cast<const v4u*>(W + (size_t)(n0 + 4 * j + lrow) * ldw + 4 * min(g, g1 - 1));
            else
                buf[j] = g < g1 ? *reinterpret_cast<const v4u*>(W + (size_t)(n0 + 4 * j + lrow) * ldw + 4 * g)
                                : v4u{0u, 0u, 0u, 0u};
        }
    };

    int xrow[MT];
    bool live[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) {
        live[t] = 16 * t + col < M;
        xrow[t] = min(16 * t + col, M - 1);
    }
    v8f acc[MT];
#pragma unroll
    for (int t = 0; t < MT; t++) acc[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};

    // Staggered start: this workgroup's waves begin at block blockIdx.x % nb of their ranges and wrap around.
    const int nb = g1 > g0 ? (g1 - g0 + BG - 1) / BG : 0;
#ifdef R9700_W2_NO_STAGGER
    const int sb = 0;
#else
    const int sb = nb ? (int)(blockIdx.x % nb) : 0;
#endif
    auto start = [&](int b) { const int bb = b + sb; return g0 + (bb >= nb ? bb - nb : bb) * BG; };
    if (nb) gload(start(0));
    for (int b = 0; b < nb; b++) {
        const int gb = start(b);
#pragma unroll
        for (int j = 0; j < 4; j++) *reinterpret_cast<v4u*>(my + (4 * j + lrow) * PITCH + 16 * lchunk) = buf[j];
        __builtin_amdgcn_wave_barrier();
        const v4u sraw = *reinterpret_cast<const v4u*>(S + (size_t)(n0 + col) * lds + gb);
        // Activation-first loop (XF): the block's activation loads go out before the next block's weight loads.
        // Vector loads complete in order, so waiting for activations issued after the prefetch also waits for the
        // prefetch, and the prefetch then never overlaps the products. Rows past M read row M - 1 without a select:
        // an output row depends only on its own activation row and rows past M are not stored. The last block
        // prefetches itself again (cached) instead of skipping the loads behind a branch. Card variants
        // (December 18): 497 to 593 GB/s at 5 rows against 467 to 584; with two row tiles the
        // same order ran three times slower, so XF covers one tile only.
        v8s xa[BG], xb[BG];
        if constexpr (XF) {
#pragma unroll
            for (int c = 0; c < BG; c++) {
                const uint16_t* xr = x + (size_t)xrow[0] * ldx + 32 * min(gb + c, g1 - 1) + 8 * half;
                xa[c] = *reinterpret_cast<const v8s*>(xr);
                xb[c] = *reinterpret_cast<const v8s*>(xr + 16);
            }
            __builtin_amdgcn_sched_barrier(0);
            gload(start(b + 1 < nb ? b + 1 : b));
        } else {
            if (b + 1 < nb) gload(start(b + 1));
        }
        const int ng = min(BG, g1 - gb);
#pragma unroll
        for (int c = 0; c < BG; c++) {
            if constexpr (!XF) {
                if (c >= ng) break;
            }
            const int g = gb + c;
            const uint32_t* wr = reinterpret_cast<const uint32_t*>(my + col * PITCH + 16 * c);
            const v8s b0 = codes_bf16(wr[half]);        // depth 0..15: words 0 and 1
            const v8s b1 = codes_bf16(wr[2 + half]);    // depth 16..31: words 2 and 3
            const uint32_t sw = (c & 1) ? (sraw[c >> 1] >> 16) : (sraw[c >> 1] & 0xFFFFu);
            const float s = bf2f((uint16_t)sw);
#pragma unroll
            for (int t = 0; t < MT; t++) {
#if defined(R9700_W2_NOX)
                // Diagnostic only (wrong results): no activation loads.
                const v8s x0 = live[t] ? ones : zero, x1 = x0;
#else
                v8s x0, x1;
                if constexpr (XF) {
                    x0 = xa[c];
                    x1 = xb[c];
                } else {
                    const uint16_t* xr = x + (size_t)xrow[t] * ldx + 32 * g + 8 * half;
                    x0 = live[t] ? *reinterpret_cast<const v8s*>(xr) : zero;
                    x1 = live[t] ? *reinterpret_cast<const v8s*>(xr + 16) : zero;
                }
#endif
                v8f d = {0, 0, 0, 0, 0, 0, 0, 0}, e = d;
                d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x0, b0, d);
                d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x1, b1, d);
#ifndef R9700_W2_NOE
                // Diagnostic R9700_W2_NOE (wrong results) skips the activation sums.
                e = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x0, ones, e);
                e = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(x1, ones, e);
#endif
#pragma unroll
                for (int i = 0; i < 8; i++) acc[t][i] += (d[i] - 136.0f * e[i]) * s;
            }
        }
        __builtin_amdgcn_wave_barrier();
    }

#ifdef R9700_W2_ALIAS
    float (*part)[MT][8][32] = reinterpret_cast<float (*)[MT][8][32]>(smem);
    __syncthreads();                       // every wave is done with its tile
#else
    __shared__ float part[W2_WAVES][MT][8][32];
#endif
#pragma unroll
    for (int t = 0; t < MT; t++)
#pragma unroll
        for (int i = 0; i < 8; i++) part[wave][t][i][lane] = acc[t][i];
    __syncthreads();
    if (wave == 0) {
#pragma unroll
        for (int t = 0; t < MT; t++)
#pragma unroll
            for (int i = 0; i < 8; i++) {
                float v = 0.0f;
#pragma unroll
                for (int w = 0; w < W2_WAVES; w++) v += part[w][t][i][lane];
                const int m = 16 * t + 8 * half + i;
                if (m < M) y[(size_t)m * ldy + n0 + col] = f2bf(v);
            }
    }
}

#ifdef R9700_W2_WAVES
constexpr int W2_SMALL = R9700_W2_WAVES, W2_LARGE = R9700_W2_WAVES;
#else
constexpr int W2_SMALL = 8, W2_LARGE = 4;  // waves per workgroup up to 16 rows, and above
#endif

template <int MT, int WV>
static int launch2(const uint16_t* x, int ldx, int M, const uint32_t* W, int ldw, const uint16_t* S, int lds, int N,
                   int K, uint16_t* y, int ldy, hipStream_t st) {
    hipLaunchKernelGGL((w4_wmma2<MT, WV>), dim3(N / 16), dim3(WV * 32), 0, st, x, ldx, M, W, ldw, S, lds, N, K, y, ldy);
    return (int)hipGetLastError();
}

template <int MT>
static int launch(const uint16_t* x, int ldx, int M, const uint32_t* W, int ldw, const uint16_t* S, int lds, int N,
                  int K, uint16_t* y, int ldy, hipStream_t st) {
    hipLaunchKernelGGL((w4_wmma<MT>), dim3(N / 16), dim3(THREADS), 0, st, x, ldx, M, W, ldw, S, lds, N, K, y, ldy);
    return (int)hipGetLastError();
}

// C entries: 1 to 64 rows, N a multiple of 16, K a multiple of 256, group 32, ldw a multiple of 4 words, lds of 8
// scales and ldx of 8 values. w4_wmma_linear is version 2; w4_wmma_linear_v1 stays for comparison.
extern "C" int w4_wmma_linear(int M, int N, int K, const uint16_t* x, int ldx, const uint32_t* W, int ldw,
                              const uint16_t* S, int lds, uint16_t* y, int ldy, hipStream_t st) {
    if (M < 1 || M > 64 || N % 16 || K % 256 || ldw % 4 || lds % 8 || ldx % 8) return -100;
    if (M <= 16) return launch2<1, W2_SMALL>(x, ldx, M, W, ldw, S, lds, N, K, y, ldy, st);
    if (M <= 32) return launch2<2, W2_LARGE>(x, ldx, M, W, ldw, S, lds, N, K, y, ldy, st);
    if (M <= 48) return launch2<3, W2_LARGE>(x, ldx, M, W, ldw, S, lds, N, K, y, ldy, st);
    return launch2<4, W2_LARGE>(x, ldx, M, W, ldw, S, lds, N, K, y, ldy, st);
}

extern "C" int w4_wmma_linear_v1(int M, int N, int K, const uint16_t* x, int ldx, const uint32_t* W, int ldw,
                                 const uint16_t* S, int lds, uint16_t* y, int ldy, hipStream_t st) {
    if (M < 1 || M > 64 || N % 16 || K % 32 || ldw % 4 || ldx % 8) return -100;
    if (M <= 16) return launch<1>(x, ldx, M, W, ldw, S, lds, N, K, y, ldy, st);
    if (M <= 32) return launch<2>(x, ldx, M, W, ldw, S, lds, N, K, y, ldy, st);
    if (M <= 48) return launch<3>(x, ldx, M, W, ldw, S, lds, N, K, y, ldy, st);
    return launch<4>(x, ldx, M, W, ldw, S, lds, N, K, y, ldy, st);
}

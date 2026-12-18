// Qwen3 decode megakernel for the R9700 (gfx1201): one cooperative launch computes one token at batch 1.
//
// Every workgroup stays resident for the whole step and walks the same phases, separated by grid-wide
// barriers instead of kernel boundaries: per layer (1) RMSNorm + fused QKV product, (2) per-head
// norm + rotary + KV-cache write + attention, (3) output product + residual, (4) RMSNorm + fused
// gate/up product, (5) SiLU-gate + down product + residual; then the final norm, the output head and
// the argmax. Weights are int8 with one float32 scale per output row (r9700_vllm.kernels.w8a16), read
// once per step with non-temporal loads; activations and the residual stream are float32, the KV cache
// bfloat16. The next token and the position stay in device memory, so steps can be queued back to back.
//
// Model dimensions are compile-time constants (-DMK_H=... ; defaults: Qwen3-0.6B).
#include <hip/hip_runtime.h>
#include <stdint.h>

#ifndef MK_H
#define MK_H 1024
#endif
#ifndef MK_QH
#define MK_QH 16
#endif
#ifndef MK_KVH
#define MK_KVH 8
#endif
#ifndef MK_HD
#define MK_HD 128
#endif
#ifndef MK_I
#define MK_I 3072
#endif
#ifndef MK_V
#define MK_V 151936
#endif
#ifndef MK_L
#define MK_L 28
#endif
#ifndef MK_R_QKV
#define MK_R_QKV 4
#endif
#ifndef MK_R_GU
#define MK_R_GU 2
#endif
#ifndef MK_R_HEAD
#define MK_R_HEAD 4
#endif

#ifndef MK_PREFETCH
#define MK_PREFETCH 1
#endif
// With MK_PREFETCH, a block loads its first rows of the next phase between arriving at a barrier and waiting.
#if MK_PREFETCH
#define PREFETCH_THEN_WAIT(load, gen) do { load; mk_wait(p, gen, ep); } while (0)
#else
#define PREFETCH_THEN_WAIT(load, gen) do { mk_wait(p, gen, ep); load; } while (0)
#endif

#define MK_QKV ((MK_QH + 2 * MK_KVH) * MK_HD)
#define MK_ATT (MK_QH * MK_HD)
#define MK_THREADS 256
#define MK_WAVES (MK_THREADS / 32)
#define MK_GROUP (MK_QH / MK_KVH)
#define MK_MAX3(a, b, c) ((a) > (b) ? ((a) > (c) ? (a) : (c)) : ((b) > (c) ? (b) : (c)))
#define MK_ACT MK_MAX3(MK_H, MK_ATT, MK_I)

static_assert(MK_H % 512 == 0 && MK_ATT % 512 == 0 && MK_I % 512 == 0, "inner sizes must be multiples of 512");
static_assert(MK_HD == 128, "attention is written for heads of 128");

typedef int v4i __attribute__((ext_vector_type(4)));

#ifndef MK_NT
#define MK_NT 1
#endif
// Weights are read once per step: non-temporal loads by default (MK_NT=0 for plain loads).
#if MK_NT
#define MK_LOAD(ptr) __builtin_nontemporal_load(ptr)
#else
#define MK_LOAD(ptr) (*(ptr))
#endif

struct LayerW {
    const int8_t* qkv; const float* qkv_s;
    const int8_t* o; const float* o_s;
    const int8_t* gu; const float* gu_s;
    const int8_t* down; const float* down_s;
    const uint16_t* n1; const uint16_t* n2; const uint16_t* qn; const uint16_t* kn;  // bfloat16 bits
};

struct Params {
    const LayerW* layers;
    const uint16_t* embed;                    // (V, H) bfloat16
    const int8_t* head; const float* head_s;  // (V, H) int8, row scales
    const uint16_t* final_norm;
    const float* cos; const float* sin;       // (max_len, HD / 2)
    uint16_t* kc; uint16_t* vc;               // (L, KVH, max_len, HD) bfloat16
    float* x; float* qkv; float* att; float* gu;
    float* logits;                            // (V) or null
    unsigned long long* best;                 // packed (value, index): [0] the token's argmax, [1] screen maximum, [2] exact argmax in check mode
    int64_t* token; int32_t* pos;
    int32_t* out_tokens;                      // generated token per step, or null
    unsigned* bar;                            // grid barrier: [0] arrivals, [1] generation, [2] timeout flag
    unsigned* flags;                          // flag barrier: one epoch per workgroup
    unsigned long long* trace;                // optional: block 0's clock at every barrier arrival and exit
    const int32_t* head_sign;                 // 1-bit screen: sign words of the int8 head (V, H / 32)
    const float* head_mag;                    // 1-bit screen: mean |w| per row (V)
    float* screen;                            // 1-bit screen scores (V)
    float* att_part;                          // split attention: (QH, MK_SPLIT_MAX, 2 + HD) partial results
    unsigned* att_cnt;                        // split attention: finished splits per head
    int32_t max_len; int32_t step; float eps; float scale; float margin;
};

__device__ __forceinline__ float bf(uint16_t b) { return __uint_as_float(((uint32_t)b) << 16); }
__device__ __forceinline__ uint16_t to_bf(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}
__device__ __forceinline__ float bf_round(float f) { return bf(to_bf(f)); }

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}

#ifndef MK_BARRIER
#define MK_BARRIER 1
#endif
// MK_SCREEN: find the token with a 1-bit copy of the output head plus exact scores for the rows within a margin of
// the best screen score; MK_SCREEN_CHECK also runs the full exact head and counts disagreements in bar[5].
#ifndef MK_SCREEN
#define MK_SCREEN 0
#endif
// MK_ATT_SPLIT: split each head's cached positions over several workgroups (combined by the last to finish). Checked
// December 17: the same tokens as without the split at about 130, 1,024 and 4,096 tokens of context, 14% and 42%
// faster at the last two (after fixes for NaN from blocks without positions and for counters left by aborted steps).
#ifndef MK_ATT_SPLIT
#define MK_ATT_SPLIT 1
#endif
#define MK_SPLIT_MAX 8
#ifndef MK_SCREEN_CHECK
#define MK_SCREEN_CHECK 0
#endif
#ifndef MK_SCREEN_ROWS
#define MK_SCREEN_ROWS 16
#endif

// Spin guard shared by both barriers: a barrier that never completes would hang the card, so a waiting block
// gives up after about a quarter second (or as soon as another block has given up), records it in bar[2] and
// the arrivals it saw in bar[3]; the host checks bar[2].
__device__ __forceinline__ bool spin_give_up(const Params& p, unsigned& spins, unsigned seen) {
    if ((++spins & 1023u) != 0) return false;
    if (!__hip_atomic_load(p.bar + 2, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) && spins < (1u << 20)) return false;
    __hip_atomic_store(p.bar + 3, seen, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __hip_atomic_store(p.bar + 2, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return true;
}

__device__ __forceinline__ void trace_mark(const Params& p, unsigned idx) {
    if (p.trace && blockIdx.x == 0 && threadIdx.x == 0) p.trace[idx] = wall_clock64();
}

// A grid barrier in two halves, so a block can issue loads that do not depend on the other blocks (the next
// phase's weights) between announcing its arrival and waiting for everyone else. `ep` counts the step's
// barriers (block-uniform); the token returned by mk_arrive goes to mk_wait.
#if MK_BARRIER == 0
// One shared counter: every arrival is an atomic add on the same L2 address, and the last arrival bumps a
// generation word that the others poll.
__device__ __forceinline__ unsigned mk_arrive(const Params& p, unsigned& ep) {
    ++ep;
    trace_mark(p, 2 * ep);
    __threadfence();
    __syncthreads();
    unsigned gen = 0;
    if (threadIdx.x == 0) {
        gen = __hip_atomic_load(p.bar + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (__hip_atomic_fetch_add(p.bar, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == gridDim.x - 1) {
            __hip_atomic_store(p.bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_fetch_add(p.bar + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    return gen;
}

__device__ __forceinline__ void mk_wait(const Params& p, unsigned gen, unsigned ep) {
    if (threadIdx.x == 0) {
        unsigned spins = 0;
        while (__hip_atomic_load(p.bar + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == gen) {
            __builtin_amdgcn_s_sleep(1);
            if (spin_give_up(p, spins, __hip_atomic_load(p.bar, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT))) break;
        }
    }
    __syncthreads();
    __threadfence();
    trace_mark(p, 2 * ep + 1);
}
#else
// One flag per workgroup: a block publishes the barrier's epoch with a plain release store, and the first wave
// of every block reads all the flags at once; no read-modify-write queues at a shared address.
__device__ __forceinline__ unsigned mk_arrive(const Params& p, unsigned& ep) {
    ++ep;
    trace_mark(p, 2 * ep);
    const unsigned epoch = p.bar[4] * 256u + ep;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) __hip_atomic_store(p.flags + blockIdx.x, epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    return epoch;
}

__device__ __forceinline__ void mk_wait(const Params& p, unsigned epoch, unsigned ep) {
    if (threadIdx.x < 32) {
        unsigned spins = 0;
        while (true) {
            bool ok = true;
            unsigned seen = 0;
            for (unsigned b = threadIdx.x; b < gridDim.x; b += 32) {
                const bool arrived = (int)(__hip_atomic_load(p.flags + b, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - epoch) >= 0;
                ok &= arrived;
                seen += arrived;
            }
            if (__all(ok)) break;
            __builtin_amdgcn_s_sleep(1);
            if (spin_give_up(p, spins, (unsigned)wsum((float)seen))) break;
        }
    }
    __syncthreads();
    __threadfence();
    trace_mark(p, 2 * ep + 1);
}
#endif

// act[c] = rmsnorm(x)[c] * g[c] for the whole block; x from float32 memory or a bfloat16 embedding row.
template <int K>
__device__ void build_norm_act(const float* x, const uint16_t* e, const uint16_t* g, float eps, float* act, float* red, float* xout) {
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    float ss = 0.f;
#pragma unroll 1
    for (int c = threadIdx.x; c < K; c += MK_THREADS) {
        const float v = x ? x[c] : bf(e[c]);
        act[c] = v;
        ss += v * v;
        if (xout) xout[c] = v;
    }
    ss = wsum(ss);
    if (lane == 0) red[wv] = ss;
    __syncthreads();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < MK_WAVES; ++w) tot += red[w];
    const float rstd = rsqrtf(tot / K + eps);
#pragma unroll 1
    for (int c = threadIdx.x; c < K; c += MK_THREADS) act[c] = act[c] * rstd * bf(g[c]);
    __syncthreads();
}

template <int K>
__device__ void build_copy_act(const float* src, float* act) {
#pragma unroll 1
    for (int c = threadIdx.x; c < K; c += MK_THREADS) act[c] = src[c];
    __syncthreads();
}

// act[c] = silu(gu[c]) * gu[K + c]
template <int K>
__device__ void build_silu_act(const float* gu, float* act) {
#pragma unroll 1
    for (int c = threadIdx.x; c < K; c += MK_THREADS) {
        const float g = gu[c];
        act[c] = g / (1.f + __expf(-g)) * gu[K + c];
    }
    __syncthreads();
}

// Weight rows are stored permuted within each 512-column chunk j: lane l's 16 bytes hold, in word q, the
// columns j * 512 + q * 128 + l * 4 + (0..3) (r9700_vllm.lab.megakernel.permute_columns). The lane then reads
// its activations from LDS as four float4 that are contiguous across the wave, so the reads are conflict-free,
// and no activation copy has to stay in registers.
__device__ __forceinline__ float dot_word(int w, const float4 a) {
    return (float)((int8_t)w) * a.x + (float)((int8_t)(w >> 8)) * a.y + (float)((int8_t)(w >> 16)) * a.z
         + (float)((int8_t)(w >> 24)) * a.w;
}

__device__ __forceinline__ unsigned long long pack_best(float v, int i) {
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned long long)(0xFFFFFFFFu - (unsigned)i);
}

__device__ __forceinline__ int wsum_i(int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

__device__ __forceinline__ float unpack_best_value(unsigned long long b) {
    const unsigned u = (unsigned)(b >> 32);
    return __uint_as_float((u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u);
}

// Exact score of one row of the permuted int8 head (same layout as the weight products) against the LDS activation.
template <int K>
__device__ __forceinline__ float head_row(const int8_t* __restrict__ W, const float* __restrict__ S, const float* act, int r) {
    const int lane = threadIdx.x & 31;
    const v4i* p = (const v4i*)(W + (size_t)r * K) + lane;
    float acc = 0.f;
#pragma unroll
    for (int j = 0; j < K / 512; ++j) {
        const v4i w = MK_LOAD(p + j * 32);
        const float4* aj = (const float4*)(act + j * 512 + lane * 4);
        acc += (dot_word(w.x, aj[0]) + dot_word(w.y, aj[32])) + (dot_word(w.z, aj[64]) + dot_word(w.w, aj[96]));
    }
    return wsum(acc) * S[r];
}

// One 1,024-column piece of R consecutive rows of an int8 weight: 16 bytes per lane per 512 columns. Rows longer
// than 1,024 columns are streamed piece by piece, so the registers a row group holds do not grow with the model.
#define MK_PIECE 1024
template <int R>
struct Rows {
    v4i w[R][MK_PIECE / 512];
};

template <int K, int R>
__device__ __forceinline__ void load_rows(Rows<R>& rw, const int8_t* __restrict__ W, int N, int r0, int piece) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < R; ++i) {
        const int r = min(r0 + i, N - 1);
        const v4i* p = (const v4i*)(W + (size_t)r * K + piece * MK_PIECE) + lane;
#pragma unroll
        for (int j = 0; j < MK_PIECE / 512; ++j)
            rw.w[i][j] = piece * MK_PIECE + j * 512 < K ? MK_LOAD(p + j * 32) : v4i{0, 0, 0, 0};  // last piece may be half
    }
}

// Rows wid * R + k * nw * R of W times the activation in LDS; `cur` holds the first piece of the first group,
// already loaded; each further piece is loaded after the current one is used (other waves on the SIMD hide the
// latency).
// MODE 0: y[r] = s[r] * (W[r] . a); MODE 1: y[r] += ...; MODE 2: running argmax, and y[r] = ... when y is set.
template <int K, int R, int MODE>
__device__ void gemv(const int8_t* __restrict__ W, const float* __restrict__ S, const float* act, float* y, int N,
                     int wid, int nw, Rows<R> cur, float& best_v, int& best_i) {
    constexpr int NP = (K + MK_PIECE - 1) / MK_PIECE;  // the last piece may hold 512 columns
    const int lane = threadIdx.x & 31;
    #pragma unroll 1
    for (int r0 = wid * R; r0 < N; r0 += nw * R) {
        float acc[R];
#pragma unroll
        for (int i = 0; i < R; ++i) acc[i] = 0.f;
#pragma unroll
        for (int pc = 0; pc < NP; ++pc) {
#pragma unroll
            for (int j = 0; j < MK_PIECE / 512; ++j) {
                if (pc * MK_PIECE + j * 512 >= K) continue;
                const float4* aj = (const float4*)(act + pc * MK_PIECE + j * 512 + lane * 4);
                const float4 a0 = aj[0], a1 = aj[32], a2 = aj[64], a3 = aj[96];
#pragma unroll
                for (int i = 0; i < R; ++i)
                    acc[i] += (dot_word(cur.w[i][j].x, a0) + dot_word(cur.w[i][j].y, a1)) + (dot_word(cur.w[i][j].z, a2) + dot_word(cur.w[i][j].w, a3));
            }
            if (pc + 1 < NP) load_rows<K, R>(cur, W, N, r0, pc + 1);
        }
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const float sum = wsum(acc[i]);
            const int r = r0 + i;
            if (r < N) {
                const float v = sum * S[r];
                if (MODE == 2) {
                    if (v > best_v) { best_v = v; best_i = r; }
                    if (y && lane == 0) y[r] = v;
                } else if (lane == 0) {
                    if (MODE == 1) y[r] += v; else y[r] = v;
                }
            }
        }
        if (r0 + nw * R < N) load_rows<K, R>(cur, W, N, r0 + nw * R, 0);
    }
}

// One query head: per-head RMSNorm and rotary embedding of q and k at `pos`, K and V written to the cache
// (by the first query head of each KV group), then attention over positions 0..pos with an online softmax.
__device__ void attention(const Params& p, const LayerW& L, int layer, int h, int split, int nsplit, int pos, float* sh) {
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int kvh = h / MK_GROUP;
    constexpr int HALF = MK_HD / 2;
    float* sq = sh;
    float* sk = sh + MK_HD;
    float* sv = sh + 2 * MK_HD;
    float* sm = sh + 3 * MK_HD;
    float* sl = sm + MK_WAVES;
    float* sacc = sl + MK_WAVES;
    const size_t base = ((size_t)layer * MK_KVH + kvh) * (size_t)p.max_len * MK_HD;
    const bool writer = (h % MK_GROUP) == 0 && split == 0;
    if (wv == 0) {
        const int d0 = lane * 2;
        const float* qs = p.qkv + h * MK_HD;
        const float* ks = p.qkv + (MK_QH + kvh) * MK_HD;
        const float* vs = p.qkv + (MK_QH + MK_KVH + kvh) * MK_HD;
        float q1[2], q2[2], k1[2], k2[2];
        float qq = 0.f, kk = 0.f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            q1[i] = qs[d0 + i]; q2[i] = qs[d0 + i + HALF];
            k1[i] = ks[d0 + i]; k2[i] = ks[d0 + i + HALF];
            qq += q1[i] * q1[i] + q2[i] * q2[i];
            kk += k1[i] * k1[i] + k2[i] * k2[i];
        }
        const float rq = rsqrtf(wsum(qq) / MK_HD + p.eps), rk = rsqrtf(wsum(kk) / MK_HD + p.eps);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = d0 + i;
            const float c = p.cos[pos * HALF + d], s = p.sin[pos * HALF + d];
            const float a = q1[i] * rq * bf(L.qn[d]), b = q2[i] * rq * bf(L.qn[d + HALF]);
            sq[d] = bf_round(a * c - b * s) * p.scale;
            sq[d + HALF] = bf_round(b * c + a * s) * p.scale;
            const float ka = k1[i] * rk * bf(L.kn[d]), kb = k2[i] * rk * bf(L.kn[d + HALF]);
            const uint16_t ko1 = to_bf(ka * c - kb * s), ko2 = to_bf(kb * c + ka * s);
            sk[d] = bf(ko1);
            sk[d + HALF] = bf(ko2);
            if (writer) {
                p.kc[base + (size_t)pos * MK_HD + d] = ko1;
                p.kc[base + (size_t)pos * MK_HD + d + HALF] = ko2;
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d = lane * 4 + j;
            const uint16_t v = to_bf(vs[d]);
            sv[d] = bf(v);
            if (writer) p.vc[base + (size_t)pos * MK_HD + d] = v;
        }
    }
    __syncthreads();
    const int n = pos + 1;
    // Lane l owns dimensions 4l..4l+3: K and V rows are read coalesced (8 bytes per lane, 256 per row).
    float qd[4], kd[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { qd[j] = sq[lane * 4 + j]; kd[j] = sk[lane * 4 + j]; }
    float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
    // The current position's key and value come from LDS; cached rows 0..pos-1 from memory. Every load of a chunk is
    // issued before any is used (addresses clamped to a valid row, results selected afterwards), so a chunk costs
    // one memory round trip for its keys and one for its values.
    const float dot_cur = qd[0] * kd[0] + qd[1] * kd[1] + qd[2] * kd[2] + qd[3] * kd[3];
    float vcur[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) vcur[j] = sv[lane * 4 + j];
    const int last = pos > 0 ? pos - 1 : 0;
    const uint16_t* kbase = p.kc + base + lane * 4;
    const uint16_t* vbase = p.vc + base + lane * 4;
#pragma unroll 1
    for (int c = split * MK_WAVES + wv; c * 32 < n; c += nsplit * MK_WAVES) {
        float part[32];
        {
            uint2 kk[32];
#pragma unroll
            for (int i = 0; i < 32; ++i) kk[i] = *(const uint2*)(kbase + (size_t)min(c * 32 + i, last) * MK_HD);
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int ti = c * 32 + i;
                const float v = qd[0] * __uint_as_float(kk[i].x << 16) + qd[1] * __uint_as_float(kk[i].x & 0xffff0000u)
                              + qd[2] * __uint_as_float(kk[i].y << 16) + qd[3] * __uint_as_float(kk[i].y & 0xffff0000u);
                part[i] = ti < pos ? v : (ti == pos ? dot_cur : 0.f);
            }
        }
        // Summed over lanes by a butterfly reduce-scatter: afterwards lane l holds position c * 32 + l.
#pragma unroll
        for (int sft = 16; sft >= 1; sft >>= 1) {
            const bool upper = (lane & sft) != 0;
#pragma unroll
            for (int i = 0; i < sft; ++i) {
                const float send = upper ? part[i] : part[i + sft];
                const float keep = upper ? part[i + sft] : part[i];
                part[i] = keep + __shfl_xor(send, sft, 32);
            }
        }
        const int t = c * 32 + lane;
        const float s = t < n ? part[0] : -INFINITY;
        const float m_new = fmaxf(m, wmax(s));
        const float pr = t < n ? __expf(s - m_new) : 0.f;
        const float alpha = __expf(m - m_new);
        l = l * alpha + wsum(pr);
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] *= alpha;
        uint2 vv[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) vv[i] = *(const uint2*)(vbase + (size_t)min(c * 32 + i, last) * MK_HD);
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float pi = __shfl(pr, i, 32);  // zero past the end of the sequence
            const bool cached = c * 32 + i < pos;
            acc[0] += pi * (cached ? __uint_as_float(vv[i].x << 16) : vcur[0]);
            acc[1] += pi * (cached ? __uint_as_float(vv[i].x & 0xffff0000u) : vcur[1]);
            acc[2] += pi * (cached ? __uint_as_float(vv[i].y << 16) : vcur[2]);
            acc[3] += pi * (cached ? __uint_as_float(vv[i].y & 0xffff0000u) : vcur[3]);
        }
        m = m_new;
    }
    if (lane == 0) { sm[wv] = m; sl[wv] = l; }
#pragma unroll
    for (int j = 0; j < 4; ++j) sacc[wv * MK_HD + lane * 4 + j] = acc[j];
    __syncthreads();
    if (wv == 0) {
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < MK_WAVES; ++w) M = fmaxf(M, sm[w]);
        float tot = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < MK_WAVES; ++w) {
            // A wave (or, with split attention, a whole block) may have had no positions: its maximum is -inf, and
            // exp(-inf - -inf) would be NaN.
            const float f = sm[w] == -INFINITY ? 0.f : __expf(sm[w] - M);
            tot += f * sl[w];
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] += f * sacc[w * MK_HD + lane * 4 + j];
        }
        if (nsplit == 1) {
#pragma unroll
            for (int j = 0; j < 4; ++j) p.att[h * MK_HD + lane * 4 + j] = o[j] / tot;
        } else {
            float* part = p.att_part + ((size_t)h * MK_SPLIT_MAX + split) * (2 + MK_HD);
            if (lane == 0) { part[0] = M; part[1] = tot; }
#pragma unroll
            for (int j = 0; j < 4; ++j) part[2 + lane * 4 + j] = o[j];
        }
    }
    if (nsplit > 1) {
        // The last split of this head to finish combines all splits (no grid barrier needed).
        __threadfence();
        __syncthreads();
        __shared__ unsigned last;
        if (threadIdx.x == 0) last = __hip_atomic_fetch_add(p.att_cnt + h, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == (unsigned)(nsplit - 1);
        __syncthreads();
        if (last) {
            __threadfence();
            if (wv == 0) {
                const float* base_part = p.att_part + (size_t)h * MK_SPLIT_MAX * (2 + MK_HD);
                float M = -INFINITY;
                for (int s2 = 0; s2 < nsplit; ++s2) M = fmaxf(M, base_part[s2 * (2 + MK_HD)]);
                float tot = 0.f, o[4] = {0.f, 0.f, 0.f, 0.f};
                for (int s2 = 0; s2 < nsplit; ++s2) {
                    const float* ps = base_part + s2 * (2 + MK_HD);
                    if (ps[0] == -INFINITY) continue;  // a split without positions
                    const float f = __expf(ps[0] - M);
                    tot += f * ps[1];
#pragma unroll
                    for (int j = 0; j < 4; ++j) o[j] += f * ps[2 + lane * 4 + j];
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) p.att[h * MK_HD + lane * 4 + j] = o[j] / tot;
                if (lane == 0) __hip_atomic_store(p.att_cnt + h, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(MK_THREADS) qwen3_mk(Params p) {
    __shared__ __attribute__((aligned(16))) float act[MK_ACT];
    __shared__ float red[MK_WAVES];
    __shared__ float att_sh[3 * MK_HD + 2 * MK_WAVES + MK_WAVES * MK_HD];
    __shared__ unsigned long long best_sh[MK_WAVES];
    const int lane = threadIdx.x & 31, wv = threadIdx.x >> 5;
    const int wid = blockIdx.x * MK_WAVES + wv, nw = gridDim.x * MK_WAVES;
    const int pos = min(max(__hip_atomic_load(p.pos, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), 0), p.max_len - 1);
    // Clamped so that a corrupt token (for example after an aborted step) cannot index outside the embedding.
    const int64_t tok = min(max(__hip_atomic_load(p.token, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT), (int64_t)0), (int64_t)(MK_V - 1));
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    // The head's rows share the QKV holder (same width and row count), so nothing extra stays live across layers.
    static_assert(MK_R_HEAD == MK_R_QKV, "the head prefetch reuses the QKV holder");
    Rows<MK_R_QKV> rq;
    load_rows<MK_H, MK_R_QKV>(rq, p.layers[0].qkv, MK_QKV, wid * MK_R_QKV, 0);
    unsigned g, ep = 0;
    trace_mark(p, 0);
    #pragma unroll 1
    for (int layer = 0; layer < MK_L; ++layer) {
        const LayerW& L = p.layers[layer];
        if (layer == 0)
            build_norm_act<MK_H>(nullptr, p.embed + tok * MK_H, L.n1, p.eps, act, red, blockIdx.x == 0 ? p.x : nullptr);
        else
            build_norm_act<MK_H>(p.x, nullptr, L.n1, p.eps, act, red, nullptr);
        gemv<MK_H, MK_R_QKV, 0>(L.qkv, L.qkv_s, act, p.qkv, MK_QKV, wid, nw, rq, bv, bi);
        g = mk_arrive(p, ep);
        mk_wait(p, g, ep);
        {
            // Each head's positions are split over gridDim / QH blocks (at most MK_SPLIT_MAX) when there are enough.
            const int nsplit = MK_ATT_SPLIT ? max(1, min((int)gridDim.x / MK_QH, MK_SPLIT_MAX)) : 1;
            for (int u = blockIdx.x; u < MK_QH * nsplit; u += gridDim.x) attention(p, L, layer, u % MK_QH, u / MK_QH, nsplit, pos, att_sh);
        }
        Rows<1> ro;
        g = mk_arrive(p, ep);
        PREFETCH_THEN_WAIT((load_rows<MK_ATT, 1>(ro, L.o, MK_H, wid, 0)), g);
        build_copy_act<MK_ATT>(p.att, act);
        gemv<MK_ATT, 1, 1>(L.o, L.o_s, act, p.x, MK_H, wid, nw, ro, bv, bi);
        Rows<MK_R_GU> rg;
        g = mk_arrive(p, ep);
        PREFETCH_THEN_WAIT((load_rows<MK_H, MK_R_GU>(rg, L.gu, 2 * MK_I, wid * MK_R_GU, 0)), g);
        build_norm_act<MK_H>(p.x, nullptr, L.n2, p.eps, act, red, nullptr);
        gemv<MK_H, MK_R_GU, 0>(L.gu, L.gu_s, act, p.gu, 2 * MK_I, wid, nw, rg, bv, bi);
        Rows<1> rd;
        g = mk_arrive(p, ep);
        PREFETCH_THEN_WAIT((load_rows<MK_I, 1>(rd, L.down, MK_H, wid, 0)), g);
        build_silu_act<MK_I>(p.gu, act);
        gemv<MK_I, 1, 1>(L.down, L.down_s, act, p.x, MK_H, wid, nw, rd, bv, bi);
        g = mk_arrive(p, ep);
        if (layer + 1 < MK_L) {
            PREFETCH_THEN_WAIT((load_rows<MK_H, MK_R_QKV>(rq, p.layers[layer + 1].qkv, MK_QKV, wid * MK_R_QKV, 0)), g);
        } else {
            PREFETCH_THEN_WAIT((load_rows<MK_H, MK_R_HEAD>(rq, p.head, MK_V, wid * MK_R_HEAD, 0)), g);
        }
    }
    build_norm_act<MK_H>(p.x, nullptr, p.final_norm, p.eps, act, red, nullptr);
#if MK_SCREEN
    {
        // 1. Screen: every row's score from its sign bits and the eight bit-planes of the activation, quantized to
        //    int8 with one scale per step (identical in every block, which all hold the same activation).
        float amax = 0.f;
#pragma unroll 1
        for (int c = threadIdx.x; c < MK_H; c += MK_THREADS) amax = fmaxf(amax, fabsf(act[c]));
        amax = wmax(amax);
        if (lane == 0) red[wv] = amax;
        __syncthreads();
        amax = 0.f;
#pragma unroll
        for (int w = 0; w < MK_WAVES; ++w) amax = fmaxf(amax, red[w]);
        const float hs = fmaxf(amax, 1e-20f) / 127.f;
        constexpr int JS = (MK_H + 1023) / 1024;  // sign words per lane (the last set may be partial)
        unsigned planes[JS][8];
        int hpart = 0;
#pragma unroll
        for (int j = 0; j < JS; ++j) {
#pragma unroll
            for (int pl = 0; pl < 8; ++pl) planes[j][pl] = 0u;
            const bool col_ok = j * 1024 + lane * 32 < MK_H;
#pragma unroll 4
            for (int b = 0; b < 32; ++b) {
                const int q = col_ok ? (int)rintf(act[j * 1024 + lane * 32 + b] / hs) : 0;
                hpart += q;
                const unsigned u = (unsigned)q & 0xFFu;
#pragma unroll
                for (int pl = 0; pl < 8; ++pl) planes[j][pl] |= ((u >> pl) & 1u) << b;
            }
        }
        const int hsum = wsum_i(hpart);
        float smax = -INFINITY;
        // MK_SCREEN_ROWS consecutive rows per wave and step, all their sign words loaded before any is used, so a
        // wave keeps several loads in flight (one row at a time left the screen waiting on memory latency).
        constexpr int RS = MK_SCREEN_ROWS;
#pragma unroll 1
        for (int r0 = wid * RS; r0 < MK_V; r0 += nw * RS) {
            unsigned w[RS][JS];
#pragma unroll
            for (int i = 0; i < RS; ++i) {
                const int r = min(r0 + i, MK_V - 1);
#pragma unroll
                for (int j = 0; j < JS; ++j)
                    w[i][j] = j * 32 + lane < MK_H / 32 ? (unsigned)__builtin_nontemporal_load(p.head_sign + (size_t)r * (MK_H / 32) + j * 32 + lane) : 0u;
            }
#pragma unroll
            for (int i = 0; i < RS; ++i) {
                int wh = 0;
#pragma unroll
                for (int j = 0; j < JS; ++j) {
#pragma unroll
                    for (int pl = 0; pl < 7; ++pl) wh += __popc(w[i][j] & planes[j][pl]) << pl;
                    wh -= __popc(w[i][j] & planes[j][7]) << 7;
                }
                wh = wsum_i(wh);
                const int r = r0 + i;
                if (r < MK_V) {
                    const float sc = p.head_mag[r] * hs * (float)(2 * wh - hsum);
                    if (lane == 0) p.screen[r] = sc;
                    smax = fmaxf(smax, sc);
                }
            }
        }
        if (lane == 0) best_sh[wv] = pack_best(smax, 0);
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned long long b = 0;
#pragma unroll
            for (int w = 0; w < MK_WAVES; ++w) b = best_sh[w] > b ? best_sh[w] : b;
            atomicMax(p.best + 1, b);
        }
    }
    g = mk_arrive(p, ep);
    mk_wait(p, g, ep);
    {
        // 2. Exact int8 scores for the rows whose screen score is within `margin` of the best one.
        const float thr = unpack_best_value(__hip_atomic_load(p.best + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT)) - p.margin;
        unsigned cnt = 0;
#pragma unroll 1
        for (int r0 = wid * 32; r0 < MK_V; r0 += nw * 32) {
            const int r = r0 + lane;
            const bool cand = r < MK_V && p.screen[r] >= thr;
            unsigned mask = (unsigned)__ballot(cand);
            cnt += __popc(mask);
            while (mask) {
                const int i = __ffs(mask) - 1;
                mask &= mask - 1;
                const float v = head_row<MK_H>(p.head, p.head_s, act, r0 + i);
                if (v > bv || (v == bv && r0 + i < bi)) { bv = v; bi = r0 + i; }
            }
        }
        if (lane == 0 && cnt) atomicAdd(p.bar + 6, cnt);
    }
#if MK_SCREEN_CHECK
    {
        // Check mode: the full exact head as well, its argmax in best[2].
        float ev = -INFINITY;
        int ei = 0x7fffffff;
        gemv<MK_H, MK_R_HEAD, 2>(p.head, p.head_s, act, p.logits, MK_V, wid, nw, rq, ev, ei);
        if (lane == 0) best_sh[wv] = pack_best(ev, ei);
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned long long b = 0;
#pragma unroll
            for (int w = 0; w < MK_WAVES; ++w) b = best_sh[w] > b ? best_sh[w] : b;
            atomicMax(p.best + 2, b);
        }
        __syncthreads();
    }
#endif
#else
    gemv<MK_H, MK_R_HEAD, 2>(p.head, p.head_s, act, p.logits, MK_V, wid, nw, rq, bv, bi);
#endif
    if (lane == 0) best_sh[wv] = pack_best(bv, bi);
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned long long b = 0;
#pragma unroll
        for (int w = 0; w < MK_WAVES; ++w) b = best_sh[w] > b ? best_sh[w] : b;
        atomicMax(p.best, b);
    }
    g = mk_arrive(p, ep);
    mk_wait(p, g, ep);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const unsigned long long b = __hip_atomic_load(p.best, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        const int next = (int)(0xFFFFFFFFu - (unsigned)(b & 0xFFFFFFFFull));
        *p.token = next;
        *p.pos = pos + 1;
        if (p.out_tokens) p.out_tokens[p.step] = next;
#if MK_SCREEN_CHECK
        // Steps where the screened token differs from the exact one, in bar[5].
        if ((unsigned)(p.best[2] & 0xFFFFFFFFull) != (unsigned)(b & 0xFFFFFFFFull)) p.bar[5] += 1;
#endif
        p.best[0] = 0;
        p.best[1] = 0;
        p.best[2] = 0;
        p.bar[4] += 1;  // next step's barrier epochs
    }
}

extern "C" int mk_step(const Params* hp, int nblocks, hipStream_t stream) {
    void* args[] = {(void*)hp};
    return (int)hipLaunchCooperativeKernel((const void*)qwen3_mk, dim3(nblocks), dim3(MK_THREADS), args, 0, stream);
}

extern "C" int mk_max_blocks(int* out) {
    int per_cu = 0, dev = 0;
    hipDeviceProp_t prop;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&per_cu, (const void*)qwen3_mk, MK_THREADS, 0) != hipSuccess) return -1;
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) return -2;
    *out = per_cu * prop.multiProcessorCount;
    return 0;
}

extern "C" int mk_params_size() { return (int)sizeof(Params); }

extern "C" int mk_wall_clock_khz() {
    int dev = 0, khz = 0;
    if (hipGetDevice(&dev) != hipSuccess || hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) != hipSuccess) return -1;
    return khz;
}

// ncx_r3_dsa.cuh - DSA indexer scores and selection for RDNA3 (gfx11, wave32). Empty bodies on every other card.
//   Scores: BF16 WMMA. The keys stay in the registers of the waves and the queries stay in the LDS: half an LDS fragment per product, one barrier per block.
//   Selection: one row per block, read once into the registers. The smallest score to keep is found by bisection, then the indices are written in order.
//   NCX_R3_DSA=0 / NCX_R3_TOPK=0 go back to the shipped kernels, NCX_R3_SCORE_MIB sets the size of the score buffer.
#pragma once
#include <climits>
#include "ncx_r3_common.cuh"

namespace ncx {
namespace r3dsa {

constexpr int HEADS = 4, DIM = 128;                    // the only shape the launcher accepts
constexpr int S_TOK = 32, S_WAVES = 8, S_KEYS = 256;   // one block of scores: 32 query tokens x 256 keys, 32 keys per wave
constexpr int S_LDK = DIM + 8;                         // 272-byte LDS rows, an ODD number of 16-byte units: the 16 rows of one ds_load_b128 never share a bank

typedef float f32x4 __attribute__((ext_vector_type(4)));
typedef float f32x2g __attribute__((ext_vector_type(2), aligned(4)));  // global memory: one global_store_b64, 4-byte alignment

// LDS row of (token tk of the block, head h). A 16x16 product puts row 2i + half in element i of a lane: in this order elements 0..3 are the 4 heads of
// token `half` of the tile and elements 4..7 those of token 2 + half. The sum over the heads stays in the lane, in the order 0, 1, 2, 3 of the shipped kernel.
__device__ __forceinline__ int s_row(int tk, int h) { return (tk & ~3) * HEADS + ((tk & 2) * 2 + h) * 2 + (tk & 1); }

#if STRATA_HIP_UNSLOTH_WMMA_GFX11
struct ScoreKeys { r3::Frag f[2][8]; };  // f[r][s]: dimensions 16 s .. 16 s + 15 of key first + 2 l + r

// The queries of the block, 4 tokens (16 rows) at a time, against the 32 keys of this wave. WHOLE: every score is wanted, no test per value.
template <bool WHOLE>
__device__ __forceinline__ void score_tiles(const __bf16 (*s_q)[S_LDK], const f32x4* s_w, const ScoreKeys& keys, float* __restrict__ scores, int stride,
                                            int pos_start, int t0, int tc, int first, int lane) {
    const int l = lane & 15, half = lane >> 4, key = first + 2 * l;
    int tk = 0;
    if (!WHOLE) tk = max(0, (first - pos_start - t0) & ~3);  // the queries before this tile see none of the 32 keys
    #pragma unroll 1
    for (; tk < tc; tk += 4) {
        const __bf16* q = s_q[tk * HEADS + l];
        r3::f32x8 c[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
        #pragma unroll
        for (int s = 0; s < DIM / 16; ++s) {
            const r3::Frag a = r3::frag_lds(q + s * 16);
            c[0] = r3::mma(a, keys.f[0][s], c[0]);
            c[1] = r3::mma(a, keys.f[1][s], c[1]);
        }
        #pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int t = tk + 2 * v + half;
            const f32x4 w = s_w[t];
            float total[2] = {0.f, 0.f};
            #pragma unroll
            for (int h = 0; h < HEADS; ++h) {
                total[0] = fmaf(w[h], fmaxf(0.f, c[0][4 * v + h]), total[0]);
                total[1] = fmaf(w[h], fmaxf(0.f, c[1][4 * v + h]), total[1]);
            }
            float* out = scores + (size_t)(t0 + tk + 2 * v) * stride + (unsigned)(half * stride + key);
            if (WHOLE) {
                *reinterpret_cast<f32x2g*>(out) = f32x2g{total[0], total[1]};
            } else if (t < tc) {
                if (key <= pos_start + t0 + t) out[0] = total[0];
                if (key + 1 <= pos_start + t0 + t) out[1] = total[1];
            }
        }
    }
}
#endif

// Grid: x = groups of 32 query tokens, y = groups of 256 keys. x runs first, so the blocks that read the same keys run together and share them in the L2.
__global__ void __launch_bounds__(S_WAVES * 32) k_r3_dsa_scores(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx, const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores, int pos_start, int T, int stride, float w_scale) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int t0 = blockIdx.x * S_TOK, j0 = blockIdx.y * S_KEYS, tc = min(S_TOK, T - t0);
    const int last = pos_start + t0 + tc - 1;  // last key that the last query of the block may see
    if (j0 > last) return;                     // block above the diagonal: all the threads leave here, before the barrier

    __shared__ __bf16 s_q[S_TOK * HEADS][S_LDK] __attribute__((aligned(16)));
    __shared__ f32x4 s_w[S_WAVES * 32];        // 32 are read; one slot per thread, so that no branch sits around the load
    const int tid = threadIdx.x, lane = tid & 31;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);  // the same number in the 32 lanes, in a scalar register: the branches on it are scalar too
    const int first = j0 + wave * 32;

    // All the global loads, at clamped addresses, then the LDS stores: the keys of the wave are still in flight when the block meets at the barrier.
    r3::u32x4 vq[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int i = tid + s * S_WAVES * 32, r = i >> 4;
        vq[s] = *reinterpret_cast<const r3::u32x4g*>(q_idx + ((size_t)min(t0 + r / HEADS, T - 1) * HEADS + r % HEADS) * DIM + (i & 15) * 8);
    }
    const uint2 vw = *reinterpret_cast<const uint2*>(w_idx + (size_t)min(t0 + tid, T - 1) * HEADS);
    ScoreKeys keys;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const __nv_bfloat16* k = idx_k_cache + (size_t)min(first + 2 * (lane & 15) + r, pos_start + T - 1) * DIM;
        #pragma unroll
        for (int s = 0; s < DIM / 16; ++s) keys.f[r][s] = r3::frag_mem(k + s * 16);
    }
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int i = tid + s * S_WAVES * 32, r = i >> 4;
        *reinterpret_cast<r3::u32x4*>(&s_q[s_row(r / HEADS, r % HEADS)][(i & 15) * 8]) = vq[s];
    }
    s_w[tid] = f32x4{__uint_as_float(vw.x << 16) * w_scale, __uint_as_float(vw.x & 0xffff0000u) * w_scale,
                     __uint_as_float(vw.y << 16) * w_scale, __uint_as_float(vw.y & 0xffff0000u) * w_scale};
    r3::lds_barrier();

    if (first > last) return;  // no query of the block sees these 32 keys: the wave only helped to fill the LDS
    if (tc == S_TOK && first + 31 <= pos_start + t0) score_tiles<true>(s_q, s_w, keys, scores, stride, pos_start, t0, tc, first, lane);
    else score_tiles<false>(s_q, s_w, keys, scores, stride, pos_start, t0, tc, first, lane);
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores; (void)pos_start; (void)T; (void)stride; (void)w_scale;
#endif
}

// scores[t * score_stride + j] = sum_h w[t, h] / sqrt(heads * dim) * relu(q[t, h] . k[j]) for j <= pos_start + t; the other cells are left alone.
// false = nothing launched, the caller runs the shipped kernel.
static bool launch_scores(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache, float* scores,
                          int pos_start, int T, int score_stride, int idx_heads, int idx_dim, cudaStream_t st) {
    static const int env = r3_env("NCX_R3_DSA");
    // T <= 8: decode steps and verify windows keep the bits of the shipped kernel
    if (idx_heads != HEADS || idx_dim != DIM || T <= 8 || pos_start < 0 || !r3::wanted(r3_switch.dsa, env)) return false;
    const dim3 grid((unsigned)((T + S_TOK - 1) / S_TOK), (unsigned)((pos_start + T + S_KEYS - 1) / S_KEYS));
    if (grid.y > 65535 || !r3::may_launch()) return false;
    k_r3_dsa_scores<<<grid, S_WAVES * 32, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, score_stride, 1.0f / sqrtf((float)(idx_dim * idx_heads)));
    return r3::launched("DSA scores (RDNA3)");
}

// ---- selection ----

constexpr int K_WAVES = 32, K_THREADS = K_WAVES * 32;  // one block per row: 8 waves on each SIMD of a WGP, their registers hold up to 128K keys
constexpr int K_CHUNK = K_THREADS * 8;                 // keys of the row for 8 registers of each thread

#if STRATA_HIP_UNSLOTH_WMMA_GFX11
__device__ __forceinline__ unsigned lanes(bool p) { return __builtin_amdgcn_ballot_w32(p); }  // bit l = p of lane l, in a scalar register

// Keys of the wave at or above v. The order is that of k_topk_det_fast: the bits of the float as a signed integer, with the 31 low bits of a negative
// float inverted. It is total, NaN included. The keys keep their raw bits, only v is converted: one compare per key.
template <int KEYS>
__device__ __forceinline__ unsigned count_ge(const unsigned (&k)[KEYS], int v) {
    const unsigned raw = (unsigned)v ^ 0x7fffffffu;
    unsigned n = 0;
    if (v >= 0) {
        #pragma unroll
        for (int i = 0; i < KEYS; i += 2) n += __popcll((unsigned long long)lanes((int)k[i + 1] >= v) << 32 | lanes((int)k[i] >= v));
    } else {
        #pragma unroll
        for (int i = 0; i < KEYS; i += 2) n += __popcll((unsigned long long)lanes(k[i + 1] <= raw) << 32 | lanes(k[i] <= raw));
    }
    return n;
}

// r[m] = base + how many keys set in x come before key m of this lane, for 256 keys in index order (8 per lane, lane after lane). base then moves past them.
__device__ __forceinline__ void ranks(const unsigned (&x)[8], unsigned& base, unsigned (&r)[8]) {
    unsigned p = base;
    #pragma unroll
    for (int m = 0; m < 8; ++m) { p = __builtin_amdgcn_mbcnt_lo(x[m], p); base += __popc(x[m]); }
    #pragma unroll
    for (int m = 0; m < 8; ++m) { r[m] = p; p += __builtin_amdgcn_inverse_ballot_w32(x[m]); }
}
#endif

// Grid: one block per row, of at most CHUNKS * K_CHUNK keys. Wave w holds the keys w * CHUNKS * 256 and up, 256 per chunk.
template <int CHUNKS>
__global__ void __launch_bounds__(K_THREADS) k_r3_dsa_topk(const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, n = pos_start + t + 1;
    int32_t* dst = topk_out + (size_t)t * topk;
    if (n <= topk) {
        for (int i = tid; i < topk; i += K_THREADS) dst[i] = i < n ? i : -1;
        return;
    }

    __shared__ unsigned s_count[32], s_ge[K_WAVES], s_gt[K_WAVES];
    const float* row = scores + (size_t)t * stride;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5), first = wave * CHUNKS * 256 + lane * 8;
    unsigned k[CHUNKS * 8];
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const r3::u32x4g* p = reinterpret_cast<const r3::u32x4g*>(row + min(first + c * 256, n - 8));  // never past the row
        const r3::u32x4g a = p[0], b = p[1];
        #pragma unroll
        for (int m = 0; m < 4; ++m) { k[c * 8 + m] = a[m]; k[c * 8 + 4 + m] = b[m]; }
    }
    if (tid < 32) { s_count[tid] = 0; s_ge[tid] = 0; s_gt[tid] = 0; }
    // A clamped address loads keys that belong to earlier lanes: they get the lowest value of the order, which no pass counts.
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int twice = first + c * 256 - (n - 8);
        #pragma unroll
        for (int m = 0; m < 8; ++m) if (m < twice) k[c * 8 + m] = ~0u;
    }
    r3::lds_barrier();

    // all_lo = keys >= lo in the row, at least topk. all_hi = keys > hi, less than topk. my_lo and my_hi: the same for this wave, which is full if a later
    // wave has keys. Each pass halves lo..hi, so 32 at most. The search ends early when exactly topk keys are >= lo.
    int lo = INT_MIN, hi = INT_MAX;
    unsigned all_lo = n, all_hi = 0, my_lo = CHUNKS * 256, my_hi = 0;
    for (int pass = 0; lo < hi && all_lo != (unsigned)topk; ++pass) {
        const int mid = (int)((unsigned)hi - (((unsigned)hi - (unsigned)lo) >> 1));  // lo < mid <= hi
        const unsigned my = count_ge(k, mid);
        if (lane == 0) atomicAdd(&s_count[pass], my);
        r3::lds_barrier();
        const unsigned all = __builtin_amdgcn_readfirstlane(s_count[pass]);
        if (all >= (unsigned)topk) { lo = mid; all_lo = all; my_lo = my; }
        else { hi = mid - 1; all_hi = all; my_hi = my; }
    }
    if (lane > wave) { atomicAdd(&s_ge[lane], my_lo); atomicAdd(&s_gt[lane], my_hi); }  // each wave adds its keys to the sums of all the later waves
    r3::lds_barrier();

    // The keys above hi are all kept, those in lo..hi only up to `need`, lowest indices first.
    const unsigned need = topk - all_hi, flip = lo < 0 ? 0x7fffffffu : 0u;
    unsigned out = __builtin_amdgcn_readfirstlane(s_gt[wave]), tie = __builtin_amdgcn_readfirstlane(s_ge[wave]) - out;
    out += min(tie, need);
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        const int j = first + c * 256, twice = j - (n - 8);
        unsigned x[8], r[8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) x[m] = lanes((int)(k[c * 8 + m] ^ flip) >= lo && m >= twice);
        if (all_lo != (unsigned)topk) {  // then lo == hi and too many keys are equal to it
            unsigned e[8];
            #pragma unroll
            for (int m = 0; m < 8; ++m) e[m] = x[m] & lanes((int)(k[c * 8 + m] ^ flip) == lo);
            ranks(e, tie, r);
            #pragma unroll
            for (int m = 0; m < 8; ++m) x[m] &= ~e[m] | lanes(r[m] < need);
        }
        ranks(x, out, r);
        #pragma unroll
        for (int m = 0; m < 8; ++m)
            if (__builtin_amdgcn_inverse_ballot_w32(x[m])) dst[r[m]] = min(j, n - 8) + m;
    }
#else
    (void)scores; (void)stride; (void)topk_out; (void)pos_start; (void)topk;
#endif
}

// Same rows, same order, same tie-break as k_topk_det_fast, for any T: decode steps get the same list too. false = nothing launched.
static bool launch_topk(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
    static const int env = r3_env("NCX_R3_TOPK");
    // topk >= 8: the keys are read 8 at a time, never past the end of a row
    if (T <= 0 || T > 65535 || pos_start < 0 || pos_start > 16 * K_CHUNK - T || topk < 8 || !r3::wanted(r3_switch.topk, env) || !r3::may_launch()) return false;
    const int keys = pos_start + T;  // of the longest row
    if (keys <= 2 * K_CHUNK) k_r3_dsa_topk<2><<<T, K_THREADS, 0, st>>>(scores, stride, topk_out, pos_start, topk);
    else if (keys <= 4 * K_CHUNK) k_r3_dsa_topk<4><<<T, K_THREADS, 0, st>>>(scores, stride, topk_out, pos_start, topk);
    else if (keys <= 8 * K_CHUNK) k_r3_dsa_topk<8><<<T, K_THREADS, 0, st>>>(scores, stride, topk_out, pos_start, topk);
    else k_r3_dsa_topk<16><<<T, K_THREADS, 0, st>>>(scores, stride, topk_out, pos_start, topk);
    return r3::launched("DSA selection (RDNA3)");
}

// ---- score buffer ----

// Number of query rows run_dsa() should score at once when the score buffer holds `rows` of them.
static int score_rows(int rows) { return rows >= S_TOK ? rows - rows % S_TOK : rows; }

// Floats run_dsa()'s score buffer should have, given what the shipped code allocates (`elems`) and the context length.
// 64 MiB: 256 rows of 64K keys instead of 64, so more than 5 rows per WGP for the selection, and the scores are still in the 96 MB Infinity Cache, beside the
// keys, when it reads them. Cards under 20 GB keep the shipped size.
static size_t score_elems(size_t elems, size_t max_ctx) {
    static const int env = r3_env("NCX_R3_DSA");
    int dev = 0;
    cudaDeviceProp p{};
    if (!r3::wanted(r3_switch.dsa, env) || cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess ||
        p.totalGlobalMem < (size_t)20000000000) return elems;
    const char* mib = std::getenv("NCX_R3_SCORE_MIB");
    const size_t want = (size_t)std::max(0, mib != nullptr ? std::atoi(mib) : 64) << 18;
    return std::max(elems, std::min(want, max_ctx * 4096));  // no more rows than the largest batch
}

}  // namespace r3dsa
}  // namespace ncx

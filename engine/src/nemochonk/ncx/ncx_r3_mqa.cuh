// ncx_r3_mqa.cuh - DSA attention (one K/V head, 16 query heads of 256) for RDNA3 (gfx11, wave32). Empty bodies on every other card.
//   Both products are BF16 WMMA with FP32 sums. The K and V rows of a token are read once for its 16 heads, one step ahead of their use.
//   NCX_R3_MQA=0 goes back to k_mqa_prefill_whole_row_portable.
#pragma once
#include "ncx_r3_common.cuh"

namespace ncx {
namespace r3mqa {

constexpr int HEADS = 16, DIM = 256, ROW = DIM * 2;     // the only shape the launcher accepts; ROW: bytes of a row of Q, K, V or of the output
constexpr int KEYS = 16;                                // keys per step, one WMMA tile
constexpr int WAVES = 4, WDIM = DIM / WAVES;            // a block is a token, wave w does the dimensions WDIM * w .. WDIM * w + 63 of Q, K, V and of the output
constexpr float SCALE = 0.0625f * 1.4426950408889634f;  // q . k / 16 in powers of two: exp2f() is one instruction, expf() a dozen

typedef float f32x4 __attribute__((ext_vector_type(4)));

// V of a step in the LDS, by dimension: [dimension / 8][dimension % 8][2 bytes per key]. Eight lanes write rows of the same number together: the ninth row,
// never used, keeps them from all wanting the same banks.
typedef unsigned char ValueTile[WDIM / 8][9][2 * KEYS];

#if STRATA_HIP_UNSLOTH_WMMA_GFX11
// x of lane v ^ 16. r3::swap16() also keeps the old destination, one copy per call: every lane is active here, nothing old is ever read.
__device__ __forceinline__ unsigned other_half(unsigned x) { return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, true, true); }
__device__ __forceinline__ float other_half(float x) { return __uint_as_float(other_half(__float_as_uint(x))); }

template <int L>  // x of lane L of the same half (row_share)
__device__ __forceinline__ float share(float x) {
    return __uint_as_float(__builtin_amdgcn_update_dpp(__float_as_uint(x), __float_as_uint(x), 0x150 + L, 0xf, 0xf, true));
}

// One value per head, in lane l = head of both halves -> element r = the value of head 2 r + h, the rows of a WMMA result.
__device__ __forceinline__ r3::f32x8 by_row(float x, int h) {
    const float next = r3::swap_xor<1>(x), y = h ? next : x;
    return {share<0>(y), share<2>(y), share<4>(y), share<6>(y), share<8>(y), share<10>(y), share<12>(y), share<14>(y)};
}

// The 16 keys of a step. Lanes l and l + 16 hold the K row of key l, operand A of the scores. Lane 8 g + slot holds 16 bytes of the V rows of the keys
// 4 g .. 4 g + 3: every load reads whole cache lines.
template <bool SPARSE>
struct Keys {
    const char *k_rows, *v_rows, *list;  // K and V of key 0 at the first dimension of the wave; SPARSE: the key numbers of the token
    int n, l, g, slot;
    int ik;                              // key numbers, negative = no key
    r3::u32x4 iv;
    unsigned present, k_at;              // bit i: key i of the step exists; byte offsets of the rows
    r3::u32x4 v_at;
    r3::Frag k[WDIM / 16];
    r3::u32x4 v[4];

    __device__ __forceinline__ void read_numbers(int step) {
        const unsigned first = (unsigned)step * KEYS;
        if constexpr (SPARSE) {
            ik = *reinterpret_cast<const int32_t*>(list + (size_t)((first + l) * 4));
            iv = *reinterpret_cast<const r3::u32x4g*>(list + (size_t)((first + 4 * g) * 4));
        } else {
            ik = (int)first + l < n ? (int)first + l : -1;
            #pragma unroll
            for (int i = 0; i < 4; ++i) iv[i] = (int)first + 4 * g + i < n ? (int)first + 4 * g + i : -1;
        }
    }
    // A missing key reads row 0, always there; its score is discarded. No branch: a WMMA needs its operands in every lane.
    __device__ __forceinline__ void locate() {
        present = __builtin_amdgcn_ballot_w32(ik >= 0) & 0xffffu;
        k_at = (unsigned)max(ik, 0) * ROW;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v_at[i] = (unsigned)max((int)iv[i], 0) * ROW + slot * 16;
    }
    __device__ __forceinline__ void load_k() {
        #pragma unroll
        for (int i = 0; i < WDIM / 16; ++i) k[i] = r3::frag_mem(k_rows + (size_t)k_at + i * 32);
    }
    __device__ __forceinline__ void load_v() {
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = *reinterpret_cast<const r3::u32x4g*>(v_rows + (size_t)v_at[i]);
    }
    // V by dimension, the 16 keys of a dimension side by side: what operand B wants
    __device__ __forceinline__ void transpose_v(ValueTile& to) const {
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            const unsigned pick = d & 1 ? 0x07060302u : 0x05040100u;
            uint2 y;
            y.x = __builtin_amdgcn_perm(v[1][d >> 1], v[0][d >> 1], pick);
            y.y = __builtin_amdgcn_perm(v[3][d >> 1], v[2][d >> 1], pick);
            *reinterpret_cast<uint2*>(&to[slot][d][8 * g]) = y;
        }
    }
};
#endif

// Per step of 16 keys: partial scores of each wave -> LDS -> their sum, the softmax of the 16 heads (every wave does all of it: sharing it takes a second
// barrier for little gain), then out += P . V. Weights are relative to the largest score so far, as in k_mqa_prefill_tc_w4: its key, often a large part of the
// sum, then weighs 1, free of the error of its BF16 pieces. The sums are rescaled when that maximum moves.
template <bool SPARSE>
__global__ void __launch_bounds__(WAVES * 32) k_r3_mqa(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k_cache,
                                                       const __nv_bfloat16* __restrict__ v_cache, const int32_t* __restrict__ sparse_idx, int topk,
                                                       __nv_bfloat16* __restrict__ out, int pos_start) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    const int t = blockIdx.x, lane = threadIdx.x & 31, l = lane & 15, h = lane >> 4;
    const int w = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    const int n = SPARSE ? topk : pos_start + t + 1, last = (n - 1) / KEYS;

    __shared__ __align__(16) f32x4 s_part[2][WAVES][2][32];              // partial scores, two steps in turn
    __shared__ __align__(16) ValueTile s_v[WAVES];

    Keys<SPARSE> keys;
    keys.k_rows = reinterpret_cast<const char*>(k_cache + w * WDIM);
    keys.v_rows = reinterpret_cast<const char*>(v_cache + w * WDIM);
    keys.list = SPARSE ? reinterpret_cast<const char*>(sparse_idx + (size_t)t * topk) : nullptr;
    keys.n = n; keys.l = l; keys.g = lane >> 3; keys.slot = lane & 7;

    r3::Frag qf[WDIM / 16];
    const char* q_rows = reinterpret_cast<const char*>(q + (size_t)t * (HEADS * DIM) + w * WDIM);
    #pragma unroll
    for (int i = 0; i < WDIM / 16; ++i) qf[i] = r3::frag_mem(q_rows + (size_t)(unsigned)(l * ROW) + i * 32);

    r3::f32x8 acc[WDIM / 16] = {};     // acc[j][r]: head 2 r + h, dimension 16 j + l of the wave
    float ref = -1e30f, den = 0.0f;    // head l; ref: its largest score, in powers of two; den: the keys of this lane only

    keys.read_numbers(0);
    keys.locate();
    keys.read_numbers(min(1, last));
    keys.load_k();
    keys.load_v();

    #pragma unroll 1
    for (int s = 0; s <= last; ++s) {
        const unsigned present = keys.present;
        r3::f32x8 c = {};              // c[r]: score of key 2 r + h for head l
        #pragma unroll
        for (int i = 0; i < WDIM / 16; ++i) c = r3::mma(keys.k[i], qf[i], c);

        keys.locate();
        keys.read_numbers(min(s + 2, last));
        keys.load_k();
        r3::wave_fence();              // the previous step has read s_v
        s_part[s & 1][w][0][lane] = c.lo;
        s_part[s & 1][w][1][lane] = c.hi;
        keys.transpose_v(s_v[w]);
        keys.load_v();
        // One barrier for two buffers: s_part[s & 1] is written again at step s + 2, after the barrier of step s + 1, which a wave reaches with step s read.
        r3::lds_barrier();

        r3::f32x8 x;
        x.lo = (s_part[s & 1][0][0][lane] + s_part[s & 1][1][0][lane]) + (s_part[s & 1][2][0][lane] + s_part[s & 1][3][0][lane]);
        x.hi = (s_part[s & 1][0][1][lane] + s_part[s & 1][1][1][lane]) + (s_part[s & 1][2][1][lane] + s_part[s & 1][3][1][lane]);
        if (present != 0xffffu) {
            const unsigned mine = present >> h;
            #pragma unroll
            for (int r = 0; r < 8; ++r) x[r] = (mine >> (2 * r)) & 1u ? x[r] : -INFINITY;
        }
        float e[8], top = -INFINITY;
        #pragma unroll
        for (int r = 0; r < 8; ++r) { e[r] = fmaf(x[r], SCALE, -ref); top = fmaxf(top, e[r]); }
        if (__builtin_amdgcn_ballot_w32(top > 0.0f)) {   // a new maximum somewhere; both halves of a head take the same one
            float m = x[0];
            #pragma unroll
            for (int r = 1; r < 8; ++r) m = fmaxf(m, x[r]);
            m = fmaxf(m, other_half(m)) * SCALE;
            const float old = ref;
            ref = fmaxf(ref, m);
            const float fall = exp2f(old - ref);
            const r3::f32x8 f = by_row(fall, h);
            den *= fall;
            #pragma unroll
            for (int j = 0; j < WDIM / 16; ++j) acc[j] *= f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) e[r] = fmaf(x[r], SCALE, -ref);
        }

        // Each weight as the sum of three BF16: the nearest one, the nearest to what is left, then the rest, exact. Two pieces, as in k_mqa_prefill_tc_w4, are
        // off by up to 2^-16 and round four times as many outputs to the wrong BF16.
        r3::u32x4 hi[2], mid[2], lo[2];
        float sum = 0.0f;              // of the step first: den then takes one rounding per step, not eight
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float p = exp2f(e[r]);
            sum = r == 0 ? p : sum + p;
            const unsigned a = __float_as_uint(p) + 0x8000u;
            const float left = p - __uint_as_float(a & 0xffff0000u);
            const unsigned b = __float_as_uint(left) + 0x8000u, c3 = __float_as_uint(left - __uint_as_float(b & 0xffff0000u)) + 0x8000u;
            const unsigned mine = __builtin_amdgcn_perm(a, b, 0x07060302u), its = other_half(mine);  // key 2 r + h and key 2 r + 1 - h, a in the high half
            hi[r >> 2][r & 3] = __builtin_amdgcn_perm(its, mine, h ? 0x03020706u : 0x07060302u);
            mid[r >> 2][r & 3] = __builtin_amdgcn_perm(its, mine, h ? 0x01000504u : 0x05040100u);
            lo[r >> 2][r & 3] = __builtin_amdgcn_perm(other_half(c3), c3, h ? 0x03020706u : 0x07060302u);
        }
        den += sum;
        const r3::Frag p_hi = {hi[0], hi[1]}, p_mid = {mid[0], mid[1]}, p_lo = {lo[0], lo[1]};
        #pragma unroll
        for (int j = 0; j < WDIM / 16; ++j) {
            const r3::Frag v = r3::frag_lds(s_v[w][2 * j + (l >> 3)][l & 7]);
            acc[j] = r3::mma(p_hi, v, acc[j]);
            acc[j] = r3::mma(p_mid, v, acc[j]);
            acc[j] = r3::mma(p_lo, v, acc[j]);
        }
    }

    den += other_half(den);
    const r3::f32x8 f = by_row(den > 0.0f ? 1.0f / den : 0.0f, h);
    __nv_bfloat16* o = out + (size_t)t * (HEADS * DIM) + w * WDIM;
    #pragma unroll
    for (int j = 0; j < WDIM / 16; ++j)
        #pragma unroll
        for (int r = 0; r < 8; ++r) o[(unsigned)((2 * r + h) * DIM + 16 * j + l)] = __float2bfloat16_rn(acc[j][r] * f[r]);
#else
    (void)q; (void)k_cache; (void)v_cache; (void)sparse_idx; (void)topk; (void)out; (void)pos_start;
#endif
}

// out[t, h] = softmax(q[t, h] . k[p] / 16) . v[p] over the keys p of token t: sparse_idx[t][0 .. topk - 1] (negative = no key), or 0 .. pos_start + t when it
// is null.
// false = nothing launched, the caller runs the shipped kernel.
static bool launch_mqa(const __nv_bfloat16* q, const __nv_bfloat16* k_cache, const __nv_bfloat16* v_cache, const int32_t* sparse_idx, int topk,
                       __nv_bfloat16* out, int pos_start, int T, int n_heads, cudaStream_t st) {
    static const int env = r3_env("NCX_R3_MQA");
    // T <= 8: decode steps and verify windows keep the bits of the shipped kernel. 2^23 keys: the byte offsets of their rows fit in 32 bits.
    if (n_heads != HEADS || T <= 8 || pos_start < 0 || pos_start > (1 << 23) - T || !r3::wanted(r3_switch.mqa, env)) return false;
    if (sparse_idx != nullptr && (topk <= 0 || topk % KEYS != 0)) return false;
    // A key of a token is 1 KB of K and V: 9 ms for 4096 tokens on 2048 keys if all of it comes from the VRAM. 2^26 keys, which nobody asks for, would take 70.
    if ((long long)T * (sparse_idx != nullptr ? topk : pos_start + T) > (1LL << 26) || !r3::may_launch()) return false;
    if (sparse_idx != nullptr) k_r3_mqa<true><<<T, WAVES * 32, 0, st>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start);
    else k_r3_mqa<false><<<T, WAVES * 32, 0, st>>>(q, k_cache, v_cache, nullptr, 0, out, pos_start);
    return r3::launched("DSA attention (RDNA3)");
}

}  // namespace r3mqa
}  // namespace ncx

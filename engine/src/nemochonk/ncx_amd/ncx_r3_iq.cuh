// ncx_r3_iq.cuh - routed experts of the GGUF IQ* files in large batches, for RDNA3 (gfx11). Included by ncx_kernels.cu on HIP after ncx_hip_iq.cuh (inside namespace ncx).
//
// The grouped kernels of ncx_hip_iq.cuh read the blocks of the file as they are: every item of 32 pairs looks its weights up in a grid in memory (two loads for 8 weights),
// and every launch reads the 16 KB of each pair of the chunk for the activation. Here the experts of a layer go through the card in sub-groups:
//   1. k_r3q_lists         once per layer: the pairs of each chunk sorted by expert and cut into items of 16, 32 or 64, for all the sub-groups;
//   2. k_r3q_convert       once per sub-group: its experts rewritten as 4-bit codes that a few byte operations turn into INT8, with no table in memory;
//   3. k_r3q_w1, k_r3q_w2  per chunk: the loops of the experts of the Strata pack (ncx_expert_grouped_hip.inc) on these codes, the activation done on the pairs of the item;
//   4. k_r3q_combine       per chunk.
// The host reads the number of items of every sub-group back once per layer: the grids of step 3 have no empty group.
// Each pair gets the bits of ncx_hip_iq.cuh: same INT8 activations, same weights, same scales, sums in the same order. Only the order in which the 10 experts of a token
// add up depends on the sub-groups, as it already depends on which experts are on the card.
//
// A converted matrix: 12288 blocks of 256 weights in the order of the file, for both matrices of an expert. First [12288][32] words of 8 codes, then [12288] records of
// 16 bytes {scale of the block, 8 bytes of sub-scales, 0}. Word l holds the weights 8l .. 8l + 7: byte k = code[8l + k] | code[8l + k + 4] << 4.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#if defined(STRATA_USE_HIP)

constexpr int R3Q_BLOCKS = 12288, R3Q_MAT = R3Q_BLOCKS * 144;  // 4096 x 768 = 768 x 4096 = 12288 x 256
static_assert(R3Q_EXPERT == 2 * (size_t)R3Q_MAT && R3Q_ZQ == 2 * NCX_ZQ);

// How a code becomes INT8. LIN: 2c - 15, the word rotated left by one bit. TAB: a table of 16 bytes. SIX, SIX2: a table of 8 bytes. SIX2 has one scale for 16 weights, the others one for 32.
enum : int { R3Q_LIN, R3Q_TAB, R3Q_SIX, R3Q_SIX2 };
constexpr int r3q_kind(int code) {
    return code == DC_IQ3_S ? R3Q_LIN : code == DC_IQ3_XXS ? R3Q_TAB : code == DC_IQ2_XXS || code == DC_IQ1_S ? R3Q_SIX : R3Q_SIX2;
}
constexpr int r3q_block_bytes(int code) {
    return code == DC_IQ1_S ? 50 : code == DC_IQ1_M ? 56 : code == DC_IQ2_XXS ? 66 : code == DC_IQ2_XS ? 74 : code == DC_IQ2_S ? 82 : code == DC_IQ3_XXS ? 98 : 110;
}

// The tables of SIX and SIX2, for V_PERM_B32: code = magnitude (0, 1, 2) | sign << 2. IQ2: +-8, 25, 43. IQ1: {-8, 0, 8} + 1, then - 1.
inline uint2 r3q_table(int code) { return code == DC_IQ1_S || code == DC_IQ1_M ? make_uint2(0x000901F9u, 0x0007FFF7u) : make_uint2(0x002B1908u, 0x00D5E7F8u); }

// A table of 16 bytes out of two V_PERM_B32. A selector of 0..7 picks a byte; 8..11 give the sign of bytes 1, 3, 5, 7; 12 gives 0x00; 13..15 give 0xFF.
// The first instruction answers for the codes 0..7, the second (selector ^ 8) for 8..15: each entry is stored XORed with what the other one gives for that code.
struct R3qTab { uint32_t a0, a1, b0, b1; };
constexpr R3qTab r3q_tab16(const int (&v)[16]) {
    uint32_t A[8] = {}, B[8] = {};
    for (int i = 7; i >= 0; --i) {
        const uint32_t ka = i > 4 ? 0xFFu : i == 4 ? 0u : (A[2 * i + 1] & 0x80u) ? 0xFFu : 0u;
        const uint32_t kb = i > 4 ? 0xFFu : i == 4 ? 0u : (B[2 * i + 1] & 0x80u) ? 0xFFu : 0u;
        A[i] = ((uint32_t)v[i] & 0xFFu) ^ kb;
        B[i] = ((uint32_t)v[8 + i] & 0xFFu) ^ ka;
    }
    return {A[0] | A[1] << 8 | A[2] << 16 | A[3] << 24, A[4] | A[5] << 8 | A[6] << 16 | A[7] << 24, B[0] | B[1] << 8 | B[2] << 16 | B[3] << 24, B[4] | B[5] << 8 | B[6] << 16 | B[7] << 24};
}

// ---- 1. The work of a layer -------------------------------------------------------------------------------------------------------------------------------------------
// place[e] = sub-group << 8 | position of expert e in it. One block per chunk of np_chunk pairs. order: the pairs of the chunk by expert. items: {position, first pair in
// order, pairs, 0}, sorted by sub-group then by size (16, 32, 64). ranges[3 * sub + size] = {first item, items}.
__global__ void __launch_bounds__(1024) k_r3q_lists(const int32_t* __restrict__ ids, const int32_t* __restrict__ place, int np_chunk, int np_all, int nsub,
                                                    int32_t* __restrict__ order, int4* __restrict__ items, int2* __restrict__ ranges) {
    __shared__ int cnt[512], start[512], fill[512], at[512];
    __shared__ int2 rg[3 * R3Q_SUBS];
    const int tid = threadIdx.x, c = blockIdx.x, np = min(np_chunk, np_all - c * np_chunk);
    const int32_t* id = ids + (size_t)c * np_chunk;
    int32_t* ord = order + (size_t)c * np_chunk;
    int4* out = items + (size_t)c * r3q_items(np_chunk);
    if (tid < 512) { at[tid] = place[tid]; cnt[tid] = 0; fill[tid] = 0; }
    if (tid < 3 * R3Q_SUBS) rg[tid] = make_int2(0, 0);
    __syncthreads();
    for (int i = tid; i < np; i += 1024) atomicAdd(&cnt[id[i]], 1);
    __syncthreads();
    if (tid == 0) {
        for (int pass = 0, s = 0; pass < 2; ++pass) {  // count, then write
            for (int e = 0; e < 512; ++e) {
                const int n = cnt[e], r = 3 * (at[e] >> 8), big = (n + 31) >> 6, rest = max(0, n - 64 * big), b = r + (rest > 16 ? 1 : 0);  // rest <= 32
                if (pass == 0) {
                    start[e] = s;
                    s += n;
                    rg[r + 2].y += big;
                    rg[b].y += rest > 0 ? 1 : 0;
                    continue;
                }
                for (int k = 0; k < big; ++k) out[rg[r + 2].x++] = make_int4(at[e] & 255, start[e] + 64 * k, min(64, n - 64 * k), 0);
                if (rest > 0) out[rg[b].x++] = make_int4(at[e] & 255, start[e] + 64 * big, rest, 0);
            }
            if (pass == 0)
                for (int r = 0, first = 0; r < 3 * nsub; ++r) {
                    rg[r].x = first;
                    ranges[(size_t)c * 3 * R3Q_SUBS + r] = make_int2(first, rg[r].y);
                    first += rg[r].y;
                }
        }
    }
    __syncthreads();
    for (int i = tid; i < np; i += 1024) {
        const int e = id[i];
        ord[start[e] + atomicAdd(&fill[e], 1)] = i;
    }
}

// ---- 2. Conversion ---------------------------------------------------------------------------------------------------------------------------------------------------
#if defined(NCX_HAVE_WMMA) && !defined(__GFX12__)
template <int SRC>
__device__ __forceinline__ const uint32_t* r3q_grid() {
    if constexpr (SRC == DC_IQ3_S) return iqtab::iq3s_grid;
    else if constexpr (SRC == DC_IQ3_XXS) return iqtab::iq3xxs_grid;
    else if constexpr (SRC == DC_IQ2_XXS) return reinterpret_cast<const uint32_t*>(iqtab::iq2xxs_grid);
    else if constexpr (SRC == DC_IQ2_XS) return reinterpret_cast<const uint32_t*>(iqtab::iq2xs_grid);
    else if constexpr (SRC == DC_IQ2_S) return reinterpret_cast<const uint32_t*>(iqtab::iq2s_grid);
    else return iqtab::iq1s_grid_gpu;
}
// What a lane reads of a block of the file: d = scale of the block, s = sub-scales, a = grid indices, b = their high bits, g = signs
struct R3qRaw { uint32_t d, s, a, b, g; };
template <int SRC>
__device__ __forceinline__ R3qRaw r3q_read(const uint8_t* sb, int lane) {
    using hipiq::rd16_a2; using hipiq::rd32_a2;
    const int ib = lane >> 2, m = lane & 3;
    R3qRaw r = {0u, 0u, 0u, 0u, 0u};
    if constexpr (SRC == DC_IQ1_M) {
        const uint2 h = *reinterpret_cast<const uint2*>(sb + 48);  // 56-byte blocks: aligned
        r.d = ((h.x >> 12) & 0xFu) | ((h.x >> 24) & 0xF0u) | ((h.y >> 4) & 0xF00u) | ((h.y >> 16) & 0xF000u);
        r.s = (ib < 4 ? h.x : h.y) >> (ib & 2 ? 16 : 0);
        r.a = sb[lane];
        r.b = sb[32 + ib * 2 + (m >> 1)];
        return r;
    } else r.d = rd16_a2(sb);
    if constexpr (SRC == DC_IQ3_S) { r.a = rd16_a2(sb + 2 + 2 * lane); r.b = sb[66 + ib]; r.g = sb[74 + lane]; r.s = sb[106 + (ib >> 1)]; }
    if constexpr (SRC == DC_IQ3_XXS) { r.a = rd16_a2(sb + 2 + 2 * lane); r.s = rd32_a2(sb + 66 + 4 * ib); }
    if constexpr (SRC == DC_IQ2_XXS) { r.a = sb[2 + 8 * ib + m]; r.s = rd32_a2(sb + 6 + 8 * ib); }
    if constexpr (SRC == DC_IQ2_XS) { r.a = rd16_a2(sb + 2 + 2 * lane); r.s = sb[66 + ib]; }
    if constexpr (SRC == DC_IQ2_S) { r.a = sb[2 + lane]; r.b = sb[66 + ib]; r.g = sb[34 + lane]; r.s = sb[74 + ib]; }
    if constexpr (SRC == DC_IQ1_S) { r.a = sb[2 + lane]; r.b = rd16_a2(sb + 34 + 2 * ib); }
    return r;
}
__device__ __forceinline__ uint32_t r3q_bits4(uint32_t s) { return ((s & 0xFu) * 0x00204081u) & 0x01010101u; }                  // bit k -> byte k
__device__ __forceinline__ uint32_t r3q_parity8(uint32_t s7) { return s7 | (((uint32_t)__popc(s7) & 1u) << 7); }                 // 7 stored signs; the 8th makes their number even
#endif

// Experts of a sub-group: list[y] -> out + y * R3Q_EXPERT + mat * R3Q_MAT. SRC: the code of the matrix in the file. Grid: (12288 / 64, experts), Block: 256 (8 warps, 8 blocks of 256 weights each).
template <int SRC>
__global__ void __launch_bounds__(256) k_r3q_convert(const ExpDesc* __restrict__ list, int mat, uint8_t* __restrict__ out) {
#if defined(NCX_HAVE_WMMA) && !defined(__GFX12__)
    constexpr int IT = 4, U = 2, SBB = r3q_block_bytes(SRC), GW = SRC == DC_IQ3_S || SRC == DC_IQ2_XXS ? 512 : SRC == DC_IQ3_XXS ? 256 : SRC == DC_IQ2_XS ? 1024 : 2048;
    alignas(16) __shared__ uint32_t grid[GW];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, ib = lane >> 2, m = lane & 3;
    const uint32_t* gm = r3q_grid<SRC>();
    uint32_t gv[GW / 256];
    #pragma unroll
    for (int i = 0; i < GW / 256; ++i) gv[i] = gm[i * 256 + tid];
    #pragma unroll
    for (int i = 0; i < GW / 256; ++i) grid[i * 256 + tid] = gv[i];
    const ExpDesc d = list[blockIdx.y];
    const uint8_t* src = d.base + (mat ? d.w2off : 0u);
    uint8_t* words = out + (size_t)blockIdx.y * R3Q_EXPERT + (size_t)mat * R3Q_MAT;
    __syncthreads();
    #pragma unroll 1
    for (int it = 0; it < IT; ++it) {
        const int b0 = (blockIdx.x * IT + it) * (8 * U) + warp;
        R3qRaw raw[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) raw[u] = r3q_read<SRC>(src + (size_t)(b0 + 8 * u) * SBB, lane);
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            const R3qRaw& r = raw[u];
            float ds = iq_fp16((uint16_t)r.d);
            uint32_t w, sc;  // the 8 codes of the lane, the sub-scales of its 32 weights
            if constexpr (SRC == DC_IQ3_S) {
                // magnitude v = 1, 3, .. 15: 2c = 15 + v = v ^ 0x11 or 15 - v = v ^ 0x0F
                const uint32_t v0 = grid[(r.a & 255u) | ((r.b << (8 - 2 * m)) & 256u)], v1 = grid[(r.a >> 8) | ((r.b << (7 - 2 * m)) & 256u)];
                const uint32_t c0 = v0 ^ 0x11111111u ^ (r3q_bits4(r.g) * 0x1Eu), c1 = v1 ^ 0x11111111u ^ (r3q_bits4(r.g >> 4) * 0x1Eu);
                w = c0 | __builtin_rotateleft32(c1, 4);
                sc = 1u + 2u * ((r.s >> (4 * (ib & 1))) & 15u);
            } else if constexpr (SRC == DC_IQ3_XXS) {
                const uint32_t sg = r3q_parity8((r.s >> (7 * m)) & 127u);
                const uint32_t c0 = ((grid[r.a & 255u] >> 3) & 0x07070707u) | (r3q_bits4(sg) << 3), c1 = ((grid[r.a >> 8] >> 3) & 0x07070707u) | (r3q_bits4(sg >> 4) << 3);
                w = c0 | (c1 << 4);
                sc = 1u + 2u * (r.s >> 28);
                ds *= 0.5f;
            } else if constexpr (SRC == DC_IQ1_S || SRC == DC_IQ1_M) {
                const bool s = SRC == DC_IQ1_S;
                const uint32_t hi = s ? (r.b >> (3 * m)) & 7u : (r.b >> (4 * (m & 1))) & 7u;
                const bool minus = s ? (r.b & 0x8000u) != 0u : (r.b & (m & 1 ? 0x80u : 0x08u)) != 0u;
                w = (grid[r.a | (hi << 8)] & 0x33333333u) | (minus ? 0x44444444u : 0u);
                sc = s ? 1u + 2u * ((r.b >> 12) & 7u) : ((r.s >> (6 * (ib & 1))) & 7u) | (((r.s >> (6 * (ib & 1) + 3)) & 7u) << 4);
                ds *= 0.125f;
            } else {
                uint32_t i = r.a, sg = r.g;
                if constexpr (SRC == DC_IQ2_XXS) { sg = r3q_parity8((r.s >> (7 * m)) & 127u); sc = 1u + 2u * (r.s >> 28); }
                if constexpr (SRC == DC_IQ2_XS) { i = r.a & 511u; sg = r3q_parity8(r.a >> 9); sc = r.s; }
                if constexpr (SRC == DC_IQ2_S) { i |= (r.b << (8 - 2 * m)) & 0x300u; sc = r.s; }
                const uint2 v = *reinterpret_cast<const uint2*>(&grid[2 * i]);  // 8, 25, 43: the high nibble says which
                w = ((v.x >> 4) & 0x03030303u) | (r3q_bits4(sg) << 2) | (v.y & 0x30303030u) | (r3q_bits4(sg >> 4) << 6);
                ds *= 0.125f;
            }
            const size_t b = (size_t)(b0 + 8 * u);
            reinterpret_cast<uint32_t*>(words + b * 128)[lane] = w;
            uint8_t* rec = words + (size_t)R3Q_BLOCKS * 128 + b * 16;
            if (m == 0) rec[4 + ib] = (uint8_t)sc;
            if (lane == 0) {
                *reinterpret_cast<float*>(rec) = ds;
                *reinterpret_cast<uint32_t*>(rec + 12) = 0u;
            }
        }
    }
#endif
}

// ---- 3. The two matrices ---------------------------------------------------------------------------------------------------------------------------------------------
#if defined(NCX_HAVE_WMMA) && !defined(__GFX12__)
template <int KIND>
__device__ __forceinline__ ncx_ifrag r3q_dec16(uint32_t a, uint32_t b, const uint2& t6) {  // two words -> the 16 weights in order
    ncx_ifrag r;
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint32_t x = k ? b : a;
        if constexpr (KIND == R3Q_LIN) {
            r[2 * k] = (int)(((x & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
            r[2 * k + 1] = (int)(((__builtin_rotateright32(x, 4) & 0x1E1E1E1Eu) + 0x71717171u) ^ 0x80808080u);
        } else if constexpr (KIND == R3Q_TAB) {
            constexpr R3qTab t = r3q_tab16({2, 6, 10, 14, 18, 22, 26, 31, -2, -6, -10, -14, -18, -22, -26, -31});
            const uint32_t lo = x & 0x0F0F0F0Fu, hi = (x >> 4) & 0x0F0F0F0Fu;
            r[2 * k] = (int)(__builtin_amdgcn_perm(t.a1, t.a0, lo) ^ __builtin_amdgcn_perm(t.b1, t.b0, lo ^ 0x08080808u));
            r[2 * k + 1] = (int)(__builtin_amdgcn_perm(t.a1, t.a0, hi) ^ __builtin_amdgcn_perm(t.b1, t.b0, hi ^ 0x08080808u));
        } else {
            r[2 * k] = (int)__builtin_amdgcn_perm(t6.y, t6.x, x & 0x0F0F0F0Fu);
            r[2 * k + 1] = (int)__builtin_amdgcn_perm(t6.y, t6.x, (x >> 4) & 0x0F0F0F0Fu);
        }
    }
    return r;
}

// 128 columns, one scale of the activations, 4 bytes ss of sub-scales. The weights (raw) come one block of 32 ahead: no wait for memory between the products.
// The INT32 sums start at the bits of 12582912.f = 1.5 * 2^23: as |sum| < 2^22, the register read as a float is 12582912 + sum, and one exact subtraction gives the float that
// V_CVT_F32_I32 would (V_DUAL_* pairs the subtraction, not the conversion).
// SPLIT: the products of the scales are not moved up before the tiles, which takes 32 registers more: with 64 pairs, w2 fits three times in a WGP instead of two (w1 is held by its LDS).
template <int NT_M, int KIND, bool SPLIT>
__device__ __forceinline__ void r3q_128(const uint8_t* wr, uint4& raw, float ds, uint32_t ss, const uint2& t6, const ncx_i8& i0, const int8_t* xs, int stride, int k0,
                                        const float* sc, int sc_stride, int lane, float (&facc)[NT_M][8]) {
    const int n = lane & 15, hh = lane >> 4;
    float sx[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) sx[mi][i] = sc[(mi * 16 + ncx_tok(i, hh)) * sc_stride];
    #pragma unroll 1
    for (int j = 0; j < 4; ++j) {
        const uint4 w = raw;
        raw = *reinterpret_cast<const uint4*>(wr + 16 * j + 16);
        const uint32_t sj = ss >> (8 * j);
        ncx_i8 itile[NT_M];
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const ncx_ifrag b = t ? r3q_dec16<KIND>(w.z, w.w, t6) : r3q_dec16<KIND>(w.x, w.y, t6);
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi)
                itile[mi] = ncx_wmma_i8(ncx_load_a_i8_swz(xs, stride, mi * 16 + n, k0 + 32 * j + 16 * t, hh), b, t && KIND != R3Q_SIX2 ? itile[mi] : i0);
            if (KIND != R3Q_SIX2 && t == 0) continue;
            if constexpr (SPLIT) __builtin_amdgcn_sched_barrier(0);
            const float wsc = KIND == R3Q_SIX2 ? fmaf((float)((sj >> (4 * t)) & 15u), 2.f * ds, ds) : ds * (float)(sj & 255u);  // exact: 11 + 5 bits
            #pragma unroll
            for (int mi = 0; mi < NT_M; ++mi)
                #pragma unroll
                for (int i = 0; i < 8; ++i) facc[mi][i] = fmaf(__int_as_float(itile[mi][i]) - 12582912.f, wsc * sx[mi][i], facc[mi][i]);
        }
    }
}

template <int M> __device__ __forceinline__ float r3q_xmask(float x) { return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x160 + M, 0xf, 0xf, true)); }  // lane ^ M
// sm86q::quant128<false>, the largest of the 128 values found in the registers (V_PERMLANEX16, DPP) and not through the LDS: same bits
__device__ __forceinline__ uint32_t r3q_quant128(const float (&v)[4], float& scale) {
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = fmaxf(m, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(m), 0x76543210, 0xfedcba98, true, true)));
    m = fmaxf(m, r3q_xmask<8>(m));
    m = fmaxf(m, r3q_xmask<4>(m));
    m = fmaxf(m, r3q_xmask<2>(m));
    m = fmaxf(m, r3q_xmask<1>(m));
    scale = m > 0.f ? m * (1.0f / 127.0f) : 1.0f;
    const float inv = m > 0.f ? 127.0f / m : 0.f;
    uint32_t w = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) w |= (uint32_t)(max(-127, min(127, __float2int_rn(v[i] * inv))) & 255) << (8 * i);
    return w;
}
#endif

// Up projection and activation: items of 16 * NT_M pairs at most. Grid: (4096 / 128, items), Block: 256 (8 warps x 16 rows). order and zq are those of the chunk.
template <int NT_M, int KIND>
__global__ void __launch_bounds__(256) k_r3q_w1(const uint8_t* __restrict__ conv, const int4* __restrict__ items, const int32_t* __restrict__ order,
                                                const int8_t* __restrict__ zq, int K10, float clamp_scale, uint2 t6, int8_t* __restrict__ aq, float* __restrict__ asc) {
#if defined(NCX_HAVE_WMMA) && !defined(__GFX12__)
    constexpr int ROWS = 4096, COLS = 768, GM = 16 * NT_M;
    alignas(16) __shared__ int8_t xs[GM * COLS];
    __shared__ float xsc[GM * (COLS / 128)];
    const int4 item = items[blockIdx.y];
    const int cnt = item.z;
    const int32_t* pairs = order + item.y;
    const uint8_t* base = conv + (size_t)item.x * R3Q_EXPERT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, n = lane & 15, hh = lane >> 4;
    {   // the latents of the item, GM rows of 48 x 16 bytes, into XOR-swizzled LDS. All the loads first: one trip to the cache, not one per row
        const int r = threadIdx.x >> 4, c16 = threadIdx.x & 15;
        uint4 v[NT_M][3];
        float sc[NT_M];
        #pragma unroll
        for (int i = 0; i < NT_M; ++i) {
            const int8_t* zr = zq + (size_t)((unsigned)pairs[min(i * 16 + r, cnt - 1)] / (unsigned)K10) * (2 * NCX_ZQ);
            #pragma unroll
            for (int g = 0; g < 3; ++g) v[i][g] = *reinterpret_cast<const uint4*>(zr + g * 256 + c16 * 16);
            sc[i] = *reinterpret_cast<const float*>(zr + COLS + c16 * 4);
        }
        #pragma unroll
        for (int i = 0; i < NT_M; ++i) {
            const int q = i * 16 + r;
            #pragma unroll
            for (int g = 0; g < 3; ++g)
                *reinterpret_cast<uint4*>(xs + q * COLS + (((g * 16 + c16) ^ (q & 7)) << 4)) = q < cnt ? v[i][g] : make_uint4(0u, 0u, 0u, 0u);
            if (c16 < COLS / 128) xsc[q * 6 + c16] = q < cnt ? sc[i] : 0.f;
        }
    }
    __syncthreads();

    const int row = blockIdx.x * 128 + warp * 16 + n;
    const uint8_t* wr = base + (size_t)row * (COLS >> 1);
    const uint4* sr = reinterpret_cast<const uint4*>(base + (size_t)R3Q_BLOCKS * 128) + (size_t)row * (COLS / 256);
    ncx_i8 i0 = {0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000};
    asm volatile("" : "+v"(i0));  // one copy for all the products
    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;
    uint4 raw = *reinterpret_cast<const uint4*>(wr), rec = sr[0];
    #pragma unroll 1
    for (int ch = 0; ch < COLS / 128; ++ch) {
        const uint4 next = sr[min((ch + 1) >> 1, COLS / 256 - 1)];
        r3q_128<NT_M, KIND, false>(wr + ch * 64, raw, __uint_as_float(rec.x), ch & 1 ? rec.z : rec.y, t6, i0, xs, COLS, ch * 128, xsc + ch, COLS / 128, lane, facc);
        rec = next;
    }

    // The outputs go through the LDS of the latents (free now) as [pair][row], then warp w activates and quantizes the pairs w, w + 8, ... of the item
    float (*s)[128] = reinterpret_cast<float (*)[128]>(xs);
    __syncthreads();
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) s[mi * 16 + ncx_tok(i, hh)][warp * 16 + n] = facc[mi][i];
    __syncthreads();
    #pragma unroll 1
    for (int q0 = warp; q0 < cnt; q0 += 16) {
        size_t p[2];
        float4 hv[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) { p[u] = (size_t)pairs[min(q0 + 8 * u, cnt - 1)]; hv[u] = *reinterpret_cast<const float4*>(&s[q0 + 8 * u][lane * 4]); }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const float v[4] = {act_relu2(hv[u].x, clamp_scale), act_relu2(hv[u].y, clamp_scale), act_relu2(hv[u].z, clamp_scale), act_relu2(hv[u].w, clamp_scale)};
            float sc;
            const uint32_t w = r3q_quant128(v, sc);
            if (q0 + 8 * u >= cnt) break;
            *reinterpret_cast<uint32_t*>(aq + p[u] * ROWS + blockIdx.x * 128 + lane * 4) = w;
            if (lane == 0) asc[p[u] * (ROWS / 128) + blockIdx.x] = sc;
        }
    }
#endif
}

// Down projection. Grid: (768 / 128, items), Block: 256 (8 warps x 16 rows). The activations come 512 columns at a time.
template <int NT_M, int KIND>
__global__ void __launch_bounds__(256) k_r3q_w2(const uint8_t* __restrict__ conv, const int4* __restrict__ items, const int32_t* __restrict__ order,
                                                uint2 t6, const int8_t* __restrict__ aq, const float* __restrict__ asc, float* __restrict__ y) {
#if defined(NCX_HAVE_WMMA) && !defined(__GFX12__)
    constexpr int ROWS = 768, COLS = 4096, KT = 512, GM = 16 * NT_M;
    alignas(16) __shared__ int8_t xs[GM * KT];
    __shared__ float xsc[GM * (KT / 128)];
    const int4 item = items[blockIdx.y];
    const int cnt = item.z;
    const int32_t* pairs = order + item.y;
    const uint8_t* base = conv + (size_t)item.x * R3Q_EXPERT + R3Q_MAT;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n = lane & 15, hh = lane >> 4;
    const int row = blockIdx.x * 128 + warp * 16 + n;
    const uint8_t* wr = base + (size_t)row * (COLS >> 1);
    const uint4* sr = reinterpret_cast<const uint4*>(base + (size_t)R3Q_BLOCKS * 128) + (size_t)row * (COLS / 256);
    ncx_i8 i0 = {0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000};
    asm volatile("" : "+v"(i0));
    float facc[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) facc[mi][i] = 0.f;
    uint4 raw = *reinterpret_cast<const uint4*>(wr), rec = sr[0];
    int32_t pr[2 * NT_M];  // the pairs whose activations this thread moves: row (tid >> 5) + 8i of the item, 16 bytes at lane * 16
    #pragma unroll
    for (int i = 0; i < 2 * NT_M; ++i) pr[i] = pairs[min(warp + 8 * i, cnt - 1)];
    #pragma unroll 1
    for (int kt = 0; kt < COLS / KT; ++kt) {
        uint4 v[2 * NT_M];
        float sc[2 * NT_M];
        #pragma unroll
        for (int i = 0; i < 2 * NT_M; ++i) {
            v[i] = *reinterpret_cast<const uint4*>(aq + (size_t)pr[i] * COLS + kt * KT + lane * 16);
            sc[i] = asc[(size_t)pr[i] * (COLS / 128) + kt * (KT / 128) + (lane & 3)];
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 2 * NT_M; ++i) {
            const int q = warp + 8 * i;
            *reinterpret_cast<uint4*>(xs + q * KT + ((lane ^ (q & 7)) << 4)) = q < cnt ? v[i] : make_uint4(0u, 0u, 0u, 0u);
            if (lane < KT / 128) xsc[q * (KT / 128) + lane] = q < cnt ? sc[i] : 0.f;
        }
        __syncthreads();
        #pragma unroll 1
        for (int c4 = 0; c4 < KT / 128; ++c4) {
            const int ch = kt * (KT / 128) + c4;
            const uint4 next = sr[min((ch + 1) >> 1, COLS / 256 - 1)];
            r3q_128<NT_M, KIND, NT_M == 4>(wr + ch * 64, raw, __uint_as_float(rec.x), ch & 1 ? rec.z : rec.y, t6, i0, xs, KT, c4 * 128, xsc + c4, KT / 128, lane, facc);
            rec = next;
        }
    }
    int32_t po[NT_M][8];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i) po[mi][i] = pairs[min(mi * 16 + ncx_tok(i, hh), cnt - 1)];
    #pragma unroll
    for (int mi = 0; mi < NT_M; ++mi)
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            if (mi * 16 + ncx_tok(i, hh) < cnt) y[(size_t)po[mi][i] * ROWS + row] = facc[mi][i];
#endif
}

// ---- 4. The experts of the sub-group added to the tokens that use them, in the order of the router. Grid: tokens, Block: 192 (4 columns each) ---------------------------
__global__ void __launch_bounds__(192) k_r3q_combine(const int32_t* __restrict__ place, int sub, const int32_t* __restrict__ ids, const float* __restrict__ y, const float* __restrict__ wts,
                                                     float* __restrict__ z_acc) {
    constexpr int K10 = 10;
    const size_t p0 = (size_t)blockIdx.x * K10;
    const int j = threadIdx.x * 4;
    int e[K10];
    float w[K10];
    uint32_t here = 0u;
    #pragma unroll
    for (int k = 0; k < K10; ++k) { e[k] = ids[p0 + k]; w[k] = wts[p0 + k]; }
    #pragma unroll
    for (int k = 0; k < K10; ++k) here |= (place[e[k]] >> 8) == sub ? 1u << k : 0u;
    if (here == 0u) return;
    float4* out = reinterpret_cast<float4*>(z_acc + (size_t)blockIdx.x * 768 + j);
    float4 acc = *out;
    #pragma unroll
    for (int k = 0; k < K10; ++k)
        if (here >> k & 1u) {
            const float4 v = *reinterpret_cast<const float4*>(y + (p0 + k) * 768 + j);
            acc.x = fmaf(v.x, w[k], acc.x);
            acc.y = fmaf(v.y, w[k], acc.y);
            acc.z = fmaf(v.z, w[k], acc.z);
            acc.w = fmaf(v.w, w[k], acc.w);
        }
    *out = acc;
}

// ---- host side ----
bool r3q_on() {
    static const int env = r3_env("NCX_R3_IQ");
    return r3::wanted(r3_switch.iq, env);
}
bool r3q_known(int code) { return code >= DC_IQ1_S && code <= DC_IQ3_S; }

void launch_r3q_lists(const int32_t* ids, const int32_t* place, int np_chunk, int np_all, int nsub, int32_t* order, int4* items, int2* ranges, cudaStream_t st) {
    k_r3q_lists<<<(np_all + np_chunk - 1) / np_chunk, 1024, 0, st>>>(ids, place, np_chunk, np_all, nsub, order, items, ranges);
}

void launch_r3q_latents(const __nv_bfloat16* z, int T, int8_t* zq, cudaStream_t st) { k_expert_z_q8_hip<<<T, 192, 0, st>>>(z, zq); }

void launch_r3q_convert(const ExpDesc* list, int n, int c1, int c2, uint8_t* conv, cudaStream_t st) {
    const dim3 grid(R3Q_BLOCKS / 64, (unsigned)n);
    for (int mat = 0; mat < 2; ++mat) switch (mat ? c2 : c1) {
        case DC_IQ1_S:   k_r3q_convert<DC_IQ1_S><<<grid, 256, 0, st>>>(list, mat, conv); break;
        case DC_IQ1_M:   k_r3q_convert<DC_IQ1_M><<<grid, 256, 0, st>>>(list, mat, conv); break;
        case DC_IQ2_XXS: k_r3q_convert<DC_IQ2_XXS><<<grid, 256, 0, st>>>(list, mat, conv); break;
        case DC_IQ2_XS:  k_r3q_convert<DC_IQ2_XS><<<grid, 256, 0, st>>>(list, mat, conv); break;
        case DC_IQ2_S:   k_r3q_convert<DC_IQ2_S><<<grid, 256, 0, st>>>(list, mat, conv); break;
        case DC_IQ3_XXS: k_r3q_convert<DC_IQ3_XXS><<<grid, 256, 0, st>>>(list, mat, conv); break;
        case DC_IQ3_S:   k_r3q_convert<DC_IQ3_S><<<grid, 256, 0, st>>>(list, mat, conv); break;
    }
}

#define R3Q_BY_KIND(CODE, GO)               \
    switch (r3q_kind(CODE)) {               \
        case R3Q_LIN: GO(R3Q_LIN); break;   \
        case R3Q_TAB: GO(R3Q_TAB); break;   \
        case R3Q_SIX: GO(R3Q_SIX); break;   \
        default:      GO(R3Q_SIX2); break;  \
    }
void launch_r3q_pairs(const uint8_t* conv, int c1, int c2, const int4* items, const int2* ranges, const int32_t* order, const int8_t* zq, int K10, float clamp_scale,
                      int8_t* aq, float* asc, float* y, cudaStream_t st) {
    const uint2 t1 = r3q_table(c1), t2 = r3q_table(c2);
#define R3Q_W1(KIND)                                                                                                                                                         \
    if (ranges[2].y) k_r3q_w1<4, KIND><<<dim3(4096 / 128, ranges[2].y), 256, 0, st>>>(conv, items + ranges[2].x, order, zq, K10, clamp_scale, t1, aq, asc);                  \
    if (ranges[1].y) k_r3q_w1<2, KIND><<<dim3(4096 / 128, ranges[1].y), 256, 0, st>>>(conv, items + ranges[1].x, order, zq, K10, clamp_scale, t1, aq, asc);                  \
    if (ranges[0].y) k_r3q_w1<1, KIND><<<dim3(4096 / 128, ranges[0].y), 256, 0, st>>>(conv, items + ranges[0].x, order, zq, K10, clamp_scale, t1, aq, asc)
#define R3Q_W2(KIND)                                                                                                                                                         \
    if (ranges[2].y) k_r3q_w2<4, KIND><<<dim3(768 / 128, ranges[2].y), 256, 0, st>>>(conv, items + ranges[2].x, order, t2, aq, asc, y);                                      \
    if (ranges[1].y) k_r3q_w2<2, KIND><<<dim3(768 / 128, ranges[1].y), 256, 0, st>>>(conv, items + ranges[1].x, order, t2, aq, asc, y);                                      \
    if (ranges[0].y) k_r3q_w2<1, KIND><<<dim3(768 / 128, ranges[0].y), 256, 0, st>>>(conv, items + ranges[0].x, order, t2, aq, asc, y)
    R3Q_BY_KIND(c1, R3Q_W1)
    R3Q_BY_KIND(c2, R3Q_W2)
#undef R3Q_W1
#undef R3Q_W2
    ++r3_switch.iq_runs;
}
#undef R3Q_BY_KIND

void launch_r3q_combine(const int32_t* place, int sub, const int32_t* ids, const float* y, const float* wts, int T, float* z_acc, cudaStream_t st) {
    k_r3q_combine<<<T, 192, 0, st>>>(place, sub, ids, y, wts, z_acc);
}

#endif  // STRATA_USE_HIP

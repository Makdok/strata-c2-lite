// ncx_r3_gate.cuh - router gate for RDNA3 (gfx11, wave32): y = x . w^T with BF16 operands and FP32 sums. Empty body on every other card.
//   rocBLAS has no WMMA kernel for BF16 x BF16 -> FP32 on gfx1100: it converts to FP32, runs FMAs, and waits for the VRAM and for two barriers every 8 values of k.
//   NCX_R3_GATE=0 goes back to it. Same precision here: exact BF16 products, FP32 additions.
#pragma once
#include <cuda_bf16.h>
#include <cstdint>
#include "ncx_r3_common.cuh"

namespace ncx {
namespace r3gate {

constexpr int KS = 64;        // values of k per slice: exactly one 128-byte cache line per row, which no other slice reads again
constexpr int LDK = KS + 8;   // 144-byte LDS rows, an ODD number of 16-byte units: the 16 rows of one ds_load_b128 never share a bank

// One block = 4 waves of TM x TN tiles = 32 TM rows of x by 32 TN rows of w. Grid: x = blocks of rows of w, y = blocks of rows of x. x runs first, so the
// blocks that read the same rows of x run together and share them in the L2.
// The LDS holds one slice: the rows of x, then those of w. While the waves multiply it, the next one travels from the VRAM to their registers.
template <int TM, int TN>
__global__ void __launch_bounds__(128) k_r3_gemm_f32(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, float* __restrict__ y, int M, int N, int K) {
#if STRATA_HIP_UNSLOTH_WMMA_GFX11
    constexpr int BM = 32 * TM, BN = 32 * TN, LOADS = (BM + BN) / 16;
    __shared__ __bf16 s[BM + BN][LDK] __attribute__((aligned(16)));
    const int tid = threadIdx.x, wave = tid >> 5, half = (tid >> 4) & 1, l = tid & 15;
    const int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;

    // This thread moves values col .. col + 7 of the slice for rows row + 16 i of the LDS. Rows past the end read the last one again, nothing stores their products.
    const int row = tid >> 3, col = (tid & 7) * 8;
    unsigned at[LOADS];
    #pragma unroll
    for (int i = 0; i < LOADS; ++i) at[i] = (unsigned)(16 * i < BM ? min(m0 + row + 16 * i, M - 1) : min(n0 + row + 16 * i - BM, N - 1)) * (2u * K) + 2 * col;
    r3::u32x4 next[LOADS];
    auto fetch = [&](unsigned k) {  // the 32-bit sum stays here: that is what gives one scalar-base load and one addition per row
        #pragma unroll
        for (int i = 0; i < LOADS; ++i)
            next[i] = *reinterpret_cast<const r3::u32x4g*>(reinterpret_cast<const char*>(16 * i < BM ? x : w) + (size_t)(at[i] + 2u * k));
    };

    const __bf16* sa = s[(wave >> 1) * 16 * TM + l];
    const __bf16* sb = s[BM + (wave & 1) * 16 * TN + l];
    r3::f32x8 acc[TM][TN] = {};
    fetch(0);
    #pragma unroll 1
    for (int k0 = KS;; k0 += KS) {
        #pragma unroll
        for (int i = 0; i < LOADS; ++i) *reinterpret_cast<r3::u32x4*>(&s[row + 16 * i][col]) = next[i];
        r3::lds_barrier();
        if (k0 < K) fetch(k0);
        #pragma unroll
        for (int k = 0; k < KS; k += 16) {
            r3::Frag a[TM], b[TN];
            #pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = r3::frag_lds(sa + 16 * i * LDK + k);
            #pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = r3::frag_lds(sb + 16 * j * LDK + k);
            __builtin_amdgcn_sched_barrier(0);  // all the loads before all the products: fewer waits, fewer registers
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = r3::mma(a[i], b[j], acc[i][j]);
        }
        if (k0 >= K) break;
        r3::lds_barrier();  // every wave has read the slice, the next one may take its place
    }

    // Element r of tile (i, j) is row 16 i + 2 r + half, column 16 j + l of the values of this wave.
    const int m = m0 + (wave >> 1) * 16 * TM + half, n = n0 + (wave & 1) * 16 * TN + l;
    float* out = y + (size_t)m * N + n;
    auto store = [&](bool whole) {
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    if (whole || (m + 16 * i + 2 * r < M && n + 16 * j < N)) out[(size_t)(16 * i + 2 * r) * N + 16 * j] = acc[i][j][r];
    };
    if (m0 + BM <= M && n0 + BN <= N) store(true);
    else store(false);
#else
    (void)x; (void)w; (void)y; (void)M; (void)N; (void)K;
#endif
}

template <int TM, int TN>
static void launch_blocks(const __nv_bfloat16* x, const __nv_bfloat16* w, float* y, int M, int N, int K, cudaStream_t st) {
    const dim3 grid((unsigned)((N + 32 * TN - 1) / (32 * TN)), (unsigned)((M + 32 * TM - 1) / (32 * TM)));
    k_r3_gemm_f32<TM, TN><<<grid, 128, 0, st>>>(x, w, y, M, N, K);
}

// y[m, n] = x[m, :] . w[n, :], x [M, K] and w [N, K] in BF16, y [M, N] in FP32, all rows contiguous. false = nothing launched, the caller runs nc_bf16_linear_f32().
static bool launch_gemm_f32(const __nv_bfloat16* x, const __nv_bfloat16* w, float* y, int M, int N, int K, cudaStream_t st) {
    static const int env = r3_env("NCX_R3_GATE");
    // M <= 8: decode rows, the callers keep them on the row-invariant GEMV. A 16-byte load needs an address that is a multiple of 4.
    if (M <= 8 || N < 1 || K < KS || K % KS != 0 || ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) & 3) != 0) return false;
    // Byte offsets are 32-bit in the kernel. 2^41 products take about 50 ms: a longer launch would freeze the display and come near the watchdog of Windows.
    if ((size_t)(M > N ? M : N) * K * 2 > UINT32_MAX || (double)M * N * K > (double)(1ull << 41)) return false;
    if (M > 64 * 65535 || !r3::wanted(r3_switch.gate, env) || !r3::may_launch()) return false;  // grid.y stays under 65 536
    if (M >= 2048) launch_blocks<3, 4>(x, w, y, M, N, K, st);  // 96 x 128: the fewest LDS reads per product
    else launch_blocks<2, 2>(x, w, y, M, N, K, st);            // 64 x 64: few rows, shared more evenly between the 48 WGPs
    return r3::launched("BF16 product to FP32 (RDNA3)");
}

}  // namespace r3gate
}  // namespace ncx

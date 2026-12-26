// ncx_r3_common.cuh - what the RDNA3 prefill kernels share: WMMA operands, moves between lanes that never touch the LDS, fences, card detection.
//
// gfx11, wave32, one 16x16x16 product D = A . B + C. In lane v, with l = v & 15 and h = v >> 4:
//   A: a[r] = A[l][2r] | A[l][2r + 1] << 16   row l of A, the SAME registers in lanes l and l + 16
//   B: b[r] = B[2r][l] | B[2r + 1][l] << 16   column l of B, idem. For S = Q . K^T that is row l of K: both operands load as 32 contiguous bytes
//   C: c[r] = C[2r + h][l]
// A WMMA ignores EXEC but the loads that feed it do not: never put either under a divergent branch, clamp the address instead and guard the final store.
#pragma once
#include "strata/kernels/hip_unsloth_wmma.hpp"  // STRATA_HIP_UNSLOTH_WMMA_GFX11, hip_lds_barrier, gcn_is_gfx11_wmma
#include "ncx_r3.hpp"

namespace ncx {
namespace r3 {

namespace hu = strata::kernels::hip_unsloth;

typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));
typedef unsigned u32x4 __attribute__((ext_vector_type(4)));               // LDS: the address is a multiple of 16, one ds_load_b128
typedef unsigned u32x4g __attribute__((ext_vector_type(4), aligned(4)));  // global memory: a multiple of 4 is enough, one global_load_b128
struct Frag { u32x4 lo, hi; };  // 16 BF16 along k. A struct of two vectors: arrays of bf16x16 cost 88 extra instructions per 18 WMMA

__device__ __forceinline__ Frag frag_lds(const void* p) { return {reinterpret_cast<const u32x4*>(p)[0], reinterpret_cast<const u32x4*>(p)[1]}; }
__device__ __forceinline__ Frag frag_mem(const void* p) { return {reinterpret_cast<const u32x4g*>(p)[0], reinterpret_cast<const u32x4g*>(p)[1]}; }

#if STRATA_HIP_UNSLOTH_WMMA_GFX11
__device__ __forceinline__ f32x8 mma(const Frag& a, const Frag& b, f32x8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(bf16x16, a), __builtin_bit_cast(bf16x16, b), c);
}
// x of lane v ^ 16
__device__ __forceinline__ unsigned swap16(unsigned x) { return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false); }
__device__ __forceinline__ float swap16(float x) { return __uint_as_float(swap16(__float_as_uint(x))); }
// x of lane v ^ M, 1 <= M <= 15 (row_xmask)
template <int M>
__device__ __forceinline__ unsigned swap_xor(unsigned x) { return __builtin_amdgcn_update_dpp(x, x, 0x160 + M, 0xf, 0xf, false); }
template <int M>
__device__ __forceinline__ float swap_xor(float x) { return __uint_as_float(swap_xor<M>(__float_as_uint(x))); }
#endif

// Barrier of the block for data that lives in the LDS only: global loads already in flight stay in flight (__syncthreads waits for them).
__device__ __forceinline__ void lds_barrier() { hu::hip_lds_barrier(); }

// Order between LDS accesses of ONE wave, no instruction: the hardware runs the LDS operations of a wave in order, this only stops the compiler from moving them.
__device__ __forceinline__ void wave_fence() {
#if defined(EMU_HIP)
    (void)__builtin_amdgcn_ballot_w32(true);  // the CPU emulation runs the lanes one after the other: make them meet here
#elif defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_ACQ_REL, "wavefront", "local");
#endif
}

// ---- host side ----

// The kernels of this family are empty bodies on every other card: check before any launch. (nc_device_sm_version() is 110 on a gfx1100 and says nothing about the card.)
static bool card_ok() {
    static const bool ok = [] {
        int dev = 0;
        cudaDeviceProp p{};
        return cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess && hu::gcn_is_gfx11_wmma(p.gcnArchName);
    }();
    return ok;
}
// `sw`: the field of r3_switch, `env`: r3_env("NCX_R3_...") read once by the caller
static bool wanted(int sw, int env) { return (sw >= 0 ? sw : env) != 0 && card_ok(); }

// Before a launch: false = decline it, the caller uses the shipped kernel. HIP keeps an error until someone reads it, a launch that succeeds does not clear it.
// "Invalid value" is what rocBLAS and hipBLASLt leave behind calls that worked (forward() ignores it too): dropped here, or launched() would take it for a refusal
// and both kernels would run. Any other error comes from an earlier launch and belongs to forward(), which reports it after the block: it stays pending.
static bool may_launch() {
    const cudaError_t e = cudaPeekAtLastError();
    if (e == cudaErrorInvalidValue) (void)cudaGetLastError();
    return e == cudaSuccess || e == cudaErrorInvalidValue;
}

// After a launch: true when it was accepted. `what` failed once = the caller uses the shipped kernel for this call and the message says so.
static bool launched(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e == cudaSuccess) return true;
    ++r3_switch.refused;
    std::fprintf(stderr, "[ncx] %s: launch failed (%s), shipped kernel instead\n", what, cudaGetErrorString(e));
    return false;
}

}  // namespace r3
}  // namespace ncx

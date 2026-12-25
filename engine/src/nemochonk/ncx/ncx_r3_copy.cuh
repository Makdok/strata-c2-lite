// ncx_r3_copy.cuh - the kernel of ncx_r3_copy.hpp. Included by ncx_kernels.cu.
#pragma once
#include "ncx_r3_common.cuh"
#include "ncx_r3_copy.hpp"

namespace ncx {
namespace r3copy {

constexpr int SLABS = 10;           // experts of one token
constexpr uint32_t CHUNK = 16384;   // bytes of one block: 8 waves, 4 loads of 512 contiguous bytes each

struct SlabList {
    const uint8_t* src[SLABS];
    uint8_t* dst[SLABS];
    uint32_t bytes[SLABS], first[SLABS];  // first block of each slab
    int n;
};

typedef unsigned u32x4 __attribute__((ext_vector_type(4)));

// The slots are not arguments, so the runtime sees no dependency here. Their former readers are done (the host has read router ids that come from them). Their next readers,
// the expert kernels, take as an argument the table that is written after this kernel, by a copy or by k_flow_table: the barrier the runtime puts between the two waits for
// every kernel launched before, this one included.
__global__ void k_slab_copy(const SlabList s) {
    const uint32_t b = blockIdx.x;
    const uint8_t* src = s.src[0];
    uint8_t* dst = s.dst[0];
    uint32_t bytes = s.bytes[0], first = 0;
    #pragma unroll
    for (int i = 1; i < SLABS; ++i) {  // constant indices: a variable one would copy the argument to the stack
        if (i < s.n && b >= s.first[i]) {
            src = s.src[i];
            dst = s.dst[i];
            bytes = s.bytes[i];
            first = s.first[i];
        }
    }
    const uint32_t at = (b - first) * CHUNK + threadIdx.x * 16u;
    u32x4 v[4];
    #pragma unroll
    for (uint32_t r = 0; r < 4; ++r) {  // volatile: the CPU rewrites the staging ring between two launches, no load may come from a cache of the card
        if (at + r * 4096u < bytes) v[r] = *reinterpret_cast<const volatile u32x4*>(src + at + r * 4096u);
    }
    #pragma unroll
    for (uint32_t r = 0; r < 4; ++r) {
        if (at + r * 4096u < bytes) *reinterpret_cast<u32x4*>(dst + at + r * 4096u) = v[r];
    }
}

}  // namespace r3copy

bool launch_slab_copies(const SlabCopy* c, int n, cudaStream_t st) {
    using namespace r3copy;
    if (n < 1 || n > SLABS || !r3::card_ok()) return false;
    SlabList s{};
    uint32_t blocks = 0;
    for (int i = 0; i < n; ++i) {
        const uintptr_t low = reinterpret_cast<uintptr_t>(c[i].src) | reinterpret_cast<uintptr_t>(c[i].dst) | c[i].bytes;
        if (c[i].src == nullptr || c[i].dst == nullptr || c[i].bytes == 0 || c[i].bytes > (64u << 20) || (low & 15) != 0) return false;
        s.src[i] = c[i].src;
        s.dst[i] = c[i].dst;
        s.bytes[i] = c[i].bytes;
        s.first[i] = blocks;
        blocks += (c[i].bytes + CHUNK - 1) / CHUNK;
    }
    s.n = n;
    if (!r3::may_launch()) return false;
    k_slab_copy<<<blocks, 256, 0, st>>>(s);
    return r3::launched("expert copy by a kernel");
}

}  // namespace ncx

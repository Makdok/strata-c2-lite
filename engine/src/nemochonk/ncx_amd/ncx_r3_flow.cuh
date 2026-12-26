// ncx_r3_flow.cuh - the two kernels of ncx_r3_flow.hpp. Included by ncx_kernels.cu.
#pragma once
#include "ncx_r3_common.cuh"
#include "ncx_r3_flow.hpp"

namespace ncx {
namespace r3flow {

__global__ void k_flow_ids(const int32_t* __restrict__ ids, int n_ids, const uint32_t* __restrict__ latent, int n_latent, uint32_t tag, uint32_t* __restrict__ out) {
    const int t = threadIdx.x;
    if (n_latent > 0) {
        for (int i = t; i < n_latent; i += 128) out[FLOW_LATENT + i] = latent[i];
        __threadfence_system();  // each wave sees its own stores out,
        __syncthreads();         // then waits for the others: no id is visible before the whole latent
    }
    if (t < n_ids) *reinterpret_cast<volatile uint32_t*>(out + t) = tag | (uint32_t)ids[t];
    __threadfence_system();
}

// `tab` and `pairs` are also arguments of the expert kernels: the runtime orders two launches by their pointer arguments only, and never looks inside the table.
__global__ void k_flow_table(const FlowTable t, ExpDesc* __restrict__ tab, int32_t* __restrict__ pairs) {
    #pragma unroll
    for (int i = 0; i < FLOW_IDS; ++i) {  // constant indices: a variable one would copy the argument to the stack
        if (threadIdx.x == i && i < t.n) {
            tab[t.e[i]] = t.d[i];
            pairs[i] = t.pair[i];
        }
    }
}

}  // namespace r3flow

bool launch_flow_ids(const int32_t* ids, int n_ids, const __nv_bfloat16* latent, int n_latent, uint32_t seq, uint32_t* out, cudaStream_t st) {
    if (!r3::card_ok() || (n_latent & 1) != 0 || !r3::may_launch()) return false;
    r3flow::k_flow_ids<<<1, 128, 0, st>>>(ids, n_ids, reinterpret_cast<const uint32_t*>(latent), n_latent / 2, seq << 16, out);
    return r3::launched("router ids by mapped memory");
}

bool launch_flow_table(const FlowTable& t, ExpDesc* tab, int32_t* pairs, cudaStream_t st) {
    if (!r3::card_ok() || !r3::may_launch()) return false;
    r3flow::k_flow_table<<<1, 32, 0, st>>>(t, tab, pairs);
    return r3::launched("expert table by arguments");
}

}  // namespace ncx

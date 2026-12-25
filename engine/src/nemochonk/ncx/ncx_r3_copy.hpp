// ncx_r3_copy.hpp - one-token decode on AMD: the experts missing from the card are copied by a kernel of the compute stream. Off unless NCX_R3_COPY=1.
//
// As shipped, the copy engine brings them in on a second stream while the mixer runs, and the expert kernels wait for that stream. On Windows the runtime makes the CPU do
// this wait, with the compute queue drained first, and submits every slab apart. Here a kernel reads the mapped pinned memory itself, in the order of the compute stream:
// one submission and no wait between streams, but no overlap with the mixer either. Which one wins depends on the card and on the driver (issue 10872: +12% on an
// RX 6800 XT under Windows), so it has to be asked for. The bytes that reach the pool are the same.
#pragma once
#include <cstdlib>
#include <vector>

#include "ncx_kernels.hpp"

namespace ncx {

struct SlabCopy {
    const uint8_t* src;    // pinned memory as the card sees it
    uint8_t* dst;          // slot of the pool
    uint32_t bytes;
    const uint8_t* h_src;  // the same memory as the host sees it
    int stage;             // its slot in the staging ring, -1 for the pinned tier
};

// ncx_r3_copy.cuh. false = nothing launched
bool launch_slab_copies(const SlabCopy* c, int n, cudaStream_t st);

struct R3Copy {
    bool on = false;             // the misses of the MoE layer at hand go this way
    bool usable = [] { const char* v = std::getenv("NCX_R3_COPY"); return v != nullptr && std::atoi(v) != 0; }();
    std::vector<SlabCopy> todo;  // noted by fetch_expert(), not launched yet
};

}  // namespace ncx

// ncx_r3_flow.hpp - one-token decode on AMD: no runtime wait between the router of a MoE layer and its mixer. NCX_R3_FLOW=0 turns it off.
//
// The HIP runtime of Windows records the launches of a stream and submits them in batches. cudaEventSynchronize() on the router ids waits for the batch of the router
// and submits the mixer and the shared expert, queued behind it, only afterwards: the card idles once per MoE layer. A host copy of 1 KiB or more (the expert table, the
// latent of the CPU experts) costs another idle period: it waits for the compute queue on the CPU, then takes the copy engine.
// Here a kernel behind the router writes the ids, and the latent, to mapped memory. The host submits the mixer and polls that memory, and the table entries of the ten
// experts go down as kernel arguments. The same kernels run the same experts on the same inputs: the tokens do not change.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "ncx_kernels.hpp"

namespace ncx {

constexpr int FLOW_IDS = 10;          // experts of one token
constexpr int FLOW_LATENT = 16;       // mailbox, in 32-bit words: the ids, then the latent from here
constexpr int FLOW_WORDS = 1024;

struct FlowTable {
    ExpDesc d[FLOW_IDS];
    int32_t e[FLOW_IDS], pair[FLOW_IDS];
    int n;
};

// ncx_r3_flow.cuh. false = nothing launched
bool launch_flow_ids(const int32_t* ids, int n_ids, const __nv_bfloat16* latent, int n_latent, uint32_t seq, uint32_t* out, cudaStream_t st);
bool launch_flow_table(const FlowTable& t, ExpDesc* tab, int32_t* pairs, cudaStream_t st);

class R3Flow {
public:
    bool on = false;  // the MoE layer at hand goes this way: set with the answer of begin(), read until its experts are launched

    // Behind the router: queues the kernel that publishes the ids, and the latent when n_latent > 0. false = the caller copies them.
    bool begin(const int32_t* d_ids, int n_ids, const __nv_bfloat16* d_latent, int n_latent, cudaStream_t st) {
        return n_ids <= FLOW_IDS && FLOW_LATENT + n_latent / 2 <= FLOW_WORDS && ready() && launch_flow_ids(d_ids, n_ids, d_latent, n_latent, ++seq, d_box, st);
    }

    // Behind the mixer and the shared expert: submits them, then waits for the ids. `queued` is an event recorded behind begin().
    // false = they never came: off for good, the caller copies them (the device buffers still hold this layer).
    bool wait(int32_t* h_ids, int n_ids, uint16_t* h_latent, int n_latent, cudaEvent_t queued, cudaStream_t st) {
        submit(st);
        const bool in_time = poll(h_ids, n_ids);
        const bool lost = !in_time && (cudaEventSynchronize(queued) != cudaSuccess || !poll(h_ids, n_ids));
        late = in_time ? 0 : late + 1;
        if (lost || late == 8) {  // eight layers in a row: here the ids show only once the runtime has waited, and every layer pays the 2 ms of poll() on top
            std::fprintf(stderr, "[ncx] NCX_R3_FLOW: the router ids %s, back to copies\n", lost ? "did not reach the host" : "always come late");
            state = -1;
        }
        if (lost) return on = false;
        if (n_latent > 0) std::memcpy(h_latent, h_box + FLOW_LATENT, (size_t)n_latent * 2);
        return true;
    }

    // The table entries of `experts` and the pair list, for one row: one pair per expert. false = the caller uploads both.
    bool table(const std::vector<int>& experts, const ExpDesc* tab, const int* pairs, int npairs, ExpDesc* d_tab, int32_t* d_pairs, cudaStream_t st) {
        if (!on || npairs != (int)experts.size() || npairs > FLOW_IDS) return false;
        FlowTable t{};
        t.n = npairs;
        for (int i = 0; i < npairs; ++i) {
            t.e[i] = experts[(size_t)i];
            t.d[i] = tab[(size_t)experts[(size_t)i]];
            t.pair[i] = pairs[i];
        }
        return launch_flow_table(t, d_tab, d_pairs, st);
    }

    // Windows: hands the recorded launches to the card and does not wait. Everywhere else a launch goes out at once.
    void submit(cudaStream_t st) {
#if defined(_WIN32)
        if (on) (void)cudaEventRecord(kick, st);
#else
        (void)st;
#endif
    }

private:
    bool ready() {
        if (state != 0) return state > 0;
        state = -1;
        if (r3_env("NCX_R3_FLOW") == 0) return false;
        void* dev = nullptr;
        if (cudaHostAlloc((void**)&h_box, FLOW_WORDS * 4, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&dev, h_box, 0) != cudaSuccess ||
            cudaEventCreateWithFlags(&kick, cudaEventDisableTiming) != cudaSuccess) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "[ncx] NCX_R3_FLOW: no mapped memory, off\n");
            return false;
        }
        std::memset(h_box, 0, FLOW_WORDS * 4);
        d_box = static_cast<uint32_t*>(dev);
        state = 1;
        std::fprintf(stderr, "[ncx] decode: router ids by mapped memory (NCX_R3_FLOW=0: by copies)\n");
        return true;
    }

    // Every word carries the number of its layer, so no order between the words is assumed. 2 ms is many layers: past it the runtime does the waiting.
    bool poll(int32_t* h_ids, int n_ids) {
        const volatile uint32_t* w = h_box;
        const auto t0 = std::chrono::steady_clock::now();
        for (int p = 0; p < n_ids; ++p) {
            uint32_t v = w[p];
            for (unsigned k = 1; (v >> 16) != (seq & 0xffffu); ++k, v = w[p]) {
#if defined(__x86_64__) || defined(_M_X64)
                _mm_pause();
#endif
                if ((k & 63) != 0) continue;
                const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
                if (us > 2000) return false;
                if (us > 200) std::this_thread::yield();
            }
            h_ids[p] = (int32_t)(v & 0xffffu);
        }
        std::atomic_thread_fence(std::memory_order_acquire);  // the latent was written before the ids
        return true;
    }

    int state = 0;  // 0 = not tried yet, 1 = usable, -1 = off
    int late = 0;   // layers in a row whose ids poll() gave up on
    uint32_t seq = 0;
    uint32_t* h_box = nullptr;
    uint32_t* d_box = nullptr;
    cudaEvent_t kick = nullptr;
};

}  // namespace ncx

// ncx_r3.hpp - switches of the RDNA3 (gfx11) prefill path: ncx_r3_dsa.cuh, ncx_r3_mqa.cuh, ncx_r3_gate.cuh, ncx_gdp_rdna3_seq.cuh, the routed experts
// (ncx_expert_grouped_hip.inc for the Strata packs, ncx_r3_iq.cuh for the GGUF IQ* files) and the super-batch reads of the server.
//
//   NCX_R3=0           everything below goes back to the path of Strata 0.2.40. The routed experts keep its bits, not its machine code (their kernels are templates now, without
//                      its scratch memory): to compare speeds, run the program Strata ships
//   NCX_R3_DSA=0       DSA scores:       k_dsa_indexer_scores_vec
//   NCX_R3_TOPK=0      DSA selection:    k_topk_det_fast
//   NCX_R3_MQA=0       DSA attention:    k_mqa_prefill_whole_row_portable
//   NCX_R3_GATE=0      router gate:      nc_bf16_linear_f32 (rocBLAS)
//   NCX_R3_EXPERTS=0   routed experts:   k_expert_act_q8_hip over all the pairs of every launch (same bits either way)
//   NCX_R3_IQ=0        IQ* experts:      the grouped kernels of ncx_hip_iq.cuh (same bits for each expert, the 10 of a token added up in another order)
//   NCX_R3_IQ_GROUP=64 IQ* experts:      how many are converted at a time, 8 to 256
//   NCX_R3_GRID=0      routed experts:   grids for 512 experts at every launch, however few the table holds (same bits either way)
//   NCX_R3_ORDER=0     super-batches:    the mixer of a layer before its experts (same bits either way)
//   NCX_GDP_SCAN=2     GDP recurrence:   k_gdp_scan_prompt (0 = ncx_gdp_rdna3_seq.cuh, 1 = k_gdp_scan_strided; 0 and 1 give the same bits)
//   NCX_SERVE_SUPER=0  server:           forward() on at most 4096 tokens
// One-token decode:
//   NCX_R3_FLOW=0      router ids and expert table by copies and event waits (ncx_r3_flow.hpp)
//   NCX_R3_RELAY=0     --cpu-experts: slabs promoted from pageable memory are staged by the thread that feeds the card (PromoRelay, ncx_main.cu)
//   NCX_R3_COPY=1      off unless asked for: missing experts copied by a kernel, not by the copy engine (ncx_r3_copy.hpp)
// A variable of its own always wins over NCX_R3.
#pragma once
#include <cstdlib>

namespace ncx {

struct R3Switch {
    int dsa = -1, topk = -1, mqa = -1, gate = -1, experts = -1, iq = -1;  // -1 = the environment decides, 0 = the kernel Strata ships, 1 = the RDNA3 one
    int gdp = -1;                                  // -1, or a value of NCX_GDP_SCAN
    unsigned topk_runs = 0, mqa_runs = 0, experts_runs = 0, iq_runs = 0;  // launches of the RDNA3 selection, attention and experts: their launchers fall back without telling the caller
    unsigned refused = 0;                          // launches the runtime refused: the shipped kernel ran instead
};
extern R3Switch r3_switch;  // ncx_kernels.cu; only `hiptest` sets the switches, to run both versions in one process, and reads the counters

inline int r3_env(const char* name) {  // value of `name`, or of NCX_R3 when it is not set, or 1
    const char* v = std::getenv(name);
    if (v == nullptr) v = std::getenv("NCX_R3");
    return v != nullptr ? std::atoi(v) : 1;
}

}  // namespace ncx

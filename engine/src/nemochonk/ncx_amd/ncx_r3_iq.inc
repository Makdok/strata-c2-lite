// ncx_r3_iq.inc - Engine side of ncx_r3_iq.cuh: the routed experts of the GGUF IQ* files in super-batches, on RDNA3. Included by ncx_main.cu on HIP before prefill_super().
//
// pp_begin() cuts the 512 experts of every MoE layer into sub-groups: the residents by R3Iq::group, then the staging groups of the layer. For each layer prefill_super() lists the
// pairs of all its chunks once, then takes the sub-groups one after the other: convert the experts, run every chunk through them. A staging slot is free again as soon as its
// expert is converted, so the next copy starts without waiting for the products.
// The converted experts and the INT8 latents live in xs.h, which these kernels do not use; the mixer of the layer shares that memory: the latents are made again after it.
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.

// Bytes of the tables below in the borrowed arena, 0 when the path is off
size_t Engine::r3iq_bytes(int T, int super_T) const {
    if (!pack.is_gguf || !ncx::r3q_on()) return 0;
    const size_t cells = pack.moe_ids.size() * (size_t)NEXP, chunks = (size_t)((super_T + T - 1) / T);
    return cells * (sizeof(ncx::ExpDesc) + sizeof(int32_t)) + (size_t)super_T * TOPK * sizeof(int32_t) +
           chunks * ((size_t)ncx::r3q_items(T * TOPK) * sizeof(int4) + 3 * ncx::R3Q_SUBS * sizeof(int2)) + 5 * 256;
}

// resident: the table of pp_begin(), base == nullptr for the experts that the staging groups bring
void Engine::r3iq_begin(int T, int super_T, const std::vector<ncx::ExpDesc>& resident) {
    r3iq.group = 0;
    if (r3iq_bytes(T, super_T) == 0) return;
    static const int env = std::getenv("NCX_R3_IQ_GROUP") ? std::atoi(std::getenv("NCX_R3_IQ_GROUP")) : 64;
    const size_t room = (size_t)T * TOPK * IDIM * sizeof(float), latents = (size_t)super_T * ncx::R3Q_ZQ + 256;
    const int group = std::min({env, 256, room > latents ? (int)std::min<size_t>(256, (room - latents) / ncx::R3Q_EXPERT) : 0});
    if (group < 8 || super_T < R3IQ_MIN) return;

    const size_t n_moe = pack.moe_ids.size(), chunks = (size_t)((super_T + T - 1) / T);
    std::vector<ncx::ExpDesc> list(n_moe * NEXP);
    std::vector<int32_t> place(n_moe * NEXP, 0);
    r3iq.subs.assign(n_moe, {});
    for (size_t m = 0; m < n_moe; ++m) {
        std::vector<R3Iq::Sub>& subs = r3iq.subs[m];
        int at = 0;
        auto add = [&](const std::vector<int>& experts, const std::vector<ncx::ExpDesc>& descs, int stg) {
            for (int i = 0, n = (int)experts.size(); i < n; i += group) {
                R3Iq::Sub sub{at, std::min(group, n - i), stg, i == 0, i + group >= n};
                for (int j = 0; j < sub.n; ++j) {
                    list[m * NEXP + (size_t)(at + j)] = descs[(size_t)(i + j)];
                    place[m * NEXP + (size_t)experts[(size_t)(i + j)]] = (int32_t)subs.size() << 8 | j;
                }
                at += sub.n;
                subs.push_back(sub);
            }
        };
        std::vector<int> experts;
        std::vector<ncx::ExpDesc> descs;
        for (int e = 0; e < NEXP; ++e)
            if (const ncx::ExpDesc& d = resident[m * NEXP + (size_t)e]; d.base != nullptr) { experts.push_back(e); descs.push_back(d); }
        add(experts, descs, -1);
        for (int gi = pp_layer_g0[m]; gi < pp_layer_g0[m] + pp_layer_gn[m]; ++gi) {
            const PPStgGroup& grp = pp_stg_groups[(size_t)gi];
            experts.clear();
            descs.clear();
            for (size_t j = 0; j < grp.gs.size(); ++j) {
                experts.push_back(grp.gs[j] % NEXP);
                descs.push_back(h_tab_meta[(size_t)grp.gs[j]]);
                descs.back().base = tier.d_pool + tier.slot_off[(size_t)grp.slots[j]];
            }
            add(experts, descs, gi);
        }
        if (at != NEXP || subs.size() > (size_t)ncx::R3Q_SUBS) subs.clear();  // this layer keeps the kernels of ncx_hip_iq.cuh
    }
    r3iq.list = dalloc<ncx::ExpDesc>(n_moe * NEXP);
    r3iq.place = dalloc<int32_t>(n_moe * NEXP);
    r3iq.order = dalloc<int32_t>((size_t)super_T * TOPK);
    r3iq.items = dalloc<int4>(chunks * (size_t)ncx::r3q_items(T * TOPK));
    r3iq.ranges = dalloc<int2>(chunks * 3 * ncx::R3Q_SUBS);
    CK(cudaMemcpy(r3iq.list, list.data(), list.size() * sizeof(list[0]), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(r3iq.place, place.data(), place.size() * sizeof(place[0]), cudaMemcpyHostToDevice));
    if (chunks > r3iq.h_chunks) {
        if (r3iq.h_ranges) CK(cudaFreeHost(r3iq.h_ranges));
        CK(cudaMallocHost((void**)&r3iq.h_ranges, chunks * 3 * ncx::R3Q_SUBS * sizeof(int2)));
        r3iq.h_chunks = chunks;
    }
    if (!r3iq.listed) CK(cudaEventCreateWithFlags(&r3iq.listed, cudaEventDisableTiming));
    r3iq.group = group;
}

// Step B2 of prefill_super() for the MoE layer m. false: nothing was launched, the caller takes the other kernels.
template <class Issue, class Mixer>
bool Engine::r3iq_layer(int m, int M_tot, bool mixer_late, const int& next_stg, Issue&& issue_stg, Mixer&& mixer_all) {
    const ncx::ExpDesc& dm = h_tab_meta[(size_t)m * NEXP];  // one format per matrix and per layer in these files
    if (r3iq.group == 0 || M_tot < R3IQ_MIN || r3iq.subs[(size_t)m].empty() || !ncx::r3q_known(dm.c1) || !ncx::r3q_known(dm.c2)) return false;
    const std::vector<R3Iq::Sub>& subs = r3iq.subs[(size_t)m];
    const int C = pp_T, S = (M_tot + C - 1) / C, items = ncx::r3q_items(C * TOPK), rows = 3 * ncx::R3Q_SUBS;
    const int32_t* place = r3iq.place + (size_t)m * NEXP;
    uint8_t* const conv = reinterpret_cast<uint8_t*>(xs.h);
    int8_t* const zq = reinterpret_cast<int8_t*>(conv + (size_t)r3iq.group * ncx::R3Q_EXPERT);
    ncx::launch_r3q_lists(d_lm_ids, place, C * TOPK, M_tot * TOPK, (int)subs.size(), r3iq.order, r3iq.items, r3iq.ranges, st);
    CK(cudaMemcpyAsync(r3iq.h_ranges, r3iq.ranges, (size_t)S * rows * sizeof(int2), cudaMemcpyDeviceToHost, st));
    CK(cudaEventRecord(r3iq.listed, st));
    CK(cudaMemsetAsync(d_lm_zacc, 0, (size_t)M_tot * LAT * sizeof(float), st));
    ncx::launch_r3q_latents(d_lm_latent, M_tot, zq, st);
    const int g0 = pp_layer_g0[(size_t)m], gn = pp_layer_gn[(size_t)m];
    bool counted = false;
    for (int s = 0; s < (int)subs.size(); ++s) {
        const R3Iq::Sub& sub = subs[(size_t)s];
        const int half = sub.stg >= 0 ? pp_stg_groups[(size_t)sub.stg].half : 0;
        if (sub.stg >= 0 && sub.starts) {
            while (next_stg <= sub.stg) issue_stg();
            CK(cudaStreamWaitEvent(st, ev_cp[half], 0));
        }
        ncx::launch_r3q_convert(r3iq.list + (size_t)m * NEXP + sub.first, sub.n, dm.c1, dm.c2, conv, st);
        if (sub.stg >= 0 && sub.ends) {
            CK(cudaEventRecord(ev_comp[half], st));
            issue_stg();
        }
        if (!counted) { CK(cudaEventSynchronize(r3iq.listed)); counted = true; }  // the card converts meanwhile
        for (int c = 0; c < S; ++c) {
            const int2* range = r3iq.h_ranges + (size_t)c * rows + 3 * s;
            if (range[0].y + range[1].y + range[2].y == 0) continue;
            const size_t off = (size_t)c * C;
            ncx::launch_r3q_pairs(conv, dm.c1, dm.c2, r3iq.items + (size_t)c * items, range, r3iq.order + off * TOPK, zq + off * ncx::R3Q_ZQ, TOPK, CLAMP, xs.aq, xs.as, xs.y, st);
            ncx::launch_r3q_combine(place, s, d_lm_ids + off * TOPK, xs.y, d_lm_wts + off * TOPK, std::min(C, M_tot - (int)off), d_lm_zacc + off * LAT, st);
        }
        if (next_stg == 0 && (s + 1 == (int)subs.size() || subs[(size_t)s + 1].stg >= 0)) { issue_stg(); issue_stg(); }  // first layer of the super-batch, once its residents are launched
        if (mixer_late && sub.ends && sub.stg == g0 + 1) {
            mixer_all();
            if (s + 1 < (int)subs.size()) ncx::launch_r3q_latents(d_lm_latent, M_tot, zq, st);
        }
    }
    if (mixer_late && gn < 2) mixer_all();
    return true;
}

// ncx_r3_test.inc - `strata-nemochonk hiptest`: the RDNA3 prefill kernels against the shipped ones and a double-precision host reference, on random data, without a model.
//
//   strata-nemochonk hiptest [--exact | --speed] [--json FILE] [--small]
//     --exact  results only      --speed  timings only
//     --json   every number      --small  small shapes, for a CPU emulation of the card
//   Exit code: 0 no gap, 1 at least one gap or a HIP error, 2 nothing could be tested on this machine.
//
// Both versions of a kernel run in the same process through ncx::r3_switch (0 = shipped, 1 = RDNA3), called like run_dsa(), run_gdp() and the router gate call them: same
// shapes, strides, tiles and order. A launcher that declines is reported as such, never as a success.
// Included by ncx_main.cu at file scope.
#if defined(STRATA_USE_HIP)
#include <array>
#include <cstdarg>
#include <iterator>
#include <memory>

#include "strata/kernels/hip_unsloth_wmma.hpp"  // gcn_is_gfx11_wmma

namespace ht {

constexpr double TARGET_US = 1e6 / 3000;             // 3000 tokens/s for the whole prefill
constexpr double U = 0x1p-24;                        // errors are counted in U * sum |terms| of the exact result: a plain FP32 accumulation stays under 3
constexpr double LIMIT = 16, LIMIT_ATTENTION = 256;  // 256 U = 2^-16: softmax weights carried as two BF16 pieces. A single piece gives 6000 and more
constexpr double LIMIT_EXPERTS = 0.05;               // relative gap between the INT8 experts and FP32 ones: the INT8 recipe of the pack costs about 0.02 on random data
constexpr size_t NEED_VRAM = (size_t)3 << 30;         // the test itself holds less than 2 GiB
constexpr size_t GUARD = 4096;                       // bytes watched after an output
constexpr int CONV_ELEMS = (DQ + DK + DV) * 3;       // GDP convolution state: q, k, v

enum Step { SCORES, SELECTION, ATTENTION, RECURRENCE, GATE, EXPERTS, EXPERTS_IQ, STEPS };  // EXPERTS: Strata packs, EXPERTS_IQ: GGUF IQ* files. A model has one or the other
struct StepInfo { const char *name, *key, *undo; int layers; };  // printed name, JSON name, variable that brings the shipped kernel back, layers of the model that run it
static const StepInfo INFO[STEPS] = {{"DSA key scores", "scores", "NCX_R3_DSA=0", 8},
                                     {"DSA key choice", "selection", "NCX_R3_TOPK=0", 8},
                                     {"Attention", "attention", "NCX_R3_MQA=0", 8},
                                     {"GDP recurrence", "recurrence", "NCX_GDP_SCAN=2", 32},
                                     {"Router gate", "gate", "NCX_R3_GATE=0", 28},
                                     {"Experts", "experts", "NCX_R3_EXPERTS=0", 28},
                                     {"Experts, IQ* file", "experts_iq", "NCX_R3_IQ=0", 28}};

// ---- text and report ----

static std::string txt(const char* f, ...) {
    char b[1024];
    va_list a;
    va_start(a, f);
    std::vsnprintf(b, sizeof b, f, a);
    va_end(a);
    return b;
}
static std::string num(double v, int digits = 1) {
    if (!std::isfinite(v)) return "infinite";
    const double a = std::fabs(v);
    return a >= 1e5 || (a > 0 && a < 1e-3) ? txt("%.1e", v) : txt("%.*f", digits, v);
}
static std::string pad(std::string s, size_t columns) {  // UTF-8 continuation bytes take no column
    const size_t used = (size_t)std::count_if(s.begin(), s.end(), [](char c) { return ((unsigned char)c & 0xc0) != 0x80; });
    return s.append(used < columns ? columns - used : 1, ' ');
}
static std::string tok(int n) { return txt(n > 1 ? "%d tokens" : "%d token", n); }
static std::string js(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') o += '\\';
        o += (unsigned char)c < 32 ? ' ' : c;
    }
    return o + "\"";
}
static std::string js(double v) { return std::isfinite(v) ? txt("%.6g", v) : "null"; }

struct Report {
    std::string path, head, cases, speed, tail;
    int good[STEPS] = {}, bad[STEPS] = {}, absent[STEPS] = {};
    int full[STEPS][2] = {};  // uses at the size of a real lot: declined, run by the RDNA3 kernel
    bool available(int s) const { return full[s][1] > 0 && full[s][0] == 0; }
    void save(bool done) const {  // after every case: what is known survives a lost device
        if (path.empty()) return;
        std::ofstream(path, std::ios::binary) << "{" << head << ",\n\"cases\": [" << cases << "\n],\n\"speed\": [" << speed << "\n]" << tail << ",\n\"complete\": "
                                              << (done ? "true" : "false") << "}\n";
    }
};
static Report rep;

[[noreturn]] static void stop(int code, const std::string& verdict) {
    std::printf("\nVERDICT: %s\n", verdict.c_str());
    rep.tail = ",\n\"verdict\": " + js(verdict) + txt(",\n\"code\": %d", code);
    rep.save(true);
    std::exit(code);
}
static void ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return;
    if (e == cudaErrorMemoryAllocation) stop(2, "TEST STOPPED. Not enough free VRAM: close the other programs and try again.");
    stop(1, txt("TEST STOPPED. The card reported an error (%s): %s.", what, cudaGetErrorString(e)));
}
static void sync(const char* what) {  // drains the card; a refused launch or a lost device ends the test
    ok(cudaDeviceSynchronize(), what);
    ok(cudaGetLastError(), what);
}

static Step cur;
static std::string cur_what;
static unsigned refused;  // R3Switch::refused at the start of the case
static void begin(Step s, const std::string& what) {  // printed before the work: the last line of a crash names the case
    cur = s;
    cur_what = what;
    refused = ncx::r3_switch.refused;
    (void)cudaGetLastError();
    std::printf("  %s %s: ", pad(INFO[s].name, 18).c_str(), what.c_str());
}
static void end(int (&count)[STEPS], const char* word, const std::string& text, const std::string& json) {
    ++count[cur];
    std::printf("%s\n", text.c_str());
    rep.cases += std::string(rep.cases.empty() ? "" : ",") + "\n {\"step\": \"" + INFO[cur].key + "\", \"what\": " + js(cur_what) + ", \"result\": \"" + word + "\"" + json + "}";
    rep.save(false);
}
static void end_checked(std::vector<std::string> faults, const std::string& text, const std::string& json) {
    if (ncx::r3_switch.refused != refused) faults.push_back("the card refused to launch the new kernel");
    if (faults.empty()) return end(rep.good, "ok", "ok, " + text, json);
    std::string s = "ERROR: ", j;
    for (const std::string& f : faults) { s += f + "; "; j += (j.empty() ? "" : ", ") + js(f); }
    end(rep.bad, "gap", s + text, json + ", \"faults\": [" + j + "]");
}
static void end_absent() {
    if (ncx::r3_switch.refused != refused) return end_checked({}, "the shipped one ran", "");
    end(rep.absent, "absent", "no new kernel for this size, the shipped one runs", "");
}

// ---- data ----

struct Rng {  // splitmix64
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    int below(int n) { return (int)(next() % (uint64_t)n); }
    double normal() {
        auto unit = [&] { return (double)(next() >> 11) * 0x1p-53; };
        const double r = std::sqrt(-2.0 * std::log(1.0 - unit()));
        return r * std::cos(6.283185307179586 * unit());
    }
};
static std::vector<uint16_t> normals(size_t n, double scale, Rng& r) {  // BF16, drawn from a table of 65536 normal values: the largest buffer holds 76 million of them
    std::vector<uint16_t> table(65536), v(n);
    for (auto& x : table) x = f2bf((float)(r.normal() * scale));
    for (size_t i = 0; i < n; i += 4) {
        uint64_t u = r.next();
        for (size_t j = i; j < std::min(n, i + 4); ++j, u >>= 16) v[j] = table[u & 0xffff];
    }
    return v;
}
static std::vector<float> normals_f32(size_t n, double scale, double shift, Rng& r) {
    std::vector<float> v(n);
    for (float& x : v) x = (float)(r.normal() * scale + shift);
    return v;
}

// Device array, 256 bytes into its allocation: the engine carves its buffers from an arena that aligns them to 256 bytes and no more. GUARD bytes follow it.
template <class T>
struct Buf {
    uint8_t* base = nullptr;
    explicit Buf(size_t n) { ok(cudaMalloc(&base, 256 + n * sizeof(T) + GUARD), "memory allocation"); }
    explicit Buf(const std::vector<T>& h) : Buf(h.size()) { up(h.data(), h.size()); }
    Buf(const Buf&) = delete;
    ~Buf() { (void)cudaFree(base); }
    T* at(size_t i = 0) const { return reinterpret_cast<T*>(base + 256) + i; }
    bf16* bf(size_t i = 0) const { return reinterpret_cast<bf16*>(at(i)); }
    void up(const T* h, size_t n, size_t i = 0) const { ok(cudaMemcpy(at(i), h, n * sizeof(T), cudaMemcpyHostToDevice), "copy to the card"); }
    void nan(size_t i, size_t n) const { ok(cudaMemset(at(i), 0xff, n * sizeof(T)), "preparation"); }     // 0xff bytes: NaN in FP32 and BF16, -1 in int32
    void arm(size_t n) const { ok(cudaMemset(base, 0xff, 256 + n * sizeof(T) + GUARD), "preparation"); }  // before a launch that fills the first n elements
    std::vector<T> down(size_t n) const {
        std::vector<T> v(n);
        ok(cudaMemcpy(v.data(), at(), n * sizeof(T), cudaMemcpyDeviceToHost), "copy from the card");
        return v;
    }
    size_t edges(size_t n) const {  // watched bytes that changed around an array armed with n elements
        std::vector<uint8_t> edge(256 + GUARD);
        ok(cudaMemcpy(edge.data(), base, 256, cudaMemcpyDeviceToHost), "copy from the card");
        ok(cudaMemcpy(edge.data() + 256, at(n), GUARD, cudaMemcpyDeviceToHost), "copy from the card");
        return edge.size() - (size_t)std::count(edge.begin(), edge.end(), (uint8_t)0xff);
    }
    std::vector<T> down(size_t n, size_t& spilled) const {  // of an armed array; `spilled` grows by edges(n)
        spilled += edges(n);
        return down(n);
    }
};

struct Data {  // what the attention layers read, on the host (h*) and on the card
    bool small;
    int ctx, tmax, smv;
    Rng rng{20261223};
    cudaStream_t st = nullptr;
    std::vector<uint16_t> hq, hw, hik, hk, hv, hmq;  // index queries [T][4][128], their weights [T][4], index keys [ctx][128]; keys, values [ctx][256], queries [T][16][256]
    double ik_norm = 0, v_max = 0;                   // largest norm of an index key, largest |value|
    size_t elems_old, elems_new;                     // score buffer of the engine, in floats: shipped size, size for the RDNA3 kernel
    Buf<uint16_t> q, w, ik, k, v, mq, out;
    Buf<int32_t> top;
    std::unique_ptr<Buf<float>> scores;
    explicit Data(bool sm)
        : small(sm), ctx(sm ? 4096 : 131072), tmax(sm ? 40 : 4096), smv(nc_device_sm_version(0)), hq(normals((size_t)tmax * IDX_HEADS * IDX_HD, 1, rng)),
          hw(normals((size_t)tmax * IDX_HEADS, 1, rng)), hik(normals((size_t)ctx * IDX_HD, 1, rng)), hk(normals((size_t)ctx * ATT_HD, 1, rng)), hv(normals((size_t)ctx * ATT_HD, 1, rng)),
          hmq(normals((size_t)tmax * ATT_HEADS * ATT_HD, 1, rng)), q(hq), w(hw), ik(hik), k(hk), v(hv), mq(hmq.size()), out(hmq.size()), top((size_t)tmax * DSA_TOPK) {
        ok(cudaStreamCreate(&st), "stream creation");
        for (int j = 0; j < ctx; ++j) {
            double n = 0;
            for (int x = 0; x < IDX_HD; ++x) { const double a = bf2f_host(hik[(size_t)j * IDX_HD + x]); n += a * a; }
            ik_norm = std::max(ik_norm, std::sqrt(n));
        }
        for (uint16_t a : hv) v_max = std::max(v_max, std::fabs((double)bf2f_host(a)));
        for (int t = 0; t < tmax; ++t)  // heads 8 to 11: sharper attention
            for (size_t i = ((size_t)t * ATT_HEADS + 8) * ATT_HD; i < ((size_t)t * ATT_HEADS + 12) * ATT_HD; ++i) hmq[i] = f2bf(2 * bf2f_host(hmq[i]));
        elems_old = (size_t)IDX_TILE * ctx;
        ncx::r3_switch.dsa = 1;
        elems_new = ncx::dsa_score_elems(elems_old, (size_t)ctx);
        scores = std::make_unique<Buf<float>>(std::max({elems_old, elems_new, small ? (size_t)1 << 18 : (size_t)1 << 23}));
    }
};
struct Poison {  // the rows after the last one a kernel may use hold NaN until the end of the scope
    const Buf<uint16_t>& b;
    const std::vector<uint16_t>& h;
    size_t i, n;
    Poison(const Buf<uint16_t>& buf, const std::vector<uint16_t>& host, int width, int row, int rows)
        : b(buf), h(host), i((size_t)row * width), n((size_t)std::min(256, rows - row) * width) { if (n) b.nan(i, n); }
    ~Poison() { if (n) b.up(h.data() + i, n, i); }
};

// ---- the calls of the engine ----

// These three return true when the RDNA3 kernel ran. The launchers of the selection and of the attention fall back on the shipped one without telling: R3Switch counts for them. `row`: first query of the tile in the buffers of the lot.
static bool run_scores(const Data& d, bool r3, int pos, int T, int row = 0) {
    ncx::r3_switch.dsa = r3;
    const bf16 *q = d.q.bf((size_t)row * IDX_HEADS * IDX_HD), *w = d.w.bf((size_t)row * IDX_HEADS);
    if (ncx::launch_dsa_indexer_scores_fast(q, w, d.ik.bf(), d.scores->at(), pos, T, IDX_HEADS, IDX_HD, d.smv, d.st)) return true;
    nc_dsa_indexer_topk(q, w, d.ik.bf(), d.scores->at(), nullptr, pos, T, IDX_HEADS, IDX_HD, DSA_TOPK, d.st, nullptr, d.smv >= 80, /*scores_only=*/true);
    return false;
}
static bool run_selection(const Data& d, bool r3, int pos, int T, int row = 0) {
    ncx::r3_switch.topk = r3;
    const unsigned before = ncx::r3_switch.topk_runs;
    ncx::launch_topk_det_fast(d.scores->at(), /*stride=*/pos + T, d.top.at((size_t)row * DSA_TOPK), pos, T, DSA_TOPK, d.st);
    return ncx::r3_switch.topk_runs != before;
}
static bool run_attention(const Data& d, bool r3, bool sparse, int pos, int T) {
    ncx::r3_switch.mqa = r3;
    const unsigned before = ncx::r3_switch.mqa_runs;
    ncx::launch_mqa_prefill_whole_row(d.mq.bf(), d.k.bf(), d.v.bf(), sparse ? d.top.at() : nullptr, DSA_TOPK, d.out.bf(), pos, T, ATT_HEADS, d.smv, d.st);
    return ncx::r3_switch.mqa_runs != before;
}

// The tile loop of run_dsa() over a lot of T tokens. ran[]: the RDNA3 kernel did every tile of the step (the scores of a last tile of 8 tokens or fewer are not for it).
static void run_tiles(const Data& d, bool r3, int pos, int T, bool with_scores, bool with_selection, bool (&ran)[2]) {
    int rows = std::max(IDX_TILE, (int)std::min<size_t>((size_t)T, (r3 ? d.elems_new : d.elems_old) / (size_t)(pos + T)));
    ncx::r3_switch.dsa = r3;
    if (rows > IDX_TILE) rows = std::max(IDX_TILE, r3 ? ncx::dsa_score_rows(rows) : rows & ~31);
    ran[SCORES] = with_scores;
    ran[SELECTION] = with_selection;
    for (int t0 = 0; t0 < T; t0 += rows) {
        const int tc = std::min(rows, T - t0);
        if (with_scores && !run_scores(d, r3, pos + t0, tc, t0) && tc > 8) ran[SCORES] = false;
        if (with_selection && !run_selection(d, r3, pos + t0, tc, t0)) ran[SELECTION] = false;
    }
}

// ---- exact values and comparisons ----

static double dot(const uint16_t* a, const uint16_t* b, int n, double& mag) {  // the FP32 product of two BF16 is exact. mag = sum |terms|, n is a multiple of 8
    double s[8] = {}, m[8] = {};
    for (int i = 0; i < n; i += 8)
        for (int j = 0; j < 8; ++j) {
            const double p = (double)(bf2f_host(a[i + j]) * bf2f_host(b[i + j]));
            s[j] += p;
            m[j] += std::fabs(p);
        }
    double r = 0;
    mag = 0;
    for (int j = 0; j < 8; ++j) { r += s[j]; mag += m[j]; }
    return r;
}
static double norm(const uint16_t* a, int n) { double m; return std::sqrt(dot(a, a, n, m)); }
static double exact_score(const Data& d, int t, int j, double& mag) {
    double r = 0, m = 0;
    mag = 0;
    for (int h = 0; h < IDX_HEADS; ++h) {
        const double w = bf2f_host(d.hw[(size_t)t * IDX_HEADS + h]) / std::sqrt((double)(IDX_HEADS * IDX_HD));
        r += w * std::max(0.0, dot(&d.hq[((size_t)t * IDX_HEADS + h) * IDX_HD], &d.hik[(size_t)j * IDX_HD], IDX_HD, m));
        mag += std::fabs(w) * m;
    }
    return r;
}
static double bf_step(double x) {  // distance between two neighbour BF16 values around x
    int e = -125;
    if (std::fabs(x) > 1.2e-38) std::frexp(x, &e);
    return std::ldexp(1.0, e - 8);
}
struct Gap {  // distance to the exact values, in U * mag, once the half step of the BF16 rounding is taken off
    double worst = 0, se = 0, sr = 0;
    void add(double got, double exact, double mag, bool bf) {
        const double e = std::fabs(got - exact), rest = e - (bf ? 0.5 * std::max(bf_step(got), bf_step(exact)) : 0.0);
        worst = std::isfinite(got) ? std::max(worst, rest / (U * std::max(mag, 1e-30))) : INFINITY;
        se += e * e;
        sr += exact * exact;
    }
    double rms() const { return std::sqrt(se / std::max(sr, 1e-300)); }  // relative
};
static std::string gap_text(const Gap& old, const Gap& fresh, double limit) {
    return "error " + num(fresh.worst) + " (limit " + num(limit, 0) + ", shipped kernel " + num(old.worst) + ")";
}
static std::string gap_json(int T, int pos, const Gap& old, const Gap& fresh, double limit) {
    return txt(", \"tokens\": %d, \"position\": %d, \"limit\": %g", T, pos, limit) + ", \"error_shipped\": " + js(old.worst) + ", \"error_new\": " + js(fresh.worst) +
           ", \"rms_shipped\": " + js(old.rms()) + ", \"rms_new\": " + js(fresh.rms());
}
static std::vector<int> some_rows(int T) {  // first, last, both sides of the usual tile edges, two in the middle
    std::vector<int> r;
    for (int t : {0, 1, 15, 16, 31, 32, T / 3, T / 2 + 1, T - 2, T - 1}) if (t >= 0 && t < T) r.push_back(t);
    std::sort(r.begin(), r.end());
    r.erase(std::unique(r.begin(), r.end()), r.end());
    return r;
}
template <class T>
static bool same_bits(const std::vector<T>& a, const std::vector<T>& b) { return std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0; }

struct Lists {  // two selections of the same lot: a key that only one of them holds must have the same exact score as the key it replaces, rounding errors aside
    size_t swapped = 0, wrong = 0, broken = 0;  // keys, keys, rows out of order or out of range
    void add(const Data& d, const int32_t* a, const int32_t* b, int pos, int T) {
        for (int t = 0; t < T; ++t, a += DSA_TOPK, b += DSA_TOPK) {
            const int n = std::min(DSA_TOPK, pos + t + 1);
            bool fine = b[0] >= 0 && b[n - 1] <= pos + t;
            for (int i = 1; i < n; ++i) fine &= b[i] > b[i - 1];
            for (int i = n; i < DSA_TOPK; ++i) fine &= b[i] == -1;
            broken += !fine;
            if (!fine || std::equal(a, a + n, b)) continue;
            std::vector<int32_t> x;
            std::set_symmetric_difference(a, a + n, b, b + n, std::back_inserter(x));
            swapped += x.size() / 2;
            if (wrong > 1000) continue;  // a broken kernel: no need for the exact scores of millions of keys
            double lo = INFINITY, hi = -INFINITY, mag = 0, m = 0;
            for (int32_t j : x) {
                const double r = exact_score(d, t, j, m);
                lo = std::min(lo, r);
                hi = std::max(hi, r);
                mag = std::max(mag, m);
            }
            if (!(hi - lo <= 2 * LIMIT * U * mag)) wrong += x.size() / 2;
        }
    }
    std::string text() const { return swapped ? txt("%zu swap(s) between keys of the same score", swapped - wrong) : "same keys chosen"; }
    std::string json() const { return txt(", \"swaps\": %zu, \"wrong_swaps\": %zu, \"broken_rows\": %zu", swapped, wrong, broken); }
    void faults(std::vector<std::string>& f) const {
        if (wrong) f.push_back(txt("%zu keys wrongly chosen", wrong));
        if (broken) f.push_back(txt("%zu broken lists of keys", broken));
    }
};

// ---- cases ----

static void scores_case(const Data& d, int pos, int T) {  // one tile
    begin(SCORES, tok(T) + txt(" at position %d", pos));
    const int kv = pos + T;
    const size_t cells = (size_t)T * kv;
    const Poison future(d.ik, d.hik, IDX_HD, kv, d.ctx);
    size_t spill[2] = {};
    bool ran = false;
    std::vector<int32_t> list[2];
    auto run = [&](bool r3) {
        d.scores->arm(cells);
        ran = run_scores(d, r3, pos, T);
        sync("key scores");
        std::vector<float> h = d.scores->down(cells, spill[r3]);
        for (int t = 0; t < T; ++t)
            for (int j = pos + t + 1; j < kv; ++j) { uint32_t u; std::memcpy(&u, &h[(size_t)t * kv + j], 4); spill[r3] += u != 0xffffffffu; }
        run_selection(d, false, pos, T);  // what the model keeps of the scores
        sync("key choice");
        list[r3] = d.top.down((size_t)T * DSA_TOPK);
        return h;
    };
    const std::vector<float> b = run(true);
    if (!ran) return end_absent();
    const std::vector<float> a = run(false);
    const bool same = same_bits(b, run(true));

    Gap ga, gb;
    double mag;
    for (int t : some_rows(T))
        for (int j = 0; j <= pos + t; ++j) {
            const double r = exact_score(d, t, j, mag);
            ga.add(a[(size_t)t * kv + j], r, mag, false);
            gb.add(b[(size_t)t * kv + j], r, mag, false);
        }
    size_t apart = 0;  // every cell against the shipped kernel. |q| |k| bounds the sum of |terms|
    for (int t = 0; t < T; ++t) {
        double bound = 0;
        for (int h = 0; h < IDX_HEADS; ++h) bound += std::fabs(bf2f_host(d.hw[(size_t)t * IDX_HEADS + h])) * norm(&d.hq[((size_t)t * IDX_HEADS + h) * IDX_HD], IDX_HD);
        bound *= d.ik_norm / std::sqrt((double)(IDX_HEADS * IDX_HD));
        for (int j = 0; j <= pos + t; ++j) apart += !(std::fabs(a[(size_t)t * kv + j] - b[(size_t)t * kv + j]) <= 2 * LIMIT * U * bound);
    }
    std::vector<std::string> faults;
    if (!(gb.worst <= LIMIT)) faults.push_back("too far from the exact result");
    if (apart) faults.push_back(txt("%zu scores differ from the shipped kernel", apart));
    if (spill[1]) faults.push_back(txt("%zu writes outside the allowed area", spill[1]));
    if (!same) faults.push_back("two runs give different results");
    Lists l;
    if (faults.empty()) l.add(d, list[0].data(), list[1].data(), pos, T);
    l.faults(faults);
    end_checked(faults, gap_text(ga, gb, LIMIT) + (faults.empty() ? ", " + l.text() : ""),
                gap_json(T, pos, ga, gb, LIMIT) + txt(", \"different_scores\": %zu, \"outside\": %zu", apart, spill[1]) + l.json());
}

enum Kind { SPREAD, TIES, NEGATIVE, EQUAL };
static void selection_case(Data& d, Kind kind, int pos, int T) {
    static const char* const name[] = {"varied scores", "many ties", "negative scores", "all scores equal"};
    begin(SELECTION, tok(T) + txt(" at position %d, %s", pos, name[kind]));
    const int kv = pos + T;
    const std::vector<uint16_t> r = normals((size_t)T * kv, 1, d.rng);
    std::vector<float> s(r.size());
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < kv; ++j) {
            const size_t i = (size_t)t * kv + j;
            const float x = bf2f_host(r[i]);
            if (j > pos + t) s[i] = 3e38f;                                                             // not a score: it must not be chosen
            else if (kind == SPREAD) s[i] = x * (1 + (float)(d.rng.next() & 0xffff) * 0x1p-22f);  // hardly any tie, neighbours a few last bits apart
            else if (kind == TIES) s[i] = x < 0 ? 0.0f : std::floor(x * 4) * 0.25f;                    // about ten values, zero for half of the keys as after the ReLU
            else if (kind == NEGATIVE) s[i] = std::floor(x * 4) * 0.25f - 4;                           // same with the sign of a negative head weight
            else s[i] = 0.5f;
        }
    d.scores->up(s.data(), s.size());
    size_t spill[2] = {};
    bool ran = false;
    auto run = [&](bool r3) {
        d.top.arm((size_t)T * DSA_TOPK);
        ran = run_selection(d, r3, pos, T);
        sync("key choice");
        return d.top.down((size_t)T * DSA_TOPK, spill[r3]);
    };
    const std::vector<int32_t> b = run(true);
    if (!ran) return end_absent();
    const std::vector<int32_t> a = run(false);
    const bool same = same_bits(b, run(true));
    size_t wrong_old = 0, wrong = 0;
    std::vector<int32_t> best;
    for (int t = 0; t < T; ++t) {  // the best scores, the lowest index first among equals, then in ascending order
        const float* x = &s[(size_t)t * kv];
        const int n = std::min(DSA_TOPK, pos + t + 1);
        best.resize((size_t)(pos + t + 1));
        std::iota(best.begin(), best.end(), 0);
        std::partial_sort(best.begin(), best.begin() + n, best.end(), [&](int i, int j) { return x[i] != x[j] ? x[i] > x[j] : i < j; });
        best.resize(DSA_TOPK, -1);
        std::sort(best.begin(), best.begin() + n);
        for (int i = 0; i < DSA_TOPK; ++i) {
            if (i >= n) best[i] = -1;
            wrong_old += a[(size_t)t * DSA_TOPK + i] != best[i];
            wrong += b[(size_t)t * DSA_TOPK + i] != best[i];
        }
    }
    std::vector<std::string> faults;
    if (wrong) faults.push_back(txt("%zu wrong places out of %zu", wrong, b.size()));
    if (wrong_old) faults.push_back(txt("the shipped kernel is wrong too (%zu places)", wrong_old));
    if (spill[1]) faults.push_back(txt("%zu bytes changed outside the list", spill[1]));
    if (!same) faults.push_back("two runs give different results");
    end_checked(faults, faults.empty() ? "same lists as the processor and the shipped kernel" : "lists compared with those of the processor",
                txt(", \"tokens\": %d, \"position\": %d, \"wrong_places\": %zu, \"wrong_places_shipped\": %zu, \"outside\": %zu", T, pos, wrong, wrong_old, spill[1]));
}

// `lists` [T][2048]: the keys of each token, -1 after the last one. Null: every key up to the token, as run_dsa() does while the context holds 2048 tokens at most.
static void attention_case(Data& d, const std::string& what, int pos, int T, const int32_t* lists) {
    begin(ATTENTION, what);
    const Poison future_k(d.k, d.hk, ATT_HD, pos + T, d.ctx), future_v(d.v, d.hv, ATT_HD, pos + T, d.ctx);
    auto keys = [&](int t) { const int32_t* l = lists + (size_t)t * DSA_TOPK; return lists ? (int)(std::find(l, l + DSA_TOPK, -1) - l) : pos + t + 1; };
    auto key = [&](int t, int i) { return lists ? lists[(size_t)t * DSA_TOPK + i] : i; };
    for (int t = 0; lists != nullptr && t < T; ++t) {
        const int32_t* l = lists + (size_t)t * DSA_TOPK;
        if (std::none_of(l, l + DSA_TOPK, [&](int32_t j) { return j < -1 || j > pos + t; }) && keys(t) > 0) continue;
        return end_checked({"the keys chosen by the shipped kernel cannot be used"}, "attention not tested", "");
    }
    // Heads 12 to 15 look for one key, which then takes all the weight: a forbidden one (it must not show), one at random, the first and the last permitted.
    for (int t = 0; t < T; ++t) {
        const int n = keys(t);
        int out = 0;
        while (out < n && key(t, out) == out) ++out;  // the first key that is not in the list, or the next token
        const int want[4] = {out < pos + T ? out : -1, key(t, d.rng.below(n)), key(t, 0), key(t, n - 1)};
        for (int h = 0; h < 4; ++h)
            for (int x = 0; want[h] >= 0 && x < ATT_HD; ++x) d.hmq[((size_t)t * ATT_HEADS + 12 + h) * ATT_HD + x] = f2bf(2 * bf2f_host(d.hk[(size_t)want[h] * ATT_HD + x]));
        for (int x = 0; n == 1 && x < ATT_HD; ++x)  // a lone key with a score near -128, whose exponential is 0 in FP32: it still takes all the weight
            d.hmq[((size_t)t * ATT_HEADS + 11) * ATT_HD + x] = f2bf(-8 * bf2f_host(d.hk[(size_t)key(t, 0) * ATT_HD + x]));
    }
    const size_t cells = (size_t)T * ATT_HEADS * ATT_HD;
    d.mq.up(d.hmq.data(), cells);
    if (lists) d.top.up(lists, (size_t)T * DSA_TOPK);
    size_t spill[2] = {};
    bool ran = false;
    auto run = [&](bool r3) {
        d.out.arm(cells);
        ran = run_attention(d, r3, lists != nullptr, pos, T);
        sync("attention");
        return d.out.down(cells, spill[r3]);
    };
    const std::vector<uint16_t> b = run(true);
    if (T == d.tmax) ++rep.full[ATTENTION][ran];
    if (!ran) return end_absent();
    const std::vector<uint16_t> a = run(false);
    const bool same = same_bits(b, run(true));

    Gap ga, gb;
    std::vector<double> l, y(ATT_HD), mag(ATT_HD);
    for (int t : some_rows(T))
        for (int h = 0; h < ATT_HEADS; ++h) {
            const size_t row = ((size_t)t * ATT_HEADS + h) * ATT_HD;
            double m, sum = 0;
            l.resize((size_t)keys(t));
            for (size_t i = 0; i < l.size(); ++i) l[i] = dot(&d.hmq[row], &d.hk[(size_t)key(t, (int)i) * ATT_HD], ATT_HD, m) / 16;
            const double top = *std::max_element(l.begin(), l.end());
            std::fill(y.begin(), y.end(), 0.0);
            std::fill(mag.begin(), mag.end(), 0.0);
            for (size_t i = 0; i < l.size(); ++i) {
                const double w = std::exp(l[i] - top);
                const uint16_t* v = &d.hv[(size_t)key(t, (int)i) * ATT_HD];
                sum += w;
                for (int x = 0; x < ATT_HD; ++x) { const double p = w * bf2f_host(v[x]); y[x] += p; mag[x] += std::fabs(p); }
            }
            for (int x = 0; x < ATT_HD; ++x) {
                ga.add(bf2f_host(a[row + x]), y[x] / sum, mag[x] / sum, true);
                gb.add(bf2f_host(b[row + x]), y[x] / sum, mag[x] / sum, true);
            }
        }
    size_t apart = 0;  // every value against the shipped kernel. The weights sum to 1: the largest |value| bounds the sum of |terms|
    for (size_t i = 0; i < cells; ++i) {
        const double p = bf2f_host(a[i]), r = bf2f_host(b[i]);
        apart += !(std::fabs(p - r) <= std::max(bf_step(p), bf_step(r)) + 2 * LIMIT_ATTENTION * U * d.v_max);
    }
    std::vector<std::string> faults;
    if (!(gb.worst <= LIMIT_ATTENTION)) faults.push_back("too far from the exact result");
    if (apart) faults.push_back(txt("%zu values differ from the shipped kernel", apart));
    if (spill[1]) faults.push_back(txt("%zu bytes changed outside the result", spill[1]));
    if (!same) faults.push_back("two runs give different results");
    end_checked(faults, gap_text(ga, gb, LIMIT_ATTENTION), gap_json(T, pos, ga, gb, LIMIT_ATTENTION) + txt(", \"different_values\": %zu, \"outside\": %zu", apart, spill[1]));
}
static void attention_lists_case(Data& d, int pos, int T) {  // 2048 keys at random in ascending order; fewer, down to one, for some tokens
    std::vector<int32_t> l((size_t)T * DSA_TOPK, -1);
    for (int t = 0; t < T; ++t) {
        const int n = pos + t + 1, want = t == 0 ? 1 : t % 4 == 1 ? 1 + d.rng.below(std::min(n, DSA_TOPK)) : std::min(n, DSA_TOPK);
        for (int j = 0, have = 0; have < want; ++j)
            if (d.rng.below(n - j) < want - have) l[(size_t)t * DSA_TOPK + have++] = j;
    }
    attention_case(d, txt("%d tokens at position %d, chosen keys", T, pos), pos, T, l.data());
}

static void lot_case(Data& d, int pos, int T) {  // run_dsa() on a whole lot: scores and selection by tiles, then the attention on the chosen keys
    begin(SCORES, txt("batch of %d tokens up to position %d, scores then choice", T, pos + T));
    size_t spill[2] = {};
    auto run = [&](bool r3, bool (&ran)[2]) {
        d.top.arm((size_t)T * DSA_TOPK);
        run_tiles(d, r3, pos, T, true, true, ran);
        sync("key scores and choice");
        return d.top.down((size_t)T * DSA_TOPK, spill[r3]);
    };
    bool ran[2], old[2];
    std::vector<int32_t> a = run(true, ran);
    for (Step s : {SCORES, SELECTION}) ++rep.full[s][ran[s]];
    if (!ran[SCORES] && !ran[SELECTION]) end_absent();
    else {
        const std::vector<int32_t> b = std::move(a);
        a = run(false, old);
        Lists l;
        l.add(d, a.data(), b.data(), pos, T);
        const bool declined = ncx::r3_switch.refused != refused;
        if (declined ? ran[SCORES] : !ran[SCORES] || l.broken || spill[1] || (rep.bad[SELECTION] && !rep.bad[SCORES])) cur = SELECTION;  // which of the two gets the blame, if any
        std::vector<std::string> faults;
        l.faults(faults);
        if (spill[1]) faults.push_back(txt("%zu bytes changed outside the lists", spill[1]));
        end_checked(faults, l.text(), txt(", \"tokens\": %d, \"position\": %d", T, pos) + l.json());
    }
    attention_case(d, txt("same batch, up to position %d", pos + T), pos, T, a.data());
}

struct Gdp {  // one GDP layer on random data
    int T;
    std::vector<uint16_t> h_conv;
    std::vector<float> h_ssm;
    Buf<uint16_t> pristine, fused, conv, conv_w, o_norm, o, onorm;
    Buf<float> A_log, dt_bias, ssm;
    Gdp(Data& d, int tokens)
        : T(tokens), h_conv(normals(CONV_ELEMS, 0.7, d.rng)), h_ssm(normals_f32((size_t)GDP_HEADS * GDP_V * GDP_QK, 0.3, 0, d.rng)), pristine(normals((size_t)T * GDP_FUSED, 0.7, d.rng)),
          fused((size_t)T * GDP_FUSED), conv(h_conv), conv_w(normals((size_t)CONV_ELEMS / 3 * 4, 0.7, d.rng)), o_norm(normals(DG, 0.7, d.rng)), o((size_t)T * DG), onorm((size_t)T * DG),
          A_log(normals_f32(GDP_HEADS, 0.5, -1, d.rng)), dt_bias(normals_f32(GDP_HEADS, 1, -2, d.rng)), ssm(h_ssm) {}
    void refill(int row, int n) const {  // the convolution works in place
        ok(cudaMemcpy(fused.at(), pristine.at((size_t)row * GDP_FUSED), (size_t)n * GDP_FUSED * 2, cudaMemcpyDeviceToDevice), "preparation");
    }
    void launch(const Data& d, int mode, int n) const {  // mode: a value of NCX_GDP_SCAN
        ncx::r3_switch.gdp = mode;
        ncx::launch_gdp_prefill_fused(fused.bf(), conv.bf(), conv.bf((size_t)DQ * 3), conv.bf((size_t)(DQ + DK) * 3), conv_w.bf(), A_log.at(), dt_bias.at(), ssm.at(), o_norm.bf(),
                                      o.bf(), onorm.bf(), nullptr, 0, n, GDP_HEADS, -1e30f, EPS, d.st);
    }
};
static void recurrence_cases(Data& d) {  // consecutive lots: every mode goes on from its own state
    const Gdp g(d, d.tmax);
    struct Result { std::vector<uint16_t> conv, o, onorm; std::vector<float> ssm; size_t spill = 0; } r[3];  // by mode
    for (Result& x : r) { x.conv = g.h_conv; x.ssm = g.h_ssm; }
    int done = 0;
    for (int n : d.small ? std::vector<int>{21, 9, 40} : std::vector<int>{4096, 1003, 9, 2048}) {
        begin(RECURRENCE, txt("%d tokens after %d", n, done));
        Result again;  // the new kernel a second time, from the same state
        for (int mode : {2, 1, -1, 0}) {
            if (mode < 0) again = r[0];
            Result& x = mode < 0 ? again : r[mode];
            g.conv.arm(x.conv.size());
            g.ssm.arm(x.ssm.size());
            g.o.arm((size_t)n * DG);
            g.onorm.arm((size_t)n * DG);
            g.conv.up(x.conv.data(), x.conv.size());
            g.ssm.up(x.ssm.data(), x.ssm.size());
            g.refill((g.T - n) / 2, n);
            g.launch(d, std::max(mode, 0), n);
            sync("recurrence");
            x.spill = 0;
            x.conv = g.conv.down(x.conv.size(), x.spill);
            x.ssm = g.ssm.down(x.ssm.size(), x.spill);
            x.o = g.o.down((size_t)n * DG, x.spill);
            x.onorm = g.onorm.down((size_t)n * DG, x.spill);
        }
        ++rep.full[RECURRENCE][1];
        auto differ = [](const auto& a, const auto& b) { size_t c = 0; for (size_t i = 0; i < a.size(); ++i) c += std::memcmp(&a[i], &b[i], sizeof a[i]) != 0; return c; };
        const size_t out = differ(r[0].o, r[1].o) + differ(r[0].onorm, r[1].onorm), state = differ(r[0].ssm, r[1].ssm) + differ(r[0].conv, r[1].conv);
        Gap go, gs;  // the shipped mode takes another path to the same result
        for (size_t i = 0; i < r[1].o.size(); ++i) go.add(bf2f_host(r[2].o[i]), bf2f_host(r[1].o[i]), 1, false);
        for (size_t i = 0; i < r[1].ssm.size(); ++i) gs.add(r[2].ssm[i], r[1].ssm[i], 1, false);
        std::vector<std::string> faults;
        if (out) faults.push_back(txt("%zu outputs differ from the token by token kernel", out));
        if (state) faults.push_back(txt("%zu state values differ from the token by token kernel", state));
        if (r[0].spill) faults.push_back(txt("%zu bytes changed outside the result", r[0].spill));
        if (!(same_bits(r[0].o, again.o) && same_bits(r[0].onorm, again.onorm) && same_bits(r[0].ssm, again.ssm) && same_bits(r[0].conv, again.conv)))
            faults.push_back("two runs give different results");
        if (!(gs.rms() < 1e-4 && go.rms() < 2e-3)) faults.push_back("too far from the shipped kernel");  // 2e-3: every output rounded to the other BF16 neighbour
        end_checked(faults, (faults.empty() ? "same bits as the token by token kernel, " : "") + ("gap with the shipped kernel " + num(gs.rms())),
                    txt(", \"tokens\": %d, \"before\": %d, \"different_outputs\": %zu, \"different_states\": %zu, \"outside\": %zu", n, done, out, state, r[0].spill) +
                        ", \"gap_shipped_output\": " + js(go.rms()) + ", \"gap_shipped_state\": " + js(gs.rms()));
        done += n;
    }
}

struct Gate {  // router gate of one MoE layer, then its choice of 10 experts
    std::vector<uint16_t> hx, hw;
    std::vector<float> hb;
    Buf<uint16_t> x, w;
    Buf<float> bias, y, wts;
    Buf<int32_t> ids;
    cublasHandle_t cb;
    explicit Gate(Data& d)
        : hx(normals((size_t)d.tmax * H, 1, d.rng)), hw(normals((size_t)NEXP * H, 0.05, d.rng)), hb(normals_f32(NEXP, 0.1, 0, d.rng)), x(hx), w(hw), bias(hb), y((size_t)d.tmax * NEXP),
          wts((size_t)d.tmax * TOPK), ids((size_t)d.tmax * TOPK) {
        if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) stop(1, "TEST STOPPED. hipBLAS does not start.");
    }
    ~Gate() { cublasDestroy(cb); }
    bool launch(const Data& d, bool r3, int T) const {
        ncx::r3_switch.gate = r3;
        if (ncx::launch_gate_gemm_f32(x.bf(), w.bf(), y.at(), T, NEXP, H, d.st)) return true;
        nc_bf16_linear_f32(cb, x.bf(), w.bf(), y.at(), T, NEXP, H, d.st);
        (void)cudaGetLastError();  // hipBLASLt leaves a hipErrorInvalidValue behind successful calls
        return false;
    }
};
static void gate_case(const Data& d, const Gate& g, int T) {
    begin(GATE, txt("%d tokens", T));
    const size_t cells = (size_t)T * NEXP;
    std::vector<int32_t> ids[2];
    size_t spill[2] = {};
    bool ran = false;
    auto run = [&](bool r3) {
        g.y.arm(cells);
        ran = g.launch(d, r3, T);
        sync("router gate");
        std::vector<float> h = g.y.down(cells, spill[r3]);
        nc_moe_router_topk(g.y.at(), g.bias.at(), g.ids.at(), g.wts.at(), T, NEXP, TOPK, ROUTED_SCALE, true, d.st);
        sync("choice of the experts");
        ids[r3] = g.ids.down((size_t)T * TOPK);
        return h;
    };
    const std::vector<float> b = run(true);
    if (T == d.tmax) ++rep.full[GATE][ran];
    if (!ran) return end_absent();
    const std::vector<float> a = run(false);
    const bool same = same_bits(b, run(true));

    Gap ga, gb;
    double mag, wn = 0;
    for (int t : some_rows(T))
        for (int e = 0; e < NEXP; ++e) {
            const double r = dot(&g.hx[(size_t)t * H], &g.hw[(size_t)e * H], H, mag);
            ga.add(a[(size_t)t * NEXP + e], r, mag, false);
            gb.add(b[(size_t)t * NEXP + e], r, mag, false);
        }
    for (int e = 0; e < NEXP; ++e) wn = std::max(wn, norm(&g.hw[(size_t)e * H], H));
    size_t apart = 0, swapped = 0, wrong = 0;
    for (int t = 0; t < T; ++t) {
        const uint16_t* x = &g.hx[(size_t)t * H];
        const double bound = 2 * LIMIT * U * norm(x, H) * wn;
        for (int e = 0; e < NEXP; ++e) apart += !(std::fabs(a[(size_t)t * NEXP + e] - b[(size_t)t * NEXP + e]) <= bound);
        std::vector<int32_t> s[2], other;
        for (int i = 0; i < 2; ++i) {
            s[i].assign(ids[i].begin() + (size_t)t * TOPK, ids[i].begin() + (size_t)(t + 1) * TOPK);
            std::sort(s[i].begin(), s[i].end());
        }
        std::set_symmetric_difference(s[0].begin(), s[0].end(), s[1].begin(), s[1].end(), std::back_inserter(other));
        double lo = INFINITY, hi = -INFINITY;
        for (int32_t e : other) {
            const double key = 1 / (1 + std::exp(-dot(x, &g.hw[(size_t)e * H], H, mag))) + g.hb[(size_t)e];
            lo = std::min(lo, key);
            hi = std::max(hi, key);
        }
        swapped += other.size() / 2;
        if (!other.empty() && !(hi - lo <= bound / 4 + 1e-6)) wrong += other.size() / 2;  // slope of the sigmoid: 1/4 at most. 1e-6: its own FP32 rounding
    }
    std::vector<std::string> faults;
    if (!(gb.worst <= LIMIT)) faults.push_back("too far from the exact result");
    if (apart) faults.push_back(txt("%zu values differ from the shipped kernel", apart));
    if (wrong) faults.push_back(txt("%zu experts wrongly chosen", wrong));
    if (spill[1]) faults.push_back(txt("%zu bytes changed outside the result", spill[1]));
    if (!same) faults.push_back("two runs give different results");
    end_checked(faults, gap_text(ga, gb, LIMIT) + (!faults.empty() ? "" : swapped ? txt(", %zu swap(s) between experts of the same score", swapped) : ", same 10 experts"),
                gap_json(T, 0, ga, gb, LIMIT) + txt(", \"different_values\": %zu, \"swaps\": %zu, \"wrong_swaps\": %zu, \"outside\": %zu", apart, swapped, wrong, spill[1]));
}

struct Experts {  // the routed experts of one MoE layer: 10 of 512 for each token, some far more popular than others
    enum { S3K = 3, E8P = 7, MXFP4 = 9 };  // ncx_codec.cuh
    enum Table { ALL, A_FIFTH, EVERY_FORMAT, FEW };
    static constexpr int GROUPS = 5;
    int kinds;                      // different experts: more weights than the cache of the card holds. One of them again in E8P, which Ultra does not use
    std::vector<int32_t> h_ids, h_few;  // [T][10], then the choices of few()
    std::vector<ncx::ExpDesc> h_tab;  // every expert; a fifth of them, five times; every format and rotation, some experts absent; the experts of few()
    Buf<uint8_t> weights, e8p;
    Buf<uint16_t> z;
    Buf<int32_t> ids, pairs;
    Buf<ncx::ExpDesc> tab;
    Buf<float> h, y, as;
    Buf<int8_t> aq;

    static size_t bytes(int code) { return (size_t)LAT * IDIM / 256 * (code == MXFP4 ? 136 : code == S3K ? 102 : 70); }
    static size_t room(int code) { return (2 * bytes(code) + 255) & ~(size_t)255; }
    int code(int kind) const { return kind == kinds ? E8P : kind % 5 == 3 ? S3K : MXFP4; }  // Ultra: 4 experts of 5 in MXFP4, the others in S3_K
    static void fill(int code, uint8_t* p, Rng& r) {  // one matrix: values of about 0.3, the 4-bit ones then an exponent for 32 of them, or blocks of 256 behind their scales
        const size_t n = bytes(code), values = (size_t)LAT * IDIM / 2, block = n / ((size_t)LAT * IDIM / 256);
        for (size_t i = 0; i < n; i += 8) { const uint64_t u = r.next(); std::memcpy(p + i, &u, std::min<size_t>(8, n - i)); }
        for (size_t i = values; code == MXFP4 && i < n; ++i) p[i] = (uint8_t)(120 + p[i] % 6);
        for (size_t b = 0; code != MXFP4 && b < n; b += block) {
            p[b + 1] = (uint8_t)((code == S3K ? 0x30 : 0x1c) | (p[b + 1] & 3));  // FP16: 1/8 to 1/4, or 1/256 to 1/128
            for (int i = 2; i < 6; ++i) p[b + i] |= 128;
        }
    }
    explicit Experts(Data& d)
        : kinds(d.small ? 5 : 128), h_ids((size_t)d.tmax * TOPK), h_tab((size_t)(3 + GROUPS) * NEXP), weights([&] { size_t n = 0; for (int k = 0; k <= kinds; ++k) n += room(code(k)); return n; }()),
          e8p(2048), z((size_t)d.tmax * LAT), ids(h_ids.size()), pairs(h_ids.size()), tab(h_tab.size()), h(h_ids.size() * IDIM), y(h_ids.size() * LAT), as(h_ids.size() * (IDIM / 128)),
          aq(h_ids.size() * IDIM) {
        std::vector<size_t> at;
        std::vector<uint8_t> w;
        size_t end = 0;
        for (int k = 0; k <= kinds; ++k) {
            w.resize(room(code(k)));
            fill(code(k), w.data(), d.rng);
            fill(code(k), w.data() + bytes(code(k)), d.rng);
            weights.up(w.data(), w.size(), end);
            at.push_back(end);
            end += w.size();
        }
        w.resize(2048);
        for (uint8_t& b : w) b = (uint8_t)d.rng.below(120);
        e8p.up(w.data(), w.size());
        const int used = d.small ? 24 : NEXP;  // experts that the tokens ask for, with a popularity in 1 / (rank + flat): lots of 1 to 64 pairs at both sizes
        const double flat = d.small ? 1 : 20;
        for (size_t t = 0; t < h_ids.size(); t += TOPK)
            for (int i = 0; i < TOPK; ++i) {
                int32_t* const row = &h_ids[t];
                do row[i] = ((int)(flat * (std::pow(used / flat + 1, d.rng.below(1 << 20) * 0x1p-20) - 1)) * 197 + 31) % NEXP;
                while (std::find(row, row + i, row[i]) != row + i);
            }
        ids.up(h_ids.data(), h_ids.size());
        std::vector<uint16_t> x = normals((size_t)d.tmax * LAT, 1, d.rng);
        std::fill_n(x.begin() + 3 * LAT + 256, 128, (uint16_t)0);  // a block of zeros, then a token of zeros: the scale of the INT8 values is 0
        std::fill_n(x.begin() + 5 * LAT, LAT, (uint16_t)0);
        z.up(x.data(), x.size());
        for (int e = 0; e < NEXP; ++e) {
            auto expert = [&](int kind, int flags) {
                const int c = code(kind);
                return ncx::ExpDesc{weights.at(at[(size_t)kind]), (uint32_t)bytes(c), (uint8_t)c, (uint8_t)c, (uint16_t)flags};
            };
            const int kind = e % kinds;
            h_tab[(size_t)e] = h_tab[(size_t)(1 + e % GROUPS) * NEXP + e] = expert(kind, code(kind) == MXFP4 ? 0 : 3);  // what the engine does: MXFP4 experts are not rotated
            if (e % 9 != 4) h_tab[(size_t)(1 + GROUPS) * NEXP + e] = expert(e % 7 == 2 ? kinds : kind, e / 7 % 4);
        }
        tab.up(h_tab.data(), h_tab.size());
    }
    // n experts, alone in their table, share all the pairs of T tokens equally: they leave n items of one size, and the grids bounded by n have none to spare, or nearly
    void few(int n, int T) {
        const size_t at = (size_t)(2 + GROUPS) * NEXP;
        auto expert = [&](int j) { return (j * 37 + 5) % NEXP; };
        std::fill_n(h_tab.begin() + at, NEXP, ncx::ExpDesc{});
        for (int j = 0; j < n; ++j) h_tab[at + (size_t)expert(j)] = h_tab[(size_t)expert(j)];
        h_few.resize((size_t)T * TOPK);
        for (size_t p = 0; p < h_few.size(); ++p) h_few[p] = expert((int)(p % (size_t)n));  // n >= 10: ten different experts for each token
        tab.up(&h_tab[at], NEXP, at);
    }
    const ncx::ExpDesc* host_table(Table t, int group = 0) const { return &h_tab[(size_t)(t == ALL ? 0 : t == A_FIFTH ? 1 + group : t == EVERY_FORMAT ? 1 + GROUPS : 2 + GROUPS) * NEXP]; }
    const ncx::ExpDesc* table(Table t, int group = 0) const { return tab.at((size_t)(host_table(t, group) - h_tab.data())); }
    int present(const ncx::ExpDesc* t) const {  // experts of a table on the card, as prefill_super() counts them: never fewer than 1
        const ncx::ExpDesc* const h = &h_tab[(size_t)(t - tab.at())];
        return std::max(1, (int)std::count_if(h, h + NEXP, [](const ncx::ExpDesc& d) { return d.base != nullptr; }));
    }
    // list: null for every pair of the T tokens. grouped = false: the FP32 kernels that take the pairs one by one. True when the RDNA3 kernels ran
    bool launch(const Data& d, bool r3, const ncx::ExpDesc* t, const int32_t* list, int np, int T, bool grouped = true) const {
        ncx::r3_switch.experts = r3;
        ncx::set_grouped_prefill(grouped);
        ncx::set_grouped_i8(1);
        ncx::set_expert_rows(T);
        ncx::ExpertScratch s;
        s.h = s.a = h.at();
        s.y = y.at();
        s.aq = aq.at();
        s.as = as.at();
        ncx::launch_expert_prep(z.bf(), T, s, d.st);
        const unsigned before = ncx::r3_switch.experts_runs;
        ncx::launch_expert_pairs(t, ids.at(), list, np, TOPK, CLAMP, e8p.at(), s, d.st, r3 && list == nullptr ? present(t) : 0);  // with a list, as the pool of forward(): not known
        return ncx::r3_switch.experts_runs != before;
    }
};
static void experts_case(Data& d, Experts& x, int T, Experts::Table which, bool some, int n = 0) {  // some: a list with two pairs of three, in any order, as the pool of the engine gives. n: for FEW
    begin(EXPERTS, txt("%d tokens, %s%s", T, which == Experts::FEW ? txt("%d experts for all", n).c_str() : which == Experts::EVERY_FORMAT ? "every format" : "a fifth of the experts",
                       some ? ", list of pairs" : ""));
    if (which == Experts::FEW) x.few(n, T);
    const std::vector<int32_t>& chosen = which == Experts::FEW ? x.h_few : x.h_ids;
    x.ids.up(chosen.data(), std::min(chosen.size(), (size_t)T * TOPK));
    const size_t all = (size_t)T * TOPK, cells = all * LAT;
    const ncx::ExpDesc* const t = x.host_table(which, 1);
    std::vector<int32_t> list;
    for (size_t p = 0; p < all; ++p) if (!some || d.rng.below(3)) list.push_back((int32_t)p);
    for (size_t i = list.size(); some && i > 1; --i) std::swap(list[i - 1], list[(size_t)d.rng.below((int)i)]);
    std::vector<uint8_t> on(all, 0);  // the pairs that must be computed
    for (int32_t p : list) on[(size_t)p] = t[chosen[(size_t)p]].base != nullptr;
    size_t spill[2] = {}, stray = 0;
    bool ran = false;
    auto run = [&](bool r3, const std::vector<int32_t>* only) {
        x.y.arm(cells);
        x.aq.arm(all * IDIM);
        x.as.arm(all * (IDIM / 128));
        x.h.arm(all * IDIM);
        const std::vector<int32_t>& l = only ? *only : list;
        if (some || only) x.pairs.up(l.data(), l.size());
        ran = x.launch(d, r3, x.table(which, 1), some || only ? x.pairs.at() : nullptr, (int)l.size(), T, only == nullptr);
        sync("experts");
        spill[r3] += x.h.edges(all * IDIM) + x.aq.edges(all * IDIM) + x.as.edges(all * (IDIM / 128));
        return x.y.down(cells, spill[r3]);
    };
    const std::vector<float> b = run(true, nullptr);
    if (T == d.tmax) ++rep.full[EXPERTS][ran];
    if (!ran) return end_absent();
    const std::vector<float> a = run(false, nullptr);
    const bool same = same_bits(b, run(true, nullptr));
    std::vector<int32_t> few;  // against FP32: 32 pairs from one end of the lot to the other
    for (size_t i = 0; i < 32; ++i) {
        size_t p = i * (all - 1) / 31;
        while (p < all && !on[p]) ++p;
        if (p < all && (few.empty() || few.back() < (int32_t)p)) few.push_back((int32_t)p);
    }
    const std::vector<float> r = run(false, &few);

    size_t apart = 0;
    for (size_t p = 0; p < all; ++p)
        for (size_t i = p * LAT; i < (p + 1) * LAT; ++i) {
            uint32_t u;
            std::memcpy(&u, &b[i], 4);
            if (on[p]) apart += std::memcmp(&a[i], &b[i], 4) != 0 || !std::isfinite(b[i]);
            else stray += u != 0xffffffffu;
        }
    Gap g[2];
    for (int32_t p : few)
        for (size_t i = (size_t)p * LAT; i < ((size_t)p + 1) * LAT; ++i) { g[0].add(a[i], r[i], 1, false); g[1].add(b[i], r[i], 1, false); }
    std::vector<std::string> faults;
    if (apart) faults.push_back(txt("%zu values differ from the shipped kernel", apart));
    if (!(g[1].rms() <= LIMIT_EXPERTS && g[1].sr > 0)) faults.push_back("too far from the 32-bit result");
    if (stray) faults.push_back(txt("%zu values written for absent experts", stray));
    if (spill[1]) faults.push_back(txt("%zu bytes changed outside the result", spill[1]));
    if (!same) faults.push_back("two runs give different results");
    end_checked(faults, (faults.empty() ? "same bits as the shipped kernel, " : "") + ("gap with the 32-bit result " + num(100 * g[1].rms()) + " % (limit " + num(100 * LIMIT_EXPERTS, 0) + " %)"),
                txt(", \"tokens\": %d, \"pairs\": %zu, \"different_values\": %zu, \"absent_experts_written\": %zu, \"outside\": %zu", T, list.size(), apart, stray, spill[1]) +
                    ", \"rms_shipped\": " + js(g[0].rms()) + ", \"rms_new\": " + js(g[1].rms()));
}

struct IqExperts {  // the routed experts of one MoE layer of a GGUF IQ* file, one format for each matrix, through the calls of Engine::r3iq_layer()
    static constexpr int FIRST = 31, FORMATS = 7, IQ3_XXS = 36, IQ3_S = 37;  // ncx_codec.cuh: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S
    static constexpr int BLOCK[FORMATS] = {50, 56, 66, 74, 82, 98, 110};      // bytes of 256 weights
    static constexpr int CHUNKS = 4;                                          // of a super-batch, at most
    static const char* name(int code) {
        static const char* const n[FORMATS] = {"IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"};
        return n[code - FIRST];
    }
    struct Sub { int first, n; };
    int kinds, group, staged;                // different experts; experts converted at a time; staging groups, which bring half of the experts
    int c1 = 0, c2 = 0;                      // formats of the two matrices
    std::vector<int> present;                // experts that the tokens ask for
    std::vector<int32_t> h_ids, h_place;
    std::vector<Sub> subs;
    std::vector<std::vector<int>> parts;     // experts of each launch of the shipped kernels: residents, then the staging groups
    std::vector<ncx::ExpDesc> h_tab, h_list;
    std::vector<int2> h_ranges;
    Buf<uint8_t> weights, conv;              // conv: converted experts, then the INT8 latents
    Buf<uint16_t> z;
    Buf<int32_t> ids, place, order;
    Buf<ncx::ExpDesc> tab, list;             // tab: all the experts, then each part alone
    Buf<int4> items;
    Buf<int2> ranges;
    Buf<float> wts, h, y, as, acc;
    Buf<int8_t> aq;

    static size_t bytes(int code) { return (size_t)LAT * IDIM / 256 * BLOCK[code - FIRST]; }
    static constexpr size_t ROOM = (2 * (size_t)LAT * IDIM / 256 * 110 + 64 + 255) & ~(size_t)255;
    static void fill(int code, uint8_t* p, Rng& r) {  // one matrix: random bits behind FP16 scales of 2^-11 to 2^-10, for outputs of about 1
        const size_t n = bytes(code), block = (size_t)BLOCK[code - FIRST];
        for (size_t i = 0; i < n; i += 8) { const uint64_t u = r.next(); std::memcpy(p + i, &u, std::min<size_t>(8, n - i)); }
        for (uint8_t* b = p; b < p + n; b += block) {
            if (code != FIRST + 1) b[1] = (uint8_t)(0x10 | (b[1] & 3));
            else { b[53] &= 0x3f; b[55] = (uint8_t)(0x10 | (b[55] & 15)); }  // IQ1_M: the scale lies in the high bits of the last four 16-bit words
        }
    }
    explicit IqExperts(Data& d)
        : kinds(d.small ? 5 : 61), group(d.small ? 5 : 64), staged(d.small ? 2 : 8), h_ids((size_t)d.tmax * TOPK), h_place(NEXP, 0), h_tab((size_t)(2 + staged) * NEXP), h_ranges((size_t)CHUNKS * 3 * ncx::R3Q_SUBS),
          weights((size_t)kinds * ROOM), conv((size_t)group * ncx::R3Q_EXPERT + (size_t)d.tmax * ncx::R3Q_ZQ), z(normals((size_t)d.tmax * LAT, 1, d.rng)), ids(h_ids.size()), place(NEXP), order(h_ids.size()),
          tab(h_tab.size()), list(NEXP), items((size_t)CHUNKS * ncx::r3q_items(d.tmax * TOPK)), ranges(h_ranges.size()), wts(h_ids.size()), h(h_ids.size() * IDIM), y(h_ids.size() * LAT),
          as(h_ids.size() * (IDIM / 128)), acc((size_t)d.tmax * LAT), aq(h_ids.size() * IDIM) {
        const int used = d.small ? 24 : NEXP;  // with a popularity in 1 / (rank + flat), as in Experts
        const double flat = d.small ? 1 : 20;
        auto expert = [](int rank) { return (rank * 197 + 31) % NEXP; };
        for (int i = 0; i < used; ++i) present.push_back(expert(i));
        for (size_t t = 0; t < h_ids.size(); t += TOPK)
            for (int i = 0; i < TOPK; ++i) {
                int32_t* const row = &h_ids[t];
                do row[i] = expert((int)(flat * (std::pow(used / flat + 1, d.rng.below(1 << 20) * 0x1p-20) - 1)));
                while (std::find(row, row + i, row[i]) != row + i);
            }
        ids.up(h_ids.data(), h_ids.size());
        std::vector<float> w(h_ids.size());
        for (float& v : w) v = (float)(1 + d.rng.below(1000)) * 1e-3f;
        wts.up(w.data(), w.size());
        const std::vector<uint16_t> zero(LAT, 0);
        z.up(zero.data(), 128, 3 * LAT + 256);  // a block of zeros, then a token of zeros: the scale of the INT8 values is 0
        z.up(zero.data(), LAT, 5 * LAT);
        parts.resize(1 + staged);
        for (int i = 0; i < used; ++i) parts[i % 2 ? (size_t)(1 + i / 2 % staged) : 0].push_back(present[(size_t)i]);
        for (const std::vector<int>& p : parts)
            for (int i = 0; i < (int)p.size(); i += group) {
                const Sub sub{(int)h_list.size(), std::min(group, (int)p.size() - i)};
                for (int j = 0; j < sub.n; ++j) {
                    h_place[(size_t)p[(size_t)(i + j)]] = (int32_t)subs.size() << 8 | j;
                    h_list.push_back(ncx::ExpDesc{weights.at((size_t)(p[(size_t)(i + j)] % kinds) * ROOM), 0, 0, 0, 0});
                }
                subs.push_back(sub);
            }
        place.up(h_place.data(), h_place.size());
    }
    void formats(Data& d, int a, int b) {
        c1 = a;
        c2 = b;
        std::vector<uint8_t> w(ROOM);
        const uint32_t w2off = (uint32_t)((bytes(a) + 63) & ~(size_t)63);
        for (int k = 0; k < kinds; ++k) {
            fill(a, w.data(), d.rng);
            fill(b, w.data() + w2off, d.rng);
            weights.up(w.data(), w.size(), (size_t)k * ROOM);
        }
        std::fill(h_tab.begin(), h_tab.end(), ncx::ExpDesc{});
        for (size_t p = 0; p < parts.size(); ++p)
            for (int e : parts[p]) h_tab[(size_t)e] = h_tab[(p + 1) * NEXP + (size_t)e] = ncx::ExpDesc{weights.at((size_t)(e % kinds) * ROOM), w2off, (uint8_t)a, (uint8_t)b, 0};
        for (ncx::ExpDesc& x : h_list) x = ncx::ExpDesc{x.base, w2off, (uint8_t)a, (uint8_t)b, 0};
        tab.up(h_tab.data(), h_tab.size());
        list.up(h_list.data(), h_list.size());
    }
    // split: a launch for each part, as prefill_super() without ncx_r3_iq.cuh. The whole is done `times` times, like the chunks of a long read
    void shipped(const Data& d, int T, bool split, int times = 1) const {
        ncx::set_gguf_iq_experts(true);
        ncx::set_gguf_iq_layer_codes(c1, c2);
        ncx::set_grouped_prefill(true);
        ncx::set_expert_rows(T);
        ncx::ExpertScratch s;
        s.h = s.a = h.at();
        s.y = y.at();
        s.aq = aq.at();
        s.as = as.at();
        ncx::launch_expert_prep(z.bf(), T, s, d.st);
        for (int i = 0; i < times; ++i)
            for (int p = split ? 1 : 0, end = split ? (int)parts.size() : 0; p <= end; ++p) {
                const ncx::ExpDesc* t = tab.at((size_t)p * NEXP);
                ncx::launch_expert_pairs(t, ids.at(), nullptr, T * TOPK, TOPK, CLAMP, nullptr, s, d.st);
                ncx::launch_expert_combine_accum(t, ids.at(), y.at(), wts.at(), T, TOPK, acc.at(), p <= 1, d.st);
            }
        ncx::set_gguf_iq_experts(false);
    }
    bool fresh(const Data& d, int T, int C, int times = 1) {  // false: not on this card
        ncx::r3_switch.iq = 1;
        if (!ncx::r3q_on()) return false;
        const int S = (T + C - 1) / C, per = ncx::r3q_items(C * TOPK), rows = 3 * ncx::R3Q_SUBS;
        int8_t* const zq = reinterpret_cast<int8_t*>(conv.at((size_t)group * ncx::R3Q_EXPERT));
        ncx::launch_r3q_lists(ids.at(), place.at(), C * TOPK, T * TOPK, (int)subs.size(), order.at(), items.at(), ranges.at(), d.st);
        ok(cudaMemsetAsync(acc.at(), 0, (size_t)T * LAT * sizeof(float), d.st), "preparation");
        ncx::launch_r3q_latents(z.bf(), T, zq, d.st);
        ok(cudaMemcpy(h_ranges.data(), ranges.at(), (size_t)S * rows * sizeof(int2), cudaMemcpyDeviceToHost), "copy from the card");
        for (int s = 0; s < (int)subs.size(); ++s) {
            ncx::launch_r3q_convert(list.at((size_t)subs[(size_t)s].first), subs[(size_t)s].n, c1, c2, conv.at(), d.st);
            for (int c = 0; c < S * times; ++c) {
                const int2* const range = &h_ranges[(size_t)(c % S) * rows + 3 * (size_t)s];
                const size_t off = (size_t)(c % S) * C, p = off * TOPK;
                if (range[0].y + range[1].y + range[2].y == 0) continue;
                ncx::launch_r3q_pairs(conv.at(), c1, c2, items.at((size_t)(c % S) * per), range, order.at(p), zq + off * ncx::R3Q_ZQ, TOPK, CLAMP, aq.at(p * IDIM), as.at(p * (IDIM / 128)), y.at(p * LAT), d.st);
                ncx::launch_r3q_combine(place.at(), s, ids.at(p), y.at(p * LAT), wts.at(p), std::min(C, T - (int)off), acc.at(off * LAT), d.st);
            }
        }
        return true;
    }
};
static void iq_case(Data& d, IqExperts& x, int T, int C, int a, int b) {
    begin(EXPERTS_IQ, txt("%d tokens, %s then %s%s", T, IqExperts::name(a), IqExperts::name(b), C < T ? txt(", chunks of %d", C).c_str() : ""));
    x.formats(d, a, b);
    const size_t pairs = (size_t)T * TOPK;
    struct Out { std::vector<float> y, acc; };
    size_t spill[2] = {};
    bool ran = false;
    auto run = [&](bool r3) {
        x.y.arm(pairs * LAT);
        x.acc.arm((size_t)T * LAT);
        x.aq.arm(pairs * IDIM);
        x.as.arm(pairs * (IDIM / 128));
        x.order.arm(pairs);
        x.conv.arm((size_t)x.group * ncx::R3Q_EXPERT + (size_t)T * ncx::R3Q_ZQ);
        if (r3) ran = x.fresh(d, T, C);
        else x.shipped(d, T, false);
        sync("experts");
        spill[r3] += x.aq.edges(pairs * IDIM) + x.as.edges(pairs * (IDIM / 128)) + x.order.edges(pairs) + x.conv.edges((size_t)x.group * ncx::R3Q_EXPERT + (size_t)T * ncx::R3Q_ZQ);
        Out o;
        o.y = x.y.down(pairs * LAT, spill[r3]);
        o.acc = x.acc.down((size_t)T * LAT, spill[r3]);
        return o;
    };
    const Out n = run(true);
    if (T == d.tmax) ++rep.full[EXPERTS_IQ][ran];
    if (!ran) return end_absent();
    const Out o = run(false), again = run(true);
    size_t apart = 0, zeros = 0;
    for (size_t i = 0; i < n.y.size(); ++i) { apart += std::memcmp(&n.y[i], &o.y[i], 4) != 0 || !std::isfinite(n.y[i]); zeros += n.y[i] == 0; }
    double top = 0, gap = 0;
    for (size_t i = 0; i < n.acc.size(); ++i) { top = std::max(top, std::fabs((double)o.acc[i])); gap = std::max(gap, std::fabs((double)n.acc[i] - o.acc[i])); }
    gap = std::isfinite(gap) && top > 0 ? gap / top : INFINITY;
    std::vector<std::string> faults;
    if (apart) faults.push_back(txt("%zu values differ from the shipped kernel", apart));
    if (zeros > n.y.size() / 4) faults.push_back("the outputs are zeros");
    if (!(gap < 1e-6)) faults.push_back("the experts of a token are not added up right");
    if (spill[1]) faults.push_back(txt("%zu bytes changed outside the result", spill[1]));
    if (!(same_bits(n.y, again.y) && same_bits(n.acc, again.acc))) faults.push_back("two runs give different results");
    end_checked(faults, (faults.empty() ? "same bits as the shipped kernel, " : "") + ("gap of the sums " + num(gap)),
                txt(", \"tokens\": %d, \"different_values\": %zu, \"outside\": %zu", T, apart, spill[1]) + ", \"gap_sums\": " + js(gap));
}

static void correctness(Data& d) {
    std::printf("\nRESULTS: new kernel, shipped kernel and exact result of the processor, on random data.\n"
                "\"error\": distance to the exact result, in roundings of a 32-bit number. Under the limit it has no effect on the answers of the model.\n");
    struct Shape { int pos, T; };
    struct Pick { Kind kind; int pos, T; };
    const int end = d.ctx;
    for (const Shape& s : d.small ? std::vector<Shape>{{0, 9}, {0, 16}, {5, 37}, {2100, 1}, {2110, 40}, {end - 33, 33}}
                                  : std::vector<Shape>{{0, 9}, {0, 16}, {5, 37}, {2048, 128}, {12286, 500}, {30001, 1}, {61407, 65}, {120000, 33}, {end - 32, 32}})
        scores_case(d, s.pos, s.T);
    for (const Pick& p : d.small ? std::vector<Pick>{{SPREAD, 2030, 40}, {TIES, 2030, 40}, {SPREAD, 0, 9}, {TIES, 4001, 17}, {NEGATIVE, 4001, 17}, {EQUAL, end - 17, 17}}
                                 : std::vector<Pick>{{SPREAD, 2020, 64}, {TIES, 2020, 64}, {SPREAD, 0, 100}, {SPREAD, 12345, 37}, {TIES, 12345, 320}, {NEGATIVE, 40000, 48}, {EQUAL, 61001, 33}, {SPREAD, end - 32, 32}, {TIES, end - 32, 32}})
        selection_case(d, p.kind, p.pos, p.T);
    for (const Shape& s : d.small ? std::vector<Shape>{{0, 9}, {5, 37}} : std::vector<Shape>{{0, 9}, {5, 37}, {1048, 1000}})
        attention_case(d, txt("%d tokens at position %d, all the keys", s.T, s.pos), s.pos, s.T, nullptr);
    for (const Shape& s : d.small ? std::vector<Shape>{{2100, 17}} : std::vector<Shape>{{2100, 37}, {30001, 100}}) attention_lists_case(d, s.pos, s.T);
    for (int e : d.small ? std::vector<int>{2070, end} : std::vector<int>{4096, 30720, 122880, end}) lot_case(d, e - d.tmax, d.tmax);
    recurrence_cases(d);
    {
        const Gate g(d);
        for (int T : d.small ? std::vector<int>{9, 40} : std::vector<int>{9, 16, 37, 500, 4096}) gate_case(d, g, T);
    }
    {
        Experts x(d);
        if (!d.small) experts_case(d, x, 33, Experts::EVERY_FORMAT, false);
        experts_case(d, x, d.small ? 33 : 500, Experts::EVERY_FORMAT, true);
        experts_case(d, x, d.tmax, Experts::EVERY_FORMAT, false);
        experts_case(d, x, d.tmax, Experts::A_FIFTH, false);
        for (const auto& [n, T] : {std::pair{32, 32}, {16, 32}, {10, 36}, {10, 109}})  // 10, 20, 36 and 109 pairs for each expert: items of the three sizes, then of 64 and 45
            if (T <= d.tmax) experts_case(d, x, T, Experts::FEW, false, n);
    }
    IqExperts x(d);
    for (int f = 0; f < IqExperts::FORMATS; ++f) iq_case(d, x, d.tmax, d.tmax, IqExperts::FIRST + f, IqExperts::FIRST + (f + 1) % IqExperts::FORMATS);  // every format in both matrices
    iq_case(d, x, d.small ? 37 : 3001, d.small ? 17 : 1024, IqExperts::IQ3_S, IqExperts::IQ3_XXS);  // three chunks, the last one shorter
}

// ---- speed ----

struct Laps {
    std::vector<double> s;  // seconds per call
    int calls = 1;          // per sample
    double median() const { std::vector<double> v = s; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
};
// Every variant in turn, several times: heat and clock changes then weigh on all of them alike. Host clock around a drained card: HIP events return 0 or absurd times with some
// Windows drivers. A sample is short, so that the desktop stays fluid.
static std::vector<Laps> race(bool small, const std::vector<std::function<void()>>& variants, const std::function<void()>& prepare) {
    std::vector<Laps> laps(variants.size());
    auto lap = [&](size_t i) {
        if (prepare) { prepare(); sync("timing"); }
        const double t = now_s();
        for (int c = 0; c < laps[i].calls; ++c) variants[i]();
        sync("timing");
        return (now_s() - t) / laps[i].calls;
    };
    for (size_t i = 0; i < variants.size() && !small; ++i) {  // an idle card runs at a low clock: 50 ms of work first, which also tell how many calls make a sample of 20 ms
        const double t = now_s();
        double one;
        do one = lap(i); while (now_s() - t < 0.05);
        laps[i].calls = (int)std::clamp(std::ceil(0.02 / one), 1.0, 16.0);
    }
    const double t = now_s();
    for (int r = 0; r < (small ? 1 : 7) && (r < 3 || now_s() - t < 6); ++r)
        for (size_t i = 0; i < variants.size(); ++i) laps[i].s.push_back(lap(i));
    return laps;
}

struct Speed { double us[2] = {}; bool r3 = false; };  // microseconds per token, all layers: shipped, new. r3: the new one is the RDNA3 kernel
struct Extra { const char *key, *text; };                // a variant that is timed but stays out of the table: JSON name, printed name
// variants: shipped, new, then one for each `extra`. The second one tells through `r3` whether the RDNA3 kernel took part.
static Speed measure(const Data& d, Step step, int end, const bool& r3, const std::vector<std::function<void()>>& variants, const std::function<void()>& prepare = nullptr,
                     const std::vector<Extra>& extra = {}, int chunks = 1) {  // chunks: of tmax tokens, in one call of a variant
    auto who = [&](size_t i) { return i == 0 ? "shipped" : i == 1 ? "new" : extra[i - 2].key; };
    std::printf("  %s %s: ", pad(INFO[step].name, 18).c_str(), (end ? txt("%d tokens up to position %d", d.tmax, end) : txt("%d tokens", d.tmax * chunks)).c_str());
    refused = ncx::r3_switch.refused;
    const std::vector<Laps> laps = race(d.small, variants, prepare);
    if (ncx::r3_switch.refused != refused) {
        ++rep.bad[step];
        std::printf("ERROR: the card refused to launch the new kernel; ");
    }
    ++rep.full[step][r3];
    const double k = 1e6 * INFO[step].layers / ((double)d.tmax * chunks);
    const Speed s{{laps[0].median() * k, laps[1].median() * k}, r3};
    std::string j = txt("%s\n {\"step\": \"%s\", \"end\": %d, \"tokens\": %d, \"layers\": %d, \"new_kernel\": %s", rep.speed.empty() ? "" : ",", INFO[step].key, end, d.tmax * chunks, INFO[step].layers, r3 ? "true" : "false");
    for (size_t i = 0; i < laps.size(); ++i) {
        j += txt(", \"%s_us\": %.4g, \"%s_samples\": [", who(i), laps[i].median() * k, who(i));
        for (size_t c = 0; c < laps[i].s.size(); ++c) j += txt(c ? ", %.4g" : "%.4g", laps[i].s[c] * k);
        j += "]";
    }
    rep.speed += j + "}";
    const bool slower = s.us[1] > s.us[0];
    if (r3) std::printf("%s -> %s us per token, %s times %s\n", num(s.us[0]).c_str(), num(s.us[1]).c_str(), num(slower ? s.us[1] / s.us[0] : s.us[0] / s.us[1]).c_str(), slower ? "slower" : "faster");
    else std::printf("%s us per token, no new kernel\n", num(s.us[0]).c_str());
    for (size_t i = 0; i < extra.size(); ++i) std::printf("  %s %s: %s us per token\n", pad("", 18).c_str(), extra[i].text, num(laps[i + 2].median() * k).c_str());
    rep.save(false);
    return s;
}

static void speed(Data& d) {
    std::printf("\nSPEED: both kernels in turn, median of up to 7 samples, for all the layers of the model\n");
    const int T = d.tmax;
    const std::vector<int> ends = d.small ? std::vector<int>{2070, d.ctx} : std::vector<int>{4096, 30720, 61440, 122880};
    std::vector<std::array<Speed, STEPS>> table(ends.size());
    {   // the selection is timed alone: whatever its stride, it must read plausible scores
        const std::vector<uint16_t> r = normals(std::max(d.elems_old, d.elems_new), 1, d.rng);
        std::vector<float> s(r.size());
        for (size_t i = 0; i < s.size(); ++i) s[i] = bf2f_host(r[i]) * (1 + (float)(i & 0xffff) * 0x1p-22f);
        d.scores->up(s.data(), s.size());
    }
    d.mq.up(d.hmq.data(), d.hmq.size());
    for (size_t e = 0; e < ends.size(); ++e) {
        const int pos = ends[e] - T;
        bool ran[2], old[2], att = false;
        table[e][SCORES] = measure(d, SCORES, ends[e], ran[SCORES], {[&] { run_tiles(d, false, pos, T, true, false, old); }, [&] { run_tiles(d, true, pos, T, true, false, ran); }});
        table[e][SELECTION] = measure(d, SELECTION, ends[e], ran[SELECTION], {[&] { run_tiles(d, false, pos, T, false, true, old); }, [&] { run_tiles(d, true, pos, T, false, true, ran); }});
        run_tiles(d, false, pos, T, true, true, old);
        table[e][ATTENTION] = measure(d, ATTENTION, ends[e], att, {[&] { run_attention(d, false, true, pos, T); }, [&] { att = run_attention(d, true, true, pos, T); }});
    }
    {
        const Gdp g(d, T);
        table[0][RECURRENCE] = measure(d, RECURRENCE, 0, true, {[&] { g.launch(d, 2, T); }, [&] { g.launch(d, 0, T); }, [&] { g.launch(d, 1, T); }}, [&] { g.refill(0, T); },
                                       {{"token_by_token", "same result, token by token"}});
    }
    {
        const Gate g(d);
        bool ran = false;
        table[0][GATE] = measure(d, GATE, 0, ran, {[&] { g.launch(d, false, T); }, [&] { ran = g.launch(d, true, T); }});
    }
    {   // as prefill_super() does while the experts do not all fit in VRAM: several launches per layer, each with every pair and a part of the experts
        const Experts x(d);
        bool ran = true;  // by every launch
        auto lot = [&](bool r3, bool split) {
            for (int g = 0; g < (split ? Experts::GROUPS : 1); ++g)
                if (!x.launch(d, r3, x.table(split ? Experts::A_FIFTH : Experts::ALL, g), nullptr, T * TOPK, T) && r3) ran = false;
        };
        table[0][EXPERTS] = measure(d, EXPERTS, 0, ran, {[&] { lot(false, true); }, [&] { lot(true, true); }, [&] { lot(false, false); }, [&] { lot(true, false); }}, nullptr,
                                    {{"shipped_one_launch", "all the experts in VRAM, shipped kernel"}, {"new_one_launch", "all the experts in VRAM, new kernel"}});
    }
    {   // the most common formats of the IQ3_S file on a 24 GB card: 256 experts in VRAM, then 8 groups that arrive one after the other. They are converted once for all the chunks of a read
        IqExperts x(d);
        x.formats(d, IqExperts::IQ3_S, IqExperts::IQ3_XXS);
        bool ran = true;
        for (int chunks : {1, 8})
            table[0][EXPERTS_IQ] = measure(d, EXPERTS_IQ, 0, ran, {[&] { x.shipped(d, T, true, chunks); }, [&] { ran = x.fresh(d, T, T, chunks); }}, nullptr, {}, chunks);
    }
    std::printf("\nTIME PER TOKEN in microseconds, shipped kernel -> new kernel\n%s", pad("  reading up to position", 34).c_str());
    for (int e : ends) std::printf("%s", pad(std::to_string(e), 18).c_str());
    std::vector<std::array<std::array<double, 2>, 2>> total(ends.size());  // Strata pack, then IQ* file
    bool star = false;
    for (int s = 0; s < STEPS; ++s) {
        std::printf("\n%s", pad(txt("  %s (%d layers)", INFO[s].name, INFO[s].layers), 34).c_str());
        for (size_t e = 0; e < ends.size(); ++e) {
            const Speed& v = table[s < RECURRENCE ? e : 0][s];  // the recurrence, the gate and the experts cost the same at every position
            for (int i = 0; i < 2; ++i) {
                if (s != EXPERTS_IQ) total[e][0][i] += v.us[i];
                if (s != EXPERTS) total[e][1][i] += v.us[i];
            }
            star |= !v.r3;
            std::printf("%s", pad(num(v.us[0]) + " -> " + num(v.us[1]) + (v.r3 ? "" : " *"), 18).c_str());
        }
    }
    rep.tail = ",\n\"totals\": [";
    for (int file = 0; file < 2; ++file) {
        std::printf("\n%s", pad(file ? "  Total, GGUF IQ* file" : "  Total, Strata pack", 34).c_str());
        for (size_t e = 0; e < ends.size(); ++e) {
            const std::array<double, 2>& t = total[e][(size_t)file];
            std::printf("%s", pad(num(t[0]) + " -> " + num(t[1]), 18).c_str());
            rep.tail += txt("%s{\"file\": \"%s\", \"end\": %d, \"shipped_us\": %.4g, \"new_us\": %.4g}", file || e ? ", " : "", file ? "iq" : "strata", ends[e], t[0], t[1]);
        }
    }
    rep.tail += "]";
    std::printf("\n");
    if (star) std::printf("  * no new kernel: the shipped one ran twice.\n");
    std::printf("  %.0f us per token, everything included, make 3000 tokens per second. The rest of the reading (dense matrices, transfers) is not measured here.\n", TARGET_US);
}

}  // namespace ht

static int cmd_hiptest(int argc, char** argv) {
    using namespace ht;
    setvbuf(stdout, nullptr, _IONBF, 0);  // a lost device kills the process: keep every line already printed
#if defined(_WIN32)
    static const UINT code_page = GetConsoleOutputCP();
    SetConsoleOutputCP(CP_UTF8);
    std::atexit([] { SetConsoleOutputCP(code_page); });
#endif
    bool exact = true, fast = true, small = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--exact") fast = false;
        else if (a == "--speed") exact = false;
        else if (a == "--small") small = true;
        else if (a == "--json" && i + 1 < argc) rep.path = argv[++i];
        else {
            std::printf("Unknown or incomplete option: %s\nUsage: strata-nemochonk hiptest [--exact | --speed] [--json file] [--small]\n", a.c_str());
            return 2;
        }
    }
    if (!exact && !fast) exact = fast = true;
    if (!rep.path.empty() && !std::ofstream(rep.path, std::ios::binary)) { std::printf("Cannot write %s\n", rep.path.c_str()); return 2; }
    const double t0 = now_s();
    std::printf("TEST OF THE RDNA3 PREFILL KERNELS, without a model, in a few minutes. Run nothing else on the card meanwhile.\n");
    rep.head = "\n\"program\": \"strata-nemochonk hiptest\", \"version\": " + js(std::string(NCX_VERSION));

    int count = 0, dev = 0;
    cudaDeviceProp prop{};
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1 || cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess)
        stop(2, "NOTHING TO TEST. No usable AMD card on this machine.");
    size_t free_b = 0, total_b = 0;
    int driver = 0;
    (void)cudaMemGetInfo(&free_b, &total_b);
    (void)cudaDriverGetVersion(&driver);
    std::printf("Card: %s (%s), %s GiB of VRAM free out of %s\n", prop.name, prop.gcnArchName, num(free_b / 1073741824.0).c_str(), num(total_b / 1073741824.0).c_str());
    rep.head += ",\n\"card\": " + js(std::string(prop.name)) + ", \"chip\": " + js(std::string(prop.gcnArchName)) +
                txt(", \"hip_driver\": %d, \"vram_free_gib\": %.2f,\n\"options\": {\"exact\": %s, \"speed\": %s, \"small\": %s}", driver, free_b / 1073741824.0, exact ? "true" : "false",
                    fast ? "true" : "false", small ? "true" : "false");
    if (!strata::kernels::hip_unsloth::gcn_is_gfx11_wmma(prop.gcnArchName)) stop(2, "NOTHING TO TEST. These kernels are for the Radeon RX 7000 (gfx11 chips).");
    if (free_b != 0 && free_b < NEED_VRAM)  // Windows would lend system memory instead of refusing: the timings would be wrong
        stop(2, "TEST NOT STARTED. It needs " + num(NEED_VRAM / 1073741824.0, 0) + " GiB of free VRAM: close the other programs and try again.");
    {
        Data d(small);
        if (exact) correctness(d);
        if (fast) speed(d);
    }
    ncx::r3_switch = ncx::R3Switch{};

    int bad = 0, good = 0, tested = 0;
    std::string missing, undo, keys;
    for (int s = 0; s < STEPS; ++s) {
        bad += rep.bad[s];
        good += rep.good[s];
        tested += rep.available(s);
        if (!rep.available(s)) { missing += (missing.empty() ? "" : ", ") + std::string(INFO[s].name); keys += (keys.empty() ? "" : ", ") + js(std::string(INFO[s].key)); }
        if (rep.bad[s]) undo += (undo.empty() ? "" : " and ") + std::string(INFO[s].undo);
    }
    const int code = bad ? 1 : tested ? 0 : 2;
    std::string v;
    if (bad) v = txt("ERROR. %d case(s) out of %d failed: do not use this program as it is. The shipped kernels come back with ", bad, bad + good) + undo + ".";
    else if (!tested) v = "NOTHING TO TEST. No new kernel is available here.";
    else {
        v = !exact ? std::string("SPEED MEASURED. The results were not checked (option --speed).") : txt("%s. %d cases passed.", missing.empty() ? "ALL GOOD" : "NO ERROR", good);
        if (!missing.empty()) v += " No new kernel at the real size, the shipped one stays in use for: " + missing + ".";
    }
    std::printf("\nVERDICT: %s\nTime: %.0f s.%s\n", v.c_str(), now_s() - t0, rep.path.empty() ? "" : (" All the numbers: " + rep.path).c_str());
    rep.tail += ",\n\"not_available\": [" + keys + "],\n\"verdict\": " + js(v) + txt(",\n\"code\": %d, \"seconds\": %.1f", code, now_s() - t0);
    rep.save(true);
    return code;
}
#endif

// ncx_c2_trunk_test.cu - checks and timings of the trunk products for writing (ncx_c2_trunk.cu) on the real matrices of a GGUF file,
// against the former products (k_gemv_iq_q8 of ncx_iq_trunk.cuh, BF16 for the matrices kept decoded: what the engine runs with
// NCX_C2_TRUNK=0) and the sums in double.  CMake target of the same name.
//
//   ncx_c2_trunk_test <model.gguf> [checks] [speed] [token] [launch] [--rows 1,2,4,8] [--layers N] [--made-up IQ2_S]
//
//   checks  against the former kernel and against the sums in double; the same bits for 1 to 8 rows, in launches and in captured
//           graphs (other shapes of kernels), for the products of several matrices and for the residual write; the rounding of the
//           activations and the layout of Q6_K bit for bit.  On the matrices of the file, then on made-up ones of every format the
//           products take, whatever the file holds: K from 256 to 12,288, multiples of 512 or not, and, for the formats that
//           may, matrices that stand 2 bytes after a multiple of 4; they end where the mapped memory ends, so a read beyond them is a CUDA error; then batches of 1 to
//           6 matrices of any formats, and those of the layers of the file
//   speed   every shape and format of the trunk, former and new products, in plain launches and in captured graphs.  The real matrix
//           is repeated in a buffer larger than the L2 of the card and the products walk it
//   token   every product of the trunk for one pass, layer after layer, on the matrices of the file
//   launch  what an empty launch costs
//   none of these words: all four.  --rows: rows per pass in speed and token (1); --layers: the first N layers in token (all);
//   --made-up: checks of the made-up matrices alone, every line printed for the format named
//
// Pass: every check says "ok", the last line is "ALL CHECKS PASS", exit code 0 ("DIFFERENT" and 1: a check failed or the model cannot be
// read, 2: wrong argument or CUDA error).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include <cublas_v2.h>
#include <cuda.h>  // types only, see DRIVER
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "nc_kernels.cuh"
#include "nc_pdl.cuh"
#include "ncx_c2_trunk.hpp"
#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"

using bf16 = __nv_bfloat16;
using namespace strata::nemochonk;  // the kernels of nc_kernels.cuh
namespace c2 = ncx::c2;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } } while (0)

static constexpr float CLAMP = 16.0f;  // of the engine (ncx_main.cu)
static constexpr int H = 3072, ROW = 18528;
static std::string g_made_up;  // --made-up

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static float bf(const bf16& v) { return __bfloat162float(v); }

__global__ void k_nothing(int) {}

// Finished on return: cudaMemcpy from pageable memory and cudaMemset may return before the card is done, and the kernels run on a
// stream that does not wait for them
static void to_card(void* d, const void* h, size_t bytes) {
    CK(cudaMemcpy(d, h, bytes, cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());
}
static void fill_card(void* d, int v, size_t bytes) {
    CK(cudaDeviceSynchronize());
    CK(cudaMemset(d, v, bytes));
    CK(cudaDeviceSynchronize());
}

// Memory of the card with nothing mapped around it: a product that reads beyond the end of a matrix standing there stops on an illegal access, where it would
// silently read what follows in memory from cudaMalloc.  The driver's functions come through the runtime: nothing more to link
#define DRIVER(f, ...) do { \
        static void* p_ = nullptr; \
        if (!p_) CK(cudaGetDriverEntryPoint(#f, &p_, cudaEnableDefault)); \
        const CUresult e_ = p_ ? reinterpret_cast<decltype(&f)>(p_)(__VA_ARGS__) : CUDA_ERROR_NOT_FOUND; \
        if (e_ != CUDA_SUCCESS) { std::fprintf(stderr, "CUDA driver error %d in %s\n", (int)e_, #f); std::exit(2); } \
    } while (0)
struct Guarded {
    CUdeviceptr va = 0;           // the addresses reserved: 16 steps free, those that are mapped, 16 steps free
    size_t step = 0, size = 0;
    CUmemGenericAllocationHandle h{};
    uint8_t* end() const { return reinterpret_cast<uint8_t*>(va + 16 * step + size); }
};
static Guarded guarded(size_t bytes) {
    Guarded g;
    CUmemAllocationProp pr{};
    pr.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    pr.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    pr.location.id = 0;
    CUmemAccessDesc rw{};
    rw.location = pr.location;
    rw.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    DRIVER(cuMemGetAllocationGranularity, &g.step, &pr, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    g.size = (bytes + g.step - 1) / g.step * g.step;
    DRIVER(cuMemAddressReserve, &g.va, g.size + 32 * g.step, 0, 0, 0);
    DRIVER(cuMemCreate, &g.h, g.size, &pr, 0);
    DRIVER(cuMemMap, g.va + 16 * g.step, g.size, 0, g.h, 0);
    DRIVER(cuMemSetAccess, g.va + 16 * g.step, g.size, &rw, 1);
    return g;
}
static void release(const Guarded& g) {
    DRIVER(cuMemUnmap, g.va + 16 * g.step, g.size);
    DRIVER(cuMemRelease, g.h);
    DRIVER(cuMemAddressFree, g.va, g.size + 32 * g.step);
}

// ------------------------------------------------------------------------------------------------ the matrices
struct M {
    std::string name, role;
    int layer = -1, code = 0, N = 0, K = 0;
    size_t bytes = 0;            // GGUF
    const uint8_t* gg = nullptr; // on the card, GGUF order
    c2::Mat m;                   // on the card, layout of the new products
    const bf16* dec = nullptr;   // on the card, decoded: the former path keeps these as BF16 (latents, k and v of the DSA layers, indexer)
    Guarded guard;               // made-up matrices: where the one of the new products stands
};
static std::vector<M> g_all;
static std::map<std::string, int> g_by_name;
static cudaStream_t g_st;
static cublasHandle_t g_cb;
static int g_bad = 0;

static const M* get(const std::string& n) { auto it = g_by_name.find(n); return it == g_by_name.end() ? nullptr : &g_all[(size_t)it->second]; }
static const M* lay(int l, const char* s) { return get("layers." + std::to_string(l) + "." + s); }

static bool load(ncx::Pack& pk, bool with_former) {
    static const char* const roles[] = {
        "attention.wq", "attention.wk", "attention.wv", "attention.wgate", "attention.wdecay", "attention.wbeta", "attention.wo", "attention.indexer.wk",
        "attention.indexer.wq_b", "ffn.ffn.w1", "ffn.ffn.w2", "shared_experts.w1", "shared_experts.w2", "routed_expert_down_proj", "routed_expert_up_proj", "output"};
    size_t up = 0, extra = 0;
    for (auto& t : pk.tensors) {
        std::string role = t.name;
        int layer = -1;
        if (role.rfind("layers.", 0) == 0) {
            layer = std::atoi(role.c_str() + 7);
            role = role.substr(role.find('.', 7) + 1);
        }
        const size_t dot = role.rfind(".weight");
        if (dot == std::string::npos || dot + 7 != role.size()) continue;
        role.resize(dot);
        if (std::find_if(std::begin(roles), std::end(roles), [&](const char* r) { return role == r; }) == std::end(roles)) continue;
        if (!c2::trunk_supported(t.code, t.rows(), t.cols())) { std::printf("  %s: code %d, %lld x %lld: not for these products, skipped\n", t.name.c_str(), t.code, (long long)t.rows(), (long long)t.cols()); continue; }
        M m;
        m.name = t.name; m.role = role; m.layer = layer; m.code = t.code; m.N = (int)t.rows(); m.K = (int)t.cols(); m.bytes = (size_t)t.bytes;
        uint8_t* d = nullptr;
        CK(cudaMalloc(&d, m.bytes));
        to_card(d, pk.ptr(t), m.bytes);
        up += m.bytes;
        m.gg = d;
        m.m.layout = c2::layout_for(m.code);
        m.m.N = m.N;
        m.m.K = m.K;
        m.m.raw = d;
        if (m.m.layout != m.code) {
            uint8_t* r = nullptr;
            const size_t rb = c2::layout_bytes(m.m.layout, m.N, m.K);
            CK(cudaMalloc(&r, rb));
            c2::launch_relayout(m.code, d, r, m.N, m.K, g_st);
            CK(cudaStreamSynchronize(g_st));
            m.m.raw = r;
            extra += rb;
        }
        const bool as_bf16 = role == "routed_expert_down_proj" || role == "routed_expert_up_proj" || role == "attention.indexer.wk" || role == "attention.indexer.wq_b" ||
                             ((role == "attention.wk" || role == "attention.wv") && m.N == 256);
        if (m.code == ncx::C_BF16) {
            m.dec = reinterpret_cast<const bf16*>(d);  // the matrix itself
        } else if (with_former && as_bf16) {
            bf16* b = nullptr;
            CK(cudaMalloc(&b, (size_t)m.N * m.K * 2));
            ncx::launch_decode_bf16(m.code, d, m.N, m.K, false, nullptr, b, g_st);
            CK(cudaStreamSynchronize(g_st));
            m.dec = b;
            extra += (size_t)m.N * m.K * 2;
        }
        g_by_name[role == "output" ? "output" : "layers." + std::to_string(layer) + "." + role] = (int)g_all.size();
        g_all.push_back(m);
    }
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    std::printf("%zu matrices of the trunk, %.3f GB on the card, %.3f GB of second copies for the comparison, %.2f GiB free\n", g_all.size(), up / 1e9, extra / 1e9, fr / 1073741824.0);
    return !g_all.empty();
}
// one matrix of each role, format and shape
static std::vector<const M*> distinct() {
    std::vector<const M*> v;
    std::map<std::string, bool> seen;
    for (auto& m : g_all) {
        const std::string k = m.role + " " + std::to_string(m.code) + " " + std::to_string(m.N) + "x" + std::to_string(m.K);
        if (!seen[k]) { seen[k] = true; v.push_back(&m); }
    }
    return v;
}
static const char* fmt(int code) {
    switch (code) {
        case ncx::C_IQ1_S: return "IQ1_S";
        case ncx::C_IQ1_M: return "IQ1_M";
        case ncx::C_IQ2_XXS: return "IQ2_XXS";
        case ncx::C_IQ2_XS: return "IQ2_XS";
        case ncx::C_IQ2_S: return "IQ2_S";
        case ncx::C_IQ3_XXS: return "IQ3_XXS";
        case ncx::C_IQ3_S: return "IQ3_S";
        case ncx::C_IQ4_XS: return "IQ4_XS";
        case ncx::C_Q4_K: return "Q4_K";
        case ncx::C_Q5_K: return "Q5_K";
        case ncx::C_Q6_K: return "Q6_K";
        case ncx::C_Q8_0: return "Q8_0";
        case ncx::C_BF16: return "BF16";
        default: return "?";
    }
}
static bool relu2_role(const M& m) { return m.role == "ffn.ffn.w2" || m.role == "shared_experts.w2"; }

struct Graph {
    cudaGraphExec_t e = nullptr;
    explicit Graph(const std::function<void()>& f) {
        cudaGraph_t g = nullptr;
        CK(cudaStreamBeginCapture(g_st, cudaStreamCaptureModeThreadLocal));
        f();
        CK(cudaStreamEndCapture(g_st, &g));
        CK(cudaGraphInstantiate(&e, g, 0));
        CK(cudaGraphDestroy(g));
    }
    ~Graph() {
        cudaDeviceSynchronize();
        cudaGraphExecDestroy(e);
    }
    void go() const { CK(cudaGraphLaunch(e, g_st)); }
};

// ------------------------------------------------------------------------------------------------ checks
static std::string g_title;     // of the matrix being checked
static bool g_quiet = false;    // print the title and the checks only when something is wrong
static void verdict(const char* what, bool ok, const char* detail = "") {
    if (!ok) ++g_bad;
    if (g_quiet && !ok) std::printf("  %s\n", g_title.c_str());
    if (!g_quiet || !ok) std::printf("    %-66s %s%s\n", what, ok ? "ok" : "DIFFERENT", detail);
}
struct Diff { double rel, worst; size_t n; };
template <class A, class B>
static Diff diff(const std::vector<A>& a, const std::vector<B>& b, size_t n) {
    double d2 = 0, r2 = 0, w = 0;
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) {
        const double x = (double)a[i], y = (double)b[i];
        d2 += (x - y) * (x - y);
        r2 += y * y;
        w = std::max(w, std::fabs(x - y));
        c += x != y;
    }
    const double rms = std::sqrt(r2 / (double)n);
    return {r2 > 0 ? std::sqrt(d2 / r2) : std::sqrt(d2), rms > 0 ? w / rms : w, c};
}
template <class T>
static std::vector<T> fetch(const T* d, size_t n) {
    std::vector<T> v(n);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(v.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
static std::vector<float> widen(const std::vector<bf16>& b) {
    std::vector<float> v(b.size());
    for (size_t i = 0; i < b.size(); ++i) v[i] = bf(b[i]);
    return v;
}
static std::vector<bf16> narrow(const std::vector<float>& f) {
    std::vector<bf16> v(f.size());
    for (size_t i = 0; i < f.size(); ++i) v[i] = __float2bfloat16(f[i]);
    return v;
}
// A number for the bits of a result: two builds that print the same one gave the same values
template <class T>
static unsigned long long bits_of(const std::vector<T>& v) {
    unsigned long long h = 14695981039346656037ull;
    for (size_t i = 0; i < v.size() * sizeof(T); ++i) h = (h ^ reinterpret_cast<const uint8_t*>(v.data())[i]) * 1099511628211ull;
    return h;
}
template <class T>
static size_t bits_differ(const T* a, const T* b, size_t n) {
    size_t c = 0;
    for (size_t i = 0; i < n; ++i) c += std::memcmp(a + i, b + i, sizeof(T)) != 0;
    return c;
}
// BF16 values of two kernels that add in another order: how many differ, and by more than one step of BF16 (beside 0: more than 2e-6 of the rms)
struct Flips { size_t n = 0, far = 0; };
static Flips flips(const std::vector<bf16>& a, const std::vector<bf16>& b) {
    double r2 = 0;
    for (auto& v : b) r2 += (double)bf(v) * bf(v);
    const double noise = 2e-6 * std::sqrt(r2 / (double)b.size());
    Flips f;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = bf(a[i]), y = bf(b[i]), top = std::max(std::fabs(x), std::fabs(y));
        if (x == y) continue;
        ++f.n;
        f.far += !(std::fabs(x - y) <= std::max(noise, std::ldexp(1.0, std::ilogb(top) - 7)));  // NaN counts
    }
    return f;
}

// activations like those of a pass: normal values, another scale per row, a few large ones, one group of 32 zeros
static std::vector<bf16> activations(int rows, int K, uint32_t seed) {
    std::vector<bf16> x((size_t)rows * K);
    uint64_t s = seed * 7919ull + 17;
    auto uni = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (double)((s >> 33) + 1) / 2147483649.0; };
    for (int m = 0; m < rows; ++m) {
        const double scale = 0.4 + 0.35 * m;
        for (int k = 0; k < K; ++k) {
            double v = scale * std::sqrt(-2.0 * std::log(uni())) * std::cos(6.283185307179586 * uni());
            if ((k * 31 + m) % 977 == 0) v *= 12.0;
            if (k / 32 == 5 + m) v = 0.0;
            x[(size_t)m * K + k] = __float2bfloat16((float)v);
        }
    }
    return x;
}

// ---- made-up matrices: every bit of the codes drawn, so that all the entries of the tables are met, and scales of the usual size
static std::vector<uint8_t> made_up(int code, int N, int K, uint32_t seed) {
    std::vector<uint8_t> v(c2::layout_bytes(code, N, K));
    uint64_t s = seed * 104729ull + 71;
    auto draw = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (uint32_t)(s >> 32); };
    for (auto& b : v) b = (uint8_t)(draw() >> 11);
    auto half = [&](size_t at) {  // +-2^-13 to 2^-8
        const uint32_t h = (draw() & 0x83FFu) | ((2u + draw() % 5u) << 10);
        v[at] = (uint8_t)h;
        v[at + 1] = (uint8_t)(h >> 8);
    };
    if (code == ncx::C_BF16) {
        for (size_t i = 0; i < v.size(); i += 2) {
            const uint32_t h = (draw() & 0x807Fu) | ((117u + draw() % 8u) << 7);
            v[i] = (uint8_t)h;
            v[i + 1] = (uint8_t)(h >> 8);
        }
        return v;
    }
    const size_t sb = c2::layout_bytes(code, 1, 256);
    for (size_t p = 0; p < v.size(); p += sb) {
        if (code == ncx::C_IQ1_M) v[p + 55] = (uint8_t)((v[p + 55] & 0x8Fu) | 0x10u);  // the high digit of the shared scale
        else if (code == ncx::C_Q6_K) half(p + 208);
        else if (code == ncx::C_Q8_0) { for (int g = 0; g < 8; ++g) half(p + 34 * g); }
        else half(p);
        if (code == ncx::C_Q4_K || code == ncx::C_Q5_K) half(p + 2);
    }
    return v;
}
// Formats that may stand at any even address; the others keep the alignment ncx_c2_trunk.hpp asks for
static bool any_even_address(int code) {
    for (int c : {ncx::C_IQ1_M, ncx::C_IQ2_XXS, ncx::C_IQ3_XXS, ncx::C_IQ4_XS, ncx::C_Q4_K, ncx::C_Q5_K, ncx::C_Q6_K}) if (code == c) return false;
    return true;
}
static M on_card(const std::string& role, int code, int N, int K, const uint8_t* bytes, int shift = 0) {
    M m;
    m.name = "made up"; m.role = role; m.code = code; m.N = N; m.K = K;
    m.bytes = c2::layout_bytes(code, N, K);
    uint8_t* d = nullptr;  // for the former kernel
    CK(cudaMalloc(&d, m.bytes));
    to_card(d, bytes, m.bytes);
    m.gg = d;
    m.m.layout = c2::layout_for(code);
    m.m.N = N;
    m.m.K = K;
    const size_t n = c2::layout_bytes(m.m.layout, N, K);
    m.guard = guarded(n + shift);
    uint8_t* r = m.guard.end() - shift - n;
    c2::launch_relayout(code, d, r, N, K, g_st);
    CK(cudaStreamSynchronize(g_st));
    m.m.raw = r;
    return m;
}
static void release(M& m) {
    CK(cudaDeviceSynchronize());
    release(m.guard);
    CK(cudaFree(const_cast<uint8_t*>(m.gg)));
}

constexpr int MR = 8, NEX = 2048;  // rows of activations, rows of each matrix compared with the sums in double
struct Bufs {
    bf16 *x, *yb, *extra;
    float *xf, *yf, *w, *streams, *par;
    size_t nw;                     // values w holds
    c2::Quant q;
};
static double g_worst_old = 0, g_worst_exact = 0;

// What the former kernel can answer: float for these formats, BF16 only for the other IQ ones (its float output does nothing, without a word), and
// nothing for IQ1_S, which the engine packs again as another format
static bool former_f32(int code) { return code == ncx::C_IQ3_S || code == ncx::C_IQ4_XS || code == ncx::C_Q4_K || code == ncx::C_Q5_K || code == ncx::C_Q6_K || code == ncx::C_Q8_0 || code == ncx::C_BF16; }

static void check(const M& m, const Bufs& b) {
    const bool plain = m.code == ncx::C_BF16;  // activations not rounded
    const size_t ny = (size_t)MR * m.N;
    char s[200];
    std::snprintf(s, sizeof s, "%-26s %-7s %6d x %5d   (%s)", m.role.c_str(), fmt(m.code), m.N, m.K, m.name.c_str());
    g_title = s;
    if (!g_quiet) std::printf("  %s\n", s);
    const std::vector<bf16> x = activations(MR, m.K, 3u + (uint32_t)m.N);
    const std::vector<float> xf = widen(x);
    to_card(b.x, x.data(), x.size() * 2);
    to_card(b.xf, xf.data(), xf.size() * 4);

    // the rounding of the activations
    c2::launch_quant(c2::Act(b.x), MR, m.K, b.q, g_st);
    const std::vector<int8_t> qc = fetch(b.q.q, (size_t)MR * m.K);
    const std::vector<float2> qs = fetch(b.q.s, (size_t)MR * m.K / 32);
    size_t bad_q = 0;
    std::vector<double> xq(x.size());  // the activations the kernels work with
    for (size_t g = 0; g < qs.size(); ++g) {
        float am = 0;
        for (int k = 0; k < 32; ++k) am = std::max(am, std::fabs(xf[g * 32 + k]));
        const float d = am > 0 ? am * (1.0f / 127.0f) : 0.f, inv = am > 0 ? 127.0f / am : 0.f;
        int sum = 0;
        for (int k = 0; k < 32; ++k) {
            const int q = (int)std::max(-127.0f, std::min(127.0f, std::nearbyintf(xf[g * 32 + k] * inv)));
            sum += q;
            bad_q += q != qc[g * 32 + k];
            xq[g * 32 + k] = plain ? (double)xf[g * 32 + k] : (double)d * q;
        }
        bad_q += qs[g].x != d || qs[g].y != d * (float)sum;
    }
    verdict("rounding of the activations: the codes and scales computed on the host", bad_q == 0);

    // the new product, one row at a time, float output
    fill_card(b.yf, 0xFF, ny * 4);
    for (int r = 0; r < MR; ++r) c2::launch_lin(m.m, c2::Act(b.x + (size_t)r * m.K), 1, b.yf + (size_t)r * m.N, g_st);
    const std::vector<float> one = fetch(b.yf, ny);
    const std::vector<bf16> want = narrow(one);
    // the former kernel, one row at a time
    std::vector<float> old_f;
    if (former_f32(m.code)) {
        fill_card(b.yf, 0xFF, ny * 4);
        for (int r = 0; r < MR; ++r) {
            if (plain) nc_bf16_linear_f32(g_cb, b.x + (size_t)r * m.K, reinterpret_cast<const bf16*>(m.gg), b.yf + (size_t)r * m.N, 1, m.N, m.K, g_st);
            else ncx::launch_gemv_iq_f32(m.code, m.gg, b.x + (size_t)r * m.K, 1, m.N, m.K, b.yf + (size_t)r * m.N, g_st);
        }
        old_f = fetch(b.yf, ny);
        const Diff a = diff(one, old_f, ny);
        g_worst_old = std::max(g_worst_old, a.rel);
        std::snprintf(s, sizeof s, "   relative %.2e, worst value %.2e of the rms", a.rel, a.worst);
        verdict("against the former kernel (float, below 1e-6)", a.rel < 1e-6, s);
    }

    // the same bits for 2 to 8 rows together
    bool same = true;
    for (int mm = 2; mm <= MR; ++mm) {
        fill_card(b.yf, 0xFF, ny * 4);
        c2::launch_lin(m.m, c2::Act(b.x), mm, b.yf, g_st);
        const std::vector<float> v = fetch(b.yf, ny);
        const size_t c = bits_differ(v.data(), one.data(), (size_t)mm * m.N);
        size_t past = 0;
        for (size_t i = (size_t)mm * m.N; i < ny; ++i) past += std::memcmp(&v[i], "\xFF\xFF\xFF\xFF", 4) != 0;
        if (c || past) { same = false; std::printf("    %d rows together: %zu values differ, %zu written past the last row\n", mm, c, past); }
    }
    std::snprintf(s, sizeof s, "   bits %016llx", bits_of(one));
    verdict("the same bits for 1 row and for 2 to 8 rows together", same, s);
    same = true;
    for (int mm = 1; mm <= MR; ++mm) {  // captured: the activations are rounded by a kernel of their own more often
        Graph g([&] { c2::launch_lin(m.m, c2::Act(b.x), mm, b.yf, g_st); });
        fill_card(b.yf, 0xFF, ny * 4);
        g.go();
        const std::vector<float> v = fetch(b.yf, (size_t)mm * m.N);
        const size_t c = bits_differ(v.data(), one.data(), v.size());
        if (c) { same = false; std::printf("    %d rows together in a graph: %zu values differ\n", mm, c); }
    }
    for (int mm : {1, 2, 3, MR}) {
        c2::Act pre(b.q);
        if (plain) pre.x = b.x;
        fill_card(b.yf, 0xFF, ny * 4);
        c2::launch_lin(m.m, pre, mm, b.yf, g_st);
        const std::vector<float> v = fetch(b.yf, (size_t)mm * m.N);
        const size_t c = bits_differ(v.data(), one.data(), v.size());
        if (c) { same = false; std::printf("    %d rows, activations rounded before: %zu values differ\n", mm, c); }
    }
    verdict("the same bits in captured graphs, and with activations rounded before", same);
    // BF16 output, float input
    same = true;
    for (int mm : {1, 2, 4, MR}) {
        fill_card(b.yb, 0xFF, ny * 2);
        c2::launch_lin(m.m, c2::Act(b.xf), mm, b.yb, g_st);
        const std::vector<bf16> yb = fetch(b.yb, (size_t)mm * m.N);
        same = same && bits_differ(yb.data(), want.data(), yb.size()) == 0;
    }
    verdict("BF16 output from float activations: the same bits", same);
    if (!plain && m.code != ncx::C_IQ1_S) {  // the BF16 output of the former kernel: how many roundings fall on the other side, and by how much
        fill_card(b.yb, 0xFF, ny * 2);
        for (int r = 0; r < MR; ++r) ncx::launch_gemv_iq_bf16(m.code, m.gg, b.x + (size_t)r * m.K, 1, m.N, m.K, false, CLAMP, b.yb + (size_t)r * m.N, g_st);
        const std::vector<bf16> ob = fetch(b.yb, ny);
        const Flips a = flips(want, ob);
        std::snprintf(s, sizeof s, "   %zu of %zu values differ", a.n, ny);
        verdict("against the former kernel (BF16: one step at most, 1 value in 200)", a.far == 0 && a.n * 200 <= ny, s);
    }

    // sums in double on the first rows: with the rounded activations (what the kernels compute) and with the activations themselves
    const int nx = (int)std::min<size_t>(std::min(m.N, NEX), b.nw / m.K);
    std::vector<float> w;
    if (plain) w = widen(fetch(reinterpret_cast<const bf16*>(m.m.raw), (size_t)nx * m.K));
    else {
        ncx::launch_decode_f32(m.code, m.gg, nx, m.K, false, nullptr, b.w, g_st);
        w = fetch(b.w, (size_t)nx * m.K);
    }
    auto exact = [&](const std::vector<double>& a, const std::vector<float>& got_all, std::vector<double>& ex, std::vector<float>& got) {
        ex.resize((size_t)MR * nx);
        got.resize(ex.size());
        for (int r = 0; r < MR; ++r)
            for (int n = 0; n < nx; ++n) {
                const float* wr = w.data() + (size_t)n * m.K;
                const double* ar = a.data() + (size_t)r * m.K;
                double q = 0;
                for (int k = 0; k < m.K; ++k) q += (double)wr[k] * ar[k];
                ex[(size_t)r * nx + n] = q;
                got[(size_t)r * nx + n] = got_all[(size_t)r * m.N + n];
            }
    };
    std::vector<double> ex;
    std::vector<float> got;
    exact(xq, one, ex, got);
    const Diff q = diff(got, ex, got.size());
    g_worst_exact = std::max(g_worst_exact, q.rel);
    std::snprintf(s, sizeof s, "   relative %.2e", q.rel);
    verdict(plain ? "against the sums in double (below 1e-6)" : "against the sums in double, rounded activations (below 1e-6)", q.rel < 1e-6, s);
    if (!plain && !g_quiet) {
        exact(std::vector<double>(xf.begin(), xf.end()), one, ex, got);
        std::printf("    against the sums in double, activations not rounded: relative %.2e (rounding of the activations to int8)\n", diff(got, ex, got.size()).rel);
    }

    if (relu2_role(m) || m.layer < 0) {
        fill_card(b.yf, 0xFF, ny * 4);
        for (int r = 0; r < MR; ++r) c2::launch_lin(m.m, c2::Act(b.x + (size_t)r * m.K, true, CLAMP), 1, b.yf + (size_t)r * m.N, g_st);
        const std::vector<float> r1 = fetch(b.yf, ny);
        const std::vector<bf16> rw = narrow(r1);
        same = true;
        for (int mm : {2, 4, MR}) {
            c2::launch_lin(m.m, c2::Act(b.xf, true, CLAMP), mm, b.yb, g_st);
            const std::vector<bf16> v = fetch(b.yb, (size_t)mm * m.N);
            same = same && bits_differ(v.data(), rw.data(), v.size()) == 0;
        }
        std::snprintf(s, sizeof s, "   bits %016llx", bits_of(r1));
        verdict("relu^2 first: the same bits for 1 row and for 2, 4 and 8 rows together", same, s);
        // the same product, the activations squared on the host: tanh is not the same to the last bit there
        std::vector<float> a2(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) { const float c = CLAMP * std::tanh(xf[i] / CLAMP), r = c > 0 ? c : 0; a2[i] = r * r; }
        std::vector<double> aq(a2.begin(), a2.end());
        if (!plain)
            for (size_t g = 0; g < aq.size(); g += 32) {
                float am = 0;
                for (int k = 0; k < 32; ++k) am = std::max(am, a2[g + k]);
                const float d = am > 0 ? am * (1.0f / 127.0f) : 0.f, inv = am > 0 ? 127.0f / am : 0.f;
                for (int k = 0; k < 32; ++k) aq[g + k] = (double)d * std::max(-127.0f, std::min(127.0f, std::nearbyintf(a2[g + k] * inv)));
            }
        exact(aq, r1, ex, got);
        const Diff d = diff(got, ex, got.size());
        std::snprintf(s, sizeof s, "   relative %.2e", d.rel);
        verdict("relu^2 first: against the sums in double (below 2e-3)", d.rel < 2e-3, s);  // a value of tanh one bit away may move a rounding by one
        if (!plain && m.code != ncx::C_IQ1_S) {
            fill_card(b.yb, 0xFF, ny * 2);
            for (int r = 0; r < MR; ++r) ncx::launch_gemv_iq_bf16(m.code, m.gg, b.x + (size_t)r * m.K, 1, m.N, m.K, true, CLAMP, b.yb + (size_t)r * m.N, g_st);
            const std::vector<bf16> ro = fetch(b.yb, ny);
            const Diff o = diff(widen(rw), widen(ro), ny);
            std::snprintf(s, sizeof s, "   relative %.2e, %zu of %zu values differ", o.rel, o.n, ny);
            verdict("relu^2 first: against the former kernel (BF16, below 2e-3)", o.rel < 2e-3 && o.n * 200 <= ny, s);
        }
    }
    if (m.N == H) {  // products that end on the wide streams
        const std::vector<bf16> e2 = activations(MR, H, 99);
        to_card(b.extra, e2.data(), e2.size() * 2);
        std::vector<float> s0((size_t)MR * 3 * H);
        for (size_t i = 0; i < s0.size(); ++i) s0[i] = bf(e2[i % e2.size()]) * (1.0f + 0.001f * (float)(i % 1013));
        bool ok = true;
        for (int mm : {1, 2, 3, 4, 8})
            for (int with : {0, 1}) {
                to_card(b.streams, s0.data(), s0.size() * 4);
                c2::launch_lin(m.m, c2::Act(b.x), mm, b.yb, g_st);
                nc_wide_write(b.streams, with ? b.extra : b.yb, with ? b.yb : nullptr, b.par, b.par + 3, 0.1f, mm, H, 3, g_st, true);
                const std::vector<float> sep = fetch(b.streams, (size_t)mm * 3 * H);
                to_card(b.streams, s0.data(), s0.size() * 4);
                c2::Residual rs;
                rs.streams = b.streams; rs.wp = b.par; rs.rp = b.par + 3; rs.extra = with ? b.extra : nullptr;
                c2::launch_lin_residual(m.m, c2::Act(b.x), mm, rs, g_st);
                const std::vector<float> tog = fetch(b.streams, (size_t)mm * 3 * H);
                ok = ok && bits_differ(sep.data(), tog.data(), tog.size()) == 0;
            }
        verdict("residual write in the same launch: the bits of nc_wide_write", ok);
    }
    if (plain) {
        const size_t n = std::min<size_t>(m.bytes, (size_t)64 << 20);
        verdict("the layout of BF16 holds the bytes of the file", std::memcmp(fetch(m.m.raw, n).data(), fetch(m.gg, n).data(), n) == 0);
    }
    if (m.code == ncx::C_Q6_K && (size_t)m.N * m.K <= b.nw) {
        const size_t n = (size_t)m.N * m.K;
        ncx::launch_decode_bf16(m.code, m.gg, m.N, m.K, false, nullptr, reinterpret_cast<bf16*>(b.w), g_st);
        const std::vector<bf16> d0 = fetch(reinterpret_cast<bf16*>(b.w), n);
        c2::launch_layout_decode_bf16(m.m.raw, m.N, m.K, reinterpret_cast<bf16*>(b.w), g_st);
        const std::vector<bf16> d1 = fetch(reinterpret_cast<bf16*>(b.w), n);
        verdict("the layout decodes to the bits of launch_decode_bf16", bits_differ(d0.data(), d1.data(), n) == 0);
        // the same matrix in GGUF order: another order of summation, so other last bits
        c2::Mat gg = m.m;
        gg.layout = m.code;
        gg.raw = m.gg;
        for (int r = 0; r < MR; ++r) c2::launch_lin(gg, c2::Act(b.x + (size_t)r * m.K), 1, b.yf + (size_t)r * m.N, g_st);
        const std::vector<float> g1 = fetch(b.yf, ny);
        same = true;
        for (int mm = 2; mm <= MR; ++mm) {
            c2::launch_lin(gg, c2::Act(b.x), mm, b.yf, g_st);
            const std::vector<float> v = fetch(b.yf, (size_t)mm * m.N);
            same = same && bits_differ(v.data(), g1.data(), v.size()) == 0;
        }
        const Diff dg = diff(g1, old_f, ny);
        std::snprintf(s, sizeof s, "   relative %.2e", dg.rel);
        verdict("GGUF order: against the former kernel, the same bits for 1 to 8 rows", same && dg.rel < 1e-6, s);
    }
    std::fflush(stdout);
}

// Several matrices in one launch, 1 to 8 rows, launched and captured: the bits of the separate products, and nothing written beside them.
// side: the outputs side by side in one row of ld values (the inputs of a GDP layer), otherwise one after the other
static bool check_many(const std::vector<c2::Mat>& w, const Bufs& b, bool side, bool gdp = false) {
    const int n = (int)w.size(), K = w[0].K;
    const std::vector<bf16> x = activations(MR, K, 41);
    to_card(b.x, x.data(), x.size() * 2);
    int total = 0;
    for (auto& m : w) total += m.N;
    std::vector<bf16> sep((size_t)MR * total);  // [row][matrix after matrix]
    int col = 0;
    for (auto& m : w) {
        c2::launch_lin(m, c2::Act(b.x), MR, b.yb, g_st);
        const std::vector<bf16> v = fetch(b.yb, (size_t)MR * m.N);
        for (int r = 0; r < MR; ++r) std::memcpy(sep.data() + (size_t)r * total + col, v.data() + (size_t)r * m.N, (size_t)m.N * 2);
        col += m.N;
    }
    c2::launch_quant(c2::Act(b.x), MR, K, b.q, g_st);
    bool ok = true;
    for (int mm = 1; mm <= MR; ++mm)
        for (int mode = 0; mode < 3; ++mode) {  // launched, captured, activations rounded before
            bf16* y[c2::MANY_MAX];
            int ld[c2::MANY_MAX];
            col = 0;
            for (int i = 0; i < n; ++i) {
                y[i] = side ? b.yb + col : b.yb + (size_t)col * mm;
                ld[i] = side ? total : w[i].N;
                col += w[i].N;
            }
            c2::Act a(b.x);
            if (mode == 2) a.rounded = b.q;
            auto go = [&] {
                if (gdp && mode < 2) c2::launch_gdp_inputs(w.data(), b.x, mm, b.yb, g_st);
                else c2::launch_lin_many(w.data(), y, ld, n, a, mm, g_st);
            };
            fill_card(b.yb, 0xFF, (size_t)(MR + 1) * total * 2);
            std::vector<bf16> v;
            if (mode == 1) {
                Graph g(go);
                fill_card(b.yb, 0xFF, (size_t)(MR + 1) * total * 2);
                g.go();
                v = fetch(b.yb, (size_t)(mm + 1) * total);
            } else {
                go();
                v = fetch(b.yb, (size_t)(mm + 1) * total);
            }
            size_t bad = 0;
            col = 0;
            for (int i = 0; i < n; ++i) {
                for (int r = 0; r < mm; ++r) bad += bits_differ(v.data() + (y[i] - b.yb) + (size_t)r * ld[i], sep.data() + (size_t)r * total + col, (size_t)w[i].N);
                col += w[i].N;
            }
            for (size_t i = (size_t)mm * total; i < v.size(); ++i) bad += std::memcmp(&v[i], "\xFF\xFF", 2) != 0;
            if (bad) { ok = false; std::printf("    %d rows, %s: %zu values differ\n", mm, mode == 0 ? "launched" : mode == 1 ? "captured" : "rounded before", bad); }
        }
    return ok;
}

static void checks() {
    std::printf("\n== checks (8 rows of activations; relative: L2 norm of the difference over the L2 norm of the reference) ==\n");
    const auto list = distinct();
    size_t max_n = ROW;
    Bufs b;
    b.nw = (size_t)NEX * 12288;
    for (auto* m : list) max_n = std::max(max_n, (size_t)m->N);
    CK(cudaMalloc(&b.x, (size_t)MR * 12288 * 2));
    CK(cudaMalloc(&b.xf, (size_t)MR * 12288 * 4));
    CK(cudaMalloc(&b.yb, (size_t)(MR + 1) * std::max<size_t>(max_n, 65536) * 2));
    CK(cudaMalloc(&b.yf, (size_t)MR * max_n * 4));
    CK(cudaMalloc(&b.w, b.nw * 4));
    CK(cudaMalloc(&b.streams, (size_t)MR * 3 * H * 4));
    CK(cudaMalloc(&b.extra, (size_t)MR * H * 2));
    CK(cudaMalloc(&b.par, 6 * 4));
    CK(cudaMalloc(&b.q.q, (size_t)MR * 12288));
    CK(cudaMalloc(&b.q.s, (size_t)MR * 12288 / 32 * sizeof(float2)));
    const float par[6] = {0.93f, 1.07f, 0.41f, 0.991f, 0.87f, 1.0f};  // write factors, retention factors
    to_card(b.par, par, sizeof par);

    if (g_made_up.empty()) {
        std::printf(" -- the matrices of the file: one of each role, format and shape\n");
        for (const M* m : list) check(*m, b);
    }

    std::printf(" -- made-up matrices, every code drawn at random\n");
    static const int codes[] = {ncx::C_IQ1_S, ncx::C_IQ1_M, ncx::C_IQ2_XXS, ncx::C_IQ2_XS, ncx::C_IQ2_S, ncx::C_IQ3_XXS, ncx::C_IQ3_S, ncx::C_IQ4_XS, ncx::C_BF16, ncx::C_Q4_K, ncx::C_Q5_K, ncx::C_Q6_K, ncx::C_Q8_0};
    static const int shapes[][2] = {{8, 256}, {40, 768}, {200, 1280}, {H, 1536}, {104, 2304}, {264, 3072}, {1000, 4096}, {200, 12288}};
    for (int code : codes)
        for (int shift : {0, 2}) {
            if (shift && !any_even_address(code)) continue;
            const int bad = g_bad;
            g_quiet = g_made_up != fmt(code);
            for (auto& sh : shapes) {
                M m = on_card(shift ? "made up, 2 bytes off" : "made up", code, sh[0], sh[1], made_up(code, sh[0], sh[1], (uint32_t)(code * 100 + sh[1])).data(), shift);
                check(m, b);
                release(m);
            }
            g_quiet = false;
            char s[120];
            std::snprintf(s, sizeof s, "%s, %zu shapes%s: every check above", fmt(code), std::size(shapes), shift ? ", 2 bytes after a multiple of 4" : "");
            std::printf("    %-66s %s\n", s, g_bad == bad ? "ok" : "DIFFERENT");
            std::fflush(stdout);
        }

    std::printf(" -- several matrices in one launch: the bits of the separate products, 1 to 8 rows, launched, captured, activations rounded before\n");
    for (int K : {768, 1280, 3072, 4096}) {  // six of this list, then six others ...
        std::vector<M> ms;
        std::vector<c2::Mat> all;
        for (int i = 0; i < (int)std::size(codes); ++i) {
            const int N = 8 * (3 + 17 * i % 40);
            ms.push_back(on_card("batch", codes[i], N, K, made_up(codes[i], N, K, (uint32_t)(7 * i + K)).data(), i % 2 && any_even_address(codes[i]) ? 2 : 0));
            all.push_back(ms.back().m);
            if (codes[i] == ncx::C_Q6_K) { c2::Mat gg = ms.back().m; gg.layout = codes[i]; gg.raw = ms.back().gg; all.push_back(gg); }
        }
        bool ok = true;
        for (size_t first = 0; first < all.size(); ++first) {
            std::vector<c2::Mat> w;
            for (size_t i = 0; i < 1 + (first + 5) % 6; ++i) w.push_back(all[(first + 5 * i) % all.size()]);
            ok = check_many(w, b, first % 2 != 0) && ok;
        }
        ok = check_many({all[0], all[2], all[3], all[4], all[5], all[6]}, b, true) && ok;  // the tables of six formats do not fit in one launch
        char s[120];
        std::snprintf(s, sizeof s, "%zu batches of 1 to 6 matrices, all formats, K = %d", all.size() + 1, K);
        verdict(s, ok);
        for (auto& m : ms) release(m);
    }
    std::map<std::string, bool> seen;
    for (int l = 0; l < 256; ++l) {
        const bool gdp = lay(l, "attention.wgate") != nullptr, dsa = !gdp && lay(l, "attention.wq") != nullptr;
        if (!gdp && !dsa) continue;
        std::vector<c2::Mat> w;
        std::string mix = gdp ? "GDP" : "DSA";
        bool all = true;
        for (const char* r : gdp ? std::vector<const char*>{"attention.wq", "attention.wk", "attention.wv", "attention.wgate", "attention.wdecay", "attention.wbeta"}
                                 : std::vector<const char*>{"attention.wq", "attention.wk", "attention.wv", "attention.indexer.wk", "attention.indexer.wq_b"}) {
            const M* m = lay(l, r);
            all = all && m;
            if (m) { w.push_back(m->m); mix += std::string(" ") + fmt(m->code); }
        }
        if (!all || seen[mix]) continue;
        seen[mix] = true;
        const bool ok = check_many(w, b, gdp, gdp && w.size() == 6);
        verdict(("inputs of layer " + std::to_string(l) + ": " + mix).c_str(), ok);
        std::fflush(stdout);
    }
    std::printf("  worst relative difference: %.2e with the former kernel, %.2e with the sums in double\n", g_worst_old, g_worst_exact);
    for (void* p : {(void*)b.x, (void*)b.xf, (void*)b.yb, (void*)b.yf, (void*)b.w, (void*)b.streams, (void*)b.extra, (void*)b.par, (void*)b.q.q, (void*)b.q.s}) CK(cudaFree(p));
}

// ------------------------------------------------------------------------------------------------ timings
static cudaEvent_t g_a, g_b;
static double timed(const std::function<void()>& f, int passes = 4) {  // microseconds on the card
    double best = 1e18;
    for (int i = 0; i < passes; ++i) {
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(g_a, g_st));
        f();
        CK(cudaEventRecord(g_b, g_st));
        CK(cudaEventSynchronize(g_b));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, g_a, g_b));
        best = std::min(best, 1000.0 * ms);
    }
    CK(cudaGetLastError());
    return best;
}

static void speed(const std::vector<int>& rows) {
    std::printf("\n== speed of each product (us per product and GB/s of weights read; launches: one after the other in a stream; graph: captured, dependent launches; 0: no former product) ==\n");
    size_t fr = 0, tot = 0;
    CK(cudaMemGetInfo(&fr, &tot));
    const size_t cap = std::min<size_t>((size_t)320 << 20, fr / 3 & ~(size_t)0xFFFFF);
    uint8_t *b0, *b1;
    bf16* dx;
    float* dy;
    CK(cudaMalloc(&b0, cap));
    CK(cudaMalloc(&b1, cap));
    CK(cudaMalloc(&dx, (size_t)8 * 12288 * 2));
    CK(cudaMalloc(&dy, (size_t)8 * 262144 * 4));
    const std::vector<bf16> x = activations(8, 12288, 5);
    to_card(dx, x.data(), x.size() * 2);
    std::printf("  %-24s %-7s %-13s %7s rows |  former, launches  |  former, graph     |  new, launches     |  new, graph\n", "role", "format", "shape", "MB");
    for (const M* pm : distinct()) {
        const M& m = *pm;
        const bool act = relu2_role(m), head = m.role == "output";
        const size_t nb = c2::layout_bytes(m.m.layout, m.N, m.K), s0 = (m.bytes + 255) & ~(size_t)255, s1 = (nb + 255) & ~(size_t)255;
        const size_t db = m.dec ? (size_t)m.N * m.K * 2 : 0, sd = (db + 255) & ~(size_t)255;
        const size_t old_step = m.dec ? sd : s0;
        const uint8_t *p0 = m.dec ? reinterpret_cast<const uint8_t*>(m.dec) : m.gg, *p1 = m.m.raw;
        int c0 = 1, c1 = 1;
        if (!head) {  // copies of the real matrix, to walk more than the L2
            c0 = (int)std::min<size_t>(cap / old_step, 128);
            c1 = (int)std::min<size_t>(cap / s1, 128);
            for (int i = 0; i < c0; ++i) CK(cudaMemcpyAsync(b0 + (size_t)i * old_step, p0, m.dec ? db : m.bytes, cudaMemcpyDeviceToDevice, g_st));
            for (int i = 0; i < c1; ++i) CK(cudaMemcpyAsync(b1 + (size_t)i * s1, p1, nb, cudaMemcpyDeviceToDevice, g_st));
            CK(cudaStreamSynchronize(g_st));
            p0 = b0;
            p1 = b1;
        }
        for (int mm : rows) {
            const int n = head ? 3 : (int)std::max<size_t>(16, std::min<size_t>(128, (size_t)1200000000 / m.bytes));
            auto former = [&] {
                for (int i = 0; i < n; ++i) {
                    const uint8_t* p = p0 + (size_t)(i % c0) * old_step;
                    if (m.dec) nc_bf16_linear(g_cb, dx, reinterpret_cast<const bf16*>(p), reinterpret_cast<bf16*>(dy), mm, m.N, m.K, g_st);
                    else if (head && former_f32(m.code)) ncx::launch_gemv_iq_f32(m.code, p, dx, mm, m.N, m.K, dy, g_st);
                    else ncx::launch_gemv_iq_bf16(m.code, p, dx, mm, m.N, m.K, act, CLAMP, reinterpret_cast<bf16*>(dy), g_st);
                }
            };
            auto fresh = [&] {
                for (int i = 0; i < n; ++i) {
                    c2::Mat w = m.m;
                    w.raw = p1 + (size_t)(i % c1) * s1;
                    if (head) c2::launch_lin(w, c2::Act(dx), mm, dy, g_st);
                    else c2::launch_lin(w, c2::Act(dx, act, CLAMP), mm, reinterpret_cast<bf16*>(dy), g_st);
                }
            };
            const bool none = m.code == ncx::C_IQ1_S;  // the former kernels do not read it
            const double t0 = none ? 0 : timed(former) / n, t2 = timed(fresh) / n;
            double t1 = 0, t3;
            if (!none) { Graph g(former); t1 = timed([&] { g.go(); }) / n; }
            { Graph g(fresh); t3 = timed([&] { g.go(); }) / n; }
            const double ob = m.dec ? (double)db : (double)m.bytes;
            char sh[32];
            std::snprintf(sh, sizeof sh, "%dx%d", m.N, m.K);
            std::printf("  %-24s %-7s %-13s %7.2f %4d | %8.2f us %6.1f | %8.2f us %6.1f | %8.2f us %6.1f | %8.2f us %6.1f\n", m.role.c_str(), m.dec && m.code != ncx::C_BF16 ? "(bf16)" : fmt(m.code), sh, nb / 1e6, mm,
                        t0, none ? 0 : ob / t0 / 1e3, t1, none ? 0 : ob / t1 / 1e3, t2, nb / t2 / 1e3, t3, nb / t3 / 1e3);
            std::fflush(stdout);
        }
    }
    for (void* p : {(void*)b0, (void*)b1, (void*)dx, (void*)dy}) CK(cudaFree(p));
}

// ---- the launches of one pass, layer after layer: the products and what goes with them (rows put side by side, residual writes)
struct Pass {
    bf16 *x, *y, *y2;   // activations [8][12288], outputs
    float *logits;      // [8][262144]
    float *streams;     // [8][3][H]
    float *par;         // write factors, retention factors
    int launches = 0;
};
static void old_lin(Pass& p, const M* m, int mm, bf16* y, bool act = false) {
    ++p.launches;
    if (m->dec) nc_bf16_linear(g_cb, p.x, m->dec, y, mm, m->N, m->K, g_st);
    else ncx::launch_gemv_iq_bf16(m->code, m->gg, p.x, mm, m->N, m->K, act, CLAMP, y, g_st);
}
static void old_write(Pass& p, int mm, const bf16* u, const bf16* extra) {
    ++p.launches;
    nc_wide_write(p.streams, u, extra, p.par, p.par + 3, 0.1f, mm, H, 3, g_st, true);
}
static c2::Residual residual(const Pass& p, const bf16* extra = nullptr) {
    c2::Residual r;
    r.streams = p.streams; r.wp = p.par; r.rp = p.par + 3; r.extra = extra;
    return r;
}
static bool is_gdp(int l) { return lay(l, "attention.wgate") != nullptr; }
static bool is_dsa(int l) { return !is_gdp(l) && lay(l, "attention.wq") != nullptr; }
static const char* const GDP_IN[6] = {"attention.wq", "attention.wk", "attention.wv", "attention.wgate", "attention.wdecay", "attention.wbeta"};
static const char* const DSA_IN[4] = {"attention.wq", "attention.wk", "attention.wv", "attention.indexer.wk"};

static void former_in(Pass& p, int l, int mm) {
    if (is_gdp(l)) {
        bf16* out[6];
        int n[6];
        size_t o = 0;
        for (int i = 0; i < 6; ++i) {
            const M* m = lay(l, GDP_IN[i]);
            n[i] = m->N;
            out[i] = p.y + o;
            o += (size_t)m->N * mm;
            old_lin(p, m, mm, out[i]);
        }
        if (mm > 1) { ++p.launches; ncx::launch_pack_6_bf16(out[0], n[0], out[1], n[1], out[2], n[2], out[3], n[3], out[4], n[4], out[5], n[5], p.y2, mm, g_st); }
    } else {
        for (const char* s : DSA_IN) old_lin(p, lay(l, s), mm, p.y);
    }
}
static void new_in(Pass& p, int l, int mm) {
    ++p.launches;
    if (is_gdp(l)) {
        c2::Mat w[6];
        for (int i = 0; i < 6; ++i) w[i] = lay(l, GDP_IN[i])->m;
        c2::launch_gdp_inputs(w, p.x, mm, p.y, g_st);
    } else {
        c2::Mat w[4];
        bf16* y[4];
        int ld[4];
        size_t o = 0;
        for (int i = 0; i < 4; ++i) { w[i] = lay(l, DSA_IN[i])->m; ld[i] = w[i].N; y[i] = p.y + o; o += (size_t)w[i].N * mm; }
        c2::launch_lin_many(w, y, ld, 4, c2::Act(p.x), mm, g_st);
    }
}
static void former_layer(Pass& p, int l, int mm) {
    if (is_gdp(l) || is_dsa(l)) former_in(p, l, mm);
    if (is_dsa(l)) old_lin(p, lay(l, "attention.indexer.wq_b"), mm, p.y);
    if (const M* o = lay(l, "attention.wo")) { old_lin(p, o, mm, p.y); old_write(p, mm, p.y, nullptr); }
    if (const M* w = lay(l, "ffn.ffn.w1")) { old_lin(p, w, mm, p.y); old_lin(p, lay(l, "ffn.ffn.w2"), mm, p.y, true); old_write(p, mm, p.y, nullptr); }
    if (const M* w = lay(l, "routed_expert_down_proj")) {
        old_lin(p, w, mm, p.y);
        old_lin(p, lay(l, "shared_experts.w1"), mm, p.y);
        old_lin(p, lay(l, "shared_experts.w2"), mm, p.y2, true);
        old_lin(p, lay(l, "routed_expert_up_proj"), mm, p.y);
        old_write(p, mm, p.y, p.y2);
    }
}
static void new_layer(Pass& p, int l, int mm) {
    auto go = [&](const char* s, bf16* y, bool act = false) { ++p.launches; c2::launch_lin(lay(l, s)->m, c2::Act(p.x, act, CLAMP), mm, y, g_st); };
    auto wr = [&](const char* s, bool act, const bf16* extra) { ++p.launches; c2::launch_lin_residual(lay(l, s)->m, c2::Act(p.x, act, CLAMP), mm, residual(p, extra), g_st); };
    if (is_gdp(l) || is_dsa(l)) new_in(p, l, mm);
    if (is_dsa(l)) go("attention.indexer.wq_b", p.y);
    if (lay(l, "attention.wo")) wr("attention.wo", false, nullptr);
    if (lay(l, "ffn.ffn.w1")) { go("ffn.ffn.w1", p.y); wr("ffn.ffn.w2", true, nullptr); }
    if (lay(l, "routed_expert_down_proj")) {
        go("routed_expert_down_proj", p.y);
        go("shared_experts.w1", p.y);
        go("shared_experts.w2", p.y2, true);
        wr("routed_expert_up_proj", false, p.y2);
    }
}
static Pass make_pass() {
    Pass p;
    CK(cudaMalloc(&p.x, (size_t)8 * 12288 * 2));
    CK(cudaMalloc(&p.y, (size_t)8 * ROW * 2));
    CK(cudaMalloc(&p.y2, (size_t)8 * ROW * 2));
    CK(cudaMalloc(&p.logits, (size_t)8 * 262144 * 4));
    CK(cudaMalloc(&p.streams, (size_t)8 * 3 * H * 4));
    CK(cudaMalloc(&p.par, 6 * 4));
    const std::vector<bf16> x = activations(8, 12288, 5);
    to_card(p.x, x.data(), x.size() * 2);
    fill_card(p.streams, 0, (size_t)8 * 3 * H * 4);
    const float par[6] = {0.93f, 1.07f, 0.41f, 0.991f, 0.87f, 0.95f};
    to_card(p.par, par, sizeof par);
    return p;
}
static void free_pass(Pass& p) {
    CK(cudaDeviceSynchronize());
    for (void* q : {(void*)p.x, (void*)p.y, (void*)p.y2, (void*)p.logits, (void*)p.streams, (void*)p.par}) CK(cudaFree(q));
}

// the inputs of the attention layers, all layers one after the other (their matrices fill the L2 many times over)
static void inputs(const std::vector<int>& rows) {
    std::printf("\n== inputs of the attention layers (us per layer) ==\n");
    Pass p = make_pass();
    for (int kind = 0; kind < 2; ++kind) {
        std::vector<int> ls;
        double b0 = 0, b1 = 0;
        for (int l = 0; l < 256; ++l)
            if (kind ? is_dsa(l) : is_gdp(l)) {
                ls.push_back(l);
                for (int i = 0; i < (kind ? 4 : 6); ++i) {
                    const M* m = lay(l, kind ? DSA_IN[i] : GDP_IN[i]);
                    b0 += m->dec ? (double)m->N * m->K * 2 : (double)m->bytes;
                    b1 += (double)c2::layout_bytes(m->m.layout, m->N, m->K);
                }
            }
        if (ls.empty()) continue;
        const double n = (double)ls.size();
        for (int mm : rows) {
            auto f0 = [&] { for (int l : ls) former_in(p, l, mm); };
            auto f1 = [&] { for (int l : ls) new_in(p, l, mm); };
            const double t0 = timed(f0) / n, t2 = timed(f1) / n;
            double t1, t3;
            { Graph g(f0); t1 = timed([&] { g.go(); }) / n; }
            { Graph g(f1); t3 = timed([&] { g.go(); }) / n; }
            std::printf("  %-22s %d row%s %6.2f MB | former: launches %8.2f us %6.1f, graph %8.2f us %6.1f | new: launches %8.2f us %6.1f, graph %8.2f us %6.1f GB/s\n", kind ? "DSA (q, k, v, index k)" : "GDP (six matrices)", mm,
                        mm > 1 ? "s" : " ", b1 / n / 1e6, t0, b0 / n / t0 / 1e3, t1, b0 / n / t1 / 1e3, t2, b1 / n / t2 / 1e3, t3, b1 / n / t3 / 1e3);
            std::fflush(stdout);
        }
    }
    free_pass(p);
}

static void token(const std::vector<int>& rows, int max_layers) {
    std::printf("\n== one pass over the trunk: the products of every layer in order with their residual writes, then the output matrix; nothing else of the engine ==\n");
    Pass p = make_pass();
    int layers = 0;
    for (auto& m : g_all) layers = std::max(layers, m.layer + 1);
    layers = std::min(layers, max_layers);
    double b0 = 0, b1 = 0;
    for (auto& m : g_all)
        if (m.layer < layers) {
            b0 += m.dec ? (double)m.N * m.K * 2 : (double)m.bytes;
            b1 += (double)c2::layout_bytes(m.m.layout, m.N, m.K);
        }
    const M* out = get("output");
    auto head_old = [&](int mm) {
        if (!out) return;
        ++p.launches;
        if (former_f32(out->code)) ncx::launch_gemv_iq_f32(out->code, out->gg, p.x, mm, out->N, out->K, p.logits, g_st);
        else ncx::launch_gemv_iq_bf16(out->code, out->gg, p.x, mm, out->N, out->K, false, CLAMP, reinterpret_cast<bf16*>(p.logits), g_st);
    };
    auto head_new = [&](int mm) { if (out) { ++p.launches; c2::launch_lin(out->m, c2::Act(p.x), mm, p.logits, g_st); } };
    // from the first call of the host to the end on the card
    auto host = [&](const std::function<void()>& f) {
        double best = 1e18;
        for (int i = 0; i < 8; ++i) {
            CK(cudaDeviceSynchronize());
            const double t0 = now_us();
            f();
            CK(cudaStreamSynchronize(g_st));
            best = std::min(best, now_us() - t0);
        }
        return best;
    };
    std::printf("  %d layers; weights read: %.3f GB by the former products, %.3f GB by the new ones\n", layers, b0 / 1e9, b1 / 1e9);
    for (int mm : rows) {
        auto all_old = [&] { for (int l = 0; l < layers; ++l) former_layer(p, l, mm); head_old(mm); };
        auto all_new = [&] { for (int l = 0; l < layers; ++l) new_layer(p, l, mm); head_new(mm); };
        p.launches = 0; all_old(); const int n_old = p.launches;
        p.launches = 0; all_new(); const int n_new = p.launches;
        const double t_old = host(all_old), t_new = host(all_new);
        double g_old, g_new, l_old = 0, l_new = 0;
        { Graph g(all_old); g_old = host([&] { g.go(); }); }
        { Graph g(all_new); g_new = host([&] { g.go(); }); }
        for (int which = 0; which < 2; ++which) {  // one graph per layer
            std::vector<Graph*> gs;
            for (int l = 0; l < layers; ++l) gs.push_back(new Graph([&, l] { if (which) new_layer(p, l, mm); else former_layer(p, l, mm); }));
            gs.push_back(new Graph([&] { if (which) head_new(mm); else head_old(mm); }));
            (which ? l_new : l_old) = host([&] { for (auto* g : gs) g->go(); });
            for (auto* g : gs) delete g;
        }
        std::printf("  %d row%s  former, %3d products and writes: %8.1f us in launches, %8.1f us in one graph per layer, %8.1f us in one graph\n", mm, mm > 1 ? "s" : " ", n_old, t_old, l_old, g_old);
        std::printf("          new,    %3d products:            %8.1f us in launches, %8.1f us in one graph per layer, %8.1f us in one graph  (%.1f, %.1f, %.1f GB/s)\n", n_new, t_new, l_new, g_new,
                    b1 / t_new / 1e3, b1 / l_new / 1e3, b1 / g_new / 1e3);
        std::fflush(stdout);
    }
    free_pass(p);
}

static void launch_cost() {
    std::printf("\n== an empty launch ==\n");
    const int n = 500;
    for (int pdl = 0; pdl < 2; ++pdl) {
        ncpdl::g_on = pdl;
        auto f = [&] { for (int i = 0; i < n; ++i) ncpdl::launch(k_nothing, dim3(1), dim3(32), 0, g_st, 0); };
        const double t0 = now_us();
        f();
        const double h = (now_us() - t0) / n;
        const double c = timed(f) / n;
        Graph g(f);
        const double q = timed([&] { g.go(); }) / n;
        std::printf("  dependent launch %d: the call %.2f us, the card %.2f us per launch; in a graph %.2f us per kernel\n", pdl, h, c, q);
    }
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: ncx_c2_trunk_test <model.gguf> [checks] [speed] [token] [launch] [--rows 1,2,4,8] [--layers N] [--made-up IQ2_S]\n"); return 2; }
    bool what[4] = {};
    std::vector<int> rows;
    int layers = 1 << 20;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "checks") what[0] = true;
        else if (a == "speed") what[1] = true;
        else if (a == "token") what[2] = true;
        else if (a == "launch") what[3] = true;
        else if (a == "--layers" && i + 1 < argc) layers = std::atoi(argv[++i]);
        else if (a == "--made-up" && i + 1 < argc) { g_made_up = argv[++i]; what[0] = true; }
        else if (a == "--rows" && i + 1 < argc) { for (const char* s = argv[++i]; *s; ) { rows.push_back(std::max(1, std::min(8, std::atoi(s)))); while (*s && *s != ',') ++s; if (*s) ++s; } }
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (!what[0] && !what[1] && !what[2] && !what[3]) what[0] = what[1] = what[2] = what[3] = true;
    if (rows.empty()) rows = {1};
    CK(cudaSetDevice(0));
    CK(cudaStreamCreateWithFlags(&g_st, cudaStreamNonBlocking));
    CK(cudaEventCreate(&g_a));
    CK(cudaEventCreate(&g_b));
    cublasCreate(&g_cb);
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    std::printf("%s, sm_%d%d, %d SM\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);
    if (what[3]) launch_cost();
    ncpdl::g_on = pr.major >= 9 && !(std::getenv("NCX_PDL") && std::atoi(std::getenv("NCX_PDL")) == 0) ? 1 : 0;  // as the engine
    if (what[0] || what[1] || what[2]) {
        const double t0 = now_us();
        ncx::Pack pk;
        std::string err;
        if (!pk.open(argv[1], err)) { std::fprintf(stderr, "open: %s\n", err.c_str()); return 1; }
        c2::trunk_scratch(g_st);
        if (!load(pk, what[1] || what[2])) { std::fprintf(stderr, "no trunk matrix\n"); return 1; }
        std::printf("loaded in %.1f s\n", (now_us() - t0) / 1e6);
    }
    if (what[0]) checks();
    if (what[2]) { token(rows, layers); inputs(rows); }
    if (what[1]) speed(rows);
    std::printf("\n%s\n", g_bad ? "SOME CHECKS FAILED" : what[0] ? "ALL CHECKS PASS" : "done");
    return g_bad ? 1 : 0;
}

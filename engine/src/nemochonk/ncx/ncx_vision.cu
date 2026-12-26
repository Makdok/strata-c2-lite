// ncx_vision.cu - GPU path of the Pixtral vision encoder + the NcxVision front end (see ncx_vision.hpp).
// S8_K matrices stay in VRAM in the pack's own encoding (262 B per 256 weights) and are decoded with the inverse
// FWHT128 (launch_decode_bf16 / launch_decode_f32 of ncx_kernels) into one scratch right before their cuBLAS GEMM;
// BF16 matrices are uploaded as they are.  Activations are bf16 (reference numerics) or fp32 (precise mode).
#include "ncx_vision.hpp"

#include "ncx_kernels.hpp"
#include "ncx_pack.hpp"
#include "ncx_vision_cpu.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#if defined(STRATA_USE_HIP) && defined(hipblasVersionMajor) && (hipblasVersionMajor == 0)
// PR #10429: hipBLAS 0.54 (Ubuntu ROCm) maps through rocBLAS in hip_compat/cublas_v2.h without compute/data type aliases or strided batched ex.
using cublasComputeType_t = rocblas_datatype;
using cudaDataType_t = rocblas_datatype;
#ifndef CUBLAS_COMPUTE_32F_FAST_TF32
#define CUBLAS_COMPUTE_32F_FAST_TF32 CUBLAS_COMPUTE_32F
#endif
static inline rocblas_status cublasGemmStridedBatchedEx(
    rocblas_handle h, rocblas_operation trans_a, rocblas_operation trans_b, int m, int n, int k,
    const void* alpha, const void* a, rocblas_datatype a_type, int lda, long long stride_a,
    const void* b, rocblas_datatype b_type, int ldb, long long stride_b, const void* beta,
    void* c, rocblas_datatype c_type, int ldc, long long stride_c, int batch_count,
    rocblas_datatype compute_type, rocblas_gemm_algo algo) {
    return rocblas_gemm_strided_batched_ex(h, trans_a, trans_b, m, n, k, alpha,
        a, a_type, lda, stride_a, b, b_type, ldb, stride_b, beta,
        c, c_type, ldc, stride_c, c, c_type, ldc, stride_c, batch_count,
        compute_type, algo, 0, 0);
}
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace {

typedef __nv_bfloat16 bf16;

#define VCK(x)                                                                                           \
    do {                                                                                                 \
        cudaError_t e_ = (x);                                                                            \
        if (e_ != cudaSuccess) {                                                                         \
            err = std::string("CUDA: ") + cudaGetErrorString(e_) + " at " + #x;                          \
            return false;                                                                                \
        }                                                                                                \
    } while (0)
#define VCB(x)                                                                                           \
    do {                                                                                                 \
        cublasStatus_t s_ = (x);                                                                         \
        if (s_ != CUBLAS_STATUS_SUCCESS) {                                                               \
            err = std::string("cuBLAS status ") + std::to_string((int)s_) + " at " + #x;                 \
            return false;                                                                                \
        }                                                                                                \
    } while (0)

template <typename T> __device__ __forceinline__ float ld(const T* p);
template <> __device__ __forceinline__ float ld<float>(const float* p) { return *p; }
template <> __device__ __forceinline__ float ld<bf16>(const bf16* p) { return __bfloat162float(*p); }
template <typename T> __device__ __forceinline__ T cv(float v);
template <> __device__ __forceinline__ float cv<float>(float v) { return v; }
template <> __device__ __forceinline__ bf16 cv<bf16>(float v) { return __float2bfloat16_rn(v); }
// value as stored in T (bf16 rounding in bf16 mode)
template <typename T> __device__ __forceinline__ float rt(float v);
template <> __device__ __forceinline__ float rt<float>(float v) { return v; }
template <> __device__ __forceinline__ float rt<bf16>(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

// patches [n, 588]: element c*196 + ky*14 + kx of patch (py, px)
template <typename T>
__global__ void k_im2col(const float* __restrict__ img, int h, int w, int wp, T* __restrict__ out) {
    const int p = blockIdx.x;
    const int py = p / wp, px = p % wp;
    for (int e = threadIdx.x; e < 588; e += blockDim.x) {
        const int c = e / 196, r = e % 196, ky = r / 14, kx = r % 14;
        out[(size_t)p * 588 + e] = cv<T>(img[((size_t)c * h + py * 14 + ky) * w + px * 14 + kx]);
    }
}

__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : 0.f;
        for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float t = threadIdx.x < (blockDim.x >> 5) ? red[threadIdx.x] : -__int_as_float(0x7f800000);   // -inf (MSVC's INFINITY is (float)1e300: nvcc #221 warning)
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor_sync(0xffffffffu, t, o));
        if (threadIdx.x == 0) red[0] = t;
    }
    __syncthreads();
    return red[0];
}

// y = x * rsqrt(mean(x^2) + eps) * w, one block (256) per row
template <typename T>
__global__ void k_rmsnorm(const T* __restrict__ x, const float* __restrict__ w, int D, float eps, T* __restrict__ y) {
    __shared__ float red[32];
    const size_t r = blockIdx.x;
    const T* xr = x + r * D;
    float ss = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = ld<T>(xr + i);
        ss += v * v;
    }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / (float)D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[r * D + i] = cv<T>(ld<T>(xr + i) * inv * w[i]);
}

// 2D RoPE in place on [n, 16*128]: pair i < 32 uses row * f[2i], i >= 32 uses col * f[2(i-32)+1]
template <typename T>
__global__ void k_rope(T* __restrict__ t, int n, int wp, const float* __restrict__ fr) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;  // over n * 16 * 64
    if (idx >= n * 1024) return;
    const int p = idx >> 10, hh = (idx >> 6) & 15, i = idx & 63;
    const float pos = i < 32 ? (float)(p / wp) : (float)(p % wp);
    const float ang = pos * (i < 32 ? fr[2 * i] : fr[2 * (i - 32) + 1]);
    float s, c;
    sincosf(ang, &s, &c);
    T* e = t + (size_t)p * 2048 + hh * 128 + 2 * i;
    const float a = ld<T>(e), b = ld<T>(e + 1);
    e[0] = cv<T>(a * c - b * s);
    e[1] = cv<T>(a * s + b * c);
}

// P[row] = softmax(scale * S[row]), one block (256) per row of length n
template <typename T>
__global__ void k_softmax(const float* __restrict__ S, int n, float scale, T* __restrict__ P) {
    __shared__ float red[32];
    const size_t r = blockIdx.x;
    const float* s = S + r * n;
    float mx = -__int_as_float(0x7f800000);   // -inf (MSVC's INFINITY is (float)1e300: nvcc #221 warning)
    for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, s[j] * scale);
    mx = block_max(mx, red);
    float l = 0.f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) l += expf(s[j] * scale - mx);
    l = block_sum(l, red);
    const float il = 1.0f / l;
    for (int j = threadIdx.x; j < n; j += blockDim.x) P[r * n + j] = cv<T>(expf(s[j] * scale - mx) * il);
}

template <typename T>
__global__ void k_add(T* __restrict__ h, const T* __restrict__ y, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x)
        h[i] = cv<T>(ld<T>(h + i) + ld<T>(y + i));
}

template <typename T>
__global__ void k_swiglu(T* __restrict__ a, const T* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x) {
        const float x = ld<T>(a + i);
        const float sl = rt<T>(x / (1.0f + expf(-x)));  // F.silu output stored in T
        a[i] = cv<T>(sl * ld<T>(b + i));
    }
}

template <typename T>
__global__ void k_gelu(T* __restrict__ a, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x) {
        const float x = ld<T>(a + i);
        a[i] = cv<T>(0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))));
    }
}

// F.unfold(kernel 2, stride 2) of [hp, wp, D] -> [gh*gw, 4D], column c*4 + ky*2 + kx
template <typename T>
__global__ void k_unfold(const T* __restrict__ x, int wp, int gw, int D, T* __restrict__ out) {
    const int l = blockIdx.x;
    const int i = l / gw, j = l % gw;
    for (int e = threadIdx.x; e < 4 * D; e += blockDim.x) {
        const int c = e >> 2, ky = (e >> 1) & 1, kx = e & 1;
        out[(size_t)l * 4 * D + e] = x[((size_t)(2 * i + ky) * wp + 2 * j + kx) * D + c];
    }
}

__global__ void k_bf16_to_f32(const bf16* __restrict__ a, float* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x)
        b[i] = __bfloat162float(a[i]);
}

inline unsigned grid_for(size_t cnt) { return (unsigned)std::min<size_t>((cnt + 255) / 256, 65535 * 4); }

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <typename T> struct DT;
template <> struct DT<bf16> { static constexpr cudaDataType_t v = CUDA_R_16BF; };
template <> struct DT<float> { static constexpr cudaDataType_t v = CUDA_R_32F; };

}  // namespace

// ------------------------------------------------------------------------------------------------
// The reader on demand: its weights, from the file to the card, while a picture is read. A few threads read the next pieces into a small ring; the thread that computes sends them on, in order.
// ------------------------------------------------------------------------------------------------
struct WeightFeed {
    static constexpr size_t PIECE = 8ull << 20;
    static constexpr int ROOMS = 12, READERS = 4;
    static constexpr size_t RING = PIECE * ROOMS;  // 96 MiB of RAM
    struct Piece {
        uint64_t off;      // in the file
        size_t bytes, at;  // at: its place among the weights of its stage
    };
    const ncx::Pack& pk;
    const std::vector<Piece>& list;
    const int dev;
    uint8_t* const host;  // the ring
    cudaEvent_t gone[ROOMS] = {};  // the copy out of this room is over
    std::vector<char> state;       // of each piece: 0 on its way, 1 in its room, 2 the file could not be read
    size_t taken = 0, sent = 0;    // pieces given to a reader, pieces whose copy to the card was asked for
    bool stop = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> readers;

    WeightFeed(const ncx::Pack& pack, const std::vector<Piece>& pieces, int device, uint8_t* ring) : pk(pack), list(pieces), dev(device), host(ring), state(pieces.size(), 0) {}
    // the copies must be over
    ~WeightFeed() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_all();
        for (std::thread& t : readers) t.join();
        for (cudaEvent_t e : gone) if (e) cudaEventDestroy(e);
    }
    bool start(std::string& err) {
        for (cudaEvent_t& e : gone) VCK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming | cudaEventBlockingSync));
        for (int i = 0; i < READERS; ++i) readers.emplace_back([this] { run(); });
        return true;
    }
    void run() {
        cudaSetDevice(dev);
        for (;;) {
            size_t p;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || taken >= list.size() || taken < sent + ROOMS; });
                if (stop || taken >= list.size()) return;
                p = taken++;
            }
            const size_t room = p % ROOMS;
            bool ok = p < (size_t)ROOMS || cudaEventSynchronize(gone[room]) == cudaSuccess;
            ok = ok && pk.pread_all(host + room * PIECE, list[p].off, list[p].bytes);
            {
                std::lock_guard<std::mutex> lk(mu);
                state[p] = ok ? 1 : 2;
            }
            cv.notify_all();
        }
    }
    // the pieces up to `end`, to their places behind `dst`
    bool send(size_t end, uint8_t* dst, cudaStream_t copies, std::string& err) {
        while (sent < end) {
            const size_t p = sent, room = p % ROOMS;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return state[p] != 0; });
                if (state[p] == 2) {
                    err = "the file of the picture reader could not be read: " + pk.path;
                    return false;
                }
            }
            VCK(cudaMemcpyAsync(dst + list[p].at, host + room * PIECE, list[p].bytes, cudaMemcpyHostToDevice, copies));
            VCK(cudaEventRecord(gone[room], copies));
            {
                std::lock_guard<std::mutex> lk(mu);
                ++sent;
            }
            cv.notify_all();
        }
        return true;
    }
};

// ------------------------------------------------------------------------------------------------
// GPU encoder
// ------------------------------------------------------------------------------------------------
struct GpuVision {
    struct QMat {  // S8_K bytes as stored in the pack
        const uint8_t* raw = nullptr;
        int N = 0, K = 0;
        bool fwht = false;
    };
    struct BMat {
        bf16* w = nullptr;
        int N = 0, K = 0;
    };
    struct Layer {
        float *attn_norm = nullptr, *ffn_norm = nullptr;
        QMat wq, wk, wv, wo, w1, w2, w3;
    };
    int dev = 0;
    bool fp32 = false, tf32 = false;
    cublasComputeType_t ctype() const { return (fp32 && tf32) ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F; }
    cudaStream_t st = nullptr;
    cublasHandle_t cb = nullptr;
    std::vector<void*> allocs;
    size_t weight_bytes = 0;
    BMat patch, merger, w_in, w_out;
    float *ln_pre = nullptr, *pre_mm = nullptr, *d_fr = nullptr;
    std::vector<Layer> layers;
    void* wscr = nullptr;  // decoded weight scratch (largest matrix, bf16 or f32)
    size_t wscr_elems = 0;
    void* act = nullptr;  // activations, while a picture is read
    size_t act_bytes = 0;
    float fr[64];

    // On demand: the weights are used in stages, the patches, the 30 layers, then the projector. Two places on the card take them in turn: the next stage arrives in one while the other is in use
    static constexpr int STAGES = 32;
    struct Name {
        void** to;  // the pointer to the weights, set when they arrive
        uint64_t off;
        size_t bytes, at;
    };
    struct Stage {
        std::vector<Name> names;
        size_t end = 0;  // the pieces of the file up to this stage, included
    };
    const ncx::Pack* demand = nullptr;  // null: the weights stay on the card
    std::vector<Stage> stages;
    std::vector<WeightFeed::Piece> pieces;
    size_t place_bytes = 0;  // the largest stage
    uint8_t* places = nullptr;
    uint8_t* ring = nullptr;  // of WeightFeed
    bool ring_pinned = false;
    cudaStream_t cp = nullptr;
    cudaEvent_t there[2] = {}, used[2] = {};
    std::unique_ptr<WeightFeed> feed;

    ~GpuVision() {
        cudaSetDevice(dev);
        feed.reset();
        if (ring_pinned) cudaFreeHost(ring);
        else std::free(ring);
        for (void* p : allocs) cudaFree(p);
        if (act) cudaFree(act);
        for (cudaEvent_t e : {there[0], there[1], used[0], used[1]}) if (e) cudaEventDestroy(e);
        if (cb) cublasDestroy(cb);
        if (cp) cudaStreamDestroy(cp);
        if (st) cudaStreamDestroy(st);
    }
    // what the card needs besides memory. On demand it waits for the first picture
    bool wake(std::string& err) {
        if (!st) VCK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
        if (!cb) VCB(cublasCreate(&cb));
        VCB(cublasSetStream(cb, st));
        if (demand) {
            if (!cp) VCK(cudaStreamCreateWithFlags(&cp, cudaStreamNonBlocking));
            for (cudaEvent_t* e : {&there[0], &there[1], &used[0], &used[1]}) if (!*e) VCK(cudaEventCreateWithFlags(e, cudaEventDisableTiming));
        }
        return true;
    }
    static size_t up256(size_t n) { return (n + 255) / 256 * 256; }
    // the VRAM of the weights while a picture is read on demand: the two places, one decoded matrix, and the frequencies
    size_t demand_bytes() const { return demand ? 2 * place_bytes + up256(wscr_elems * (fp32 ? 4 : 2)) + sizeof(fr) : 0; }
    bool dalloc(void** p, size_t bytes, std::string& err) {
        VCK(cudaMalloc(p, bytes));
        allocs.push_back(*p);
        weight_bytes += bytes;
        return true;
    }

    bool load(const ncx::Pack& pk, bool on_demand, std::string& err) {
        VCK(cudaSetDevice(dev));
        demand = on_demand ? &pk : nullptr;
        if (!demand && !wake(err)) return false;
        stages.resize(STAGES);
        size_t stage = 0;
        auto get = [&](const std::string& name, int code) -> const ncx::Tensor* {
            const ncx::Tensor* t = pk.find(name);
            if (!t) err = "vision pack: missing tensor " + name;
            else if (t->code != code) {
                err = "vision pack: " + name + " has format " + t->fmt;
                t = nullptr;
            }
            return t;
        };
        auto upload = [&](const ncx::Tensor* t, void** dst) -> bool {
            if (demand) {
                stages[stage].names.push_back(Name{dst, t->off, (size_t)t->bytes, 0});
                return true;
            }
            if (!dalloc(dst, t->bytes, err)) return false;
            VCK(cudaMemcpy(*dst, pk.ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            return true;
        };
        auto f32 = [&](const std::string& name, float** dst) -> bool {
            const ncx::Tensor* t = get(name, ncx::C_F32);
            return t && upload(t, (void**)dst);
        };
        auto bmat = [&](const std::string& name, BMat& m) -> bool {
            const ncx::Tensor* t = get(name, ncx::C_BF16);
            if (!t) return false;
            m.N = (int)t->shape[0];
            m.K = (int)(t->numel() / m.N);
            wscr_elems = std::max(wscr_elems, (size_t)m.N * m.K);
            return upload(t, (void**)&m.w);
        };
        auto qmat = [&](const std::string& name, QMat& m) -> bool {
            const ncx::Tensor* t = get(name, ncx::C_S8_K);
            if (!t) return false;
            m.N = (int)t->shape[0];
            m.K = (int)t->shape[1];
            m.fwht = t->fwht;
            const size_t n = (size_t)m.N * m.K;
            if (n % 256 || m.K % 128 || t->bytes != n / 256 * 262) {
                err = "vision pack: " + name + " has an unexpected S8_K size";
                return false;
            }
            wscr_elems = std::max(wscr_elems, n);
            return upload(t, (void**)&m.raw);
        };
        bool ok = bmat("vision_encoder.patch_conv.weight", patch) && f32("vision_encoder.ln_pre.weight", &ln_pre);
        layers.resize(30);
        for (int l = 0; ok && l < 30; ++l) {
            const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            Layer& L = layers[(size_t)l];
            stage = (size_t)l + 1;
            ok = f32(p + "attention_norm.weight", &L.attn_norm) && f32(p + "ffn_norm.weight", &L.ffn_norm) &&
                 qmat(p + "attention.wq.weight", L.wq) && qmat(p + "attention.wk.weight", L.wk) &&
                 qmat(p + "attention.wv.weight", L.wv) && qmat(p + "attention.wo.weight", L.wo) &&
                 qmat(p + "feed_forward.w1.weight", L.w1) && qmat(p + "feed_forward.w2.weight", L.w2) &&
                 qmat(p + "feed_forward.w3.weight", L.w3);
        }
        stage = STAGES - 1;
        ok = ok && f32("pre_mm_projector_norm.weight", &pre_mm) && bmat("patch_merger.merging_layer.weight", merger) &&
             bmat("vision_language_adapter.w_in.weight", w_in) && bmat("vision_language_adapter.w_out.weight", w_out);
        if (!ok) return false;
        if (patch.N != 2048 || patch.K != 588 || merger.K != 8192 || w_in.N != 3072 || w_out.N != 3072) {
            err = "vision pack: unexpected projector shapes";
            return false;
        }
        for (int j = 0; j < 64; ++j) fr[j] = 1.0f / std::pow(10000.0f, (float)(2 * j) / 128.0f);
        if (demand) {
            for (Stage& s : stages) {
                std::sort(s.names.begin(), s.names.end(), [](const Name& a, const Name& b) { return a.off < b.off; });  // in the order of the file
                size_t at = 0;
                for (Name& n : s.names) {
                    n.at = at;
                    at += up256(n.bytes);
                    for (size_t o = 0; o < n.bytes; o += WeightFeed::PIECE) pieces.push_back({n.off + o, std::min(WeightFeed::PIECE, n.bytes - o), n.at + o});
                }
                s.end = pieces.size();
                place_bytes = std::max(place_bytes, at);
            }
            // Kept from now on: once the experts and a few conversations are in RAM, Windows can refuse to pin more. Memory that is not pinned does as well, a little slower
            ring_pinned = cudaHostAlloc((void**)&ring, WeightFeed::RING, cudaHostAllocDefault) == cudaSuccess;
            if (!ring_pinned) {
                cudaGetLastError();
                ring = (uint8_t*)std::malloc(WeightFeed::RING);
            }
            if (!ring) err = "no RAM left for the picture reader";
            return ring != nullptr;
        }
        if (!dalloc(&wscr, wscr_elems * (fp32 ? 4 : 2), err)) return false;
        if (!dalloc((void**)&d_fr, sizeof(fr), err)) return false;
        VCK(cudaMemcpy(d_fr, fr, sizeof(fr), cudaMemcpyHostToDevice));
        VCK(cudaGetLastError());
        return true;
    }

    // Y[M, N] = X[M, K] W^T, fp32 accumulate (no TF32)
    template <typename T>
    bool gemm(const T* W, int N, int K, const T* X, int M, size_t ldx, T* Y, std::string& err) {
        const float one = 1.f, zero = 0.f;
        VCB(cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, DT<T>::v, K, X, DT<T>::v, (int)ldx, &zero, Y, DT<T>::v, N,
                         ctype(), CUBLAS_GEMM_DEFAULT));
        return true;
    }
    template <typename T>
    bool qlinear(const QMat& m, const T* X, int M, T* Y, std::string& err) {
        if (sizeof(T) == 2) ncx::launch_decode_bf16(ncx::C_S8_K, m.raw, m.N, m.K, m.fwht, nullptr, (bf16*)wscr, st);
        else ncx::launch_decode_f32(ncx::C_S8_K, m.raw, m.N, m.K, m.fwht, nullptr, (float*)wscr, st);
        return gemm<T>((const T*)wscr, m.N, m.K, X, M, (size_t)m.K, Y, err);
    }
    template <typename T>
    bool blinear(const BMat& m, const T* X, int M, size_t ldx, T* Y, std::string& err) {
        const T* w = (const T*)m.w;
        if (sizeof(T) == 4) {
            const size_t cnt = (size_t)m.N * m.K;
            k_bf16_to_f32<<<grid_for(cnt), 256, 0, st>>>(m.w, (float*)wscr, cnt);
            w = (const T*)wscr;
        }
        return gemm<T>(w, m.N, m.K, X, M, ldx, Y, err);
    }

    bool encode(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err) {
        VCK(cudaSetDevice(dev));
        struct End {  // also when something throws
            GpuVision& v;
            bool ok = false;
            ~End() {
                if (!ok) {
                    if (v.cp) cudaStreamSynchronize(v.cp);
                    if (v.st) cudaStreamSynchronize(v.st);
                    cudaGetLastError();  // the next picture would report this error as its own
                }
                v.feed.reset();
                if (v.act) cudaFree(v.act);  // between two pictures the room is for the experts
                v.act = nullptr;
                v.act_bytes = 0;
            }
        } end{*this};
        if (demand) {
            if (!wake(err)) return false;
            feed.reset(new WeightFeed(*demand, pieces, dev, ring));
            if (!feed->start(err)) return false;
        }
        return end.ok = fp32 ? encode_t<float>(chw, h, w, out, ms, err) : encode_t<bf16>(chw, h, w, out, ms, err);
    }

    // The VRAM of a picture while it is read, n patches of 14 x 14 pixels: five matrices of n rows (the hidden state, its normalised copy, q, k and v), and the attention scores of some rows at a
    // time. The rest goes where something is over: the pixels, the two halves of the feed-forward part and the projector in k and v, the result of the attention in the normalised copy.
    // 0.6 GiB for the largest picture (1540 x 1540). With a place for each, and the scores of a whole head at once, it was 2.5
    struct Room {
        size_t mat = 0, scores = 0, total = 0;
        int score_rows = 0, ffn_rows = 0;
    };
    static Room room(int h, int w, size_t E) {
        Room r;
        const size_t n = (size_t)(h / 14) * (size_t)(w / 14), row = n * 16 * (4 + E);  // the scores of a row for the 16 heads: fp32, then T after the softmax
        r.mat = (n * 2048 * E + 255) / 256 * 256;
        r.score_rows = (int)std::max<size_t>(1, std::min<size_t>(n, (128ull << 20) / row));
        r.scores = (row * (size_t)r.score_rows + 511) / 256 * 256;
        r.ffn_rows = (int)std::min<size_t>(n, (2 * r.mat + r.scores) / (2 * 6144 * E));
        r.total = 5 * r.mat + r.scores;
        return r;
    }

    template <typename T>
    bool encode_t(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err) {
        const int hp = h / 14, wp = w / 14, n = hp * wp, D = 2048, FF = 6144, HEADS = 16;
        const int gh = hp / 2, gw = wp / 2, nt = gh * gw;
        const float eps = 1e-5f;
        const size_t E = sizeof(T);
        const Room rm = room(h, w, E);
        VCK(cudaMalloc(&act, rm.total + demand_bytes()));
        act_bytes = rm.total + demand_bytes();
        uint8_t* const base = (uint8_t*)act;
        if (demand) {
            places = base + rm.total;
            wscr = places + 2 * place_bytes;
            d_fr = (float*)((uint8_t*)wscr + up256(wscr_elems * E));
            VCK(cudaMemcpyAsync(d_fr, fr, sizeof(fr), cudaMemcpyHostToDevice, st));
        }
        auto arrive = [&](int s) -> bool {  // the kernels launched after this find the weights of stage s
            if (!demand) return true;
            uint8_t* const at = places + (size_t)(s & 1) * place_bytes;
            if (s >= 2) VCK(cudaStreamWaitEvent(cp, used[s & 1], 0));
            if (!feed->send(stages[(size_t)s].end, at, cp, err)) return false;
            VCK(cudaEventRecord(there[s & 1], cp));
            VCK(cudaStreamWaitEvent(st, there[s & 1], 0));
            for (const Name& x : stages[(size_t)s].names) *x.to = at + x.at;
            return true;
        };
        auto leave = [&](int s) -> bool {  // and those launched after this do not need them
            if (demand) VCK(cudaEventRecord(used[s & 1], st));
            return true;
        };
        T *const hid = (T*)base, *const xn = (T*)(base + rm.mat), *const q = (T*)(base + 2 * rm.mat), *const k = (T*)(base + 3 * rm.mat), *const v = (T*)(base + 4 * rm.mat);
        float* const S = (float*)(base + 5 * rm.mat);
        T* const P = (T*)(base + 5 * rm.mat + ((size_t)n * HEADS * rm.score_rows * 4 + 255) / 256 * 256);
        T* const ao = xn;  // xn is over once q, k and v are there
        T *const a = k, *const b = a + (size_t)rm.ffn_rows * FF;  // k and v are over, and the scores behind them
        float* const d_img = (float*)k;
        T* const pt = v;
        T* const unf = q;
        size_t off = 3 * rm.mat;
        auto take = [&](size_t bytes) { uint8_t* p = base + off; off += (bytes + 255) / 256 * 256; return p; };
        T *const mg = (T*)take((size_t)nt * D * E), *const ai = (T*)take((size_t)nt * 3072 * E), *const yo = (T*)take((size_t)nt * 3072 * E);
        bf16* const ob = (bf16*)take((size_t)nt * 3072 * 2);

        const double t0 = now_ms();
        if (!arrive(0)) return false;
        VCK(cudaMemcpyAsync(d_img, chw, (size_t)3 * h * w * 4, cudaMemcpyHostToDevice, st));
        k_im2col<T><<<n, 128, 0, st>>>(d_img, h, w, wp, pt);
        if (!blinear<T>(patch, pt, n, 588, q, err)) return false;
        k_rmsnorm<T><<<n, 256, 0, st>>>(q, ln_pre, D, eps, hid);
        if (!leave(0)) return false;
        VCK(cudaGetLastError());
        VCK(cudaStreamSynchronize(st));
        const double t1 = now_ms();
        const float scale = 1.0f / std::sqrt(128.0f), one = 1.f, zero = 0.f;
        const unsigned g_nd = grid_for((size_t)n * D);
        const cudaDataType_t dt = DT<T>::v;
        for (int l = 0; l < (int)layers.size(); ++l) {
            const Layer& L = layers[(size_t)l];
            if (!arrive(l + 1)) return false;
            k_rmsnorm<T><<<n, 256, 0, st>>>(hid, L.attn_norm, D, eps, xn);
            if (!qlinear<T>(L.wq, xn, n, q, err) || !qlinear<T>(L.wk, xn, n, k, err) || !qlinear<T>(L.wv, xn, n, v, err)) return false;
            k_rope<T><<<(n * 1024 + 255) / 256, 256, 0, st>>>(q, n, wp, d_fr);
            k_rope<T><<<(n * 1024 + 255) / 256, 256, 0, st>>>(k, n, wp, d_fr);
            for (int r0 = 0; r0 < n; r0 += rm.score_rows) {
                const int r = std::min(rm.score_rows, n - r0);
                const long long head = (long long)n * r;
                VCB(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, n, r, 128, &one, k, dt, D, 128, q + (size_t)r0 * D, dt, D, 128,
                                               &zero, S, CUDA_R_32F, n, head, HEADS, ctype(), CUBLAS_GEMM_DEFAULT));
                k_softmax<T><<<(unsigned)(r * HEADS), 256, 0, st>>>(S, n, scale, P);
                VCB(cublasGemmStridedBatchedEx(cb, CUBLAS_OP_N, CUBLAS_OP_N, 128, r, n, &one, v, dt, D, 128, P, dt, n, head,
                                               &zero, ao + (size_t)r0 * D, dt, D, 128, HEADS, ctype(), CUBLAS_GEMM_DEFAULT));
            }
            if (!qlinear<T>(L.wo, ao, n, q, err)) return false;
            k_add<T><<<g_nd, 256, 0, st>>>(hid, q, (size_t)n * D);
            k_rmsnorm<T><<<n, 256, 0, st>>>(hid, L.ffn_norm, D, eps, xn);
            for (int r0 = 0; r0 < n; r0 += rm.ffn_rows) {
                const int r = std::min(rm.ffn_rows, n - r0);
                const T* const x = xn + (size_t)r0 * D;
                if (!qlinear<T>(L.w1, x, r, a, err) || !qlinear<T>(L.w3, x, r, b, err)) return false;
                k_swiglu<T><<<grid_for((size_t)r * FF), 256, 0, st>>>(a, b, (size_t)r * FF);
                if (!qlinear<T>(L.w2, a, r, q + (size_t)r0 * D, err)) return false;
            }
            k_add<T><<<g_nd, 256, 0, st>>>(hid, q, (size_t)n * D);
            if (!leave(l + 1)) return false;
        }
        VCK(cudaGetLastError());
        VCK(cudaStreamSynchronize(st));
        const double t2 = now_ms();
        if (!arrive(STAGES - 1)) return false;
        k_rmsnorm<T><<<n, 256, 0, st>>>(hid, pre_mm, D, eps, xn);
        k_unfold<T><<<nt, 256, 0, st>>>(xn, wp, gw, D, unf);
        if (!blinear<T>(merger, unf, nt, 8192, mg, err)) return false;
        if (!blinear<T>(w_in, mg, nt, 2048, ai, err)) return false;
        k_gelu<T><<<grid_for((size_t)nt * 3072), 256, 0, st>>>(ai, (size_t)nt * 3072);
        if (!blinear<T>(w_out, ai, nt, 3072, yo, err)) return false;
        const bf16* res = (const bf16*)yo;
        if (sizeof(T) == 4) {
            ncxv_f32_to_bf16((const float*)yo, ob, (size_t)nt * 3072);
            res = ob;
        }
        out.resize((size_t)nt * 3072);
        VCK(cudaMemcpyAsync(out.data(), res, out.size() * 2, cudaMemcpyDeviceToHost, st));
        VCK(cudaStreamSynchronize(st));
        VCK(cudaGetLastError());
        const double t3 = now_ms();
        ms[0] = t1 - t0, ms[1] = t2 - t1, ms[2] = t3 - t2, ms[3] = t3 - t0;
        return true;
    }
    void ncxv_f32_to_bf16(const float* a, bf16* b, size_t cnt);
};

namespace {
__global__ void k_f32_to_bf16(const float* __restrict__ a, bf16* __restrict__ b, size_t cnt) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < cnt; i += (size_t)gridDim.x * blockDim.x)
        b[i] = __float2bfloat16_rn(a[i]);
}
}  // namespace
void GpuVision::ncxv_f32_to_bf16(const float* a, bf16* b, size_t cnt) { k_f32_to_bf16<<<grid_for(cnt), 256, 0, st>>>(a, b, cnt); }

// ------------------------------------------------------------------------------------------------
// front end
// ------------------------------------------------------------------------------------------------
struct NcxVisionImpl {
    bool gpu = false, demand = false;
    ncx::Pack pk;  // on demand, the file stays open
    std::unique_ptr<GpuVision> g;
    std::unique_ptr<ncxv::CpuVision> c;
};

NcxVision::NcxVision() {}
NcxVision::~NcxVision() {}

bool NcxVision::load(const std::string& vision_pack, bool use_gpu, std::string& err, bool on_demand) {
    err.clear();
    impl.reset(new NcxVisionImpl());
    ncx::Pack& pk = impl->pk;
    if (!pk.open(vision_pack, err)) return false;
    if (!pk.find("vision_encoder.patch_conv.weight")) {
        err = "not a Vision pack (no vision_encoder.patch_conv.weight): " + vision_pack;
        return false;
    }
    impl->gpu = use_gpu;
    impl->demand = use_gpu && on_demand;
    if (use_gpu) {
        impl->g.reset(new GpuVision());
        impl->g->dev = cuda_device;
        impl->g->fp32 = fp32_activations;
        impl->g->tf32 = allow_tf32;
        if (!impl->g->load(pk, impl->demand, err)) {
            impl.reset();
            return false;
        }
    } else {
        impl->c.reset(new ncxv::CpuVision());
        impl->c->threads = threads;
        impl->c->round_bf16 = !fp32_activations;
        if (!impl->c->load(pk, err)) {
            impl.reset();
            return false;
        }
    }
    if (!impl->demand) pk.close();
    return true;
}

bool NcxVision::encode(const float* chw, int h, int w, std::vector<uint16_t>& out, int& grid_h, int& grid_w, std::string& err) {
    err.clear();
    if (!impl) {
        err = "vision encoder not loaded";
        return false;
    }
    if (h <= 0 || w <= 0 || h % 28 || w % 28) {
        err = "image size must be a positive multiple of 28 (got " + std::to_string(h) + "x" + std::to_string(w) + ")";
        return false;
    }
    grid_h = h / 28, grid_w = w / 28;
    if (!impl->gpu) return impl->c->encode(chw, h, w, out, last_ms, err);
    const bool ok = impl->g->encode(chw, h, w, out, last_ms, err);
    if (impl->demand) impl->pk.renew_readers();  // what they read stays in the cache of the system, but no longer counts as used
    return ok;
}

size_t NcxVision::vram_bytes() const {
    if (!impl || !impl->gpu) return 0;
    return impl->g->weight_bytes + impl->g->act_bytes;
}
size_t NcxVision::work_bytes(int h, int w) const {
    if (!impl || !impl->gpu) return 0;
    return GpuVision::room(h, w, impl->g->fp32 ? 4 : 2).total + impl->g->demand_bytes() + (impl->g->cb ? 0 : 32ull << 20);  // cuBLAS starts with the first picture (8 MiB measured), and stays
}
size_t NcxVision::ram_bytes() const {
    if (!impl) return 0;
    return impl->gpu ? 0 : impl->c->ram_bytes();
}
bool NcxVision::on_gpu() const { return impl && impl->gpu; }
bool NcxVision::on_demand() const { return impl && impl->demand; }

bool ncx_vision_pick_gpu(const std::string& mode, int dev, std::string* why) {
    if (mode == "cpu") {
        if (why) *why = "forced cpu";
        return false;
    }
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd <= dev) {
        cudaGetLastError();
        if (why) *why = "no CUDA device -> cpu";
        return false;
    }
    if (mode == "gpu") {
        if (why) *why = "forced gpu";
        return true;
    }
    cudaDeviceProp pr;
    if (cudaGetDeviceProperties(&pr, dev) != cudaSuccess) {
        if (why) *why = "cannot query device -> cpu";
        return false;
    }
    const double gib = (double)pr.totalGlobalMem / (1024.0 * 1024.0 * 1024.0);
    const bool g = pr.integrated || gib >= 22.0;
    if (why) {
        char b[160];
        std::snprintf(b, sizeof b, "%s %.1f GiB%s -> %s", pr.name, gib, pr.integrated ? " (integrated/UMA)" : "", g ? "gpu" : "cpu");
        *why = b;
    }
    return g;
}

void ncx_vision_image_tokens(int grid_h, int grid_w, std::vector<int>& ids, std::vector<int>& emb_row) {
    ids.clear();
    emb_row.clear();
    for (int r = 0; r < grid_h; ++r) {
        for (int c = 0; c < grid_w; ++c) {
            ids.push_back(10);
            emb_row.push_back(r * grid_w + c);
        }
        ids.push_back(r + 1 == grid_h ? 13 : 12);
        emb_row.push_back(-1);
    }
}

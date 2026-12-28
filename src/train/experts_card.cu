// src/train/experts_card.cu - the experts on a card.
//
// A batch is up to kGroup experts and kRows rows: the experts' blobs (resident, or streamed into a slot) become FP16 matrices in a
// scratch, the rows are gathered beside them, and cuBLAS runs a dense product per expert and matrix.  Rows travel as FP16 over their
// largest magnitude, so neither a gradient of 1e-9 nor an activation of 1e5 leaves FP16's range; products accumulate in FP32.
#include "experts_card.hpp"

#include "kernels/cuda/iq_kernels_quant.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <stdexcept>
#include <thread>

namespace basalt::train {
namespace {

constexpr int kGroup = 8;          // experts of a batch
constexpr int64_t kRows = 2048;     // rows of a batch
constexpr int kSlots = 4;           // batches of streamed blobs in flight
constexpr int kReaders = 4;         // threads that read the file into pinned memory
constexpr int64_t kSpan = 1024;     // rows a step of the copies between parts

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(what) + ": cuBLAS status " + std::to_string((int) s));
}

// ---------------------------------------------------------------- kernels
// superblock i (256 values) of expert q: the gate/up matrix, then the down matrix; tail_off: of the blob's FP32 factors {gate, up, down}, 0: none
__global__ void __launch_bounds__(128) dequant_kernel(const uint8_t* const* __restrict__ blob, int gu_type, int d_type, int64_t down_off,
                                                      int64_t tail_off, int64_t n_gu, int64_t n_down, int experts, __half* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    const int64_t per = n_gu + n_down, q = i / per, s = i % per;
    if (q >= experts) return;
    __half* o = out + (q * per + s) * 256;
    const float f = tail_off != 0 ? ((const float*) (blob[q] + tail_off))[s < n_gu / 2 ? 0 : s < n_gu ? 1 : 2] : 1.0f;
    if (s < n_gu) kernels::dq_dispatch<__half>(gu_type, blob[q], s, o, threadIdx.x & 31, f);
    else kernels::dq_dispatch<__half>(d_type, blob[q] + down_off, s - n_gu, o, threadIdx.x & 31, f);
}

__device__ __forceinline__ float block_max(float v, float* shared) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    return fmaxf(fmaxf(shared[0], shared[1]), fmaxf(shared[2], shared[3]));
}
__device__ __forceinline__ float block_sum(float v, float* shared) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) shared[threadIdx.x >> 5] = v;
    __syncthreads();
    return shared[0] + shared[1] + shared[2] + shared[3];
}

// a row a block
__global__ void __launch_bounds__(128) pack_kernel(const float* __restrict__ src, int width, __half* __restrict__ dst,
                                                   float* __restrict__ scale) {
    __shared__ float red[4];
    const float* s = src + (int64_t) blockIdx.x * width;
    __half* d = dst + (int64_t) blockIdx.x * width;
    float m = 0.0f;
    for (int c = threadIdx.x; c < width; c += 128) m = fmaxf(m, fabsf(s[c]));
    m = block_max(m, red);
    const float inv = m > 0.0f ? 1.0f / m : 0.0f;
    for (int c = threadIdx.x; c < width; c += 128) d[c] = __float2half(s[c] * inv);
    if (threadIdx.x == 0) scale[blockIdx.x] = m;
}
__global__ void __launch_bounds__(128) unpack_add_kernel(const __half* __restrict__ src, const float* __restrict__ scale, int width,
                                                         float* __restrict__ dst) {
    const float m = scale[blockIdx.x];
    const int64_t o = (int64_t) blockIdx.x * width;
    for (int c = threadIdx.x; c < width; c += 128) dst[o + c] += m * __half2float(src[o + c]);
}
__global__ void __launch_bounds__(128) gather_kernel(const uint4* __restrict__ src, const int32_t* __restrict__ token, int words,
                                                     uint4* __restrict__ dst) {
    const uint4* s = src + (int64_t) token[blockIdx.x] * words;
    uint4* d = dst + (int64_t) blockIdx.x * words;
    for (int c = threadIdx.x; c < words; c += 128) d[c] = s[c];
}

// h = silu(g) u of rows of [gate | up] products of scaled x rows, over its largest magnitude; coef = weight * that magnitude
__global__ void __launch_bounds__(128) swiglu_kernel(const float* __restrict__ gu, const int32_t* __restrict__ token,
                                                     const float* __restrict__ xs, const float* __restrict__ weight, int F,
                                                     __half* __restrict__ h, float* __restrict__ coef) {
    __shared__ float red[4];
    const int r = blockIdx.x;
    const float* p = gu + (int64_t) r * 2 * F;
    const float s = xs[token[r]];
    float v[8], m = 0.0f;   // F <= 1024
    int n = 0;
    for (int c = threadIdx.x; c < F; c += 128, ++n) {
        const float g = s * p[c], u = s * p[F + c];
        v[n] = g / (1.0f + expf(-g)) * u;
        m = fmaxf(m, fabsf(v[n]));
    }
    m = block_max(m, red);
    const float inv = m > 0.0f ? 1.0f / m : 0.0f;
    n = 0;
    for (int c = threadIdx.x; c < F; c += 128, ++n) h[(int64_t) r * F + c] = __float2half(v[n] * inv);
    if (threadIdx.x == 0) coef[r] = weight[r] * m;
}
// v = down^T g_y (both scaled): g_w = <v, h>, and the gradient at the gate and up products, over its largest magnitude
__global__ void __launch_bounds__(128) swiglu_grad_kernel(const float* __restrict__ gu, const float* __restrict__ v,
                                                          const int32_t* __restrict__ token, const float* __restrict__ xs,
                                                          const float* __restrict__ gs, const float* __restrict__ weight, int F,
                                                          __half* __restrict__ in, float* __restrict__ coef, float* __restrict__ g_w) {
    __shared__ float red[4];
    const int r = blockIdx.x, t = token[r];
    const float* p = gu + (int64_t) r * 2 * F;
    const float* q = v + (int64_t) r * F;
    const float s = xs[t], sg = gs[t], w = weight[r];
    float a[8], b[8], m = 0.0f, dot = 0.0f;
    int n = 0;
    for (int c = threadIdx.x; c < F; c += 128, ++n) {
        const float g = s * p[c], u = s * p[F + c], y = 1.0f / (1.0f + expf(-g));
        dot += q[c] * (g * y * u);
        a[n] = q[c] * (y * (1.0f + g * (1.0f - y)) * u);
        b[n] = q[c] * (g * y);
        m = fmaxf(m, fmaxf(fabsf(a[n]), fabsf(b[n])));
    }
    m = block_max(m, red);
    const float inv = m > 0.0f ? 1.0f / m : 0.0f;
    n = 0;
    for (int c = threadIdx.x; c < F; c += 128, ++n) {
        in[(int64_t) r * 2 * F + c] = __float2half(a[n] * inv);
        in[(int64_t) r * 2 * F + F + c] = __float2half(b[n] * inv);
    }
    __syncthreads();
    dot = block_sum(dot, red);
    if (threadIdx.x == 0) {
        coef[r] = w * sg * m;
        g_w[r] = sg * dot;
    }
}
// out[t] += sum of coef[r] * rows[r] over the batch's rows r of token t, in order: a token a block
__global__ void __launch_bounds__(128) combine_kernel(const float* __restrict__ rows, const float* __restrict__ coef,
                                                      const int32_t* __restrict__ token, const int32_t* __restrict__ start,
                                                      const int32_t* __restrict__ row, int width, float* __restrict__ out) {
    const int a = start[blockIdx.x], b = start[blockIdx.x + 1];
    float* o = out + (int64_t) token[blockIdx.x] * width;
    for (int c = threadIdx.x; c < width; c += 128) {
        float s = 0.0f;
        for (int j = a; j < b; ++j) s = fmaf(coef[row[j]], rows[(int64_t) row[j] * width + c], s);
        o[c] += s;
    }
}

struct Piece {
    int32_t expert;
    int64_t begin, count;   // rows of the call
};
struct Batch {
    std::vector<Piece> pieces;
    int64_t rows = 0;
    int64_t row0 = 0, tok0 = 0, start0 = 0, n_tok = 0;   // where the batch's entries lie in the uploaded arrays
    int stream = -1;                                      // the streamed batch's number, -1: resident
};

}  // namespace

HostRows::HostRows(int64_t rows, int64_t width) {
    ck(cudaHostAlloc((void**) &v, (size_t) (rows * width) * 2, cudaHostAllocPortable), "pinned rows");
    const cudaError_t e = cudaHostAlloc((void**) &scale, (size_t) rows * 4, cudaHostAllocPortable);
    if (e != cudaSuccess) cudaFreeHost(v);
    ck(e, "pinned row scales");
}
HostRows::~HostRows() {
    cudaFreeHost(v);
    cudaFreeHost(scale);
}
void HostRows::restart() {
    std::lock_guard<std::mutex> lk(mu_);
    rows_ = 0;
    failed_ = false;
}
void HostRows::written(int64_t rows) {
    std::lock_guard<std::mutex> lk(mu_);
    rows_ = rows;
    cv_.notify_all();
}
void HostRows::fail() {
    std::lock_guard<std::mutex> lk(mu_);
    failed_ = true;
    cv_.notify_all();
}
void HostRows::wait(int64_t rows) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return failed_ || rows_ >= rows; });
    if (failed_) throw std::runtime_error("another part of the call failed");
}

// The CPUs of the card's NUMA node ("0-15,32-47"), empty when the system does not say: its pinned memory and the threads that fill it stay
// beside the card.
static std::vector<int> cpus_near(int device) {
    char id[32] = {};
    if (cudaDeviceGetPCIBusId(id, sizeof id, device) != cudaSuccess) return {};
    for (char* p = id; *p; ++p) *p = (char) std::tolower(*p);
    int node = -1;
    std::string bus(id), list;
    if (bus.size() > 12) bus = bus.substr(bus.size() - 12);
    std::ifstream("/sys/bus/pci/devices/" + bus + "/numa_node") >> node;
    std::vector<int> cpus;
    if (node < 0 || !(std::ifstream("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist") >> list)) return cpus;
    for (size_t at = 0; at < list.size();) {
        const size_t end = std::min(list.find(',', at), list.size()), dash = list.find('-', at);
        const int a = std::stoi(list.substr(at)), b = dash < end ? std::stoi(list.substr(dash + 1)) : a;
        for (int c = a; c <= b; ++c) cpus.push_back(c);
        at = end + 1;
    }
    return cpus;
}

// The experts streamed ahead of their layer's call.
struct Next {
    int64_t layer = -1;                // -1: none
    uint64_t epoch = 0;                // of the RAM copy they are read from
    std::vector<int32_t> experts;      // in the order they come; expert i goes to place i of the room
    std::vector<uint8_t> wanted;       // [n_expert], once `called`
    std::atomic<bool> called{false}, stop{false};
    std::mutex mu;
    std::condition_variable cv;
    int64_t queued = 0;                // the copies of so many are queued, or left out
    bool ended = false;
    double seconds = 0;
    int64_t bytes = 0;
    std::future<void> job;
};

struct Card::Impl {
    const Pack& pack;
    int64_t N, F, max_tokens, max_rows;
    size_t blob_max = 0;
    cublasHandle_t blas = nullptr;
    std::vector<int> near;             // the CPUs beside the card
    int dev_id;
    cudaStream_t cs = nullptr, copy = nullptr, back = nullptr;   // products, expert copies, rows to the host
    std::vector<std::future<void>> sending;                      // the input rows on their way to the host
    std::vector<uint8_t*> at;          // [layer * n_expert + expert] the resident blob
    std::vector<void*> dev, pinned;    // everything to free
    __half* in[2] = {};                // x and g_y rows [T][N]
    float* in_scale[2] = {};
    float* sum = nullptr;              // [T][N]
    __half* w = nullptr;               // [kGroup][3 F N]: gate, up, down
    __half *rx = nullptr, *rg = nullptr, *rh = nullptr;   // gathered x [kRows][N], g_y [kRows][N], h or the gate/up gradient [kRows][2 F]
    float *gu = nullptr, *v = nullptr, *out = nullptr;    // products [kRows][2 F], [kRows][F], [kRows][N]
    float* coef = nullptr;
    float *g_w = nullptr, *g_w_host = nullptr;            // [max_rows]
    int32_t *meta = nullptr, *meta_host = nullptr;        // the call's row arrays and blob pointers
    size_t meta_words = 0;
    uint8_t *slot = nullptr, *slot_host = nullptr;        // [kSlots][kGroup][blob_max]
    cudaEvent_t copied[kSlots] = {}, used[kSlots] = {}, packed[2] = {};
    Next next;
    uint8_t* room = nullptr;           // [kAhead][blob_max]: the experts streamed ahead
    cudaEvent_t landed[kAhead / kGroup] = {};
    ThreadPool readers;

    Impl(const Pack& p, int device) : pack(p), near(cpus_near(device)), dev_id(device), readers(kReaders, near) {}

    template <class T>
    T* device(int64_t n, const char* what) {
        void* p = nullptr;
        ck(cudaMalloc(&p, (size_t) n * sizeof(T)), what);
        dev.push_back(p);
        return (T*) p;
    }
    template <class T>
    T* host(int64_t n, const char* what) {
        void* p = nullptr;
        ck(cudaHostAlloc(&p, (size_t) n * sizeof(T), 0), what);
        pinned.push_back(p);
        return (T*) p;
    }
    // waits for the rows on their way to the host; the second transfer looks at the first, so it ends first
    void settle(bool report) {
        std::exception_ptr bad;
        for (; !sending.empty(); sending.pop_back()) {
            try {
                sending.back().get();
            } catch (...) {
                bad = std::current_exception();
            }
        }
        if (bad && report) std::rethrow_exception(bad);
    }
    void free_all() {
        next.stop = true;
        if (next.job.valid()) next.job.wait();
        settle(false);
        if (cs != nullptr) cudaStreamSynchronize(cs);
        if (copy != nullptr) cudaStreamSynchronize(copy);
        if (back != nullptr) cudaStreamSynchronize(back);
        if (blas != nullptr) cublasDestroy(blas);
        for (int i = 0; i < kSlots; ++i) {
            if (copied[i] != nullptr) cudaEventDestroy(copied[i]);
            if (used[i] != nullptr) cudaEventDestroy(used[i]);
        }
        for (cudaEvent_t e : packed)
            if (e != nullptr) cudaEventDestroy(e);
        for (cudaEvent_t e : landed)
            if (e != nullptr) cudaEventDestroy(e);
        for (void* p : dev) cudaFree(p);
        for (void* p : pinned) cudaFreeHost(p);
        if (cs != nullptr) cudaStreamDestroy(cs);
        if (copy != nullptr) cudaStreamDestroy(copy);
        if (back != nullptr) cudaStreamDestroy(back);
    }
    // rows [0, T) of `which` (packed) to the host, a span at a time
    void send(Input which, int64_t T, HostRows& out) {
        ck(cudaMemcpyAsync(out.scale, in_scale[which], (size_t) T * 4, cudaMemcpyDeviceToHost, back), "rows to host");
        for (int64_t a = 0; a < T; a += kSpan) {
            const int64_t n = std::min(kSpan, T - a);
            ck(cudaMemcpyAsync(out.v + a * N, in[which] + a * N, (size_t) (n * N) * 2, cudaMemcpyDeviceToHost, back), "rows to host");
            ck(cudaStreamSynchronize(back), "rows to host");
            out.written(a + n);
        }
    }
    void receive(Input which, int64_t T, HostRows& from) {
        for (int64_t a = 0; a < T; a += kSpan) {
            const int64_t n = std::min(kSpan, T - a);
            from.wait(a + n);
            ck(cudaMemcpyAsync(in[which] + a * N, from.v + a * N, (size_t) (n * N) * 2, cudaMemcpyHostToDevice, cs), "rows to card");
        }
        ck(cudaMemcpyAsync(in_scale[which], from.scale, (size_t) T * 4, cudaMemcpyHostToDevice, cs), "rows to card");
    }

    // `n` experts (layer * n_expert + expert) through slot s to `d` on the card, side by side, from the engine's RAM copy (`epoch` != 0) or
    // the file; each one's copy to the card is queued on `copy` as soon as it is read
    void fetch(int s, int n, const std::function<int64_t(int)>& which, uint8_t* d, uint64_t epoch) {
        uint8_t* h = slot_host + (size_t) s * kGroup * blob_max;
        std::vector<int> bad((size_t) n, 0);
        readers.run(n, [&](int64_t i, int) {
            const int64_t id = which((int) i), l = id / pack.n_expert, e = id % pack.n_expert;
            if (id < 0) return;   // left out
            const uint64_t off = pack.at(l, e), bytes = pack.layers[(size_t) l].bytes;
            if (epoch != 0) std::memcpy(h + (size_t) i * blob_max, pack.ram->base + pack.ram->at[(size_t) id], bytes);
            for (uint64_t done = epoch != 0 ? bytes : 0; done < bytes;) {
                const ssize_t g = pread(pack.fd, h + (size_t) i * blob_max + done, bytes - done, (off_t) (off + done));
                if (g <= 0) { bad[(size_t) i] = 1; return; }
                done += (uint64_t) g;
            }
            if (cudaSetDevice(dev_id) != cudaSuccess ||
                cudaMemcpyAsync(d + (size_t) i * blob_max, h + (size_t) i * blob_max, bytes, cudaMemcpyHostToDevice, copy) != cudaSuccess)
                bad[(size_t) i] = 2;
        });
        for (int b : bad)
            if (b) throw std::runtime_error(b == 1 ? "cannot read an expert from " + pack.path : "cannot copy an expert to the card");
    }

    uint8_t* slot_at(int s) const { return slot + (size_t) s * kGroup * blob_max; }

    // the thread of `Card::ahead`
    void bring() {
        const double t0 = now();
        try {
            run_on(near);
            ck(cudaSetDevice(dev_id), "cudaSetDevice");
            const int64_t n = (int64_t) next.experts.size();
            for (int64_t a = 0; a < n && !next.stop; a += kGroup) {
                const int s = (int) (a / kGroup % kSlots), g = (int) std::min<int64_t>(kGroup, n - a);
                const bool called = next.called;
                ck(cudaEventSynchronize(copied[s]), "event");
                fetch(s, g, [&](int i) {
                    const int32_t e = next.experts[(size_t) (a + i)];
                    return called && !next.wanted[(size_t) e] ? -1 : next.layer * pack.n_expert + e;
                }, room + (size_t) a * blob_max, next.epoch);
                next.bytes += g * (int64_t) pack.layers[(size_t) next.layer].bytes;
                ck(cudaEventRecord(copied[s], copy), "event");
                ck(cudaEventRecord(landed[a / kGroup], copy), "event");
                std::lock_guard<std::mutex> lk(next.mu);
                next.queued = std::min(n, a + kGroup);
                next.cv.notify_all();
            }
        } catch (const std::exception&) {   // the call that waits for them says so
        }
        next.seconds = now() - t0;
        std::lock_guard<std::mutex> lk(next.mu);
        next.ended = true;
        next.cv.notify_all();
    }
    // the products after this wait for the expert at place i of the room
    void land(int64_t i) {
        std::unique_lock<std::mutex> lk(next.mu);
        next.cv.wait(lk, [&] { return next.ended || next.queued > i; });
        if (next.queued <= i) throw std::runtime_error("experts streamed ahead did not come");
        lk.unlock();
        ck(cudaStreamWaitEvent(cs, landed[i / kGroup], 0), "event");
    }
    // the place of an expert streamed ahead, -1: it is none
    int64_t place(int64_t layer, int32_t e) const {
        const uint8_t* p = at[(size_t) (layer * pack.n_expert + e)];
        return p >= room && p < room + kAhead * (int64_t) blob_max ? (p - room) / (int64_t) blob_max : -1;
    }

    void product(bool transposed_w, const __half* X, const __half* W, float* Y, int64_t rows, int64_t n, int64_t k) {
        // W row-major [n][k]: Y [rows][n] = X [rows][k] W^T, or Y [rows][k] = X [rows][n] W
        const float one = 1.0f, zero = 0.0f;
        const int in_w = (int) (transposed_w ? k : n), out_w = (int) (transposed_w ? n : k);
        ck(cublasGemmEx(blas, transposed_w ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, out_w, (int) rows, in_w, &one, W, CUDA_R_16F, (int) k, X,
                        CUDA_R_16F, in_w, &zero, Y, CUDA_R_32F, out_w, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
           "cublasGemmEx");
    }
};

Card::Card(int device, const Pack& pack, const std::vector<int32_t>& resident, int64_t max_tokens, int64_t max_k)
    : p_(std::make_unique<Impl>(pack, device)), device_(device) {
    Impl& m = *p_;
    try {
        run_on(m.near);   // the constructor has a thread of its own (bt_attach)
        ck(cudaSetDevice(device), "cudaSetDevice");
        m.N = pack.n_embd;
        m.F = pack.n_ff;
        m.max_tokens = max_tokens;
        m.max_rows = max_tokens * max_k;
        for (const LayerFormat& f : pack.layers) m.blob_max = std::max(m.blob_max, (size_t) f.bytes);
        m.blob_max = (m.blob_max + 255) / 256 * 256;
        ck(cudaStreamCreateWithFlags(&m.cs, cudaStreamNonBlocking), "stream");
        ck(cudaStreamCreateWithFlags(&m.copy, cudaStreamNonBlocking), "stream");
        ck(cudaStreamCreateWithFlags(&m.back, cudaStreamNonBlocking), "stream");
        for (cudaEvent_t& e : m.packed) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
        for (cudaEvent_t& e : m.landed) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "event");
        for (int i = 0; i < kSlots; ++i) {
            ck(cudaEventCreateWithFlags(&m.copied[i], cudaEventDisableTiming), "event");
            ck(cudaEventCreateWithFlags(&m.used[i], cudaEventDisableTiming), "event");
        }
        const int64_t N = m.N, F = m.F;
        for (int i = 0; i < 2; ++i) {
            m.in[i] = m.device<__half>(max_tokens * N, "rows");
            m.in_scale[i] = m.device<float>(max_tokens, "row scales");
        }
        m.sum = m.device<float>(max_tokens * N, "sums");
        m.w = m.device<__half>(kGroup * 3 * F * N, "expert matrices");
        m.rx = m.device<__half>(kRows * N, "gathered rows");
        m.rg = m.device<__half>(kRows * N, "gathered gradients");
        m.rh = m.device<__half>(kRows * 2 * F, "hidden rows");
        m.gu = m.device<float>(kRows * 2 * F, "gate/up products");
        m.v = m.device<float>(kRows * F, "down gradients");
        m.out = m.device<float>(kRows * N, "outputs");
        m.coef = m.device<float>(kRows, "row factors");
        m.g_w = m.device<float>(m.max_rows, "weight gradients");
        m.g_w_host = m.host<float>(m.max_rows, "weight gradients");
        // token, weight, combine row, combine token, combine start (one more a batch), blob pointers
        m.meta_words = (size_t) (5 * m.max_rows + 4 * (pack.n_expert + m.max_rows / kRows + 2) * (kGroup + 1));
        m.meta = m.device<int32_t>((int64_t) m.meta_words, "row arrays");
        m.meta_host = m.host<int32_t>((int64_t) m.meta_words, "row arrays");
        m.slot = m.device<uint8_t>((int64_t) (kSlots * kGroup * m.blob_max), "streaming slots");
        m.slot_host = m.host<uint8_t>((int64_t) (kSlots * kGroup * m.blob_max), "streaming slots");
        m.room = m.device<uint8_t>(kAhead * (int64_t) m.blob_max, "experts ahead");
        ck(cublasCreate(&m.blas), "cublasCreate");
        ck(cublasSetStream(m.blas, m.cs), "cublasSetStream");

        // the resident experts, in file order through the slots
        std::vector<int32_t> order(resident);
        std::sort(order.begin(), order.end());
        size_t total = 0;
        auto bytes = [&](int32_t i) { return ((size_t) pack.layers[(size_t) (i / pack.n_expert)].bytes + 255) / 256 * 256; };
        for (int32_t i : order) total += bytes(i);
        uint8_t* arena = m.device<uint8_t>((int64_t) std::max<size_t>(total, 256), "resident experts");
        m.at.assign((size_t) (pack.n_layers * pack.n_expert), nullptr);
        for (size_t a = 0, s = 0; a < order.size(); a += kGroup, s = (s + 1) % kSlots) {
            const int n = (int) std::min<size_t>(kGroup, order.size() - a);
            ck(cudaEventSynchronize(m.used[s]), "expert copy");
            m.fetch((int) s, n, [&](int i) { return (int64_t) order[a + (size_t) i]; }, m.slot_at((int) s), pack.epoch);
            for (int i = 0; i < n; ++i) {
                const int32_t e = order[a + (size_t) i];
                ck(cudaMemcpyAsync(arena, m.slot + (s * kGroup + (size_t) i) * m.blob_max, bytes(e), cudaMemcpyDeviceToDevice, m.copy),
                   "expert copy");
                m.at[(size_t) e] = arena;
                arena += bytes(e);
            }
            ck(cudaEventRecord(m.used[s], m.copy), "event");
        }
        ck(cudaStreamSynchronize(m.copy), "expert copy");
    } catch (...) {
        m.free_all();
        throw;
    }
}

Card::~Card() {
    cudaSetDevice(device_);
    p_->free_all();
}

void Card::ahead(int64_t layer, const std::vector<int32_t>& experts) {
    Next& x = p_->next;
    if (experts.empty()) return;
    x.layer = layer;
    x.epoch = p_->pack.epoch;
    x.experts = experts;
    x.called = x.stop = x.ended = false;
    x.queued = x.bytes = 0;
    x.job = std::async(std::launch::async, [this] { p_->bring(); });
}

void Card::arrive(int64_t layer, const std::vector<int32_t>& start) {
    Impl& m = *p_;
    Next& x = m.next;
    if (x.layer < 0) return;
    const int64_t E = m.pack.n_expert;
    if (x.layer == layer && x.epoch == m.pack.epoch && !x.called) {
        x.wanted.resize((size_t) E);
        for (int64_t e = 0; e < E; ++e) x.wanted[(size_t) e] = start[(size_t) e + 1] > start[(size_t) e];
        x.called = true;
        for (size_t i = 0; i < x.experts.size(); ++i) m.at[(size_t) (layer * E + x.experts[i])] = m.room + i * m.blob_max;
        return;
    }
    x.stop = true;
    x.job.get();
    stats_.stream_s += x.seconds;
    stats_.bytes += x.bytes;
    if (x.called)
        for (int32_t e : x.experts) m.at[(size_t) (x.layer * E + e)] = nullptr;
    x.layer = -1;
}

bool Card::resident(int64_t layer, int64_t expert) const { return p_->at[(size_t) (layer * p_->pack.n_expert + expert)] != nullptr; }

void Card::input(Input which, const float* src, int64_t T, HostRows* host) {
    Impl& m = *p_;
    ck(cudaSetDevice(device_), "cudaSetDevice");
    pack_kernel<<<(unsigned) T, 128, 0, m.cs>>>(src, (int) m.N, m.in[which], m.in_scale[which]);
    ck(cudaGetLastError(), "pack_kernel");
    if (which == X) ck(cudaMemsetAsync(m.sum, 0, (size_t) (T * m.N) * 4, m.cs), "sums");
    if (host != nullptr) {
        ck(cudaEventRecord(m.packed[which], m.cs), "event");
        // x's rows, then g_y's, on one stream: the second waits for the first
        m.sending.push_back(std::async(std::launch::async, [this, &m, which, T, host, before = m.sending.empty() ? nullptr : &m.sending.back()] {
            try {
                if (before != nullptr) before->wait();
                ck(cudaSetDevice(device_), "cudaSetDevice");
                ck(cudaStreamWaitEvent(m.back, m.packed[which], 0), "event");
                m.send(which, T, *host);
            } catch (...) {
                host->fail();
                throw;
            }
        }));
    }
}

void Card::input(Input which, HostRows& in, int64_t T) {
    Impl& m = *p_;
    ck(cudaSetDevice(device_), "cudaSetDevice");
    m.receive(which, T, in);
    if (which == X) ck(cudaMemsetAsync(m.sum, 0, (size_t) (T * m.N) * 4, m.cs), "sums");
}

void Card::run(const Call& c, const std::vector<ExpertRows>& experts, const std::function<void()>& inputs) {
    Impl& m = *p_;
    m.settle(false);   // left by a call that failed
    m.sending.reserve(2);   // `input` keeps a pointer to the first
    if (experts.empty()) return inputs();
    const double t0 = now();
    ck(cudaSetDevice(device_), "cudaSetDevice");
    const LayerFormat& f = m.pack.layers[(size_t) c.layer];
    const int64_t N = m.N, F = m.F;

    // the batches: resident experts, those streamed ahead in the order they come, and streamed ones apart; then the first in turns with the
    // others, so that copies overlap products
    std::vector<Batch> kind[3];
    std::vector<ExpertRows> sorted(experts);
    std::stable_sort(sorted.begin(), sorted.end(),
                     [&](const ExpertRows& a, const ExpertRows& b) { return m.place(c.layer, a.expert) < m.place(c.layer, b.expert); });
    for (const ExpertRows& e : sorted) {
        std::vector<Batch>& b = kind[!resident(c.layer, e.expert) ? 2 : m.place(c.layer, e.expert) >= 0 ? 1 : 0];
        for (int64_t a = 0; a < e.count;) {
            if (b.empty() || b.back().rows == kRows || (int) b.back().pieces.size() == kGroup) b.emplace_back();
            const int64_t n = std::min(e.count - a, kRows - b.back().rows);
            b.back().pieces.push_back({e.expert, e.begin + a, n});
            b.back().rows += n;
            a += n;
        }
    }
    std::vector<Batch> batches;
    for (size_t i = 0; i < kind[2].size(); ++i) {
        kind[2][i].stream = (int) i;
        kind[1].push_back(std::move(kind[2][i]));
    }
    for (size_t i = 0; i < std::max(kind[0].size(), kind[1].size()); ++i)
        for (int s = 0; s < 2; ++s)
            if (i < kind[s].size()) batches.push_back(std::move(kind[s][i]));

    // the row arrays of every batch, uploaded at once
    int64_t rows = 0;
    for (const Batch& b : batches) rows += b.rows;
    const int64_t nb = (int64_t) batches.size();
    if (rows > m.max_rows) throw std::runtime_error("more rows than the card was attached for");
    int32_t* h = m.meta_host;
    const int64_t o_tok = 0, o_w = rows, o_row = 2 * rows, o_utok = 3 * rows, o_start = 4 * rows,
                  o_ptr = (5 * rows + nb + 1) / 2 * 2, words = o_ptr + 2 * nb * kGroup;
    if ((size_t) words > m.meta_words) throw std::runtime_error("more batches than the card was attached for");
    std::vector<int32_t> pick((size_t) rows), order;
    int64_t r = 0, ut = 0, st = 0;
    for (int64_t bi = 0; bi < nb; ++bi) {
        Batch& b = batches[(size_t) bi];
        b.row0 = r;
        b.tok0 = ut;
        b.start0 = st;
        for (size_t q = 0; q < b.pieces.size(); ++q) {
            const Piece& p = b.pieces[q];
            std::copy_n(c.token.data() + p.begin, p.count, h + o_tok + r);
            std::memcpy(h + o_w + r, c.weight.data() + p.begin, (size_t) p.count * 4);
            std::copy_n(c.pick.data() + p.begin, p.count, pick.data() + r);
            r += p.count;
            const uint8_t* blob = b.stream < 0 ? m.at[(size_t) (c.layer * m.pack.n_expert + p.expert)]
                                               : m.slot + ((size_t) (b.stream % kSlots) * kGroup + q) * m.blob_max;
            std::memcpy(h + o_ptr + 2 * (bi * kGroup + (int64_t) q), &blob, 8);
        }
        const int32_t* tok = h + o_tok + b.row0;
        order.resize((size_t) b.rows);
        for (int64_t i = 0; i < b.rows; ++i) order[(size_t) i] = (int32_t) i;
        std::stable_sort(order.begin(), order.end(), [&](int32_t i, int32_t j) { return tok[i] < tok[j]; });
        for (int64_t i = 0; i < b.rows; ++i) {
            h[o_row + b.row0 + i] = order[(size_t) i];
            if (i == 0 || tok[order[(size_t) i]] != tok[order[(size_t) i - 1]]) {
                h[o_utok + ut++] = tok[order[(size_t) i]];
                h[o_start + st++] = (int32_t) i;
            }
        }
        h[o_start + st++] = (int32_t) b.rows;
        b.n_tok = ut - b.tok0;
    }
    ck(cudaMemcpyAsync(m.meta, h, (size_t) words * 4, cudaMemcpyHostToDevice, m.cs), "row arrays");

    // The reader thread fills the slots ahead of the products.  submitted: batches whose copy is queued; done: whose products are.
    std::mutex mu;
    std::condition_variable cv;
    int submitted = 0, done = 0;
    bool failed = false;
    std::string fail;
    std::vector<const Batch*> streamed;
    for (const Batch& b : batches)
        if (b.stream >= 0) streamed.push_back(&b);
    std::thread reader;
    if (!streamed.empty())
        reader = std::thread([&] {
            const double s0 = now();
            try {
                run_on(m.near);
                ck(cudaSetDevice(device_), "cudaSetDevice");
                if (m.next.job.valid()) m.next.job.wait();   // the slots are its own until then
                for (int s = 0; s < kSlots; ++s) ck(cudaEventSynchronize(m.copied[s]), "event");
                for (int i = 0; i < (int) streamed.size(); ++i) {
                    const int s = i % kSlots;
                    if (i >= kSlots) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return failed || done > i - kSlots; });
                        if (failed) return;
                        lk.unlock();
                        ck(cudaEventSynchronize(m.used[s]), "event");
                    }
                    const Batch& b = *streamed[(size_t) i];
                    m.fetch(s, (int) b.pieces.size(), [&](int q) { return c.layer * m.pack.n_expert + b.pieces[(size_t) q].expert; }, m.slot_at(s),
                            m.pack.epoch);
                    ck(cudaEventRecord(m.copied[s], m.copy), "event");
                    std::lock_guard<std::mutex> lk(mu);
                    submitted = i + 1;
                    cv.notify_all();
                }
                ck(cudaStreamSynchronize(m.copy), "expert copy");
            } catch (const std::exception& e) {
                std::lock_guard<std::mutex> lk(mu);
                failed = true;
                fail = e.what();
                cv.notify_all();
            }
            stats_.stream_s += now() - s0;
        });
    try {
        inputs();
        for (int64_t bi = 0; bi < nb; ++bi) {
            const Batch& b = batches[(size_t) bi];
            if (b.stream >= 0) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return failed || submitted > b.stream; });
                if (failed) break;
                lk.unlock();
                ck(cudaStreamWaitEvent(m.cs, m.copied[b.stream % kSlots], 0), "event");
                stats_.bytes += (int64_t) (b.pieces.size() * f.bytes);
            } else if (const int64_t i = m.place(c.layer, b.pieces.back().expert); i >= 0) {
                m.land(i);
            }
            const int32_t* tok = m.meta + o_tok + b.row0;
            const float* w = (const float*) (m.meta + o_w + b.row0);
            const int64_t n_gu = 2 * F * N / 256, n_down = F * N / 256, experts_n = (int64_t) b.pieces.size();
            dequant_kernel<<<(unsigned) ((experts_n * (n_gu + n_down) + 3) / 4), 128, 0, m.cs>>>(
                (const uint8_t* const*) (m.meta + o_ptr + 2 * bi * kGroup), f.gu_type, f.d_type, (int64_t) f.down_off, (int64_t) f.tail_off, n_gu, n_down,
                (int) experts_n, m.w);
            gather_kernel<<<(unsigned) b.rows, 128, 0, m.cs>>>((const uint4*) m.in[X], tok, (int) (N / 8), (uint4*) m.rx);
            if (c.backward) gather_kernel<<<(unsigned) b.rows, 128, 0, m.cs>>>((const uint4*) m.in[G], tok, (int) (N / 8), (uint4*) m.rg);
            ck(cudaGetLastError(), "expert kernels");
            auto each = [&](auto&& fn) {
                for (int64_t q = 0, a = 0; q < experts_n; a += b.pieces[(size_t) q++].count)
                    fn(m.w + q * 3 * F * N, a, b.pieces[(size_t) q].count);
            };
            each([&](const __half* W, int64_t a, int64_t n) { m.product(true, m.rx + a * N, W, m.gu + a * 2 * F, n, 2 * F, N); });
            if (!c.backward) {
                swiglu_kernel<<<(unsigned) b.rows, 128, 0, m.cs>>>(m.gu, tok, m.in_scale[X], w, (int) F, m.rh, m.coef);
                each([&](const __half* W, int64_t a, int64_t n) { m.product(true, m.rh + a * F, W + 2 * F * N, m.out + a * N, n, N, F); });
            } else {
                each([&](const __half* W, int64_t a, int64_t n) { m.product(false, m.rg + a * N, W + 2 * F * N, m.v + a * F, n, N, F); });
                swiglu_grad_kernel<<<(unsigned) b.rows, 128, 0, m.cs>>>(m.gu, m.v, tok, m.in_scale[X], m.in_scale[G], w, (int) F, m.rh,
                                                                        m.coef, m.g_w + b.row0);
                each([&](const __half* W, int64_t a, int64_t n) { m.product(false, m.rh + a * 2 * F, W, m.out + a * N, n, 2 * F, N); });
            }
            combine_kernel<<<(unsigned) b.n_tok, 128, 0, m.cs>>>(m.out, m.coef, m.meta + o_utok + b.tok0, m.meta + o_start + b.start0,
                                                                 m.meta + o_row + b.row0, (int) N, m.sum);
            ck(cudaGetLastError(), "expert kernels");
            if (b.stream >= 0) {
                ck(cudaEventRecord(m.used[b.stream % kSlots], m.cs), "event");
                std::lock_guard<std::mutex> lk(mu);
                done = b.stream + 1;
                cv.notify_all();
            }
        }
        if (c.backward) ck(cudaMemcpyAsync(m.g_w_host, m.g_w, (size_t) rows * 4, cudaMemcpyDeviceToHost, m.cs), "weight gradients");
        ck(cudaStreamSynchronize(m.cs), "experts");
    } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lk(mu);
        failed = true;
        fail = e.what();
        cv.notify_all();
    }
    if (reader.joinable()) reader.join();
    if (failed) throw std::runtime_error(fail);
    if (c.backward)
        for (int64_t i = 0; i < rows; ++i) c.g_w[pick[(size_t) i]] = m.g_w_host[i];
    stats_.rows += rows;
    stats_.run_s += now() - t0;
}

void Card::result(int64_t T, HostRows& out) {
    Impl& m = *p_;
    ck(cudaSetDevice(device_), "cudaSetDevice");
    // the call's inputs are done with: x's rows hold the packed sum
    pack_kernel<<<(unsigned) T, 128, 0, m.cs>>>(m.sum, (int) m.N, m.in[X], m.in_scale[X]);
    ck(cudaGetLastError(), "pack_kernel");
    ck(cudaStreamSynchronize(m.cs), "pack_kernel");
    m.send(X, T, out);
}

void Card::result(int64_t T, const std::vector<HostRows*>& others, float* dst) {
    Impl& m = *p_;
    ck(cudaSetDevice(device_), "cudaSetDevice");
    m.settle(true);   // x's rows give their place to the others' sums
    for (HostRows* o : others) {
        m.receive(X, T, *o);
        unpack_add_kernel<<<(unsigned) T, 128, 0, m.cs>>>(m.in[X], m.in_scale[X], (int) m.N, m.sum);
        ck(cudaGetLastError(), "unpack_add_kernel");
    }
    ck(cudaMemcpyAsync(dst, m.sum, (size_t) (T * m.N) * 4, cudaMemcpyDeviceToDevice, m.cs), "result");
    ck(cudaStreamSynchronize(m.cs), "result");
}

}  // namespace basalt::train

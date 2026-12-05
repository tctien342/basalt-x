// src/models/qwen4exp/kernels/lora.cu - see include/basalt/models/qwen4exp/kernels/lora.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"

#include <cuda_runtime.h>

#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int kAdapters = 32;
constexpr int kDevices = 64;
constexpr int THREADS = 256;

struct HeadParams {
    const uint16_t* a[kAdapters];
    const uint16_t* b[kAdapters];
    int rank[kAdapters];
    int off[kAdapters];   // the adapter's first entry in a row's packed A x
    float scale[kAdapters];
    uint32_t mask = 0;
    int R = 0;            // the packed width: every head adapter's rank
    int N = 0, V = 0;
};

std::vector<std::string> g_names;
uint32_t g_runnable = 0;
std::vector<LoraHeadHost> g_head;
HeadParams g_host_params;      // device pointers empty: the layout only
bool g_head_dev_set[kDevices]{};
HeadParams g_head_dev[kDevices];   // process lifetime; never changed after capture

int cur_device() {
    int d = -1;
    return cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < kDevices ? d : -1;
}

__device__ __forceinline__ float bf16f(uint16_t x) { return __uint_as_float((uint32_t) x << 16); }

// one block per row: u[t, off_i + j] = scale_i * A_i[j] . h_t for each head adapter i of the row's mask
__global__ void head_down(HeadParams p, const float* h, const uint32_t* row_masks, float* scratch, int T) {
    extern __shared__ float hs[];
    const int t = blockIdx.x;
    const uint32_t m = row_masks[t] & p.mask;
    uint32_t* masks = reinterpret_cast<uint32_t*>(scratch);
    float* u = scratch + T;
    if (threadIdx.x == 0) masks[t] = m;
    if (m == 0) return;   // the whole block: the mask is the row's
    for (int k = threadIdx.x; k < p.N; k += blockDim.x) hs[k] = h[(size_t) t * p.N + k];
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (uint32_t mm = m; mm != 0; mm &= mm - 1) {
        const int i = __ffs(mm) - 1;
        for (int j = warp; j < p.rank[i]; j += nw) {
            const uint16_t* a = p.a[i] + (size_t) j * p.N;
            float s = 0.0f;
            for (int k = lane; k < p.N; k += 32) s += bf16f(a[k]) * hs[k];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) u[(size_t) t * p.R + p.off[i] + j] = p.scale[i] * s;
        }
    }
}

// one thread per vocabulary row v: logits[t, v] += B_i[v] . u[t, off_i ..] over the row's adapters, in bit order
__global__ void head_up(HeadParams p, float* logits, const float* scratch, int T) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= p.V) return;
    const uint32_t* masks = reinterpret_cast<const uint32_t*>(scratch);
    const float* u = scratch + T;
    for (int t = 0; t < T; ++t) {
        uint32_t m = masks[t];
        if (m == 0) continue;
        float acc = 0.0f;
        for (; m != 0; m &= m - 1) {
            const int i = __ffs(m) - 1;
            const uint16_t* b = p.b[i] + (size_t) v * p.rank[i];
            const float* ut = u + (size_t) t * p.R + p.off[i];
            for (int j = 0; j < p.rank[i]; ++j) acc += bf16f(b[j]) * ut[j];
        }
        logits[(size_t) t * p.V + v] += acc;
    }
}

}  // namespace

void lora_register(const std::vector<std::string>& names, uint32_t runnable) {
    g_names = names;
    g_runnable = runnable;
}
const std::vector<std::string>& lora_names() { return g_names; }
uint32_t lora_runnable_mask() { return g_runnable; }
std::string lora_info() {
    std::string s;
    for (size_t i = 0; i < g_names.size(); ++i)
        s += (i ? "," : "") + g_names[i] + ((g_runnable >> i) & 1u ? ":r" : ":-");
    return s;
}

bool lora_head_set(std::vector<LoraHeadHost> adapters, int64_t n_embd, int64_t n_vocab, std::string& err) {
    HeadParams p{};
    p.N = (int) n_embd;
    p.V = (int) n_vocab;
    for (const LoraHeadHost& a : adapters) {
        if (a.bit < 0 || a.bit >= kAdapters || (p.mask >> a.bit) & 1u || a.rank < 1 ||
            a.a.size() != (size_t) a.rank * (size_t) n_embd || a.b.size() != (size_t) n_vocab * (size_t) a.rank) {
            err = "lora: a head adapter of the wrong shape";
            return false;
        }
        p.mask |= 1u << a.bit;
        p.rank[a.bit] = a.rank;
        p.off[a.bit] = p.R;
        p.scale[a.bit] = a.scale;
        p.R += a.rank;
    }
    if (p.N < 1 || p.N > 16384) { err = "lora: unsupported head width"; return false; }
    g_head = std::move(adapters);
    g_host_params = p;
    return true;
}

uint32_t lora_head_mask() { return g_host_params.mask; }

bool lora_head_replicate(int64_t n_embd, int64_t n_vocab, std::string& err) {
    if (g_host_params.mask == 0) return true;
    if (n_embd != g_host_params.N || n_vocab != g_host_params.V) {
        err = "lora: the head adapters are " + std::to_string(g_host_params.N) + " x " + std::to_string(g_host_params.V) +
              ", the head is " + std::to_string(n_embd) + " x " + std::to_string(n_vocab);
        return false;
    }
    const int d = cur_device();
    if (d < 0) { err = "lora: unsupported CUDA device"; return false; }
    if (g_head_dev_set[d]) return true;
    HeadParams p = g_host_params;
    for (const LoraHeadHost& a : g_head) {
        void* da = nullptr;
        void* db = nullptr;
        if (cudaMalloc(&da, a.a.size() * 2) != cudaSuccess || cudaMalloc(&db, a.b.size() * 2) != cudaSuccess ||
            basalt::core::device_copy(da, a.a.data(), a.a.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            basalt::core::device_copy(db, a.b.data(), a.b.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
            if (da) cudaFree(da);
            if (db) cudaFree(db);
            err = std::string("lora: head upload: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        p.a[a.bit] = (const uint16_t*) da;
        p.b[a.bit] = (const uint16_t*) db;
    }
    g_head_dev[d] = p;
    g_head_dev_set[d] = true;
    return true;
}

int64_t lora_head_scratch_floats(int T) { return (int64_t) T * (g_host_params.R + 1); }

void lora_head_apply(float* logits, const float* h, int T, const uint32_t* row_masks, float* scratch,
                     cudaStream_t stream) {
    if (T < 1 || g_host_params.mask == 0) return;
    const int d = cur_device();
    if (d < 0 || !g_head_dev_set[d]) throw std::runtime_error("lora: head tables not on this device (lora_head_replicate)");
    const HeadParams& p = g_head_dev[d];
    head_down<<<(unsigned) T, THREADS, (size_t) p.N * sizeof(float), stream>>>(p, h, row_masks, scratch, T);
    head_up<<<(unsigned) ((p.V + THREADS - 1) / THREADS), THREADS, 0, stream>>>(p, logits, scratch, T);
    const cudaError_t st = cudaPeekAtLastError();
    if (st != cudaSuccess) throw std::runtime_error(std::string("lora: head launch: ") + cudaGetErrorString(st));
}

}  // namespace basalt::kernels

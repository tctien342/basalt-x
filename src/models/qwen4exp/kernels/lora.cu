// src/models/qwen4exp/kernels/lora.cu - see include/basalt/models/qwen4exp/kernels/lora.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <map>
#include <mutex>
#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int kAdapters = 32;
constexpr int kDevices = 64;
constexpr int THREADS = 256;
constexpr int UP_ROWS = 16;      // rows per up-kernel block (a prefill chunk's rows in tiles)
constexpr int kHeadKind = 0;

struct ModParams {
    const uint16_t* a[kAdapters];
    const uint16_t* b[kAdapters];
    int rank[kAdapters];
    int off[kAdapters];   // the adapter's first entry in a row's packed A x
    float scale[kAdapters];
    uint32_t mask = 0;
    int R = 0;            // the packed width: every adapter's rank
    int N = 0, V = 0;     // in, out
};

int key_of(int kind, int64_t layer) { return kind * 4096 + (int) (layer + 1); }

std::vector<std::string> g_names;
uint32_t g_runnable = 0;
std::map<int, std::vector<LoraModuleHost>> g_host;   // per module, its adapters
std::map<int, ModParams> g_layout;                   // per module: the layout (device pointers empty)
int g_head_n = 0, g_head_v = 0;
int g_max_r = 0;
std::mutex g_mu;                                     // replicate runs from each stage's thread
std::map<int, ModParams> g_dev[kDevices];            // process lifetime; never changed after a capture reads it

int cur_device() {
    int d = -1;
    return cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < kDevices ? d : -1;
}

__device__ __forceinline__ float bf16f(uint16_t x) { return __uint_as_float((uint32_t) x << 16); }

// one block per row: u[t, off_i + j] = scale_i * A_i[j] . x_t for each adapter i of the row's mask
template <int IN>
__global__ void lora_down(ModParams p, const void* x, const float* x2, const uint32_t* row_masks, uint32_t uniform,
                          float* scratch, int T) {
    extern __shared__ float xs[];
    const int t = blockIdx.x;
    const uint32_t m = (row_masks != nullptr ? row_masks[t] : uniform) & p.mask;
    uint32_t* masks = reinterpret_cast<uint32_t*>(scratch);
    float* u = scratch + T;
    if (threadIdx.x == 0) masks[t] = m;
    if (m == 0) return;   // the whole block: the mask is the row's
    const size_t row = (size_t) t * p.N;
    for (int k = threadIdx.x; k < p.N; k += blockDim.x) {
        float v;
        if (IN == kLoraInF32) v = ((const float*) x)[row + k];
        else if (IN == kLoraInF16) v = __half2float(((const __half*) x)[row + k]);
        else {
            const float gt = ((const float*) x)[row + k];
            v = gt / (1.0f + __expf(-gt)) * x2[row + k];
        }
        xs[k] = v;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (uint32_t mm = m; mm != 0; mm &= mm - 1) {
        const int i = __ffs(mm) - 1;
        for (int j = warp; j < p.rank[i]; j += nw) {
            const uint16_t* a = p.a[i] + (size_t) j * p.N;
            float s = 0.0f;
            for (int k = lane; k < p.N; k += 32) s += bf16f(a[k]) * xs[k];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) u[(size_t) t * p.R + p.off[i] + j] = p.scale[i] * s;
        }
    }
}

// one thread per output v, UP_ROWS rows per block: y[t, v] += B_i[v] . u[t, off_i ..] over the row's adapters
__global__ void lora_up(ModParams p, float* y, const float* scratch, int T) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= p.V) return;
    const uint32_t* masks = reinterpret_cast<const uint32_t*>(scratch);
    const float* u = scratch + T;
    const int t1 = min(T, (int) (blockIdx.y + 1) * UP_ROWS);
    for (int t = blockIdx.y * UP_ROWS; t < t1; ++t) {
        uint32_t m = masks[t];
        if (m == 0) continue;
        float acc = 0.0f;
        for (; m != 0; m &= m - 1) {
            const int i = __ffs(m) - 1;
            const uint16_t* b = p.b[i] + (size_t) v * p.rank[i];
            const float* ut = u + (size_t) t * p.R + p.off[i];
            for (int j = 0; j < p.rank[i]; ++j) acc += bf16f(b[j]) * ut[j];
        }
        y[(size_t) t * p.V + v] += acc;
    }
}

bool add_module(LoraModuleHost m, std::string& err) {
    const int k = key_of(m.kind, m.layer);
    ModParams& p = g_layout[k];
    if (m.bit < 0 || m.bit >= kAdapters || ((p.mask >> m.bit) & 1u) || m.rank < 1 || m.in < 1 || m.out < 1 ||
        m.a.size() != (size_t) m.rank * m.in || m.b.size() != (size_t) m.out * m.rank || m.in > 16384 ||
        (p.mask != 0 && (p.N != m.in || p.V != m.out))) {
        err = "lora: a module of the wrong shape (kind " + std::to_string(m.kind) + ", layer " + std::to_string(m.layer) + ")";
        return false;
    }
    p.N = m.in;
    p.V = m.out;
    p.mask |= 1u << m.bit;
    p.rank[m.bit] = m.rank;
    p.off[m.bit] = p.R;
    p.scale[m.bit] = m.scale;
    p.R += m.rank;
    g_max_r = std::max(g_max_r, p.R);
    g_host[k].push_back(std::move(m));
    return true;
}

// the modules of `keys` not yet on device d, in one allocation
bool upload(int d, const std::vector<int>& keys, std::string& err, uint64_t* bytes) {
    uint64_t total = 0;
    for (int k : keys)
        if (!g_dev[d].count(k))
            for (const LoraModuleHost& m : g_host[k]) total += ((m.a.size() + m.b.size()) * 2 + 255) / 256 * 256;
    if (bytes) *bytes = total;
    if (total == 0) return true;
    uint8_t* base = nullptr;
    if (cudaMalloc(&base, total) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "lora: no device memory for " + std::to_string(total >> 20) + " MiB of adapter weights";
        return false;
    }
    uint64_t at = 0;
    for (int k : keys) {
        if (g_dev[d].count(k)) continue;
        ModParams p = g_layout[k];
        for (const LoraModuleHost& m : g_host[k]) {
            uint8_t* a = base + at;
            uint8_t* b = a + m.a.size() * 2;
            at += ((m.a.size() + m.b.size()) * 2 + 255) / 256 * 256;
            if (basalt::core::device_copy(a, m.a.data(), m.a.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
                basalt::core::device_copy(b, m.b.data(), m.b.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = std::string("lora: upload: ") + cudaGetErrorString(cudaGetLastError());
                return false;   // (the allocation stays: process lifetime, as the uploaded ones)
            }
            p.a[m.bit] = (const uint16_t*) a;
            p.b[m.bit] = (const uint16_t*) b;
        }
        g_dev[d][k] = p;
    }
    return true;
}

void launch(const ModParams& p, const void* x, const float* x2, int input, float* y, int T, const uint32_t* row_masks,
            uint32_t uniform, float* scratch, cudaStream_t s) {
    const size_t smem = (size_t) p.N * sizeof(float);
    if (input == kLoraInF16)
        lora_down<kLoraInF16><<<(unsigned) T, THREADS, smem, s>>>(p, x, x2, row_masks, uniform, scratch, T);
    else if (input == kLoraInSwiglu)
        lora_down<kLoraInSwiglu><<<(unsigned) T, THREADS, smem, s>>>(p, x, x2, row_masks, uniform, scratch, T);
    else
        lora_down<kLoraInF32><<<(unsigned) T, THREADS, smem, s>>>(p, x, x2, row_masks, uniform, scratch, T);
    lora_up<<<dim3((unsigned) ((p.V + THREADS - 1) / THREADS), (unsigned) ((T + UP_ROWS - 1) / UP_ROWS)), THREADS, 0, s>>>(
        p, y, scratch, T);
    const cudaError_t st = cudaPeekAtLastError();
    if (st != cudaSuccess) throw std::runtime_error(std::string("lora: launch: ") + cudaGetErrorString(st));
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
    if (n_embd < 1 || n_embd > 16384) { err = "lora: unsupported head width"; return false; }
    for (LoraHeadHost& h : adapters) {
        const int64_t v = n_vocab > 0 ? n_vocab : (h.rank > 0 ? (int64_t) (h.b.size() / (size_t) h.rank) : 0);
        LoraModuleHost m;
        m.kind = kHeadKind; m.layer = -1; m.bit = h.bit; m.rank = h.rank; m.scale = h.scale;
        m.in = (int) n_embd; m.out = (int) v;
        m.a = std::move(h.a);
        m.b = std::move(h.b);
        if (!add_module(std::move(m), err)) return false;
    }
    g_head_n = (int) n_embd;
    g_head_v = g_layout.count(key_of(kHeadKind, -1)) ? g_layout[key_of(kHeadKind, -1)].V : 0;
    return true;
}

uint32_t lora_head_mask() {
    const auto it = g_layout.find(key_of(kHeadKind, -1));
    return it == g_layout.end() ? 0u : it->second.mask;
}

bool lora_head_replicate(int64_t n_embd, int64_t n_vocab, std::string& err) {
    if (lora_head_mask() == 0) return true;
    if (n_embd != g_head_n || n_vocab != g_head_v) {
        err = "lora: the head adapters are " + std::to_string(g_head_n) + " x " + std::to_string(g_head_v) +
              ", the head is " + std::to_string(n_embd) + " x " + std::to_string(n_vocab);
        return false;
    }
    const int d = cur_device();
    if (d < 0) { err = "lora: unsupported CUDA device"; return false; }
    std::lock_guard<std::mutex> lk(g_mu);
    return upload(d, {key_of(kHeadKind, -1)}, err, nullptr);
}

int64_t lora_head_scratch_floats(int T) { return (int64_t) T * (g_max_r + 1); }

void lora_head_apply(float* logits, const float* h, int T, const uint32_t* row_masks, float* scratch,
                     cudaStream_t stream) {
    lora_apply(kHeadKind, -1, h, nullptr, kLoraInF32, logits, T, row_masks, 0, scratch, stream);
}

bool lora_layer_set(std::vector<LoraModuleHost> modules, std::string& err) {
    for (LoraModuleHost& m : modules) {
        if (m.layer < 0 || m.kind == kHeadKind) { err = "lora: a layer module without a layer"; return false; }
        if (!add_module(std::move(m), err)) return false;
    }
    return true;
}

uint32_t lora_layer_mask(int64_t lb, int64_t le) {
    uint32_t m = 0;
    for (const auto& kv : g_layout) {
        const int64_t layer = kv.first % 4096 - 1;
        if (layer >= 0 && layer >= lb && layer < le) m |= kv.second.mask;
    }
    return m;
}

uint32_t lora_kv_mask() { return lora_layer_mask(0, 1 << 20); }

bool lora_module_on(int kind, int64_t layer) {
    const auto it = g_layout.find(key_of(kind, layer));
    return it != g_layout.end() && it->second.mask != 0;
}

bool lora_layer_replicate(int64_t lb, int64_t le, std::string& err, uint64_t* bytes) {
    if (bytes) *bytes = 0;
    std::vector<int> keys;
    for (const auto& kv : g_layout) {
        const int64_t layer = kv.first % 4096 - 1;
        if (layer >= 0 && layer >= lb && layer < le) keys.push_back(kv.first);
    }
    if (keys.empty()) return true;
    const int d = cur_device();
    if (d < 0) { err = "lora: unsupported CUDA device"; return false; }
    std::lock_guard<std::mutex> lk(g_mu);
    return upload(d, keys, err, bytes);
}

int64_t lora_scratch_floats(int T) { return lora_kv_mask() == 0 ? 0 : (int64_t) T * (g_max_r + 1); }

void lora_apply(int kind, int64_t layer, const void* x, const float* x2, int input, float* y, int T,
                const uint32_t* row_masks, uint32_t uniform, float* scratch, cudaStream_t stream) {
    if (T < 1) return;
    const int k = key_of(kind, layer);
    const auto lay = g_layout.find(k);
    if (lay == g_layout.end() || lay->second.mask == 0) return;
    if (row_masks == nullptr && (uniform & lay->second.mask) == 0) return;   // (a prefill chunk of another slot)
    const int d = cur_device();
    const auto it = d < 0 ? g_dev[0].end() : g_dev[d].find(k);
    if (d < 0 || it == g_dev[d].end())
        throw std::runtime_error("lora: module tables not on this device (kind " + std::to_string(kind) + ", layer " +
                                 std::to_string(layer) + ")");
    launch(it->second, x, x2, input, y, T, row_masks, uniform, scratch, stream);
}

}  // namespace basalt::kernels

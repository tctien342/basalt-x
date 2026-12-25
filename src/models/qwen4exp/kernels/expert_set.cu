// src/models/qwen4exp/kernels/expert_set.cu - see basalt/models/qwen4exp/kernels/expert_set.hpp.
#include "basalt/models/qwen4exp/kernels/expert_set.hpp"

#include "basalt/core/on_device.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace basalt::kernels {
namespace {

struct Tables {
    int64_t layers = 0, experts = 0;
    std::vector<uint8_t> host;     // (kExpertSets + 1) x layers x experts; place 0 keeps all
    std::vector<uint8_t*> dev;     // the same on each card
};
Tables& tables() { static Tables t; return t; }

// one block a row, so that a row's set is read once
__global__ void set_mask_kernel(float* __restrict__ logits, const uint8_t* __restrict__ rows, int all, const uint8_t* __restrict__ tab, int64_t set_bytes, int ne) {
    __shared__ int s_set;
    if (threadIdx.x == 0) s_set = rows != nullptr ? rows[blockIdx.x] : all;
    __syncthreads();
    const int set = s_set;
    if (set == 0) return;
    const uint8_t* const keep = tab + (int64_t) set * set_bytes;
    float* const row = logits + (int64_t) blockIdx.x * ne;
    for (int e = threadIdx.x; e < ne; e += blockDim.x)
        if (keep[e] == 0) row[e] = -INFINITY;
}

}  // namespace

uint64_t expert_set_digest(const uint8_t* keep, int64_t n) {
    uint64_t h = 14695981039346656037ull;
    for (int64_t i = 0; i < n; ++i) h = (h ^ keep[i]) * 1099511628211ull;
    return h;
}

bool expert_set_put(int index, const uint8_t* keep, int64_t layers, int64_t experts, std::string& err) {
    Tables& t = tables();
    const size_t one = (size_t) (layers * experts), whole = one * (kExpertSets + 1);
    if (index < 1 || index > kExpertSets) { err = "no such place"; return false; }
    if (t.dev.empty()) {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { err = "no card"; return false; }
        std::vector<uint8_t> host(whole, 1);
        std::vector<uint8_t*> dev;
        for (int d = 0; d < n; ++d) {
            const basalt::core::OnDevice on(d);
            uint8_t* p = nullptr;
            if (cudaMalloc((void**) &p, whole) != cudaSuccess || cudaMemcpy(p, host.data(), whole, cudaMemcpyHostToDevice) != cudaSuccess) {
                (void) cudaGetLastError();
                if (p != nullptr) cudaFree(p);
                for (int q = 0; q < d; ++q) { const basalt::core::OnDevice of(q); cudaFree(dev[(size_t) q]); }
                err = "no memory for the tables on card " + std::to_string(d);
                return false;
            }
            dev.push_back(p);
        }
        t.layers = layers; t.experts = experts; t.host = std::move(host); t.dev = std::move(dev);
    }
    if (t.layers != layers || t.experts != experts) { err = "a set of another model"; return false; }
    std::memcpy(t.host.data() + (size_t) index * one, keep, one);
    for (size_t d = 0; d < t.dev.size(); ++d) {
        const basalt::core::OnDevice on((int) d);
        if (cudaMemcpy(t.dev[d] + (size_t) index * one, keep, one, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

const uint8_t* expert_set_host(int index, int64_t layer) {
    const Tables& t = tables();
    return t.host.empty() ? nullptr : t.host.data() + ((size_t) index * (size_t) t.layers + (size_t) layer) * (size_t) t.experts;
}

void expert_set_mask(float* logits, const uint8_t* rows, int all, int64_t layer, int n_tok, void* stream) {
    const Tables& t = tables();
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || (size_t) d >= t.dev.size() || n_tok < 1) throw std::invalid_argument("expert_set_mask: no tables on this card");
    const int ne = (int) t.experts;
    set_mask_kernel<<<(unsigned) n_tok, ne < 256 ? ne : 256, 0, (cudaStream_t) stream>>>(logits, rows, all, t.dev[(size_t) d] + layer * t.experts, t.layers * t.experts, ne);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

}  // namespace basalt::kernels

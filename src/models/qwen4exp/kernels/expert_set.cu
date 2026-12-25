// src/models/qwen4exp/kernels/expert_set.cu - see basalt/models/qwen4exp/kernels/expert_set.hpp.
#include "basalt/models/qwen4exp/kernels/expert_set.hpp"

#include "basalt/core/on_device.hpp"

#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace basalt::kernels {
namespace {

struct Tables {
    int64_t layers = 0, experts = 0;
    std::vector<uint8_t> host;     // (kSetPlaces + 1) x layers x experts; place 0 keeps all
    std::vector<uint8_t*> dev;     // the same on each card
    std::vector<float*> count;     // kSlotSets x layers x experts on each card
    std::vector<cudaStream_t> own; // each card's stream for the copies: the null stream would wait for every window and prompt running there
    float* staged = nullptr;       // layers x experts, pinned
};
Tables& tables() { static Tables t; return t; }

// The first warp of a block: adds the normalised weights of the row's ten best experts of 512 to `count`, or 1 for each of them (`picks`).
__device__ void count_row(const float* row, float* count, bool picks) {
    const int lane = threadIdx.x;
    float v[16], top = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) { v[i] = row[lane + i * 32]; top = fmaxf(top, v[i]); }
#pragma unroll
    for (int m = 16; m; m >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, m, 32));
#pragma unroll
    for (int i = 0; i < 16; ++i) { v[i] = expf(v[i] - top); if (__isnanf(v[i])) v[i] = -FLT_MAX; }   // (the ten's sum divides it out: no softmax sum)
    float mine[10], sum = 0.0f;
    int pick[10], n = 0;
    for (int rank = 0; rank < 10; ++rank) {
        float best = v[0];
        int e = lane;
#pragma unroll
        for (int i = 1; i < 16; ++i) if (v[i] > best) { best = v[i]; e = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, best, m, 32);
            const int oe = __shfl_xor_sync(0xffffffffu, e, m, 32);
            if (o > best || (o == best && oe < e)) { best = o; e = oe; }
        }
        sum += best;
        if ((e & 31) == lane) { v[e / 32] = -INFINITY; mine[n] = best; pick[n++] = e; }
    }
    if (!(sum > 0.0f)) return;
    for (int i = 0; i < n; ++i) atomicAdd(&count[pick[i]], picks ? 1.0f : mine[i] / sum);
}

// one block a row, so that a row's set is read once
__global__ void set_mask_kernel(float* logits, const uint8_t* __restrict__ rows, int all, const uint8_t* __restrict__ tab, int64_t set_bytes, float* counts, int ne) {
    __shared__ int s_set;
    if (threadIdx.x == 0) s_set = rows != nullptr ? rows[blockIdx.x] : all;
    __syncthreads();
    const int set = s_set;
    if (set == 0) return;
    const uint8_t* const keep = tab + (int64_t) set * set_bytes;
    float* const row = logits + (int64_t) blockIdx.x * ne;
    if (set > kExpertSets && rows != nullptr && ne == 512) {
        if (threadIdx.x < 32) count_row(row, counts + (int64_t) (set - kExpertSets - 1) * set_bytes, keep[0] == kCountPicks);
        __syncthreads();
    }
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
    const size_t one = (size_t) (layers * experts), whole = one * (kSetPlaces + 1);
    if (index < 1 || index > kSetPlaces) { err = "no such place"; return false; }
    if (t.dev.empty()) {
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) { err = "no card"; return false; }
        std::vector<uint8_t> host(whole, 1);
        std::vector<uint8_t*> dev;
        std::vector<float*> count;
        std::vector<cudaStream_t> own;
        float* staged = nullptr;
        if (cudaHostAlloc((void**) &staged, one * sizeof(float), cudaHostAllocPortable) != cudaSuccess) { (void) cudaGetLastError(); err = "no pinned memory"; return false; }
        for (int d = 0; d < n; ++d) {
            const basalt::core::OnDevice on(d);
            uint8_t* p = nullptr;
            const size_t counted = one * kSlotSets * sizeof(float);
            cudaStream_t s = nullptr;
            // on the tables' own stream, waited for: a plain cudaMemcpy from pageable memory may still be on its way when it returns, and would
            // then land on top of the first set
            if (cudaMalloc((void**) &p, whole + counted) != cudaSuccess || cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess ||
                cudaMemcpyAsync(p, host.data(), whole, cudaMemcpyHostToDevice, s) != cudaSuccess || cudaMemsetAsync(p + whole, 0, counted, s) != cudaSuccess ||
                cudaStreamSynchronize(s) != cudaSuccess) {
                (void) cudaGetLastError();
                if (s != nullptr) cudaStreamDestroy(s);
                if (p != nullptr) cudaFree(p);
                for (int q = 0; q < d; ++q) { const basalt::core::OnDevice of(q); cudaFree(dev[(size_t) q]); cudaStreamDestroy(own[(size_t) q]); }
                cudaFreeHost(staged);
                err = "no memory for the tables on card " + std::to_string(d);
                return false;
            }
            dev.push_back(p);
            count.push_back((float*) (p + whole));
            own.push_back(s);
        }
        t.layers = layers; t.experts = experts; t.host = std::move(host); t.dev = std::move(dev);
        t.count = std::move(count); t.own = std::move(own); t.staged = staged;
    }
    if (t.layers != layers || t.experts != experts) { err = "a set of another model"; return false; }
    std::memcpy(t.host.data() + (size_t) index * one, keep, one);
    for (size_t d = 0; d < t.dev.size(); ++d) {
        const basalt::core::OnDevice on((int) d);
        if (cudaMemcpyAsync(t.dev[d] + (size_t) index * one, keep, one, cudaMemcpyHostToDevice, t.own[d]) != cudaSuccess || cudaStreamSynchronize(t.own[d]) != cudaSuccess) {
            err = cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

bool expert_set_counts(int index, std::vector<float>* out, std::string& err) {
    Tables& t = tables();
    const size_t one = (size_t) (t.layers * t.experts);
    if (t.dev.empty() || index <= kExpertSets || index > kSetPlaces) { err = "no counts at this place"; return false; }
    if (out != nullptr) out->assign(one, 0.0f);
    for (size_t d = 0; d < t.dev.size(); ++d) {
        const basalt::core::OnDevice on((int) d);
        float* const p = t.count[d] + (size_t) (index - kExpertSets - 1) * one;
        if ((out != nullptr && cudaMemcpyAsync(t.staged, p, one * sizeof(float), cudaMemcpyDeviceToHost, t.own[d]) != cudaSuccess) ||
            cudaMemsetAsync(p, 0, one * sizeof(float), t.own[d]) != cudaSuccess || cudaStreamSynchronize(t.own[d]) != cudaSuccess) {
            err = cudaGetErrorString(cudaGetLastError());
            return false;
        }
        for (size_t i = 0; out != nullptr && i < one; ++i) (*out)[i] += t.staged[i];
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
    set_mask_kernel<<<(unsigned) n_tok, ne < 256 ? ne : 256, 0, (cudaStream_t) stream>>>(logits, rows, all, t.dev[(size_t) d] + layer * t.experts, t.layers * t.experts,
                                                                                   t.count[(size_t) d] + layer * t.experts, ne);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

}  // namespace basalt::kernels

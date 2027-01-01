// src/models/qwen4exp/prefill/expert_mask.cu - a decision's picks in performance mode: experts on the cards first, no light one from elsewhere
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <cmath>
#include <cuda_runtime.h>

namespace basalt::prefill {
namespace {
__global__ void lean_kernel(float* logits, const float* on, float gain, int64_t T, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * n && on[i % n] != 0.0f) logits[i] += gain;
}

// A thread a row. The weights without the gain, their sum as it was; then what each expert that is on no card weighs at most in the run (a row's best pick: 2).
__global__ void weigh_kernel(const int32_t* ids, float* w, const float* on, float back, int* top, int64_t T, int K) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    ids += t * K; w += t * K;
    float was = 0.0f, now = 0.0f;
    for (int k = 0; k < K; ++k) {
        was += w[k];
        if (on[ids[k]] != 0.0f) w[k] *= back;
        now += w[k];
    }
    int best = 0;
    for (int k = 0; k < K; ++k) {
        if (now > 0.0f) w[k] *= was / now;
        if (w[k] > w[best]) best = k;
    }
    for (int k = 0; k < K; ++k)   // (floats of zero and more stand in the order of their bits)
        if (on[ids[k]] == 0.0f) atomicMax(&top[ids[k]], __float_as_int(k == best ? 2.0f : w[k]));
}

// A pick that is left out weighs nothing and names the row's best pick, whose expert is computed anyway. The others keep their weights.
__global__ void leave_kernel(int32_t* ids, float* w, const float* on, const int* top, float cut, float* left, int64_t T, int K) {
    const int64_t t = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    ids += t * K; w += t * K;
    int best = 0;
    for (int k = 1; k < K; ++k) if (w[k] > w[best]) best = k;
    float out = 0.0f;
    for (int k = 0; k < K; ++k)
        if (on[ids[k]] == 0.0f && __int_as_float(top[ids[k]]) < cut) { out += w[k]; w[k] = 0.0f; ids[k] = ids[best]; }
    if (out > 0.0f) atomicAdd(left, out);
}
unsigned blocks(int64_t n) { return (unsigned) ((n + 255) / 256); }
}  // namespace

void lean_logits(float* logits, const float* on, float gain, int64_t T, int64_t n_expert, void* stream) {
    lean_kernel<<<blocks(T * n_expert), 256, 0, (cudaStream_t) stream>>>(logits, on, gain, T, n_expert);
}

void leave_light(int32_t* ids, float* weights, const float* on, float gain, float cut, int* top, int64_t T, int64_t n_expert, int64_t k, void* stream) {
    const cudaStream_t cs = (cudaStream_t) stream;
    (void) cudaMemsetAsync(top, 0, (size_t) (n_expert + 1) * sizeof(int), cs);
    weigh_kernel<<<blocks(T), 256, 0, cs>>>(ids, weights, on, std::exp(-gain), top, T, (int) k);
    leave_kernel<<<blocks(T), 256, 0, cs>>>(ids, weights, on, top, cut, (float*) top + n_expert, T, (int) k);
}
}  // namespace basalt::prefill

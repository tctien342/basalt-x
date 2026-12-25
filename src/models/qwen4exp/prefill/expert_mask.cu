// src/models/qwen4exp/prefill/expert_mask.cu - the router's choice limited to some experts of a layer
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include <cmath>
#include <cuda_runtime.h>

namespace basalt::prefill {
namespace {
__global__ void mask_kernel(float* logits, const float* on, int64_t T, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * n && on[i % n] == 0.0f) logits[i] = -INFINITY;
}
}  // namespace

void mask_logits(float* logits, const float* on, int64_t T, int64_t n_expert, void* stream) {
    mask_kernel<<<(unsigned) ((T * n_expert + 255) / 256), 256, 0, (cudaStream_t) stream>>>(logits, on, T, n_expert);
}
}  // namespace basalt::prefill

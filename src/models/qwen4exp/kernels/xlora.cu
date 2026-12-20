// src/models/qwen4exp/kernels/xlora.cu - test launchers of xlora_dev.cuh's per-entry device functions (see include/basalt/models/qwen4exp/kernels/xlora.hpp);
// the tiers include xlora_dev.cuh themselves.
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"
#include "basalt/models/qwen4exp/kernels/xlora.hpp"
#include "basalt/models/qwen4exp/kernels/xlora_dev.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

// block i = entry i
__global__ void test_gu_kernel(const uint64_t* slices, const block_q8_1* xq, float* gate, float* up, float s_gu, int H, int I, int r, float* z) {
    const int e = blockIdx.x;
    xl_gu_entry(reinterpret_cast<const uint8_t*>(slices[e]), xq + (size_t) e * (H / 32), gate + (size_t) e * I, up + (size_t) e * I, s_gu, H, I, r, z + (size_t) e * r);
}
__global__ void test_dy_kernel(const uint64_t* slices, const float* h, float* dy, float s_dn, int H, int I, int r, float* z) {
    const int e = blockIdx.x;
    xl_dy_entry(reinterpret_cast<const uint8_t*>(slices[e]), h + (size_t) e * I, dy + (size_t) e * H, s_dn, H, I, r, z + (size_t) e * r);
}

void done(const char* who) {
    const cudaError_t st = cudaPeekAtLastError();
    if (st != cudaSuccess) throw std::runtime_error(std::string(who) + ": launch: " + cudaGetErrorString(st));
}

}  // namespace

void xl_test_gu(const uint64_t* slices, const void* xq, float* gate, float* up, float s_gu, int H, int I, int r, float* z, int n, int threads, void* stream) {
    if (n < 1) return;
    if (r % 16 != 0 || H % 32 != 0 || I % 32 != 0 || threads % 32 != 0 || threads < 32) throw std::runtime_error("xl_test_gu: unsupported geometry");
    test_gu_kernel<<<(unsigned) n, threads, 0, (cudaStream_t) stream>>>(slices, (const block_q8_1*) xq, gate, up, s_gu, H, I, r, z);
    done("xl_test_gu");
}
void xl_test_dy(const uint64_t* slices, const float* h, float* dy, float s_dn, int H, int I, int r, float* z, int n, int threads, void* stream) {
    if (n < 1) return;
    if (r % 16 != 0 || H % 32 != 0 || I % 32 != 0 || threads % 32 != 0 || threads < 32) throw std::runtime_error("xl_test_dy: unsupported geometry");
    test_dy_kernel<<<(unsigned) n, threads, 0, (cudaStream_t) stream>>>(slices, h, dy, s_dn, H, I, r, z);
    done("xl_test_dy");
}

}  // namespace basalt::kernels

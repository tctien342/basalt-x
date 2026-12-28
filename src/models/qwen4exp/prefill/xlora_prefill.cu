// xlora_prefill.cu - see xlora_prefill.hpp.  One block per routed row; the per-entry device functions of xlora_dev.cuh (the same code and
// reduction order as the decode tiers), so a row's delta does not depend on the other rows of the group, the chunk or the run.
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"
#include "xlora_prefill.hpp"
#include "basalt/models/qwen4exp/kernels/xlora_dev.cuh"
#include "basalt/kernels/q8_1_fm.cuh"

#include <cuda_runtime.h>

namespace basalt::prefill::xlpf {
namespace {

using namespace basalt::kernels;

constexpr int kThreads = 256;

// one warp per q8_1 block
__global__ void quantize_kernel(const float* __restrict__ x, Q81Fm* __restrict__ y, int64_t blocks, int H) {
    const int64_t w = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= blocks) return;
    const int nb = H / 32;
    q8_1_store_fm(x[(w / nb) * H + (w % nb) * 32 + lane], y + w, 0, lane);
}

__device__ __forceinline__ int expert_of(const Slices& g, int64_t row) {
    int q = 0;
    while (q + 1 < g.n && row >= g.rel[q + 1]) ++q;
    return q;
}

__global__ void gu_kernel(Slices g, const block_q8_1* __restrict__ xq, const int32_t* __restrict__ src, float* __restrict__ gu, float s,
                          int H, int I, int rank) {
    extern __shared__ float z[];
    const int64_t row = blockIdx.x;
    const int q = expert_of(g, row);
    const uint8_t* sl = g.slice[q];
    float* gate = gu + row * 2 * I;
    if (g.scales != nullptr) {   // before the delta, as the decode tiers' products do
        const float sg = g.scales[4 * q], su = g.scales[4 * q + 1];
        for (int i = threadIdx.x; i < 2 * I; i += blockDim.x) gate[i] = __fmul_rn(gate[i], i < I ? sg : su);
    }
    if (sl == nullptr) return;   // (the whole block)
    xl_gu_entry(sl, xq + (size_t) src[row] * (H / 32), gate, gate + I, s, H, I, rank, z);
}

__global__ void dn_kernel(Slices g, const float* __restrict__ h, float* __restrict__ dm, float s, int H, int I, int rank) {
    extern __shared__ float sm[];
    float* z = sm;
    float* dy = sm + rank;
    const int64_t row = blockIdx.x;
    const int q = expert_of(g, row);
    const uint8_t* sl = g.slice[q];
    const float folded = g.scales != nullptr ? g.scales[4 * q + 2] : 1.0f;
    if (sl == nullptr || folded == 0.0f) return;   // (a scale of 0 leaves no h to take it out of, as adapter_experts.cu)
    xl_dy_entry(sl, h + row * I, dy, s / folded, H, I, rank, z);
    for (int o = threadIdx.x; o < H; o += blockDim.x) dm[row * H + o] += dy[o];
}

}  // namespace

bool quantize_tokens(const float* x, void* xq, int T, int H, void* stream) {
    const int64_t blocks = (int64_t) T * (H / 32);
    if (blocks <= 0) return true;
    const int64_t grid = (blocks * 32 + kThreads - 1) / kThreads;
    quantize_kernel<<<(unsigned) grid, kThreads, 0, (cudaStream_t) stream>>>(x, (Q81Fm*) xq, blocks, H);
    return cudaGetLastError() == cudaSuccess;
}

bool gu(const Slices& g, const void* xq, const int32_t* src, float* gu, int64_t nr, float s_gu, int H, int I, int rank, void* stream) {
    if (nr <= 0) return true;
    gu_kernel<<<(unsigned) nr, kThreads, (size_t) rank * sizeof(float), (cudaStream_t) stream>>>(g, (const block_q8_1*) xq, src, gu, s_gu, H, I, rank);
    return cudaGetLastError() == cudaSuccess;
}

bool dn(const Slices& g, const float* h, float* dm, int64_t nr, float s_dn, int H, int I, int rank, void* stream) {
    if (nr <= 0) return true;
    dn_kernel<<<(unsigned) nr, kThreads, ((size_t) rank + H) * sizeof(float), (cudaStream_t) stream>>>(g, h, dm, s_dn, H, I, rank);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace basalt::prefill::xlpf

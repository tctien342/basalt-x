// src/models/qwen4exp/kernels/route_mode.cu - see basalt/models/qwen4exp/kernels/route_mode.hpp.
#include "basalt/models/qwen4exp/kernels/route_mode.hpp"


#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int NE = 512, kPicks = kDmCap;

// One block, one thread a pick: the rows agree in shared memory on which missed experts every one of them leaves out.
__global__ void __launch_bounds__(kPicks) route_mode_kernel(ResidentTabs held, const uint8_t* rows, RouteRules rules, int32_t* ids, float* w, int n, int stride, uint32_t* count) {
    __shared__ int32_t s_ids[kPicks];
    __shared__ float s_w[kPicks];
    __shared__ uint8_t s_out[kPicks];
    const int i = threadIdx.x, row = i / stride, first = row * stride, m = rows[row] & 15;
    const int32_t e = ids[i];
    const float wi = w[i];
    const bool real = e >= 0 && e < NE, miss = real && !held.held(e);
    s_ids[i] = e;
    s_w[i] = wi;
    __syncthreads();
    bool light = false, out = false;   // too light wherever it lies; left out
    if (m > 0 && real) {
        bool best = true;
        for (int j = first; j < first + stride; ++j) best = best && !(s_ids[j] >= 0 && (s_w[j] > wi || (s_w[j] == wi && j < i)));
        light = !best && wi < rules.of[m - 1].held;
        out = light || (!best && miss && wi < rules.of[m - 1].missed);
    }
    s_out[i] = out;
    __syncthreads();   // every row's wishes are in
    if (miss) for (int j = 0; out && j < n; ++j) out = s_ids[j] != e || s_out[j];
    __syncthreads();
    s_out[i] = out;
    __syncthreads();
    if (m > 0 && i == first) {
        unsigned kept = 0;
        for (int j = first; j < first + stride; ++j) kept += s_ids[j] >= 0 && !s_out[j];
        atomicAdd(&count[2 * (rows[row] >> 4)], kept);
        atomicAdd(&count[2 * (rows[row] >> 4) + 1], 1u);
    }
    if (!out) return;
    ids[i] = light ? -1 : route_left_out(e);
    w[i] = 0.0f;
}

}  // namespace

void route_mode(const ResidentTabs& held, const uint8_t* rows, const RouteRules& rules, int32_t* ids, float* weights, int n_tok, int stride, void* stream) {
    uint32_t* const count = route_count_table();
    if (n_tok < 1 || stride < 10 || stride > 32 || n_tok * stride > kPicks || rows == nullptr || count == nullptr)
        throw std::invalid_argument("route_mode: " + std::to_string(n_tok) + " rows of " + std::to_string(stride) + " picks (up to " + std::to_string(kPicks) + " in all), with their modes and this card's counts");
    route_mode_kernel<<<1, n_tok * stride, 0, (cudaStream_t) stream>>>(held, rows, rules, ids, weights, n_tok * stride, stride, count);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

}  // namespace basalt::kernels

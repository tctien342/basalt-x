// src/models/qwen4exp/kernels/route_mode.cu - see basalt/models/qwen4exp/kernels/route_mode.hpp.
#include "basalt/models/qwen4exp/kernels/route_mode.hpp"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int NE = 512, K = 10, kPicks = kRouteModeRows * K;

// One block, one thread a pick: the rows agree in shared memory on what every one of them leaves out.
__global__ void __launch_bounds__(kPicks) route_mode_kernel(ResidentTabs held, const uint8_t* modes, RouteRules rules, int32_t* ids, float* w, int n) {
    __shared__ int32_t s_ids[kPicks];
    __shared__ float s_w[kPicks];
    __shared__ uint8_t s_miss[kPicks], s_out[kPicks];
    const int i = threadIdx.x, row = i / K, first = row * K, m = modes[row];
    const int32_t e = ids[i];
    const float wi = w[i];
    const bool miss = e >= 0 && e < NE && !held.held(e);
    s_ids[i] = e;
    s_w[i] = wi;
    s_miss[i] = miss;
    __syncthreads();
    float light = 0.0f;   // this pick and the row's lighter missed ones together
    for (int j = first; j < first + K; ++j)
        if (s_miss[j] && !(s_w[j] > wi || (s_w[j] == wi && j < i))) light += s_w[j];
    bool out = m > 0 && m <= kRouteModes && miss && light <= rules.leave[m - 1];
    s_out[i] = out;
    __syncthreads();   // every row's wishes are in
    for (int j = 0; out && j < n; ++j) out = s_ids[j] != e || s_out[j];
    if (!out) return;
    ids[i] = route_left_out(e);
    w[i] = 0.0f;
}

}  // namespace

void route_mode(const ResidentTabs& held, const uint8_t* modes, const RouteRules& rules, int32_t* ids, float* weights, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > kRouteModeRows || modes == nullptr)
        throw std::invalid_argument("route_mode: " + std::to_string(n_tok) + " rows (1 to " + std::to_string(kRouteModeRows) + "), with their modes");
    route_mode_kernel<<<1, n_tok * K, 0, (cudaStream_t) stream>>>(held, modes, rules, ids, weights, n_tok * K);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

}  // namespace basalt::kernels

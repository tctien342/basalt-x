// src/models/qwen4exp/kernels/route_mode.cu - see basalt/models/qwen4exp/kernels/route_mode.hpp.
#include "basalt/models/qwen4exp/kernels/route_mode.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int NE = 512, K = 10, REG = NE / 32, kMaxRows = kRouteModeRows;
static_assert(32 * kMaxRows <= 1024, "one warp a row in one block");

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
    return v;
}

// The row's ten picks again, the held experts' probabilities counted exp(boost) times; the weights are the router's own
// probabilities of the picks, normalised over the ten (as native_router's). Returns the picks no longer among the router's ten.
__device__ __noinline__ int boosted(const float* logits, ResidentTabs held, float boost, const int32_t* was, int32_t* ids, float* w) {
    const int lane = threadIdx.x & 31;
    float v[REG], score[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) v[i] = logits[lane + i * 32];
    float top = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) top = fmaxf(top, v[i]);
    top = wmax(top);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) { v[i] = expf(v[i] - top); sum += v[i]; }
    const float inv = 1.0f / wsum(sum), up = expf(boost);
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        v[i] *= inv;
        score[i] = held.held(lane + i * 32) ? v[i] * up : v[i];
    }
    float mine = 0.0f, picked = 0.0f;
    int id = -1;
    for (int r = 0; r < K; ++r) {
        float best = score[0];
        int at = 0;
#pragma unroll
        for (int i = 1; i < REG; ++i) if (score[i] > best) { best = score[i]; at = i; }
        const float all = wmax(best);
        const unsigned who = __ballot_sync(0xffffffffu, best == all);   // equal scores: the lowest lane (any of them is as good)
        const int from = __ffs(who) - 1;
        const float p = __shfl_sync(0xffffffffu, v[at], from);
        const int e = __shfl_sync(0xffffffffu, lane + at * 32, from);
        if (lane == from) score[at] = -INFINITY;
        picked += p;
        if (lane == r) { mine = p; id = e; }
    }
    bool isnew = lane < K;
    if (lane < K) {
        for (int j = 0; j < K; ++j) isnew = isnew && was[j] != id;
        ids[lane] = id;
        w[lane] = mine / fmaxf(picked, 6.103515625e-5f);
    }
    return __popc(__ballot_sync(0xffffffffu, isnew));
}

// One block, one warp a row: the rows agree in shared memory on what every one of them leaves out. The bound keeps the registers a
// thread takes low enough for the widest window's block.
__global__ void __launch_bounds__(32 * kMaxRows) route_mode_kernel(const float* logits, ResidentTabs held, const uint8_t* modes, const RouteRule* rules,
                                  int32_t* __restrict__ ids, float* __restrict__ w, int n_tok, unsigned long long* counts) {
    __shared__ int32_t s_ids[kMaxRows * K];
    __shared__ float s_w[kMaxRows * K];
    __shared__ uint8_t s_miss[kMaxRows * K], s_drop[kMaxRows * K];
    const int row = threadIdx.x >> 5, lane = threadIdx.x & 31, at = row * K + lane, base = row * K;
    const int m = modes[row];
    const RouteRule r = m > 0 && m <= kRouteModes ? rules[m - 1] : RouteRule{};
    const bool on = m > 0 && m <= kRouteModes, mine = lane < K;
    if (mine) { s_ids[at] = ids[at]; s_w[at] = w[at]; }
    __syncwarp();
    int changed = 0;
    if (on && r.boost > 0.0f) changed = boosted(logits + (size_t) row * NE, held, r.boost, ids + base, s_ids + base, s_w + base);
    __syncwarp();
    if (mine) {
        const int32_t e = s_ids[at];
        s_miss[at] = e >= 0 && e < NE && !held.held(e);
    }
    __syncwarp();
    bool cut = false;
    if (mine) {
        const float wi = s_w[at];
        int rank = 0;
        float light = 0.0f;   // this pick and the lighter missed ones together
        for (int j = 0; j < K; ++j) {
            const float wj = s_w[base + j];
            const bool before = wj > wi || (wj == wi && j < lane);
            rank += before;
            if (!before && s_miss[base + j]) light += wj;
        }
        cut = on && r.keep > 0 && rank >= r.keep;
        s_drop[at] = on && (cut || (s_miss[at] && rank >= r.rank && wi < r.weight && light <= r.sum));
    }
    __syncthreads();   // every row's wishes are in
    bool out = mine && s_drop[at];
    if (out && !cut)
        for (int j = 0; j < n_tok * K; ++j)
            if (s_ids[j] == s_ids[at] && !s_drop[j]) { out = false; break; }
    if (!on) return;
    const float was = mine ? s_w[at] : 0.0f;
    const float total = wsum(was), left = wsum(out ? 0.0f : was);
    const float scale = r.renorm != 0 && left > 0.0f ? total / left : 1.0f;
    if (mine) {
        ids[at] = out ? route_left_out(s_ids[at]) : s_ids[at];
        w[at] = out ? 0.0f : was * scale;
    }
    const bool miss = mine && s_miss[at];
    const int n_miss = __popc(__ballot_sync(0xffffffffu, miss)), n_out = __popc(__ballot_sync(0xffffffffu, miss && out));
    const float gone = wsum(miss && out ? was : 0.0f);
    if (lane == 0 && counts != nullptr) {
        atomicAdd(&counts[0], (unsigned long long) K);
        atomicAdd(&counts[1], (unsigned long long) n_miss);
        atomicAdd(&counts[2], (unsigned long long) n_out);
        atomicAdd(&counts[3], (unsigned long long) (gone * 1e6f));
        atomicAdd(&counts[4], (unsigned long long) changed);
        atomicAdd(&counts[5], 1ull);
        atomicAdd(&counts[6], n_miss > n_out ? 1ull : 0ull);
    }
}

}  // namespace

void route_mode(const float* logits, const ResidentTabs& held, const uint8_t* modes, const RouteRule* rules, int32_t* ids,
                float* weights, int n_tok, unsigned long long* counts, void* stream) {
    if (n_tok < 1 || n_tok > kMaxRows || modes == nullptr || rules == nullptr) throw std::invalid_argument("route_mode: " + std::to_string(n_tok) + " rows (1 to " + std::to_string(kMaxRows) + "), with modes and rules");
    route_mode_kernel<<<1, 32 * n_tok, 0, (cudaStream_t) stream>>>(logits, held, modes, rules, ids, weights, n_tok, counts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

}  // namespace basalt::kernels

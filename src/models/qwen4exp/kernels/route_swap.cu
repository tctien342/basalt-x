// src/models/qwen4exp/kernels/route_swap.cu - see basalt/models/qwen4exp/kernels/route_swap.hpp.
#include "basalt/models/qwen4exp/kernels/route_swap.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int NE = 512, kRegs = NE / 32;   // a lane looks after the experts lane + i * 32

__device__ __forceinline__ float max_over(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m, 32));
    return v;
}
__device__ __forceinline__ float sum_over(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

// One row by one warp, a lane a pick (`e`, its logit `p`). The top ten with the gain are the router's ten after the lightest missed pick gave way to the heaviest expert
// at hand outside, again and again, as long as that one with its gain is above it. `hand`: bit `lane` of word i: expert lane + i * 32 is at hand.
__device__ __forceinline__ void swap_row(const float (&v)[kRegs], const uint32_t* hand, float gain, int stride, int& e, float& p) {
    const int lane = threadIdx.x;
    const auto at_hand = [&](int x) { return (hand[x >> 5] >> (x & 31) & 1u) != 0; };
    uint32_t open = 0;   // the lane's experts at hand that are no pick
#pragma unroll
    for (int i = 0; i < kRegs; ++i) open |= (hand[i] >> lane & 1u) << i;
    for (int k = 0; k < stride; ++k) {
        const int id = __shfl_sync(0xffffffffu, e, k);
        if (id >= 0 && (id & 31) == lane) open &= ~(1u << (id >> 5));
    }
    for (int k = 0; k < stride; ++k) {
        const bool missed = e >= 0 && !at_hand(e);
        const unsigned any = __ballot_sync(0xffffffffu, missed);
        if (any == 0) return;
        const float low = -max_over(missed ? -p : -INFINITY);
        const int who = 31 - __clz(__ballot_sync(0xffffffffu, missed && p == low));
        float best = -INFINITY;
        int at = NE;
#pragma unroll
        for (int i = 0; i < kRegs; ++i) if ((open >> i & 1u) && v[i] > best) { best = v[i]; at = lane + i * 32; }
#pragma unroll
        for (int m = 16; m; m >>= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, best, m, 32);
            const int oa = __shfl_xor_sync(0xffffffffu, at, m, 32);
            if (o > best || (o == best && oa < at)) { best = o; at = oa; }
        }
        if (!(best + gain > low)) return;
        if ((at & 31) == lane) open &= ~(1u << (at >> 5));
        if (lane == who) { e = at; p = best; }
    }
}

__global__ void __launch_bounds__(kRouteSwapRows * 32) route_swap_kernel(const float* logits, ResidentTabs held, const uint8_t* rows, PriorSteps gains, int32_t* ids, float* w,
                                                                        int32_t* wish, int stride, bool norm) {
    __shared__ uint32_t s_held[kRegs], s_hand[kRegs];
    const int lane = threadIdx.x, row = threadIdx.y, step = rows[row];
    logits += (int64_t) row * NE; ids += (int64_t) row * stride; w += (int64_t) row * stride; wish += (int64_t) row * stride;
    if (row == 0) {
#pragma unroll
        for (int i = 0; i < kRegs; ++i) {
            const uint32_t bits = __ballot_sync(0xffffffffu, held.held(lane + i * 32));
            if (lane == 0) s_held[i] = s_hand[i] = bits;
        }
    }
    const int was = lane < stride ? ids[lane] : -1;
    float v[kRegs], own = -INFINITY;
    if (step != 0) {
#pragma unroll
        for (int i = 0; i < kRegs; ++i) v[i] = logits[lane + i * 32];
        if (was >= 0) own = logits[was];
        if (__isnanf(own)) own = -INFINITY;
    }
    __syncthreads();
    // first every row by itself: a missed expert that it goes on with is computed, so it is at hand for all of them
    int e = was;
    float p = own;
    if (step != 0) swap_row(v, s_held, gains.of[step - 1], stride, e, p);
    if (e >= 0 && (s_held[e >> 5] >> (e & 31) & 1u) == 0) atomicOr(&s_hand[e >> 5], 1u << (e & 31));
    __syncthreads();
    if (step == 0) return;
    e = was; p = own;
    swap_row(v, s_hand, gains.of[step - 1], stride, e, p);
    if (lane < stride) wish[lane] = -1;
    if (__ballot_sync(0xffffffffu, e != was) == 0) return;   // every bit stays
    const float top = max_over(fmaxf(own, p));
    const float x = lane < stride ? w[lane] : 0.0f, now = e >= 0 ? expf(p - top) : 0.0f, before = was >= 0 ? expf(own - top) : 0.0f;
    const float scale = sum_over(x) / sum_over(norm ? now : before);
    int rank = 0;
    for (int k = 0; k < stride; ++k) {
        const float o = __shfl_sync(0xffffffffu, e >= 0 ? p : -INFINITY, k);
        if (k != lane && (o > p || (o == p && k < lane))) ++rank;
    }
    __syncwarp();
    if (e < 0) return;
    ids[rank] = e; w[rank] = now * scale; wish[rank] = e != was ? was : -1;
}

}  // namespace

void route_swap(const float* logits, const ResidentTabs& held, const uint8_t* rows, const PriorSteps& gains, int32_t* ids, float* weights, int32_t* wish, int n_tok, int stride,
                bool norm, void* stream) {
    if (n_tok < 1 || n_tok > kRouteSwapRows || stride < 10 || stride > 32 || rows == nullptr || wish == nullptr)
        throw std::invalid_argument("route_swap: " + std::to_string(n_tok) + " rows of " + std::to_string(stride) + " picks (up to " + std::to_string(kRouteSwapRows) + " rows), with their strengths and a place for the router's picks");
    route_swap_kernel<<<1, dim3(32, (unsigned) n_tok), 0, (cudaStream_t) stream>>>(logits, held, rows, gains, ids, weights, wish, stride, norm);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

}  // namespace basalt::kernels

// src/models/qwen4exp/kernels/route_trim.cu - see basalt/models/qwen4exp/kernels/route_trim.hpp.
#include "basalt/models/qwen4exp/kernels/route_trim.hpp"

#include "basalt/core/on_device.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <map>
#include <stdexcept>

namespace basalt::kernels {
namespace {

struct Counts { uint32_t* at = nullptr; cudaStream_t own = nullptr; };
std::map<int, Counts>& counts() { static std::map<int, Counts> c; return c; }

__device__ __forceinline__ float over_warp(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m, 32);
    return v;
}

// one warp a row, a lane a pick
__launch_bounds__(32, 1)
__global__ void route_trim_kernel(const float* logits, const uint16_t* rows, int late, TrimRules rules, int32_t* ids, float* w, int stride, bool norm, uint32_t* count) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const unsigned word = rows[row];
    if (word == 0) return;
    const TrimRule rule = rules.of[(word >> 5) & 1u];
    ids += (int64_t) row * stride; w += (int64_t) row * stride;
    const int e = lane < stride ? ids[lane] : -1;
    const float x = e >= 0 ? w[lane] : 0.0f;
    float whole = over_warp(lane < kTrimOf ? x : 0.0f);
    if (stride < kTrimOf) {   // the best that the router left: the row's own sum goes on to kTrimOf
        logits += (int64_t) row * 512;
        float v[16], top = -INFINITY;
#pragma unroll
        for (int i = 0; i < 16; ++i) { v[i] = logits[lane + i * 32]; top = fmaxf(top, v[i]); }
#pragma unroll
        for (int m = 16; m; m >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, m, 32));
        float mine = 0.0f, rest = 0.0f;
        for (int k = 0; k < stride; ++k) {
            const int id = __shfl_sync(0xffffffffu, e, k);
            if (id >= 0 && (id & 31) == lane) { mine += expf(v[id / 32] - top); v[id / 32] = -INFINITY; }
        }
        for (int k = stride; k < kTrimOf; ++k) {
            float best = v[0]; int at = lane;
#pragma unroll
            for (int i = 1; i < 16; ++i) if (v[i] > best) { best = v[i]; at = lane + i * 32; }
#pragma unroll
            for (int m = 16; m; m >>= 1) {
                const float o = __shfl_xor_sync(0xffffffffu, best, m, 32);
                const int oa = __shfl_xor_sync(0xffffffffu, at, m, 32);
                if (o > best || (o == best && oa < at)) { best = o; at = oa; }
            }
            rest += expf(best - top);
            if ((at & 31) == lane) v[at / 32] = -INFINITY;
        }
        mine = over_warp(mine);
        if (mine > 0.0f) whole *= 1.0f + rest / mine;
    }
    float before = 0.0f;
    for (int k = 0; k < stride; ++k) {
        const float y = __shfl_sync(0xffffffffu, x, k);
        if (k < lane) before += y;
    }
    const int most = late ? (int) (word & 31u) : kTrimOwn;
    const bool stay = e >= 0 && (lane < rule.fewest || (lane < most && before < rule.share * whole));
    const float kept = over_warp(stay ? x : 0.0f);
    if (lane < stride) {
        if (!stay) { ids[lane] = -1; w[lane] = 0.0f; }
        else if (norm && kept > 0.0f) w[lane] = x / kept;
    }
    const unsigned n = __popc(__ballot_sync(0xffffffffu, stay));
    if (lane == 0 && !(word & kTrimUncounted)) { atomicAdd(&count[2 * (word >> 8)], n); atomicAdd(&count[2 * (word >> 8) + 1], 1u); }
}

}  // namespace

bool route_trim_ready(std::string& err) {
    int d = 0;
    Counts c;
    if (cudaGetDevice(&d) != cudaSuccess) { err = "no card"; return false; }
    if (counts().count(d) != 0) return true;
    const size_t bytes = 2 * kTrimSlots * sizeof(uint32_t);
    if (cudaMalloc((void**) &c.at, bytes) != cudaSuccess || cudaMemset(c.at, 0, bytes) != cudaSuccess || cudaStreamCreateWithFlags(&c.own, cudaStreamNonBlocking) != cudaSuccess) {
        err = cudaGetErrorString(cudaGetLastError());
        if (c.at != nullptr) cudaFree(c.at);
        return false;
    }
    counts()[d] = c;
    return true;
}

void route_trim(const float* logits, const uint16_t* rows, bool late, const TrimRules& rules, int32_t* ids, float* weights, int n_tok, int stride, bool norm, void* stream) {
    int d = 0;
    if (n_tok < 1 || rows == nullptr || stride < kTrimOwn || stride > 32 || cudaGetDevice(&d) != cudaSuccess || counts().count(d) == 0)
        throw std::invalid_argument("route_trim: needs its rows, 10 to 32 picks a row and this card's counts");
    route_trim_kernel<<<(unsigned) n_tok, 32, 0, (cudaStream_t) stream>>>(logits, rows, late, rules, ids, weights, stride, norm, counts()[d].at);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

uint32_t* route_count_table() {
    int d = 0;
    return cudaGetDevice(&d) == cudaSuccess && counts().count(d) != 0 ? counts()[d].at : nullptr;
}

void route_trim_counts(int slot, uint64_t& picks, uint64_t& rows) {
    picks = rows = 0;
    for (auto& [d, c] : counts()) {
        const basalt::core::OnDevice on(d);
        uint32_t v[2] = {};
        uint32_t* const at = c.at + 2 * (slot % kTrimSlots);
        if (cudaMemcpyAsync(v, at, sizeof v, cudaMemcpyDeviceToHost, c.own) != cudaSuccess || cudaMemsetAsync(at, 0, sizeof v, c.own) != cudaSuccess ||
            cudaStreamSynchronize(c.own) != cudaSuccess) { (void) cudaGetLastError(); continue; }
        picks += v[0]; rows += v[1];
    }
}

}  // namespace basalt::kernels

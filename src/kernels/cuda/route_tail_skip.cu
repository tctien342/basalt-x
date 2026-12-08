// src/kernels/cuda/route_tail_skip.cu - see basalt/kernels/route_lossy.hpp.
#include "basalt/kernels/route_lossy.hpp"

#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <cstdlib>

namespace basalt::kernels {
namespace {

// One block, one thread per window entry.
__global__ void __launch_bounds__(kRouteTailSkipMax) route_tail_skip_kernel(int32_t* __restrict__ ids, float* __restrict__ w,
                                                                           ResidentTabs held, int n, int k, int R,
                                                                           int n_expert, unsigned long long* counts) {
    __shared__ int32_t s_ids[kRouteTailSkipMax];
    __shared__ uint8_t s_tail[kRouteTailSkipMax];   // the entry's weight rank in its token is R or lower
    const int tid = threadIdx.x;
    bool miss = false;
    if (tid < n) {
        const int32_t e = ids[tid];
        s_ids[tid] = e;
        s_tail[tid] = route_weight_rank(w, tid, k) >= R;
        miss = e >= 0 && e < n_expert && !held.held(e);
    }
    __syncthreads();
    const bool drop = tid < n && route_tail_drop(s_ids, s_tail, n, tid, miss);
    const int n_miss = __syncthreads_count(miss), n_drop = __syncthreads_count(drop);
    if (drop) {
        ids[tid] = -1;
        w[tid] = 0.0f;
    }
    if (counts != nullptr && tid == 0) {
        atomicAdd(&counts[0], (unsigned long long) n);
        atomicAdd(&counts[1], (unsigned long long) n_miss);
        atomicAdd(&counts[2], (unsigned long long) n_drop);
    }
}

// One block, one thread per window entry: counts what route_tail_skip would drop for R0 and R1, changes nothing.
__global__ void __launch_bounds__(kRouteTailSkipMax) route_tail_count_kernel(const int32_t* __restrict__ ids, const float* __restrict__ w,
                                                                            ResidentTabs held, int n, int k, int layer, int R0, int R1,
                                                                            int n_expert, unsigned long long* cnt) {
    __shared__ int32_t s_ids[kRouteTailSkipMax];
    __shared__ uint8_t s_tail[kRouteTailSkipMax];
    const int tid = threadIdx.x;
    for (int rc = 0; rc < 2; ++rc) {
        const int R = rc == 0 ? R0 : R1;
        bool miss = false, first = false;
        float wt = 0.0f;
        if (tid < n) {
            const int32_t e = ids[tid];
            s_ids[tid] = e;
            s_tail[tid] = route_weight_rank(w, tid, k) >= R;
            miss = e >= 0 && e < n_expert && !held.held(e);
            wt = w[tid];
        }
        __syncthreads();
        bool drop = false;
        if (tid < n) {
            drop = route_tail_drop(s_ids, s_tail, n, tid, miss);
            first = true;
            for (int j = 0; j < tid; ++j) first &= s_ids[j] != s_ids[tid];
        }
        const int n_miss = __syncthreads_count(miss), n_drop = __syncthreads_count(drop);
        const int d_miss = __syncthreads_count(miss && first), d_drop = __syncthreads_count(drop && first);
        __shared__ unsigned long long s_w;
        if (tid == 0) s_w = 0;
        __syncthreads();
        if (drop) atomicAdd(&s_w, (unsigned long long) (wt * 1.0e6f + 0.5f));
        __syncthreads();
        if (tid == 0) {
            unsigned long long* c = cnt + ((size_t) layer * 2 + rc) * kTailCountFields;
            atomicAdd(&c[0], 1ull);
            atomicAdd(&c[1], (unsigned long long) n);
            atomicAdd(&c[2], (unsigned long long) n_miss);
            atomicAdd(&c[3], (unsigned long long) d_miss);
            atomicAdd(&c[4], (unsigned long long) n_drop);
            atomicAdd(&c[5], (unsigned long long) d_drop);
            atomicAdd(&c[6], (unsigned long long) (d_miss > 0 && d_drop == d_miss));
            atomicAdd(&c[7], s_w);
        }
        __syncthreads();
    }
}

}  // namespace

void route_tail_count(const int32_t* ids, const float* weights, const ResidentTabs& held, int n_entries, int k, int layer,
                      int R0, int R1, int n_expert, unsigned long long* cnt, void* stream) {
    if (cnt == nullptr || n_entries < 1 || n_entries > kRouteTailSkipMax || k < 1) return;
    route_tail_count_kernel<<<1, kRouteTailSkipMax, 0, (cudaStream_t) stream>>>(ids, weights, held, n_entries, k, layer, R0, R1,
                                                                               n_expert, cnt);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "route_tail_count: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void route_tail_skip(int32_t* ids, float* weights, const ResidentTabs& held, int n_entries, int k, int rank, int n_expert,
                     unsigned long long* counts, void* stream) {
    if (rank < 1 || rank >= k || n_entries < 1 || n_entries > kRouteTailSkipMax || k < 1) return;
    route_tail_skip_kernel<<<1, kRouteTailSkipMax, 0, (cudaStream_t) stream>>>(ids, weights, held, n_entries, k, rank,
                                                                               n_expert, counts);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "route_tail_skip: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels

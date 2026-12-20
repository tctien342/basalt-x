// src/models/qwen4exp/kernels/xlora.cu - see include/basalt/models/qwen4exp/kernels/xlora.hpp.
//
// One block per routed entry (xlora_gu) / per token row (xlora_down).  An expert's record (lora_file.hpp xrecord_bytes) is read in place:
// A int8 [rank][in] with f16 scales per 32 inputs, B int8 [out][rank] with an f32 scale per row; dequantised in f32 (q * d), f32
// accumulation, fixed summation order (a 16-byte chunk, the lanes of a warp by xor-shuffle, the table order, the entry order j), so a
// result does not depend on scheduling.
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

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr size_t kSmemMax = 48 * 1024;   // (dynamic shared memory a launch may ask for without an opt-in)

__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// the record of expert `e` in a table of rank / in / out (the offsets of lora_file.hpp's xrec_* helpers, which are host functions)
struct Rec {
    const int8_t* aq;     // [rank][in]
    const uint16_t* as;   // [rank][in/32]
    const int8_t* bq;     // [out][rank]
    const float* bs;      // [out]
    __device__ __forceinline__ Rec(const uint8_t* tab, int e, int rank, int in, int out) {
        const size_t ao = (size_t) rank * in, bo = ao + (size_t) rank * (in / 32) * 2, so = bo + (size_t) out * rank;
        const uint8_t* r = tab + (size_t) e * (so + (size_t) out * 4);
        aq = reinterpret_cast<const int8_t*>(r);
        as = reinterpret_cast<const uint16_t*>(r + ao);
        bq = reinterpret_cast<const int8_t*>(r + bo);
        bs = reinterpret_cast<const float*>(r + so);
    }
};

// (Aq row * Ad) . x over `in` inputs by one warp, the result in every lane; x: float, 16-byte aligned (shared memory)
__device__ __forceinline__ float a_dot(const int8_t* q, const uint16_t* sc, const float* x, int in, int lane) {
    float acc = 0.0f;
    for (int c = lane; c < in / 16; c += 32) {
        const uint4 v = *reinterpret_cast<const uint4*>(q + (size_t) c * 16);
        const int8_t* b = reinterpret_cast<const int8_t*>(&v);
        const float4* xp = reinterpret_cast<const float4*>(x + (size_t) c * 16);
        float s = 0.0f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float4 xv = xp[e];
            s += (float) b[4 * e] * xv.x + (float) b[4 * e + 1] * xv.y + (float) b[4 * e + 2] * xv.z + (float) b[4 * e + 3] * xv.w;
        }
        acc += s * f16f(sc[c >> 1]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    return acc;
}

// Bq row o * z over the rank (rank % 16 == 0), unscaled
__device__ __forceinline__ float b_dot(const int8_t* row, const float* z, int rank) {
    float s = 0.0f;
    for (int k = 0; k < rank; k += 16) {
        const uint4 v = *reinterpret_cast<const uint4*>(row + k);
        const int8_t* b = reinterpret_cast<const int8_t*>(&v);
#pragma unroll
        for (int e = 0; e < 16; ++e) s += (float) b[e] * z[k + e];
    }
    return s;
}

__device__ __forceinline__ uint32_t row_mask_of(const XloraArgs& a, int t) {
    return a.row_mask != nullptr ? a.row_mask[t] : (a.uniform != nullptr ? *a.uniform : 0u);
}

// the tables (bit i) whose adapter the mask names
__device__ __forceinline__ uint32_t hit_tables(const XloraArgs& a, uint32_t m) {
    uint32_t tm = 0;
    for (int i = 0; i < a.n_tab; ++i)
        if (m & a.tab[i].mask) tm |= 1u << i;
    return tm;
}

// dgu[entry] = sum over the hit tables of s * Bq Bd (Aq Ad x); flag[entry] = 1 (0 when the entry has no delta)
__global__ void __launch_bounds__(kThreads) gu_kernel(const XloraArgs a) {
    extern __shared__ __align__(16) float sm[];
    float* xs = sm;                 // [H]
    float* z = sm + a.H;            // [n_tab][rank]
    const int ent = blockIdx.x, t = ent / a.K, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int id = a.ids[ent];
    const uint32_t tm = (id >= 0 && id < a.n_expert) ? hit_tables(a, row_mask_of(a, t)) : 0u;
    if (tm == 0) {
        if (tid == 0) a.flag[ent] = 0;
        return;
    }
    if (tid == 0) a.flag[ent] = 1;
    const float4* xr = reinterpret_cast<const float4*>(a.x + (size_t) t * a.H);
    for (int k = tid; k < a.H / 4; k += kThreads) reinterpret_cast<float4*>(xs)[k] = xr[k];
    __syncthreads();
    for (int i = 0; i < a.n_tab; ++i) {
        if (!((tm >> i) & 1u) || a.tab[i].gu == nullptr) continue;
        const Rec r(a.tab[i].gu, id, a.rank, a.H, 2 * a.I);
        for (int k = warp; k < a.rank; k += kWarps) {
            const float d = a_dot(r.aq + (size_t) k * a.H, r.as + (size_t) k * (a.H / 32), xs, a.H, lane);
            if (lane == 0) z[i * a.rank + k] = d;
        }
    }
    __syncthreads();
    float* dst = a.dgu + (size_t) ent * 2 * a.I;
    for (int o = tid; o < 2 * a.I; o += kThreads) {
        float acc = 0.0f;
        for (int i = 0; i < a.n_tab; ++i) {
            if (!((tm >> i) & 1u) || a.tab[i].gu == nullptr) continue;
            const Rec r(a.tab[i].gu, id, a.rank, a.H, 2 * a.I);
            acc += a.tab[i].s_gu * r.bs[o] * b_dot(r.bq + (size_t) o * a.rank, z + i * a.rank, a.rank);
        }
        dst[o] = acc;
    }
}

// out[t] += sum_j w[t*K+j] * (sum over the hit tables of s * Bq Bd (Aq Ad h'[t*K+j])) over the row's flagged entries, j ascending
__global__ void __launch_bounds__(kThreads) down_kernel(const XloraArgs a) {
    extern __shared__ __align__(16) float sm[];
    float* hs = sm;                           // [K][I]
    float* z = sm + (size_t) a.K * a.I;       // [K][n_tab][rank]
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const uint32_t tm = hit_tables(a, row_mask_of(a, t));
    if (tm == 0) return;
    bool any = false;
    for (int j = 0; j < a.K; ++j) {
        const int ent = t * a.K + j, id = a.ids[ent];
        any = any || (a.flag[ent] != 0 && id >= 0 && id < a.n_expert);
    }
    if (!any) return;
    for (int j = 0; j < a.K; ++j) {
        const int ent = t * a.K + j, id = a.ids[ent];
        if (a.flag[ent] == 0 || id < 0 || id >= a.n_expert) continue;
        const float4* hr = reinterpret_cast<const float4*>(a.hx + (size_t) ent * a.I);
        for (int k = tid; k < a.I / 4; k += kThreads) reinterpret_cast<float4*>(hs + (size_t) j * a.I)[k] = hr[k];
    }
    __syncthreads();
    const int per_tab = a.rank, per_ent = a.n_tab * a.rank;
    for (int it = warp; it < a.K * per_ent; it += kWarps) {   // (entry, table, rank row) in warps
        const int j = it / per_ent, i = (it % per_ent) / per_tab, k = it % per_tab;
        const int ent = t * a.K + j, id = a.ids[ent];
        if (!((tm >> i) & 1u) || a.tab[i].dn == nullptr || a.flag[ent] == 0 || id < 0 || id >= a.n_expert) continue;
        const Rec r(a.tab[i].dn, id, a.rank, a.I, a.H);
        const float d = a_dot(r.aq + (size_t) k * a.I, r.as + (size_t) k * (a.I / 32), hs + (size_t) j * a.I, a.I, lane);
        if (lane == 0) z[((size_t) j * a.n_tab + i) * a.rank + k] = d;
    }
    __syncthreads();
    for (int o = tid; o < a.H; o += kThreads) {
        float acc = 0.0f;
        for (int j = 0; j < a.K; ++j) {
            const int ent = t * a.K + j, id = a.ids[ent];
            if (a.flag[ent] == 0 || id < 0 || id >= a.n_expert) continue;
            float d = 0.0f;
            for (int i = 0; i < a.n_tab; ++i) {
                if (!((tm >> i) & 1u) || a.tab[i].dn == nullptr) continue;
                const Rec r(a.tab[i].dn, id, a.rank, a.I, a.H);
                d += a.tab[i].s_dn * r.bs[o] * b_dot(r.bq + (size_t) o * a.rank, z + ((size_t) j * a.n_tab + i) * a.rank, a.rank);
            }
            acc += a.w[ent] * d;
        }
        a.out[(size_t) t * a.H + o] += acc;
    }
}

void check(const XloraArgs& a, const char* who) {
    if (a.n_tab < 1 || a.n_tab > kXloraMaxTables || a.rank < 1 || a.rank % 16 != 0 || a.H % 32 != 0 || a.I % 32 != 0 || a.n_expert < 1 ||
        a.K < 1 || a.n_tok < 0)
        throw std::runtime_error(std::string(who) + ": unsupported geometry (n_tab " + std::to_string(a.n_tab) + ", rank " + std::to_string(a.rank) +
                                 ", H " + std::to_string(a.H) + ", I " + std::to_string(a.I) + ")");
}

void done(const char* who) {
    const cudaError_t st = cudaPeekAtLastError();
    if (st != cudaSuccess) throw std::runtime_error(std::string(who) + ": launch: " + cudaGetErrorString(st));
}

}  // namespace

// ---- test launchers of xlora_dev.cuh's functions: block i = entry i
namespace {
__global__ void test_gu_kernel(const uint64_t* slices, const block_q8_1* xq, float* gate, float* up, float s_gu, int H, int I, int r, float* z) {
    const int e = blockIdx.x;
    xl_gu_entry(reinterpret_cast<const uint8_t*>(slices[e]), xq + (size_t) e * (H / 32), gate + (size_t) e * I, up + (size_t) e * I, s_gu, H, I, r, z + (size_t) e * r);
}
__global__ void test_dy_kernel(const uint64_t* slices, const float* h, float* dy, float s_dn, int H, int I, int r, float* z) {
    const int e = blockIdx.x;
    xl_dy_entry(reinterpret_cast<const uint8_t*>(slices[e]), h + (size_t) e * I, dy + (size_t) e * H, s_dn, H, I, r, z + (size_t) e * r);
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

void xlora_gu(const XloraArgs& a, void* stream) {
    check(a, "xlora_gu");
    const int n = a.n_tok * a.K;
    if (n < 1) return;
    const size_t smem = ((size_t) a.H + (size_t) a.n_tab * a.rank) * sizeof(float);
    if (smem > kSmemMax) throw std::runtime_error("xlora_gu: the hidden width does not fit shared memory");
    gu_kernel<<<(unsigned) n, kThreads, smem, (cudaStream_t) stream>>>(a);
    done("xlora_gu");
}

void xlora_down(const XloraArgs& a, void* stream) {
    check(a, "xlora_down");
    if (a.n_tok < 1) return;
    const size_t smem = ((size_t) a.K * a.I + (size_t) a.K * a.n_tab * a.rank) * sizeof(float);
    if (smem > kSmemMax) throw std::runtime_error("xlora_down: K x I does not fit shared memory");
    down_kernel<<<(unsigned) a.n_tok, kThreads, smem, (cudaStream_t) stream>>>(a);
    done("xlora_down");
}

}  // namespace basalt::kernels

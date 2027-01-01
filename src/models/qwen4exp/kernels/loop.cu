// src/models/qwen4exp/kernels/loop.cu - see include/basalt/models/qwen4exp/kernels/loop.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace basalt::kernels {
namespace {

// semantics 1 (Qwen4): n 2048, 4 mixers.  semantics 2 (Looped FN, v3 gated workspace): n 2560, up to 16 mixers.
constexpr int kHc = 4, kN = 2048, kH = kHc * kN, kRank = 128, kMixers = 4;
constexpr int kN2 = 2560, kH2 = kHc * kN2, kMaxMix = 16;
constexpr float kEps = 1e-6f;
constexpr int kTile = 8;                 // rows per down/up block: the matrices are read once per tile
constexpr int kKch = 512;                // k rows per down block (inside one stream: N % kKch == 0)
constexpr int kColsUp = 256;             // output columns per up block (inside one stream)
constexpr int kUpBlocks = kH / kColsUp;  // 32
constexpr int kUpPerStream = kN / kColsUp;
constexpr int kMaxChunks = 2 * kH / kKch;   // the entry's down blocks per row tile
constexpr int kSlab = 512;               // rows per launch set: bounds the scratch (a prefill chunk loops over slabs)
constexpr int kSlab2 = 64;               // semantics 2: the 16 batched mixers need 164 KiB of down partials per row
constexpr int kBigSlab = 512;            // semantics 2, GEMM path: rows per launch set
constexpr int kRowThreads = 1024;        // combine kernels: one block per row, 256 threads x 8 elements per stream

// the thread layout of a one-block-per-row kernel: 4 streams x TPS threads x NV vectors of 8 consecutive elements
template <int N>
struct RowGeo {
    static constexpr int TPS = N == 2048 ? 256 : 160;   // threads per stream (a multiple of 32)
    static constexpr int NV = N / 8 / TPS;
    static constexpr int THREADS = 4 * TPS;
    static constexpr int WPS = TPS / 32;                // warps per stream
    static_assert(NV * TPS * 8 == N && TPS % 32 == 0 && THREADS <= 1024, "row layout");
};

__device__ __forceinline__ float rbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float gate_of(float inj) { return 2.0f / (1.0f + expf(-0.25f * inj)); }

__device__ __forceinline__ void bf16x8(const uint4 v, float* f) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        f[2 * e] = __uint_as_float(w[e] << 16);
        f[2 * e + 1] = __uint_as_float(w[e] & 0xFFFF0000u);
    }
}
__device__ __forceinline__ void ld8(const float* p, float* f) {
    const float4 a = *reinterpret_cast<const float4*>(p), b = *reinterpret_cast<const float4*>(p + 4);
    f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
}
__device__ __forceinline__ void st8(float* p, const float* f) {
    *reinterpret_cast<float4*>(p) = make_float4(f[0], f[1], f[2], f[3]);
    *reinterpret_cast<float4*>(p + 4) = make_float4(f[4], f[5], f[6], f[7]);
}

// ---- down projection: zp[t][chunk][j] = sum over the block's 512 k rows of bf16(u[t][k]) * A[k][j] ----
// u is built here from the source rows: entry, k < kH: ns = norm(flush(R, bo, inj), norm_s) (also written to s_out as the
// flushed state), k >= kH: na = norm(anchor, norm_a); mixer: norm(s_in, norm).  A block lies in one stream, so it needs
// that stream's sum of squares of its (up to 8) rows only: recomputed per block, no stats kernel.
// blockIdx.z picks a batch entry (the 16 mixers of loop_mix_deltas share one source and one launch): its norm weight, its A
// and its slice of the partials.  FP32 (semantics 2): u and the products are not rounded to bf16.
struct DownArgs {
    const float *R, *bo, *inj, *anchor, *s_in;
    float* s_out;
    const float* w_hi;                  // entry: the anchor's norm
    const float* wl[kMaxMix];           // the source's norm weight (entry: norm_s)
    const uint16_t* A[kMaxMix];
    float* zp;
    size_t zp_z;                        // floats between two batch entries' partials
    int T;
};

template <int N, bool ENTRY, bool FP32>
__global__ void __launch_bounds__(256) loop_down(const __grid_constant__ DownArgs p) {
    constexpr int H = kHc * N;
    __shared__ __align__(16) float sm[kTile * kTile * kRank];   // u [8][512] (16 KiB), then the block reduction [8][8][128]
    __shared__ float sq[8][kTile], inv[kTile], gsm[kTile];
    const int ch = blockIdx.x, t0 = blockIdx.y * kTile, nt = min(kTile, p.T - t0);
    const int k0 = ch * kKch;
    const bool anc = ENTRY && k0 >= H;
    const bool pend = ENTRY && !anc;          // the source is the pending s
    const int kb = k0 - (anc ? H : 0);
    const int c = kb / N, i0 = kb % N;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* src = anc ? p.anchor : (ENTRY ? p.R : p.s_in);
    const float* w = (anc ? p.w_hi : p.wl[blockIdx.z]) + kb;

    if (tid < kTile) gsm[tid] = (pend && p.bo != nullptr && tid < nt) ? gate_of(p.inj[(size_t) (t0 + tid) * kHc + c]) : 0.0f;
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kTile; ++r) {
        float s = 0.0f;
        if (r < nt) {
            const size_t t = (size_t) (t0 + r);
#pragma unroll
            for (int i = tid * 4; i < N; i += 1024) {
                float4 v = *reinterpret_cast<const float4*>(src + (t * kHc + c) * N + i);
                if (pend && p.bo != nullptr) {
                    const float4 b = *reinterpret_cast<const float4*>(p.bo + t * N + i);
                    const float g = gsm[r];
                    v.x += b.x * g; v.y += b.y * g; v.z += b.z * g; v.w += b.w * g;
                }
                s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) sq[warp][r] = s;
    }
    __syncthreads();
    if (tid < kTile) {
        float s = 0.0f;
        for (int q = 0; q < 8; ++q) s += sq[q][tid];
        inv[tid] = 1.0f / sqrtf(s * (1.0f / N) + kEps);
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < kTile * 2; ++m) {
        const int r = m >> 1, kk = (m & 1) * 256 + tid;
        float u = 0.0f;
        if (r < nt) {
            const size_t t = (size_t) (t0 + r), e = (t * kHc + c) * N + i0 + kk;
            float v = src[e];
            if (pend) {
                if (p.bo != nullptr) v += p.bo[t * N + i0 + kk] * gsm[r];
                p.s_out[e] = v;
            }
            u = FP32 ? v * inv[r] * w[kk] : rbf(v * inv[r] * w[kk]);
        }
        sm[r * kKch + kk] = u;
    }
    __syncthreads();
    const int kg = tid >> 4, cq = tid & 15;   // 16 k groups x 16 column octets
    float acc[kTile][8];
#pragma unroll
    for (int r = 0; r < kTile; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    const uint16_t* a = p.A[blockIdx.z] + (size_t) (k0 + kg) * kRank + cq * 8;
#pragma unroll 8
    for (int m = 0; m < kKch / 16; ++m) {
        float af[8];
        bf16x8(*reinterpret_cast<const uint4*>(a + (size_t) m * 16 * kRank), af);
        const float* us = sm + kg + 16 * m;
#pragma unroll
        for (int r = 0; r < kTile; ++r) {
            const float u = us[r * kKch];
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[r][e] += u * af[e];
        }
    }
#pragma unroll
    for (int r = 0; r < kTile; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] += __shfl_xor_sync(0xffffffffu, acc[r][e], 16);
    __syncthreads();   // (u is dead)
    if (lane < 16)
#pragma unroll
        for (int r = 0; r < kTile; ++r) {
            float* d = sm + (warp * kTile + r) * kRank + cq * 8;
            *reinterpret_cast<float4*>(d) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
            *reinterpret_cast<float4*>(d + 4) = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
        }
    __syncthreads();
    const int r = tid >> 5, j = (tid & 31) * 4;
    if (r < nt) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const float4 v = *reinterpret_cast<const float4*>(sm + (q * kTile + r) * kRank + j);
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        *reinterpret_cast<float4*>(p.zp + blockIdx.z * p.zp_z + ((size_t) (t0 + r) * gridDim.x + ch) * kRank + j) = s;
    }
}

// ---- up projection: delta[t][v] = bf16(sum_j z[t][j] * B[j][v]), z = bf16(sum of the down partials); part[t][block] =
// the block's 256 columns' sum of delta^2 ----
// Semantics 2 (FP32, no part): z and delta are not rounded.  blockIdx.z is the batch entry, as in loop_down.
struct UpArgs {
    const float* zp;
    size_t zp_z;                        // floats between two batch entries' partials
    int nchunk;
    const uint16_t* B[kMaxMix];
    float* delta;
    size_t delta_z;                     // floats between two batch entries' deltas
    float* part;                        // null for semantics 2
    int T;
};

template <int N, bool FP32>
__global__ void __launch_bounds__(128) loop_up(const __grid_constant__ UpArgs a) {
    constexpr int H = kHc * N, UpBlocks = H / kColsUp;
    const float* __restrict__ zp = a.zp + blockIdx.z * a.zp_z;
    const uint16_t* __restrict__ B = a.B[blockIdx.z];
    float* __restrict__ delta = a.delta + blockIdx.z * a.delta_z;
    const int nchunk = a.nchunk, T = a.T;
    __shared__ __align__(16) float sm[4 * kTile * kColsUp];   // partial z [4][8][128], then the warps' sums [4][8][256]
    __shared__ __align__(16) float zs[kTile][kRank];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int t0 = blockIdx.y * kTile, nt = min(kTile, T - t0);
    // z: thread group g sums chunks g, g + 4, ... of every row of the tile (float4 along j)
#pragma unroll
    for (int r = 0; r < kTile; ++r) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (r < nt) {
            const float* z = zp + (size_t) (t0 + r) * nchunk * kRank + lane * 4;
#pragma unroll 4
            for (int ch = warp; ch < nchunk; ch += 4) {
                const float4 v = *reinterpret_cast<const float4*>(z + (size_t) ch * kRank);
                s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
            }
        }
        *reinterpret_cast<float4*>(sm + (warp * kTile + r) * kRank + lane * 4) = s;
    }
    __syncthreads();
    for (int idx = tid; idx < kTile * kRank; idx += 128) {
        const int r = idx / kRank, j = idx % kRank;
        const float z = sm[(0 * kTile + r) * kRank + j] + sm[(1 * kTile + r) * kRank + j] + sm[(2 * kTile + r) * kRank + j] +
                        sm[(3 * kTile + r) * kRank + j];
        zs[r][j] = FP32 ? z : rbf(z);
    }
    __syncthreads();
    const int col0 = blockIdx.x * kColsUp + lane * 8, jb = warp * 32;
    float acc[kTile][8];
#pragma unroll
    for (int r = 0; r < kTile; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    const uint16_t* b = B + (size_t) jb * H + col0;
#pragma unroll 8
    for (int jj = 0; jj < 32; ++jj) {
        float bf[8];
        bf16x8(*reinterpret_cast<const uint4*>(b + (size_t) jj * H), bf);
#pragma unroll
        for (int r = 0; r < kTile; ++r) {
            const float z = zs[r][jb + jj];
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[r][e] += z * bf[e];
        }
    }
    __syncthreads();   // (the partial z is dead)
#pragma unroll
    for (int r = 0; r < kTile; ++r) {
        float* d = sm + (warp * kTile + r) * kColsUp + lane * 8;
        *reinterpret_cast<float4*>(d) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
        *reinterpret_cast<float4*>(d + 4) = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
    }
    __syncthreads();
    const int r = tid >> 4, c16 = tid & 15;
    float ss = 0.0f;
    float o[16];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float4 v = *reinterpret_cast<const float4*>(sm + (w * kTile + r) * kColsUp + c16 * 16 + q * 4);
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        if (FP32) {
            o[q * 4 + 0] = s.x; o[q * 4 + 1] = s.y; o[q * 4 + 2] = s.z; o[q * 4 + 3] = s.w;
        } else {
            o[q * 4 + 0] = rbf(s.x); o[q * 4 + 1] = rbf(s.y); o[q * 4 + 2] = rbf(s.z); o[q * 4 + 3] = rbf(s.w);
        }
    }
    if (!FP32) {
#pragma unroll
        for (int e = 0; e < 16; ++e) ss += o[e] * o[e];
    }
    if (r < nt) {
        float* d = delta + (size_t) (t0 + r) * H + blockIdx.x * kColsUp + c16 * 16;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            *reinterpret_cast<float4*>(d + q * 4) = make_float4(o[q * 4], o[q * 4 + 1], o[q * 4 + 2], o[q * 4 + 3]);
    }
    if (!FP32) {
#pragma unroll
        for (int m = 8; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
        if (r < nt && c16 == 0) a.part[(size_t) (t0 + r) * UpBlocks + blockIdx.x] = ss;
    }
}

// ---- combine kernels: one block per row, 4 streams x 256 threads x 8 consecutive elements ----
// the sum of v over the 256 threads of this thread's stream (red: [4][8] floats, one call per array)
template <int N>
__device__ __forceinline__ float stream_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const float* r = red + (threadIdx.x / RowGeo<N>::TPS) * RowGeo<N>::WPS;
    float s = r[0];
#pragma unroll
    for (int w = 1; w < RowGeo<N>::WPS; ++w) s += r[w];
    return s;
}
__device__ __forceinline__ float sumsq8(const float* f) {
    float s = 0.0f;
#pragma unroll
    for (int e = 0; e < 8; ++e) s += f[e] * f[e];
    return s;
}
__device__ __forceinline__ float delta_ss(const float* part, int c) {   // the stream's sum of delta^2
    const float* q = part + c * kUpPerStream;
    float s = 0.0f;
#pragma unroll
    for (int b = 0; b < kUpPerStream; ++b) s += q[b];
    return s;
}
__device__ __forceinline__ void zero8(float* p) {
    *reinterpret_cast<float4*>(p) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    *reinterpret_cast<float4*>(p + 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

template <int N>
__global__ void __launch_bounds__(RowGeo<N>::THREADS) loop_flush_k(const float* R, const float* bo, const float* inj, float* out) {
    using G = RowGeo<N>;
    const size_t t = blockIdx.x;
    const int c = threadIdx.x / G::TPS, lt = threadIdx.x % G::TPS;
#pragma unroll
    for (int v = 0; v < G::NV; ++v) {
        const int i = (lt + v * G::TPS) * 8;
        const size_t e = (t * kHc + c) * N + i;
        float x[8];
        ld8(R + e, x);
        if (bo != nullptr) {
            float b[8];
            ld8(bo + t * N + i, b);
            const float g = gate_of(inj[t * kHc + c]);
#pragma unroll
            for (int k = 0; k < 8; ++k) x[k] += b[k] * g;
        }
        st8(out + e, x);
    }
}

// R <- anchor + gs * (ns * rms(anchor) / rms(ns) - anchor) + gm * delta * rms(anchor) / rms(delta); s: the flushed s_prev
__global__ void __launch_bounds__(kRowThreads) loop_entry_k(float* R, float* bo, const float* __restrict__ anchor,
                                                            const float* __restrict__ s, const float* __restrict__ delta,
                                                            const float* __restrict__ part, const float* __restrict__ norm_s,
                                                            const float* __restrict__ gs, const float* __restrict__ gm) {
    __shared__ float red[3][32];
    const size_t t = blockIdx.x;
    const int c = threadIdx.x >> 8, i = (threadIdx.x & 255) * 8, v0 = c * kN + i;
    const size_t e = t * kH + v0;
    float a[8], sv[8], w[8], d[8], ns[8];
    ld8(anchor + e, a);
    ld8(s + e, sv);
    ld8(norm_s + v0, w);
    ld8(delta + e, d);
    const float ss_s = stream_sum<kN>(sumsq8(sv), red[0]);
    const float ss_a = stream_sum<kN>(sumsq8(a), red[1]);
    const float inv_s = 1.0f / sqrtf(ss_s * (1.0f / kN) + kEps);
#pragma unroll
    for (int k = 0; k < 8; ++k) ns[k] = sv[k] * inv_s * w[k];
    const float ss_ns = stream_sum<kN>(sumsq8(ns), red[2]);
    const float ra = sqrtf(ss_a * (1.0f / kN) + kEps);
    const float f_s = ra / sqrtf(ss_ns * (1.0f / kN) + kEps);
    const float f_d = ra / sqrtf(delta_ss(part + t * kUpBlocks, c) * (1.0f / kN) + kEps);
    float g1[8], g2[8], o[8];
    ld8(gs + v0, g1);
    ld8(gm + v0, g2);
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = a[k] + g1[k] * (ns[k] * f_s - a[k]) + g2[k] * (d[k] * f_d);
    st8(R + e, o);
    if (bo != nullptr && c == 0) zero8(bo + t * kN + i);
}

// R <- opd * x + gamma * delta * rms(x) / rms(delta), x = flush(R, bo, inj)
__global__ void __launch_bounds__(kRowThreads) loop_mixer_k(float* R, float* bo, const float* __restrict__ inj,
                                                            const float* __restrict__ delta, const float* __restrict__ part,
                                                            const float* __restrict__ opd, const float* __restrict__ gamma) {
    __shared__ float red[32];
    const size_t t = blockIdx.x;
    const int c = threadIdx.x >> 8, i = (threadIdx.x & 255) * 8, v0 = c * kN + i;
    const size_t e = t * kH + v0;
    float x[8], d[8];
    ld8(R + e, x);
    if (bo != nullptr) {
        float b[8];
        ld8(bo + t * kN + i, b);
        const float g = gate_of(inj[t * kHc + c]);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] += b[k] * g;
    }
    ld8(delta + e, d);
    const float ss_x = stream_sum<kN>(sumsq8(x), red);   // (also orders every read of bo before its zeroing below)
    const float f = sqrtf(ss_x * (1.0f / kN) + kEps) / sqrtf(delta_ss(part + t * kUpBlocks, c) * (1.0f / kN) + kEps);
    float g1[8], g2[8], o[8];
    ld8(opd + v0, g1);
    ld8(gamma + v0, g2);
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = g1[k] * x[k] + g2[k] * (d[k] * f);
    st8(R + e, o);
    if (bo != nullptr && c == 0) zero8(bo + t * kN + i);
}

// R <- rms_match(res + omega * (res - s0), res), res = flush(R, bo, inj)
__global__ void __launch_bounds__(kRowThreads) loop_cd_k(float* R, float* bo, const float* __restrict__ inj,
                                                         const float* __restrict__ s0, float omega) {
    __shared__ float red[2][32];
    const size_t t = blockIdx.x;
    const int c = threadIdx.x >> 8, i = (threadIdx.x & 255) * 8;
    const size_t e = (t * kHc + c) * kN + i;
    float x[8], z[8], v[8];
    ld8(R + e, x);
    if (bo != nullptr) {
        float b[8];
        ld8(bo + t * kN + i, b);
        const float g = gate_of(inj[t * kHc + c]);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] += b[k] * g;
    }
    ld8(s0 + e, z);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = x[k] + omega * (x[k] - z[k]);
    const float ss_x = stream_sum<kN>(sumsq8(x), red[0]);
    const float ss_v = stream_sum<kN>(sumsq8(v), red[1]);
    const float f = sqrtf(ss_x * (1.0f / kN) + kEps) / sqrtf(ss_v * (1.0f / kN) + kEps);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] *= f;
    st8(R + e, v);
    if (bo != nullptr && c == 0) zero8(bo + t * kN + i);
}

// ---- Adaptive-Looped exit (semantics 1) ----
// The hc syndrome of one flushed row x [hc][kN] (FP32): hc - |sum_a x_a / (|x_a| + 1e-8)|^2 / hc, from the stream norms and the
// six cross dot products (|sum_a u_a|^2 = sum_ab <x_a, x_b> / (d_a d_b)).  256 threads; every thread returns the value.
__device__ float hc_syndrome(const float* __restrict__ x, float* red /* [8][10] */) {
    float acc[10] = {};   // n00 n11 n22 n33 g01 g02 g03 g12 g13 g23
    for (int i = threadIdx.x * 8; i < kN; i += 256 * 8) {
        float a[kHc][8];
#pragma unroll
        for (int c = 0; c < kHc; ++c) ld8(x + (size_t) c * kN + i, a[c]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            acc[0] += a[0][k] * a[0][k]; acc[1] += a[1][k] * a[1][k]; acc[2] += a[2][k] * a[2][k]; acc[3] += a[3][k] * a[3][k];
            acc[4] += a[0][k] * a[1][k]; acc[5] += a[0][k] * a[2][k]; acc[6] += a[0][k] * a[3][k];
            acc[7] += a[1][k] * a[2][k]; acc[8] += a[1][k] * a[3][k]; acc[9] += a[2][k] * a[3][k];
        }
    }
#pragma unroll
    for (int j = 0; j < 10; ++j)
        for (int o = 16; o > 0; o >>= 1) acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], o);
    const int w = threadIdx.x >> 5;
    __syncthreads();   // (red is reused by the second call)
    if ((threadIdx.x & 31) == 0)
        for (int j = 0; j < 10; ++j) red[w * 10 + j] = acc[j];
    __syncthreads();
    float t[10];
#pragma unroll
    for (int j = 0; j < 10; ++j) {
        t[j] = 0.0f;
        for (int k = 0; k < 8; ++k) t[j] += red[k * 10 + j];
    }
    float d[kHc];
#pragma unroll
    for (int c = 0; c < kHc; ++c) d[c] = sqrtf(t[c]) + 1e-8f;
    const float sq = t[0] / (d[0] * d[0]) + t[1] / (d[1] * d[1]) + t[2] / (d[2] * d[2]) + t[3] / (d[3] * d[3]) +
                     2.0f * (t[4] / (d[0] * d[1]) + t[5] / (d[0] * d[2]) + t[6] / (d[0] * d[3]) + t[7] / (d[1] * d[2]) +
                             t[8] / (d[1] * d[3]) + t[9] / (d[2] * d[3]));
    return (float) kHc - sq / (float) kHc;
}

__device__ __forceinline__ int syn_bin(float s) {
    const int b = (int) floorf(s * (kLoopSynBins / 4.0f));
    return b < 0 ? 0 : (b >= kLoopSynBins ? kLoopSynBins - 1 : b);
}

// one block (256 threads) per row: s1 = syn(s0), s2 = syn(s1); R <- the selected state (see loop_exit), bo zeroed
__global__ void __launch_bounds__(256) loop_exit_k(float* R, float* bo, const float* __restrict__ inj, const float* __restrict__ s0,
                                                   const float* __restrict__ s1p, int passes, int mode, float tau1, float tau2,
                                                   unsigned* hist, int source) {
    __shared__ float red[8 * 10];
    __shared__ int pick_s;
    const size_t t = blockIdx.x;
    const float* x0 = s0 + t * kH;
    const float* x1 = s1p + t * kH;
    const float syn1 = hc_syndrome(x0, red);
    const float syn2 = passes >= 3 ? hc_syndrome(x1, red) : 0.0f;
    if (threadIdx.x == 0) {
        int pick = 2;   // 0: s0, 1: s1, 2: the last pass
        if (mode == 1) pick = syn1 <= tau1 ? 0 : (passes >= 3 && syn2 <= tau2 ? 1 : 2);
        pick_s = pick;
        if (hist != nullptr)
            atomicAdd(hist + ((size_t) source * kLoopSynBins + syn_bin(syn1)) * kLoopSynBins + (passes >= 3 ? syn_bin(syn2) : 0), 1u);
    }
    __syncthreads();
    const int pick = pick_s;
    const float* src = pick == 0 ? x0 : (pick == 1 ? x1 : nullptr);
    for (int e8 = threadIdx.x * 8; e8 < kH; e8 += 256 * 8) {
        const int c = e8 / kN, i = e8 % kN;
        float v[8];
        if (src != nullptr) {
            ld8(src + e8, v);
        } else {
            ld8(R + t * kH + e8, v);
            if (bo != nullptr) {
                float b[8];
                ld8(bo + t * kN + i, b);
                const float g = gate_of(inj[t * kHc + c]);
#pragma unroll
                for (int k = 0; k < 8; ++k) v[k] += b[k] * g;
            }
        }
        st8(R + t * kH + e8, v);
    }
    if (bo != nullptr) {
        __syncthreads();   // (every thread has read its bo before any is zeroed)
        for (int i = threadIdx.x * 8; i < kN; i += 256 * 8) zero8(bo + t * kN + i);
    }
}

// ---- semantics 2 (FP32, no rms_match) ----
// R <- anchor + gs * (ns * rms(anchor) - anchor) + gm * delta, ns = norm_s(s) (s: the flushed s_prev)
template <int N>
__global__ void __launch_bounds__(RowGeo<N>::THREADS) loop_entry2_k(float* R, float* bo, const float* __restrict__ anchor,
                                                                    const float* __restrict__ s, const float* __restrict__ delta,
                                                                    const float* __restrict__ norm_s, const float* __restrict__ gs,
                                                                    const float* __restrict__ gm, const int32_t* __restrict__ gate_rows) {
    using G = RowGeo<N>;
    constexpr int H = kHc * N;
    __shared__ float red[2][32];
    const size_t t = blockIdx.x;
    const size_t gr = gate_rows != nullptr ? (size_t) gate_rows[t] * H : 0;
    const int c = threadIdx.x / G::TPS, lt = threadIdx.x % G::TPS;
    float a[G::NV][8], sv[G::NV][8];
    float ssa = 0.0f, sss = 0.0f;
#pragma unroll
    for (int v = 0; v < G::NV; ++v) {
        const size_t e = t * H + c * N + (lt + v * G::TPS) * 8;
        ld8(anchor + e, a[v]);
        ld8(s + e, sv[v]);
        ssa += sumsq8(a[v]);
        sss += sumsq8(sv[v]);
    }
    const float ss_s = stream_sum<N>(sss, red[0]);
    const float ss_a = stream_sum<N>(ssa, red[1]);
    const float inv_s = 1.0f / sqrtf(ss_s * (1.0f / N) + kEps);
    const float ra = sqrtf(ss_a * (1.0f / N) + kEps);
#pragma unroll
    for (int v = 0; v < G::NV; ++v) {
        const int i = (lt + v * G::TPS) * 8, v0 = c * N + i;
        const size_t e = t * H + v0;
        float w[8], d[8], g1[8], g2[8], o[8];
        ld8(norm_s + v0, w);
        ld8(delta + e, d);
        ld8(gs + gr + v0, g1);
        ld8(gm + gr + v0, g2);
#pragma unroll
        for (int k = 0; k < 8; ++k) o[k] = a[v][k] + g1[k] * (sv[v][k] * inv_s * w[k] * ra - a[v][k]) + g2[k] * d[k];
        st8(R + e, o);
        if (bo != nullptr && c == 0) zero8(bo + t * N + i);
    }
}

// R <- opd * flush(R, bo, inj) + gamma * delta, elementwise: a block is 64 threads x 4 consecutive elements of one row, each
// thread takes the four streams of its elements (so it alone reads and then zeroes bo[t][i..i+3]).  No reduction, no
// stream or row coupling: this is what a layer's input fold could absorb (loop.hpp).
template <int N>
__global__ void __launch_bounds__(64) loop_mix_apply_k(float* R, float* bo, const float* __restrict__ inj,
                                                       const float* __restrict__ delta, const float* __restrict__ opd,
                                                       const float* __restrict__ gamma, const int32_t* __restrict__ gate_rows) {
    constexpr int H = kHc * N;
    const size_t t = blockIdx.y;
    const size_t gr = gate_rows != nullptr ? (size_t) gate_rows[t] * H : 0;
    const int i = (blockIdx.x * 64 + threadIdx.x) * 4;
    float4 b = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (bo != nullptr) b = *reinterpret_cast<const float4*>(bo + t * N + i);
#pragma unroll
    for (int c = 0; c < kHc; ++c) {
        const int v0 = c * N + i;
        const size_t e = t * H + v0;
        float4 x = *reinterpret_cast<const float4*>(R + e);
        if (bo != nullptr) {
            const float g = gate_of(inj[t * kHc + c]);
            x.x += b.x * g; x.y += b.y * g; x.z += b.z * g; x.w += b.w * g;
        }
        const float4 d = *reinterpret_cast<const float4*>(delta + e);
        const float4 o1 = *reinterpret_cast<const float4*>(opd + gr + v0), g2 = *reinterpret_cast<const float4*>(gamma + gr + v0);
        *reinterpret_cast<float4*>(R + e) = make_float4(o1.x * x.x + g2.x * d.x, o1.y * x.y + g2.y * d.y,
                                                         o1.z * x.z + g2.z * d.z, o1.w * x.w + g2.w * d.w);
    }
    if (bo != nullptr) *reinterpret_cast<float4*>(bo + t * N + i) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// ---- semantics 2, T >= kLoopBigTEntry / kLoopBigTMix: the same products as an FP32 tiled GEMM (weights read once per 128 rows) ----
// The 8-row-tile kernels above re-read a weight matrix per 8 rows: right for a verify window, 16x too much traffic for a
// prefill chunk.  Here a block computes a 128-row x 128-column tile of C = U . W (W bf16 [K][ldw], FP32 accumulation, k in
// steps of 32, each thread an 8 x 8 micro tile) and a weight matrix is read once per 128 rows.
//   DOWN: U = norm(source) built on the fly from the source rows, the stream's inverse rms (loop_stats_k) and the norm weight;
//         K = hc*n (a mixer) or 2*hc*n (the entry: half 0 = s_prev, half 1 = anchor); C = z [rows][128].  K is split over
//         gridDim.x blocks (split-K: a launch with few row tiles and mixers would otherwise leave the GPU empty); each
//         split writes its own partial z, loop_zsum_k adds them in a fixed order (deterministic).
//   UP:   U = z [rows][128] (K = 128); C = delta [rows][hc*n] column tile blockIdx.x.
// blockIdx.y: row tile, blockIdx.z: batch entry (a mixer).  The result differs from the 8-row path only in the order of the
// FP32 sums.
struct BigArgs {
    const float* src[2];               // DOWN: [rows][H] sources of k half 0 / 1
    const float* inv[2];               // DOWN: [rows][4] 1 / rms per stream of each source
    const float* w0[kMaxMix];          // DOWN: norm weight of half 0 per batch entry
    const float* w1;                   // DOWN: norm weight of half 1 (the entry's anchor)
    const uint16_t* W[kMaxMix];        // bf16 matrix per batch entry, row stride ldw
    size_t ldw;
    const float* zin;                  // UP: z [batch][rows][128]
    size_t zin_z;
    float* out;                        // DOWN: partial z [split][batch][rows][128]; UP: delta [batch][..][H]
    size_t out_z;
    size_t out_x;                      // DOWN: floats between two splits' partials
    size_t ldo;
    int rows, K;
};

// inv[row][c] = 1 / sqrt(mean(x[row][c]^2) + eps): a warp per (row, stream), 4 streams per block
template <int N>
__global__ void __launch_bounds__(128) loop_stats_k(const float* __restrict__ x, float* __restrict__ inv) {
    const size_t row = blockIdx.x;
    const int c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* p = x + (row * kHc + c) * N;
    float s = 0.0f;
    for (int i = lane * 4; i < N; i += 128) {
        const float4 v = *reinterpret_cast<const float4*>(p + i);
        s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) inv[row * kHc + c] = 1.0f / sqrtf(s * (1.0f / N) + kEps);
}

// zb[z][row][:] = sum over the splits s of part[s][z][row][:] (in order); the buffers hold `slab` rows per batch entry
__global__ void __launch_bounds__(256) loop_zsum_k(const float4* __restrict__ part, float4* __restrict__ zb, int splits, size_t split_stride4,
                                                   int count, int rows, int slab) {
    const size_t i = (size_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= (size_t) count * rows * (kRank / 4)) return;
    const size_t zi = i / ((size_t) rows * (kRank / 4)), rem = i % ((size_t) rows * (kRank / 4));
    const size_t at = zi * slab * (kRank / 4) + rem;
    float4 s = part[at];
    for (int k = 1; k < splits; ++k) {
        const float4 v = part[k * split_stride4 + at];
        s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
    }
    zb[at] = s;
}

template <bool DOWN, int N>
__global__ void __launch_bounds__(256) loop_gemm_big(const __grid_constant__ BigArgs a) {
    constexpr int H = kHc * N, S = 132;        // S: row stride of the transposed U tile (16-byte aligned, fewer bank conflicts)
    __shared__ __align__(16) float uT[32 * S];   // [k][row]
    __shared__ __align__(16) float ws_t[32 * kRank];   // the weight tile [k][col], widened
    __shared__ float invs[128], wn[32];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int row0 = blockIdx.y * 128, c0 = DOWN ? 0 : blockIdx.x * 128, z = blockIdx.z;
    const int steps = a.K / 32;
    const int s_lo = DOWN ? (int) (((size_t) blockIdx.x * steps) / gridDim.x) : 0;
    const int s_hi = DOWN ? (int) (((size_t) (blockIdx.x + 1) * steps) / gridDim.x) : steps;
    const uint16_t* W = a.W[z];
    float acc[8][8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    for (int k0 = s_lo * 32; k0 < s_hi * 32; k0 += 32) {
        int half = 0, kk0 = k0;
        if (DOWN) {
            half = k0 / H;
            kk0 = k0 - half * H;
            const int c = kk0 / N;   // a step lies inside one stream: N % 32 == 0
            if (tid < 128) invs[tid] = row0 + tid < a.rows ? a.inv[half][(size_t) (row0 + tid) * kHc + c] : 0.0f;
            else if (tid < 160) wn[tid - 128] = (half ? a.w1 : a.w0[z])[kk0 + tid - 128];
            __syncthreads();
        }
#pragma unroll
        for (int it = 0; it < 4; ++it) {   // U tile: 128 rows x 32 k = 1024 float4, 8 consecutive threads per row
            const int idx = tid + it * 256, r = idx >> 3, q = idx & 7;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (row0 + r < a.rows) {
                if (DOWN) {
                    v = *reinterpret_cast<const float4*>(a.src[half] + (size_t) (row0 + r) * H + kk0 + q * 4);
                    const float f = invs[r];
                    v.x = v.x * f * wn[q * 4 + 0];
                    v.y = v.y * f * wn[q * 4 + 1];
                    v.z = v.z * f * wn[q * 4 + 2];
                    v.w = v.w * f * wn[q * 4 + 3];
                } else {
                    v = *reinterpret_cast<const float4*>(a.zin + z * a.zin_z + (size_t) (row0 + r) * kRank + k0 + q * 4);
                }
            }
            uT[(q * 4 + 0) * S + r] = v.x;
            uT[(q * 4 + 1) * S + r] = v.y;
            uT[(q * 4 + 2) * S + r] = v.z;
            uT[(q * 4 + 3) * S + r] = v.w;
        }
#pragma unroll
        for (int it = 0; it < 2; ++it) {   // weight tile: 32 k rows x 128 columns of bf16 = 512 uint4
            const int idx = tid + it * 256, kr = idx >> 4, cq = idx & 15;
            float f[8];
            bf16x8(*reinterpret_cast<const uint4*>(W + (size_t) (k0 + kr) * a.ldw + c0 + cq * 8), f);
            st8(ws_t + kr * kRank + cq * 8, f);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            const float4 u0 = *reinterpret_cast<const float4*>(uT + k * S + ty * 8);
            const float4 u1 = *reinterpret_cast<const float4*>(uT + k * S + ty * 8 + 4);
            const float4 w0 = *reinterpret_cast<const float4*>(ws_t + k * kRank + tx * 8);
            const float4 w1 = *reinterpret_cast<const float4*>(ws_t + k * kRank + tx * 8 + 4);
            const float u[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
            const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
            for (int r = 0; r < 8; ++r)
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[r][e] += u[r] * w[e];
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int row = row0 + ty * 8 + r;
        if (row < a.rows) st8(a.out + (DOWN ? blockIdx.x * a.out_x : 0) + z * a.out_z + (size_t) row * a.ldo + c0 + tx * 8, acc[r]);
    }
}

// ---- host ----
struct Slab {   // the scratch of one slab of rows
    float* zp;      // [rows][kMaxChunks][128] down partials
    float* delta;   // [rows][kH]
    float* part;    // [rows][kUpBlocks] sum of delta^2 per up block
};

size_t up256(size_t b) { return (b + 255) / 256 * 256; }

int slab_rows(int T) { return std::min(std::max(T, 1), kSlab); }

// semantics 2 slab: down partials [rows][40][128] and delta [rows][kH2] (the entry), or [n_mix][rows][20][128] partials (mixers)
constexpr int kEntryChunks2 = 2 * kH2 / kKch, kMixChunks2 = kH2 / kKch;
int slab_rows2(int T) { return std::min(std::max(T, 1), kSlab2); }

Slab carve(void* base, int rows) {
    uint8_t* p = (uint8_t*) base;
    Slab s;
    s.zp = (float*) p;
    p += up256((size_t) rows * kMaxChunks * kRank * 4);
    s.delta = (float*) p;
    p += up256((size_t) rows * kH * 4);
    s.part = (float*) p;
    return s;
}

Slab carve2(void* base, int rows) {
    uint8_t* p = (uint8_t*) base;
    Slab s;
    s.zp = (float*) p;
    p += up256((size_t) rows * kEntryChunks2 * kRank * 4);
    s.delta = (float*) p;
    s.part = nullptr;
    return s;
}

void check_launch(const char* what) {
    const cudaError_t st = cudaPeekAtLastError();
    if (st != cudaSuccess) throw std::runtime_error(std::string("loop: ") + what + ": " + cudaGetErrorString(st));
}

// the up projection of the rows [0, rows) (down partials from `nchunk` blocks per tile)
void launch_up(const Slab& s, int nchunk, const uint16_t* B, int rows, cudaStream_t st) {
    UpArgs u{};
    u.zp = s.zp;
    u.nchunk = nchunk;
    u.B[0] = B;
    u.delta = s.delta;
    u.part = s.part;
    u.T = rows;
    loop_up<kN, false><<<dim3(kUpBlocks, (unsigned) ((rows + kTile - 1) / kTile)), 128, 0, st>>>(u);
}

// ---- semantics 2, GEMM path (host) ----
// split-K of the down GEMM: enough blocks (row tiles x batch x splits) to fill the GPU twice over, at least 16 k steps per split
int big_splits(int row_tiles, int count, int steps) {
    const int want = (96 + row_tiles * count - 1) / (row_tiles * count);
    return std::max(1, std::min({want, 16, steps / 16}));
}
// floats of the partial-z buffer for calls of up to `slab` rows (the split count grows as the last slab gets short)
size_t big_part_elems(int slab, int count, int steps) {
    size_t m = 0;
    for (int rt = 1; rt <= (slab + 127) / 128; ++rt) m = std::max(m, (size_t) big_splits(rt, count, steps) * count * slab * kRank);
    return m;
}
size_t big_scratch_entry(int slab) {
    return 2 * up256((size_t) slab * kHc * 4) + up256((size_t) slab * kRank * 4) + up256(big_part_elems(slab, 1, 2 * kH2 / 32) * 4) +
           up256((size_t) slab * kH2 * 4);
}
size_t big_scratch_mix(int slab, int count) {
    return up256((size_t) slab * kHc * 4) + up256((size_t) count * slab * kRank * 4) + up256(big_part_elems(slab, count, kH2 / 32) * 4);
}

// the down GEMM of a slab: partial z per split, then the ordered sum into zb (one split: written to zb directly)
void launch_big_down(BigArgs d, int rows, int slab, int count, float* zb, float* part, cudaStream_t st) {
    const unsigned rt = (unsigned) ((rows + 127) / 128);
    const int S = big_splits((int) rt, count, d.K / 32);
    d.out = S == 1 ? zb : part;
    d.out_x = (size_t) count * slab * kRank;
    loop_gemm_big<true, kN2><<<dim3((unsigned) S, rt, (unsigned) count), 256, 0, st>>>(d);
    if (S > 1) {
        const size_t n4 = (size_t) count * rows * (kRank / 4);
        loop_zsum_k<<<(unsigned) ((n4 + 255) / 256), 256, 0, st>>>((const float4*) part, (float4*) zb, S, d.out_x / 4, count, rows, slab);
    }
}

// deltas[m][t] for the mixers m0 .. m0 + count - 1 (layout [count][T][H2])
void mix_deltas_big(const float* m_prev, int T, const LoopDev& L, int m0, int count, float* deltas, void* scratch, cudaStream_t st) {
    const int slab = std::min(T, kBigSlab);
    float* inv = (float*) scratch;
    float* zb = (float*) ((uint8_t*) scratch + up256((size_t) slab * kHc * 4));
    float* part = (float*) ((uint8_t*) zb + up256((size_t) count * slab * kRank * 4));
    for (int t0 = 0; t0 < T; t0 += kBigSlab) {
        const int rows = std::min(kBigSlab, T - t0);
        const unsigned rt = (unsigned) ((rows + 127) / 128);
        loop_stats_k<kN2><<<(unsigned) rows, 128, 0, st>>>(m_prev + (size_t) t0 * kH2, inv);
        BigArgs d{};
        d.src[0] = m_prev + (size_t) t0 * kH2;
        d.inv[0] = inv;
        BigArgs u{};
        for (int m = 0; m < count; ++m) {
            d.w0[m] = L.mix[m0 + m].norm;
            d.W[m] = L.mix[m0 + m].a;
            u.W[m] = L.mix[m0 + m].b;
        }
        d.ldw = kRank;
        d.out_z = (size_t) slab * kRank;
        d.ldo = kRank;
        d.rows = rows;
        d.K = kH2;
        u.ldw = kH2;
        u.zin = zb;
        u.zin_z = d.out_z;
        u.out = deltas + (size_t) t0 * kH2;
        u.out_z = (size_t) T * kH2;
        u.ldo = kH2;
        u.rows = rows;
        u.K = kRank;
        launch_big_down(d, rows, slab, count, zb, part, st);
        loop_gemm_big<false, kN2><<<dim3(kH2 / 128, rt, (unsigned) count), 256, 0, st>>>(u);
        check_launch("mix_deltas (big)");
    }
}

void entry2_big(float* R, float* bo, const float* inj, const float* anchor, float* s_prev_out, int pass, int T, const LoopDev& L,
                void* scratch, cudaStream_t st) {
    const int slab = std::min(T, kBigSlab);
    uint8_t* p = (uint8_t*) scratch;
    float* inv_s = (float*) p;
    p += up256((size_t) slab * kHc * 4);
    float* inv_a = (float*) p;
    p += up256((size_t) slab * kHc * 4);
    float* zb = (float*) p;
    p += up256((size_t) slab * kRank * 4);
    float* part = (float*) p;
    p += up256(big_part_elems(slab, 1, 2 * kH2 / 32) * 4);
    float* delta = (float*) p;
    for (int t0 = 0; t0 < T; t0 += kBigSlab) {
        const int rows = std::min(kBigSlab, T - t0);
        const unsigned rt = (unsigned) ((rows + 127) / 128);
        const size_t r = (size_t) t0 * kH2;
        float* bo_t = bo ? bo + (size_t) t0 * kN2 : nullptr;
        // the flushed s_prev (also the op's s_prev_out), then both norm statistics
        loop_flush_k<kN2><<<(unsigned) rows, RowGeo<kN2>::THREADS, 0, st>>>(R + r, bo_t, inj + (size_t) t0 * kHc, s_prev_out + r);
        loop_stats_k<kN2><<<(unsigned) rows, 128, 0, st>>>(s_prev_out + r, inv_s);
        loop_stats_k<kN2><<<(unsigned) rows, 128, 0, st>>>(anchor + r, inv_a);
        BigArgs d{};
        d.src[0] = s_prev_out + r;
        d.src[1] = anchor + r;
        d.inv[0] = inv_s;
        d.inv[1] = inv_a;
        d.w0[0] = L.norm_s;
        d.w1 = L.norm_a;
        d.W[0] = L.entry_a;
        d.ldw = kRank;
        d.ldo = kRank;
        d.rows = rows;
        d.K = 2 * kH2;
        BigArgs u{};
        u.W[0] = L.entry_b;
        u.ldw = kH2;
        u.zin = zb;
        u.out = delta;
        u.ldo = kH2;
        u.rows = rows;
        u.K = kRank;
        launch_big_down(d, rows, slab, 1, zb, part, st);
        loop_gemm_big<false, kN2><<<dim3(kH2 / 128, rt, 1), 256, 0, st>>>(u);
        loop_entry2_k<kN2><<<(unsigned) rows, RowGeo<kN2>::THREADS, 0, st>>>(
            R + r, bo_t, anchor + r, s_prev_out + r, delta, L.norm_s, L.gs + (size_t) (pass - 1) * kH2,
            L.gm + (size_t) (pass - 1) * kH2, nullptr);
        check_launch("entry (big)");
    }
}

// the mixers m0 .. m0 + count - 1 of loop_mix_deltas, either path
void mix_deltas_impl(const float* m_prev, int T, const LoopDev& L, int m0, int count, float* deltas, void* scratch, cudaStream_t st) {
    if (T >= kLoopBigTMix) {
        mix_deltas_big(m_prev, T, L, m0, count, deltas, scratch, st);
        return;
    }
    const size_t zz = (size_t) slab_rows2(T) * kMixChunks2 * kRank;   // one mixer's partials (carved for the slab size)
    for (int t0 = 0; t0 < T; t0 += kSlab2) {
        const int rows = std::min(kSlab2, T - t0);
        DownArgs a{};
        a.s_in = m_prev + (size_t) t0 * kH2;
        a.zp = (float*) scratch;
        a.zp_z = zz;
        a.T = rows;
        UpArgs u{};
        u.zp = (const float*) scratch;
        u.zp_z = zz;
        u.nchunk = kMixChunks2;
        u.delta = deltas + (size_t) t0 * kH2;
        u.delta_z = (size_t) T * kH2;
        u.T = rows;
        for (int m = 0; m < count; ++m) {
            a.wl[m] = L.mix[m0 + m].norm;
            a.A[m] = L.mix[m0 + m].a;
            u.B[m] = L.mix[m0 + m].b;
        }
        const unsigned tiles = (unsigned) ((rows + kTile - 1) / kTile);
        loop_down<kN2, false, true><<<dim3(kMixChunks2, tiles, (unsigned) count), 256, 0, st>>>(a);
        loop_up<kN2, true><<<dim3(kH2 / kColsUp, tiles, (unsigned) count), 128, 0, st>>>(u);
        check_launch("mix_deltas");
    }
}

}  // namespace

LoopDev loop_at_depth(const LoopDev& L, int depth) {
    if (depth < 2 || depth > L.passes || (!L.all_depths && depth != L.passes)) throw std::invalid_argument("loop: the file has no gates for this depth");
    LoopDev d = L;
    d.base = nullptr;
    d.base_owned = false;
    if (!L.all_depths) return d;
    const size_t at = (size_t) loop_gate_row(L, depth, 1) * kH2;
    d.all_depths = false;
    d.passes = depth;
    d.gs += at;
    d.gm += at;
    for (int m = 0; m < d.n_mix; ++m) {
        d.mix[m].gamma += at;
        d.mix[m].opd += at;
    }
    return d;
}

bool loop_upload(const void* host_file_bytes, size_t len, LoopDev& out, std::string& err, void* mem, bool header_only) {
    auto fail = [&](const std::string& m) {
        err = "loop: " + m;
        return false;
    };
    const uint8_t* f = (const uint8_t*) host_file_bytes;
    constexpr size_t kFixed = 8 + 9 * 4;   // magic + the nine u32 header fields; then mixer_layer[n_mix], omega, reserved[3]
    if (host_file_bytes == nullptr || len < kFixed + 16 + 8 || std::memcmp(f, "BSLTLOOP", 8) != 0) return fail("not a .bsltloop file");
    uint32_t h[9];
    std::memcpy(h, f + 8, sizeof h);
    if (h[0] != 1 && h[0] != 2) return fail("unsupported version " + std::to_string(h[0]));
    const int sem = (int) h[0];   // version 1: semantics 1 (Qwen4); version 2: semantics 2 (stored in reserved[0])
    const int passes = (int) h[1], n_mix = (int) h[8];
    const int n = sem == 1 ? kN : kN2;
    const size_t hh = (size_t) kHc * n;
    if (sem == 1) {
        if (h[1] != 2 && h[1] != 3) return fail("passes must be 2 or 3");
        if (h[4] != (uint32_t) kHc || h[5] != (uint32_t) kN || h[6] != (uint32_t) kRank || h[7] != (uint32_t) kRank || h[8] != (uint32_t) kMixers)
            return fail("version 1 runs hc 4, n_embd 2048, ranks 128 and 4 mixers");
    } else {
        if (h[1] < 2 || h[1] > 8) return fail("passes must be 2..8");
        if (h[4] != (uint32_t) kHc || h[5] != (uint32_t) kN2 || h[6] != (uint32_t) kRank || h[7] != (uint32_t) kRank || h[8] < 1 ||
            h[8] > (uint32_t) kMaxMix)
            return fail("version 2 runs hc 4, n_embd 2560, ranks 128 and 1..16 mixers");
        if (h[3] <= h[2]) return fail("bad core layer range");
    }
    const size_t header = kFixed + (size_t) n_mix * 4 + 4 + 12;
    if (len < header + 8) return fail("truncated header");
    uint32_t layers[kMaxMix];
    std::memcpy(layers, f + kFixed, (size_t) n_mix * 4);
    float omega;
    std::memcpy(&omega, f + kFixed + (size_t) n_mix * 4, 4);
    uint32_t reserved[3];
    std::memcpy(reserved, f + kFixed + (size_t) n_mix * 4 + 4, 12);
    if (sem == 2) {
        if (reserved[0] != 2) return fail("version 2 file without semantics 2");
        if (reserved[1] > 1) return fail("unknown gate layout");
        for (int m = 0; m < n_mix; ++m)
            if (layers[m] < h[2] || layers[m] >= h[3]) return fail("a mixer layer outside the core range");
    }
    uint64_t total;
    std::memcpy(&total, f + len - 8, 8);
    if (total != len || !std::isfinite(omega)) return fail("size check failed or bad omega");
    size_t at = header;
    bool ok = true;
    auto take = [&](size_t bytes) {
        at = (at + 63) / 64 * 64;
        const size_t off = at;
        at += bytes;
        if (at + 8 > len) ok = false;
        return off;
    };
    const bool every = sem == 2 && reserved[1] == 1;   // the gates of every depth 2 .. passes, depth by depth (loop_gate_row)
    const size_t g = (size_t) (every ? passes * (passes - 1) / 2 : passes - 1) * hh * 4, hv = hh * 4, mat = hh * kRank * 2;
    const size_t o_ns = take(hv), o_na = take(hv), o_ea = take(2 * mat), o_eb = take(mat), o_gs = take(g), o_gm = take(g);
    size_t o_m[kMaxMix][5];
    for (int m = 0; m < n_mix; ++m) {
        o_m[m][0] = take(hv);
        o_m[m][1] = take(mat);
        o_m[m][2] = take(mat);
        o_m[m][3] = take(g);
        o_m[m][4] = take(g);
    }
    if (!ok || at + 8 != len) return fail("the file's size does not match its layout");
    void* base = header_only ? nullptr : mem;
    if (!header_only && base == nullptr && cudaMalloc(&base, len) != cudaSuccess) {
        (void) cudaGetLastError();
        return fail("no device memory for " + std::to_string(len >> 20) + " MiB of loop weights");
    }
    if (base != nullptr && basalt::core::device_copy(base, f, len, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("loop: upload: ") + cudaGetErrorString(cudaGetLastError());
        if (mem == nullptr) cudaFree(base);
        return false;
    }
    const uint8_t* d = (const uint8_t*) base;
    const auto wptr = [&](size_t off) { return d != nullptr ? d + off : nullptr; };   // (header only: null weight pointers)
    LoopDev dev;
    dev.semantics = sem;
    dev.passes = passes;
    dev.all_depths = every;
    dev.hc = kHc;
    dev.n = n;
    dev.rank_e = kRank;
    dev.rank_m = kRank;
    dev.n_mix = n_mix;
    dev.core_start = (int) h[2];
    dev.core_end = (int) h[3];
    dev.omega = omega;
    dev.norm_s = (const float*) wptr(o_ns);
    dev.norm_a = (const float*) wptr(o_na);
    dev.entry_a = (const uint16_t*) wptr(o_ea);
    dev.entry_b = (const uint16_t*) wptr(o_eb);
    dev.gs = (const float*) wptr(o_gs);
    dev.gm = (const float*) wptr(o_gm);
    for (int m = 0; m < n_mix; ++m) {
        dev.mix_layer[m] = (int) layers[m];
        dev.mix[m].norm = (const float*) wptr(o_m[m][0]);
        dev.mix[m].a = (const uint16_t*) wptr(o_m[m][1]);
        dev.mix[m].b = (const uint16_t*) wptr(o_m[m][2]);
        dev.mix[m].gamma = (const float*) wptr(o_m[m][3]);
        dev.mix[m].opd = (const float*) wptr(o_m[m][4]);
    }
    dev.base = base;
    dev.base_owned = mem == nullptr;
    dev.exit_mode = out.exit_mode;   // (loop_exit_setup's, kept across a lazy load / unload)
    dev.tau1 = out.tau1;
    dev.tau2 = out.tau2;
    dev.syn_hist = out.syn_hist;
    out = dev;
    return true;
}

void loop_free(LoopDev& d) {
    if (d.base != nullptr && d.base_owned) cudaFree(d.base);
    if (d.syn_hist != nullptr) cudaFree(d.syn_hist);
    d = LoopDev();
}

bool loop_exit_setup(LoopDev& d, int mode, float tau1, float tau2, bool hist, std::string& err) {
    if (mode < 0 || mode > 2) { err = "loop: loop_exit is 0, 1 (exit select) or 2 (measure)"; return false; }
    if (mode != 0 && (d.semantics != 1 || d.omega != 0.0f)) { err = "loop: loop_exit needs a semantics-1 loop file with omega 0 (the rapid sidecar)"; return false; }
    d.exit_mode = mode;
    d.tau1 = tau1;
    d.tau2 = tau2;
    if (hist && mode != 0 && d.syn_hist == nullptr) {
        const size_t bytes = (size_t) 2 * kLoopSynBins * kLoopSynBins * sizeof(unsigned);
        if (cudaMalloc(&d.syn_hist, bytes) != cudaSuccess || cudaMemset(d.syn_hist, 0, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            d.syn_hist = nullptr;
            err = "loop: the syndrome histogram does not fit";
            return false;
        }
    }
    return true;
}

bool loop_syn_hist_add(const LoopDev& d, unsigned long long* acc) {
    if (d.syn_hist == nullptr) return false;
    const size_t n = (size_t) 2 * kLoopSynBins * kLoopSynBins;
    std::vector<unsigned> h(n);
    if (cudaMemcpy(h.data(), d.syn_hist, n * sizeof(unsigned), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    for (size_t i = 0; i < n; ++i) acc[i] += h[i];
    return true;
}

size_t loop_scratch_bytes(int max_T) {
    const int rows = slab_rows(max_T);
    return up256((size_t) rows * kMaxChunks * kRank * 4) + up256((size_t) rows * kH * 4) +
           up256((size_t) rows * kUpBlocks * 4);
}

size_t loop_scratch_bytes(int max_T, const LoopDev& L) {
    if (L.semantics != 2) return loop_scratch_bytes(max_T);
    const size_t rows = (size_t) slab_rows2(max_T);
    const size_t entry = up256(rows * kEntryChunks2 * kRank * 4) + up256(rows * kH2 * 4);
    const size_t mixers = up256((size_t) L.n_mix * rows * kMixChunks2 * kRank * 4);
    size_t need = std::max(entry, mixers);
    const int slab = std::min(max_T, kBigSlab);
    if (max_T >= kLoopBigTEntry) need = std::max(need, big_scratch_entry(slab));
    if (max_T >= kLoopBigTMix) need = std::max(need, big_scratch_mix(slab, L.n_mix));
    return need;
}

size_t loop_deltas_bytes(int max_T) { return (size_t) kMaxMix * std::max(max_T, 1) * kH2 * 4; }

void loop_flush(const float* R, const float* bo, const float* inj, float* out, int T, const LoopDev& L, cudaStream_t s) {
    if (T < 1) return;
    if (L.semantics == 2)
        loop_flush_k<kN2><<<(unsigned) T, RowGeo<kN2>::THREADS, 0, s>>>(R, bo, inj, out);
    else
        loop_flush_k<kN><<<(unsigned) T, RowGeo<kN>::THREADS, 0, s>>>(R, bo, inj, out);
    check_launch("flush");
}

void loop_entry(float* R, float* bo, const float* inj, const float* anchor, float* s_prev_out, int pass, int T,
                const LoopDev& L, void* scratch, cudaStream_t st, const int32_t* gate_rows) {
    if (T < 1) return;
    if (pass < 1 || pass > L.passes - 1) throw std::invalid_argument("loop: entry pass out of range");
    const bool v2 = L.semantics == 2;
    if (L.all_depths != (gate_rows != nullptr) || (gate_rows != nullptr && T >= kLoopBigTEntry))
        throw std::invalid_argument("loop: gate rows go with a file of every depth and a window's rows");
    const size_t gr = gate_rows != nullptr ? 0 : (size_t) (pass - 1) * (v2 ? kH2 : kH);
    if (v2 && T >= kLoopBigTEntry) {
        entry2_big(R, bo, inj, anchor, s_prev_out, pass, T, L, scratch, st);
        return;
    }
    const int H = v2 ? kH2 : kH, slab = v2 ? kSlab2 : kSlab;
    const int nchunk = 2 * H / kKch;
    for (int t0 = 0; t0 < T; t0 += slab) {
        const int rows = std::min(slab, T - t0);
        const size_t r = (size_t) t0 * H;
        float* bo_t = bo ? bo + (size_t) t0 * (v2 ? kN2 : kN) : nullptr;
        DownArgs a{};
        a.R = R + r;
        a.bo = bo_t;
        a.inj = inj + (size_t) t0 * kHc;
        a.anchor = anchor + r;
        a.s_out = s_prev_out + r;
        a.w_hi = L.norm_a;
        a.wl[0] = L.norm_s;
        a.A[0] = L.entry_a;
        a.T = rows;
        const dim3 grid(nchunk, (unsigned) ((rows + kTile - 1) / kTile));
        if (v2) {
            const Slab s = carve2(scratch, slab_rows2(T));
            a.zp = s.zp;
            loop_down<kN2, true, true><<<grid, 256, 0, st>>>(a);
            UpArgs u{};
            u.zp = s.zp;
            u.nchunk = nchunk;
            u.B[0] = L.entry_b;
            u.delta = s.delta;
            u.T = rows;
            loop_up<kN2, true><<<dim3(kH2 / kColsUp, grid.y), 128, 0, st>>>(u);
            loop_entry2_k<kN2><<<(unsigned) rows, RowGeo<kN2>::THREADS, 0, st>>>(
                R + r, bo_t, anchor + r, s_prev_out + r, s.delta, L.norm_s, L.gs + gr, L.gm + gr, gate_rows != nullptr ? gate_rows + t0 : nullptr);
        } else {
            const Slab s = carve(scratch, slab_rows(T));
            a.zp = s.zp;
            loop_down<kN, true, false><<<grid, 256, 0, st>>>(a);
            launch_up(s, nchunk, L.entry_b, rows, st);
            loop_entry_k<<<(unsigned) rows, kRowThreads, 0, st>>>(R + r, bo_t, anchor + r, s_prev_out + r, s.delta, s.part,
                                                                 L.norm_s, L.gs + gr, L.gm + gr);
        }
        check_launch("entry");
    }
}

void loop_mixer(float* R, float* bo, const float* inj, const float* s_prev, int mixer_index, int pass, int T,
                const LoopDev& L, void* scratch, cudaStream_t st) {
    if (T < 1) return;
    if (L.semantics != 1) throw std::invalid_argument("loop: loop_mixer is semantics 1 (semantics 2: loop_mix_deltas + loop_mix_apply)");
    if (pass < 1 || pass > L.passes - 1 || mixer_index < 0 || mixer_index >= kMixers)
        throw std::invalid_argument("loop: mixer pass or index out of range");
    const LoopDev::Mix& m = L.mix[mixer_index];
    for (int t0 = 0; t0 < T; t0 += kSlab) {
        const int rows = std::min(kSlab, T - t0);
        const Slab s = carve(scratch, slab_rows(T));
        const size_t r = (size_t) t0 * kH;
        DownArgs a{};
        a.s_in = s_prev + r;
        a.wl[0] = m.norm;
        a.A[0] = m.a;
        a.zp = s.zp;
        a.T = rows;
        loop_down<kN, false, false><<<dim3(kH / kKch, (unsigned) ((rows + kTile - 1) / kTile)), 256, 0, st>>>(a);
        launch_up(s, kH / kKch, m.b, rows, st);
        loop_mixer_k<<<(unsigned) rows, kRowThreads, 0, st>>>(R + r, bo ? bo + (size_t) t0 * kN : nullptr,
                                                             inj + (size_t) t0 * kHc, s.delta, s.part,
                                                             m.opd + (size_t) (pass - 1) * kH, m.gamma + (size_t) (pass - 1) * kH);
        check_launch("mixer");
    }
}

void loop_mix_deltas(const float* m_prev, int pass, int T, const LoopDev& L, float* deltas, void* scratch, cudaStream_t st) {
    if (T < 1) return;
    if (L.semantics != 2) throw std::invalid_argument("loop: loop_mix_deltas needs semantics 2");
    if (pass < 1 || pass > L.passes - 1) throw std::invalid_argument("loop: mix_deltas pass out of range");
    mix_deltas_impl(m_prev, T, L, 0, L.n_mix, deltas, scratch, st);
}

void loop_mix_delta(const float* m_prev, int mixer_index, int pass, int T, const LoopDev& L, float* delta, void* scratch,
                    cudaStream_t st) {
    if (T < 1) return;
    if (L.semantics != 2) throw std::invalid_argument("loop: loop_mix_delta needs semantics 2");
    if (pass < 1 || pass > L.passes - 1 || mixer_index < 0 || mixer_index >= L.n_mix)
        throw std::invalid_argument("loop: mix_delta pass or index out of range");
    mix_deltas_impl(m_prev, T, L, mixer_index, 1, delta, scratch, st);
}

void loop_mix_apply(float* R, float* bo, const float* inj, const float* delta_i, int mixer_index, int pass, int T,
                    const LoopDev& L, cudaStream_t st, const int32_t* gate_rows) {
    if (T < 1) return;
    if (L.semantics != 2) throw std::invalid_argument("loop: loop_mix_apply needs semantics 2");
    if (pass < 1 || pass > L.passes - 1 || mixer_index < 0 || mixer_index >= L.n_mix)
        throw std::invalid_argument("loop: mix_apply pass or index out of range");
    if (L.all_depths != (gate_rows != nullptr)) throw std::invalid_argument("loop: gate rows go with a file of every depth");
    const LoopDev::Mix& m = L.mix[mixer_index];
    const size_t gr = gate_rows != nullptr ? 0 : (size_t) (pass - 1) * kH2;
    loop_mix_apply_k<kN2><<<dim3(kN2 / 256, (unsigned) T), 64, 0, st>>>(R, bo, inj, delta_i, m.opd + gr, m.gamma + gr, gate_rows);
    check_launch("mix_apply");
}

void loop_exit(float* R, float* bo, const float* inj, const float* s0, const float* s1, int T, const LoopDev& L, int source,
               cudaStream_t st) {
    if (T < 1) return;
    if (L.semantics != 1 || L.exit_mode < 1 || L.exit_mode > 2) throw std::invalid_argument("loop: loop_exit needs semantics 1 and exit_mode 1 or 2");
    loop_exit_k<<<(unsigned) T, 256, 0, st>>>(R, bo, inj, s0, s1, L.passes, L.exit_mode, L.tau1, L.tau2, L.syn_hist, source != 0 ? 1 : 0);
    check_launch("exit");
}

void loop_cd(float* R, float* bo, const float* inj, const float* s0, int T, const LoopDev& L, void*, cudaStream_t st) {
    if (T < 1) return;
    if (L.semantics != 1) throw std::invalid_argument("loop: loop_cd is semantics 1 (semantics 2 has no LoopCD: omega 0)");
    loop_cd_k<<<(unsigned) T, kRowThreads, 0, st>>>(R, bo, inj, s0, L.omega);
    check_launch("cd");
}

}  // namespace basalt::kernels

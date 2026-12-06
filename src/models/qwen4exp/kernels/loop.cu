// src/models/qwen4exp/kernels/loop.cu - see include/basalt/models/qwen4exp/kernels/loop.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int kHc = 4, kN = 2048, kH = kHc * kN, kRank = 128, kMixers = 4;
constexpr float kEps = 1e-6f;
constexpr int kTile = 8;                 // rows per down/up block: the matrices are read once per tile
constexpr int kKch = 512;                // k rows per down block (inside one stream: kN % kKch == 0)
constexpr int kColsUp = 256;             // output columns per up block (inside one stream)
constexpr int kUpBlocks = kH / kColsUp;  // 32
constexpr int kUpPerStream = kN / kColsUp;
constexpr int kMaxChunks = 2 * kH / kKch;   // the entry's down blocks per row tile
constexpr int kSlab = 512;               // rows per launch set: bounds the scratch (a prefill chunk loops over slabs)
constexpr int kRowThreads = 1024;        // combine kernels: one block per row, 256 threads x 8 elements per stream
struct PullC { float c[kHc]; };       // the pullback's per-stream coefficients (a kernel argument)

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
struct DownArgs {
    const float *R, *bo, *inj, *anchor, *s_in;
    float* s_out;
    const float *w_lo, *w_hi;
    const uint16_t* A;
    float* zp;
    int T;
};

template <bool ENTRY>
__global__ void __launch_bounds__(256) loop_down(const __grid_constant__ DownArgs p) {
    __shared__ __align__(16) float sm[kTile * kTile * kRank];   // u [8][512] (16 KiB), then the block reduction [8][8][128]
    __shared__ float sq[8][kTile], inv[kTile], gsm[kTile];
    const int ch = blockIdx.x, t0 = blockIdx.y * kTile, nt = min(kTile, p.T - t0);
    const int k0 = ch * kKch;
    const bool anc = ENTRY && k0 >= kH;
    const bool pend = ENTRY && !anc;          // the source is the pending s
    const int kb = k0 - (anc ? kH : 0);
    const int c = kb / kN, i0 = kb % kN;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float* src = anc ? p.anchor : (ENTRY ? p.R : p.s_in);
    const float* w = (anc ? p.w_hi : p.w_lo) + kb;

    if (tid < kTile) gsm[tid] = (pend && p.bo != nullptr && tid < nt) ? gate_of(p.inj[(size_t) (t0 + tid) * kHc + c]) : 0.0f;
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kTile; ++r) {
        float s = 0.0f;
        if (r < nt) {
            const size_t t = (size_t) (t0 + r);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int i = (tid + h * 256) * 4;
                float4 v = *reinterpret_cast<const float4*>(src + (t * kHc + c) * kN + i);
                if (pend && p.bo != nullptr) {
                    const float4 b = *reinterpret_cast<const float4*>(p.bo + t * kN + i);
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
        inv[tid] = 1.0f / sqrtf(s * (1.0f / kN) + kEps);
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < kTile * 2; ++m) {
        const int r = m >> 1, kk = (m & 1) * 256 + tid;
        float u = 0.0f;
        if (r < nt) {
            const size_t t = (size_t) (t0 + r), e = (t * kHc + c) * kN + i0 + kk;
            float v = src[e];
            if (pend) {
                if (p.bo != nullptr) v += p.bo[t * kN + i0 + kk] * gsm[r];
                p.s_out[e] = v;
            }
            u = rbf(v * inv[r] * w[kk]);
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
    const uint16_t* a = p.A + (size_t) (k0 + kg) * kRank + cq * 8;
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
        *reinterpret_cast<float4*>(p.zp + ((size_t) (t0 + r) * gridDim.x + ch) * kRank + j) = s;
    }
}

// ---- up projection: delta[t][v] = bf16(sum_j z[t][j] * B[j][v]), z = bf16(sum of the down partials); part[t][block] =
// the block's 256 columns' sum of delta^2 ----
__global__ void __launch_bounds__(128) loop_up(const float* __restrict__ zp, int nchunk, const uint16_t* __restrict__ B,
                                               float* __restrict__ delta, float* __restrict__ part, int T) {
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
        zs[r][j] = rbf(sm[(0 * kTile + r) * kRank + j] + sm[(1 * kTile + r) * kRank + j] + sm[(2 * kTile + r) * kRank + j] +
                       sm[(3 * kTile + r) * kRank + j]);
    }
    __syncthreads();
    const int col0 = blockIdx.x * kColsUp + lane * 8, jb = warp * 32;
    float acc[kTile][8];
#pragma unroll
    for (int r = 0; r < kTile; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    const uint16_t* b = B + (size_t) jb * kH + col0;
#pragma unroll 8
    for (int jj = 0; jj < 32; ++jj) {
        float bf[8];
        bf16x8(*reinterpret_cast<const uint4*>(b + (size_t) jj * kH), bf);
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
        o[q * 4 + 0] = rbf(s.x); o[q * 4 + 1] = rbf(s.y); o[q * 4 + 2] = rbf(s.z); o[q * 4 + 3] = rbf(s.w);
    }
#pragma unroll
    for (int e = 0; e < 16; ++e) ss += o[e] * o[e];
    if (r < nt) {
        float* d = delta + (size_t) (t0 + r) * kH + blockIdx.x * kColsUp + c16 * 16;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            *reinterpret_cast<float4*>(d + q * 4) = make_float4(o[q * 4], o[q * 4 + 1], o[q * 4 + 2], o[q * 4 + 3]);
    }
#pragma unroll
    for (int m = 8; m > 0; m >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, m);
    if (r < nt && c16 == 0) part[(size_t) (t0 + r) * kUpBlocks + blockIdx.x] = ss;
}

// ---- combine kernels: one block per row, 4 streams x 256 threads x 8 consecutive elements ----
// the sum of v over the 256 threads of this thread's stream (red: [4][8] floats, one call per array)
__device__ __forceinline__ float stream_sum(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    const float* r = red + (threadIdx.x >> 8) * 8;
    return r[0] + r[1] + r[2] + r[3] + r[4] + r[5] + r[6] + r[7];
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

__global__ void __launch_bounds__(kRowThreads) loop_flush_k(const float* R, const float* bo, const float* inj, float* out) {
    const size_t t = blockIdx.x;
    const int c = threadIdx.x >> 8, i = (threadIdx.x & 255) * 8;
    const size_t e = (t * kHc + c) * kN + i;
    float x[8];
    ld8(R + e, x);
    if (bo != nullptr) {
        float b[8];
        ld8(bo + t * kN + i, b);
        const float g = gate_of(inj[t * kHc + c]);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] += b[k] * g;
    }
    st8(out + e, x);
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
    const float ss_s = stream_sum(sumsq8(sv), red[0]);
    const float ss_a = stream_sum(sumsq8(a), red[1]);
    const float inv_s = 1.0f / sqrtf(ss_s * (1.0f / kN) + kEps);
#pragma unroll
    for (int k = 0; k < 8; ++k) ns[k] = sv[k] * inv_s * w[k];
    const float ss_ns = stream_sum(sumsq8(ns), red[2]);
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
    const float ss_x = stream_sum(sumsq8(x), red);   // (also orders every read of bo before its zeroing below)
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
    const float ss_x = stream_sum(sumsq8(x), red[0]);
    const float ss_v = stream_sum(sumsq8(v), red[1]);
    const float f = sqrtf(ss_x * (1.0f / kN) + kEps) / sqrtf(ss_v * (1.0f / kN) + kEps);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] *= f;
    st8(R + e, v);
    if (bo != nullptr && c == 0) zero8(bo + t * kN + i);
}

// R <- (1 + c_s) * res - c_s * s0 per stream s (the B2+ pullback), res = flush(R, bo, inj); FP32, no reduction
__global__ void __launch_bounds__(kRowThreads) loop_pullback_k(float* R, float* bo, const float* __restrict__ inj,
                                                               const float* __restrict__ s0, PullC pc) {
    const size_t t = blockIdx.x;
    const int c = threadIdx.x >> 8, i = (threadIdx.x & 255) * 8;
    const size_t e = (t * kHc + c) * kN + i;
    float x[8], z[8];
    ld8(R + e, x);
    if (bo != nullptr) {
        float b[8];
        ld8(bo + t * kN + i, b);
        const float g = gate_of(inj[t * kHc + c]);
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] += b[k] * g;
    }
    ld8(s0 + e, z);
    const float cs = pc.c[c], a = 1.0f + cs;
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] = a * x[k] - cs * z[k];
    st8(R + e, x);
    if (bo != nullptr && c == 0) zero8(bo + t * kN + i);
}

// ---- host ----
struct Slab {   // the scratch of one slab of rows
    float* zp;      // [rows][kMaxChunks][128] down partials
    float* delta;   // [rows][kH]
    float* part;    // [rows][kUpBlocks] sum of delta^2 per up block
};

size_t up256(size_t b) { return (b + 255) / 256 * 256; }

int slab_rows(int T) { return std::min(std::max(T, 1), kSlab); }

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

void check_launch(const char* what) {
    const cudaError_t st = cudaPeekAtLastError();
    if (st != cudaSuccess) throw std::runtime_error(std::string("loop: ") + what + ": " + cudaGetErrorString(st));
}

// the up projection of the rows [0, rows) (down partials from `nchunk` blocks per tile)
void launch_up(const Slab& s, int nchunk, const uint16_t* B, int rows, cudaStream_t st) {
    loop_up<<<dim3(kUpBlocks, (unsigned) ((rows + kTile - 1) / kTile)), 128, 0, st>>>(s.zp, nchunk, B, s.delta, s.part, rows);
}

}  // namespace

bool loop_upload(const void* host_file_bytes, size_t len, LoopDev& out, std::string& err) {
    auto fail = [&](const std::string& m) {
        err = "loop: " + m;
        return false;
    };
    const uint8_t* f = (const uint8_t*) host_file_bytes;
    constexpr size_t kHeader = 8 + 9 * 4 + kMixers * 4 + 4 + 3 * 4;
    if (host_file_bytes == nullptr || len < kHeader + 8 || std::memcmp(f, "BSLTLOOP", 8) != 0) return fail("not a .bsltloop file");
    uint32_t h[9];
    std::memcpy(h, f + 8, sizeof h);
    if (h[0] != 1) return fail("unsupported version " + std::to_string(h[0]));
    const int passes = (int) h[1];
    if (h[1] != 2 && h[1] != 3) return fail("passes must be 2 or 3");
    if (h[4] != (uint32_t) kHc || h[5] != (uint32_t) kN || h[6] != (uint32_t) kRank || h[7] != (uint32_t) kRank || h[8] != (uint32_t) kMixers)
        return fail("the kernels run hc 4, n_embd 2048, ranks 128 and 4 mixers");
    uint32_t layers[kMixers];
    std::memcpy(layers, f + 8 + 36, sizeof layers);
    float omega;
    std::memcpy(&omega, f + 8 + 36 + 16, 4);
    uint64_t total;
    std::memcpy(&total, f + len - 8, 8);
    if (total != len || !std::isfinite(omega)) return fail("size check failed or bad omega");
    size_t at = kHeader;
    bool ok = true;
    auto take = [&](size_t bytes) {
        at = (at + 63) / 64 * 64;
        const size_t off = at;
        at += bytes;
        if (at + 8 > len) ok = false;
        return off;
    };
    const size_t g = (size_t) (passes - 1) * kH * 4, hv = (size_t) kH * 4, mat = (size_t) kH * kRank * 2;
    const size_t o_ns = take(hv), o_na = take(hv), o_ea = take(2 * mat), o_eb = take(mat), o_gs = take(g), o_gm = take(g);
    size_t o_m[kMixers][5];
    for (int m = 0; m < kMixers; ++m) {
        o_m[m][0] = take(hv);
        o_m[m][1] = take(mat);
        o_m[m][2] = take(mat);
        o_m[m][3] = take(g);
        o_m[m][4] = take(g);
    }
    if (!ok || at + 8 != len) return fail("the file's size does not match its layout");
    void* base = nullptr;
    if (cudaMalloc(&base, len) != cudaSuccess) {
        (void) cudaGetLastError();
        return fail("no device memory for " + std::to_string(len >> 20) + " MiB of loop weights");
    }
    if (basalt::core::device_copy(base, f, len, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("loop: upload: ") + cudaGetErrorString(cudaGetLastError());
        cudaFree(base);
        return false;
    }
    const uint8_t* d = (const uint8_t*) base;
    LoopDev dev;
    dev.passes = passes;
    dev.hc = kHc;
    dev.n = kN;
    dev.rank_e = kRank;
    dev.rank_m = kRank;
    dev.n_mix = kMixers;
    dev.omega = omega;
    dev.norm_s = (const float*) (d + o_ns);
    dev.norm_a = (const float*) (d + o_na);
    dev.entry_a = (const uint16_t*) (d + o_ea);
    dev.entry_b = (const uint16_t*) (d + o_eb);
    dev.gs = (const float*) (d + o_gs);
    dev.gm = (const float*) (d + o_gm);
    for (int m = 0; m < kMixers; ++m) {
        dev.mix_layer[m] = (int) layers[m];
        dev.mix[m].norm = (const float*) (d + o_m[m][0]);
        dev.mix[m].a = (const uint16_t*) (d + o_m[m][1]);
        dev.mix[m].b = (const uint16_t*) (d + o_m[m][2]);
        dev.mix[m].gamma = (const float*) (d + o_m[m][3]);
        dev.mix[m].opd = (const float*) (d + o_m[m][4]);
    }
    dev.base = base;
    out = dev;
    return true;
}

void loop_free(LoopDev& d) {
    if (d.base != nullptr) cudaFree(d.base);
    d = LoopDev();
}

size_t loop_scratch_bytes(int max_T) {
    const int rows = slab_rows(max_T);
    return up256((size_t) rows * kMaxChunks * kRank * 4) + up256((size_t) rows * kH * 4) +
           up256((size_t) rows * kUpBlocks * 4);
}

void loop_flush(const float* R, const float* bo, const float* inj, float* out, int T, const LoopDev&, cudaStream_t s) {
    if (T < 1) return;
    loop_flush_k<<<(unsigned) T, kRowThreads, 0, s>>>(R, bo, inj, out);
    check_launch("flush");
}

void loop_entry(float* R, float* bo, const float* inj, const float* anchor, float* s_prev_out, int pass, int T,
                const LoopDev& L, void* scratch, cudaStream_t st) {
    if (T < 1) return;
    if (pass < 1 || pass > L.passes - 1) throw std::invalid_argument("loop: entry pass out of range");
    for (int t0 = 0; t0 < T; t0 += kSlab) {
        const int rows = std::min(kSlab, T - t0);
        const Slab s = carve(scratch, slab_rows(T));
        const size_t r = (size_t) t0 * kH;
        DownArgs a{R + r, bo ? bo + (size_t) t0 * kN : nullptr, inj + (size_t) t0 * kHc, anchor + r, nullptr,
                   s_prev_out + r, L.norm_s, L.norm_a, L.entry_a, s.zp, rows};
        loop_down<true><<<dim3(2 * kH / kKch, (unsigned) ((rows + kTile - 1) / kTile)), 256, 0, st>>>(a);
        launch_up(s, 2 * kH / kKch, L.entry_b, rows, st);
        loop_entry_k<<<(unsigned) rows, kRowThreads, 0, st>>>(R + r, bo ? bo + (size_t) t0 * kN : nullptr, anchor + r,
                                                             s_prev_out + r, s.delta, s.part, L.norm_s,
                                                             L.gs + (size_t) (pass - 1) * kH, L.gm + (size_t) (pass - 1) * kH);
        check_launch("entry");
    }
}

void loop_mixer(float* R, float* bo, const float* inj, const float* s_prev, int mixer_index, int pass, int T,
                const LoopDev& L, void* scratch, cudaStream_t st) {
    if (T < 1) return;
    if (pass < 1 || pass > L.passes - 1 || mixer_index < 0 || mixer_index >= kMixers)
        throw std::invalid_argument("loop: mixer pass or index out of range");
    const LoopDev::Mix& m = L.mix[mixer_index];
    for (int t0 = 0; t0 < T; t0 += kSlab) {
        const int rows = std::min(kSlab, T - t0);
        const Slab s = carve(scratch, slab_rows(T));
        const size_t r = (size_t) t0 * kH;
        DownArgs a{nullptr, nullptr, nullptr, nullptr, s_prev + r, nullptr, m.norm, nullptr, m.a, s.zp, rows};
        loop_down<false><<<dim3(kH / kKch, (unsigned) ((rows + kTile - 1) / kTile)), 256, 0, st>>>(a);
        launch_up(s, kH / kKch, m.b, rows, st);
        loop_mixer_k<<<(unsigned) rows, kRowThreads, 0, st>>>(R + r, bo ? bo + (size_t) t0 * kN : nullptr,
                                                             inj + (size_t) t0 * kHc, s.delta, s.part,
                                                             m.opd + (size_t) (pass - 1) * kH, m.gamma + (size_t) (pass - 1) * kH);
        check_launch("mixer");
    }
}

void loop_cd(float* R, float* bo, const float* inj, const float* s0, int T, const LoopDev& L, void*, cudaStream_t st) {
    if (T < 1) return;
    loop_cd_k<<<(unsigned) T, kRowThreads, 0, st>>>(R, bo, inj, s0, L.omega);
    check_launch("cd");
}

void loop_pullback(float* R, float* bo, const float* inj, const float* s0, const float c[4], int T, const LoopDev&, cudaStream_t st) {
    if (T < 1) return;
    PullC pc;
    for (int s = 0; s < kHc; ++s) pc.c[s] = c[s];
    loop_pullback_k<<<(unsigned) T, kRowThreads, 0, st>>>(R, bo, inj, s0, pc);
    check_launch("pullback");
}

}  // namespace basalt::kernels

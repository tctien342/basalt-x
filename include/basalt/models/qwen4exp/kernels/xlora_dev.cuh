// include/basalt/models/qwen4exp/kernels/xlora_dev.cuh - device functions of the routed-expert LoRA of ONE entry (see xlora.hpp for the slice
// layout).  Header-only, included by every tier's TU (the glue / grouped kernels, the peer kernel); the same code on CUDA0 and the peer card,
// so a flagged entry gets the same bits on both for the same inputs.
//
// Block-cooperative: every thread of the (1-D, a multiple of 32 threads) block calls them with the same arguments.  Each begins and ends with
// __syncthreads() (the results are visible to the block on return).  No static shared memory; `z` is `r` floats of global scratch of this entry
// (written and read inside the call).  `slice` may be a VRAM slot or a mapped host address (identical bits).  Fixed reduction order,
// independent of the block size:
//   z_k   = sum over the H/32 input blocks b (lane-strided, xor-shuffle tree) of  d_A[k][b] * d_x[b] * dp4a(qA[k][b], qx[b])    (gu; x = q8_1 row)
//   z'_k  = sum over the I/16 chunks (lane-strided, xor-shuffle) of  d_A[k][c/2] * sum_16 qA * h                             (dn; h = f32)
//   delta[o] = (s * d_B[o]) * sum_{k=0..r-1} qB[o][k] * z_k                                                                 (sequential in k)
// Every arithmetic statement is pinned with a rounding intrinsic (__fmul_rn / __fadd_rn / __fmaf_rn: nvcc never contracts or splits those), so the
// result is the same in every TU that includes this file (CUDA0 glue / grouped, peer, prefill) whatever its surroundings: a plain `a * b + c`
// compiles to FFMA in one kernel and FMUL+FADD in another.
// Requires r % 16 == 0, H % 32 == 0, I % 32 == 0.
#pragma once

// (block_q8_1: the includer has ggml_common.h with GGML_COMMON_DECL_CUDA in, as every tier TU does)
#include "basalt/models/qwen4exp/kernels/xlora.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {

__device__ __forceinline__ float xl_f16(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// (qB row o . z) over the rank, sequential in k
__device__ __forceinline__ float xl_b_dot(const int8_t* row, const float* z, int r) {
    float s = 0.0f;
    for (int k = 0; k < r; k += 16) {
        const uint4 v = *reinterpret_cast<const uint4*>(row + k);
        const int8_t* b = reinterpret_cast<const int8_t*>(&v);
#pragma unroll
        for (int e = 0; e < 16; ++e) s = __fmaf_rn((float) b[e], z[k + e], s);
    }
    return s;
}

/// gate[o] += s_gu * delta_o, up[o] += ... (o in [0, I)): the gate/up delta of the slice's gate_up record on the entry's q8_1 row `xq`
/// (H / 32 blocks of block_q8_1).  gate / up: I floats each (shared or global), updated in place BEFORE the SwiGLU.
__device__ inline void xl_gu_entry(const uint8_t* slice, const block_q8_1* xq, float* gate, float* up, float s_gu, int H, int I, int r, float* z) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = (int) blockDim.x >> 5;
    const int nb = H / 32;
    const int8_t* aq = reinterpret_cast<const int8_t*>(slice);
    const uint16_t* as = reinterpret_cast<const uint16_t*>(slice + (size_t) r * H);
    const int8_t* bq = reinterpret_cast<const int8_t*>(slice + (size_t) r * H + (size_t) r * nb * 2);
    const float* bs = reinterpret_cast<const float*>(slice + (size_t) r * H + (size_t) r * nb * 2 + (size_t) 2 * I * r);
    __syncthreads();
    for (int k = warp; k < r; k += nw) {
        float acc = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const uint4* a = reinterpret_cast<const uint4*>(aq + (size_t) k * H + (size_t) b * 32);
            const uint4 a0 = a[0], a1 = a[1];
            const int* xi = reinterpret_cast<const int*>(xq[b].qs);
            int s = __dp4a((int) a0.x, xi[0], 0);
            s = __dp4a((int) a0.y, xi[1], s);
            s = __dp4a((int) a0.z, xi[2], s);
            s = __dp4a((int) a0.w, xi[3], s);
            s = __dp4a((int) a1.x, xi[4], s);
            s = __dp4a((int) a1.y, xi[5], s);
            s = __dp4a((int) a1.z, xi[6], s);
            s = __dp4a((int) a1.w, xi[7], s);
            acc = __fmaf_rn(__fmul_rn(xl_f16(as[(size_t) k * nb + b]), __low2float(xq[b].ds)), (float) s, acc);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
        if (lane == 0) z[k] = acc;
    }
    __syncthreads();
    for (int o = tid; o < 2 * I; o += (int) blockDim.x) {
        const float v = __fmul_rn(__fmul_rn(s_gu, bs[o]), xl_b_dot(bq + (size_t) o * r, z, r));
        if (o < I) gate[o] = __fadd_rn(gate[o], v);
        else up[o - I] = __fadd_rn(up[o - I], v);
    }
    __syncthreads();
}

/// dy[o] = s_dn * delta_o (o in [0, H)): the down delta of the slice's down record on the entry's f32 SwiGLU output h (I floats).  dy: H floats.
__device__ inline void xl_dy_entry(const uint8_t* slice, const float* h, float* dy, float s_dn, int H, int I, int r, float* z) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = (int) blockDim.x >> 5;
    const int nb = I / 32;
    const uint8_t* d = slice + xl_gu_bytes(r, H, I);
    const int8_t* aq = reinterpret_cast<const int8_t*>(d);
    const uint16_t* as = reinterpret_cast<const uint16_t*>(d + (size_t) r * I);
    const int8_t* bq = reinterpret_cast<const int8_t*>(d + (size_t) r * I + (size_t) r * nb * 2);
    const float* bs = reinterpret_cast<const float*>(d + (size_t) r * I + (size_t) r * nb * 2 + (size_t) H * r);
    __syncthreads();
    for (int k = warp; k < r; k += nw) {
        float acc = 0.0f;
        for (int c = lane; c < I / 16; c += 32) {
            const uint4 v = *reinterpret_cast<const uint4*>(aq + (size_t) k * I + (size_t) c * 16);
            const int8_t* q = reinterpret_cast<const int8_t*>(&v);
            float s = 0.0f;
#pragma unroll
            for (int e = 0; e < 16; ++e) s = __fmaf_rn((float) q[e], h[c * 16 + e], s);
            acc = __fmaf_rn(s, xl_f16(as[(size_t) k * nb + (c >> 1)]), acc);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc = __fadd_rn(acc, __shfl_xor_sync(0xffffffffu, acc, o));
        if (lane == 0) z[k] = acc;
    }
    __syncthreads();
    for (int o = tid; o < H; o += (int) blockDim.x) dy[o] = __fmul_rn(__fmul_rn(s_dn, bs[o]), xl_b_dot(bq + (size_t) o * r, z, r));
    __syncthreads();
}

// ---------------------------------------------------------------------------------------------------------------------------------------------
// The same two steps for m <= kXlMaxRows entries of ONE slice (the entries of one expert in a window): the slice's A and B rows are loaded
// once and every row's arithmetic is the single-entry function's, statement for statement and in the same order, so a row's bits are
// those of xl_gu_entry / xl_dy_entry on it alone (tested bitwise).  `R` names the rows: R.xq(t) (q8_1 row), R.gate(t) / R.up(t) (I floats),
// R.z(t) (r floats of scratch), R.h(t) (I floats, the SwiGLU output), R.dy(t) (H floats).  Block-cooperative like the single-entry functions.
constexpr int kXlMaxRows = 4;

template<class Rows>
__device__ inline void xl_gu_rows(const uint8_t* slice, int m, const Rows& R, const float* row_scale, float s_gu, int H, int I, int r) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = (int) blockDim.x >> 5;
    const int nb = H / 32;
    const int8_t* aq = reinterpret_cast<const int8_t*>(slice);
    const uint16_t* as = reinterpret_cast<const uint16_t*>(slice + (size_t) r * H);
    const int8_t* bq = reinterpret_cast<const int8_t*>(slice + (size_t) r * H + (size_t) r * nb * 2);
    const float* bs = reinterpret_cast<const float*>(slice + (size_t) r * H + (size_t) r * nb * 2 + (size_t) 2 * I * r);
    __syncthreads();
    for (int k = warp; k < r; k += nw) {
        float acc[kXlMaxRows];
#pragma unroll
        for (int t = 0; t < kXlMaxRows; ++t) acc[t] = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const uint4* a = reinterpret_cast<const uint4*>(aq + (size_t) k * H + (size_t) b * 32);
            const uint4 a0 = a[0], a1 = a[1];
            const float sa = xl_f16(as[(size_t) k * nb + b]);
#pragma unroll
            for (int t = 0; t < kXlMaxRows; ++t) {
                if (t < m) {
                    const block_q8_1* xq = R.xq(t);
                    const int* xi = reinterpret_cast<const int*>(xq[b].qs);
                    int s = __dp4a((int) a0.x, xi[0], 0);
                    s = __dp4a((int) a0.y, xi[1], s);
                    s = __dp4a((int) a0.z, xi[2], s);
                    s = __dp4a((int) a0.w, xi[3], s);
                    s = __dp4a((int) a1.x, xi[4], s);
                    s = __dp4a((int) a1.y, xi[5], s);
                    s = __dp4a((int) a1.z, xi[6], s);
                    s = __dp4a((int) a1.w, xi[7], s);
                    acc[t] = __fmaf_rn(__fmul_rn(sa, __low2float(xq[b].ds)), (float) s, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < kXlMaxRows; ++t) {
            if (t < m) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) acc[t] = __fadd_rn(acc[t], __shfl_xor_sync(0xffffffffu, acc[t], o));
                if (lane == 0) R.z(t)[k] = acc[t];
            }
        }
    }
    __syncthreads();
    for (int o = tid; o < 2 * I; o += (int) blockDim.x) {
        float sum[kXlMaxRows];
#pragma unroll
        for (int t = 0; t < kXlMaxRows; ++t) sum[t] = 0.0f;
        const int8_t* row = bq + (size_t) o * r;
        for (int k = 0; k < r; k += 16) {
            const uint4 v = *reinterpret_cast<const uint4*>(row + k);
            const int8_t* b = reinterpret_cast<const int8_t*>(&v);
#pragma unroll
            for (int t = 0; t < kXlMaxRows; ++t) {
                if (t < m) {
                    const float* z = R.z(t);
#pragma unroll
                    for (int e = 0; e < 16; ++e) sum[t] = __fmaf_rn((float) b[e], z[k + e], sum[t]);
                }
            }
        }
        const float sb = bs[o];
#pragma unroll
        for (int t = 0; t < kXlMaxRows; ++t) {
            if (t < m) {
                const float st = row_scale != nullptr ? __fmul_rn(s_gu, row_scale[t]) : s_gu;
                const float v = __fmul_rn(__fmul_rn(st, sb), sum[t]);
                if (o < I) R.gate(t)[o] = __fadd_rn(R.gate(t)[o], v);
                else R.up(t)[o - I] = __fadd_rn(R.up(t)[o - I], v);
            }
        }
    }
    __syncthreads();
}

template<class Rows>
__device__ inline void xl_dy_rows(const uint8_t* slice, int m, const Rows& R, const float* row_scale, float s_dn, int H, int I, int r) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = (int) blockDim.x >> 5;
    const int nb = I / 32;
    const uint8_t* d = slice + xl_gu_bytes(r, H, I);
    const int8_t* aq = reinterpret_cast<const int8_t*>(d);
    const uint16_t* as = reinterpret_cast<const uint16_t*>(d + (size_t) r * I);
    const int8_t* bq = reinterpret_cast<const int8_t*>(d + (size_t) r * I + (size_t) r * nb * 2);
    const float* bs = reinterpret_cast<const float*>(d + (size_t) r * I + (size_t) r * nb * 2 + (size_t) H * r);
    __syncthreads();
    for (int k = warp; k < r; k += nw) {
        float acc[kXlMaxRows];
#pragma unroll
        for (int t = 0; t < kXlMaxRows; ++t) acc[t] = 0.0f;
        for (int c = lane; c < I / 16; c += 32) {
            const uint4 v = *reinterpret_cast<const uint4*>(aq + (size_t) k * I + (size_t) c * 16);
            const int8_t* q = reinterpret_cast<const int8_t*>(&v);
            const float sa = xl_f16(as[(size_t) k * nb + (c >> 1)]);
#pragma unroll
            for (int t = 0; t < kXlMaxRows; ++t) {
                if (t < m) {
                    const float* h = R.h(t);
                    float s = 0.0f;
#pragma unroll
                    for (int e = 0; e < 16; ++e) s = __fmaf_rn((float) q[e], h[c * 16 + e], s);
                    acc[t] = __fmaf_rn(s, sa, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < kXlMaxRows; ++t) {
            if (t < m) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) acc[t] = __fadd_rn(acc[t], __shfl_xor_sync(0xffffffffu, acc[t], o));
                if (lane == 0) R.z(t)[k] = acc[t];
            }
        }
    }
    __syncthreads();
    for (int o = tid; o < H; o += (int) blockDim.x) {
        float sum[kXlMaxRows];
#pragma unroll
        for (int t = 0; t < kXlMaxRows; ++t) sum[t] = 0.0f;
        const int8_t* row = bq + (size_t) o * r;
        for (int k = 0; k < r; k += 16) {
            const uint4 v = *reinterpret_cast<const uint4*>(row + k);
            const int8_t* b = reinterpret_cast<const int8_t*>(&v);
#pragma unroll
            for (int t = 0; t < kXlMaxRows; ++t) {
                if (t < m) {
                    const float* z = R.z(t);
#pragma unroll
                    for (int e = 0; e < 16; ++e) sum[t] = __fmaf_rn((float) b[e], z[k + e], sum[t]);
                }
            }
        }
        const float sb = bs[o];
#pragma unroll
        for (int t = 0; t < kXlMaxRows; ++t) {
            if (t < m) {
                const float st = row_scale != nullptr ? __fmul_rn(s_dn, row_scale[t]) : s_dn;
                R.dy(t)[o] = __fmul_rn(__fmul_rn(st, sb), sum[t]);
            }
        }
    }
    __syncthreads();
}

}  // namespace basalt::kernels

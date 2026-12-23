// src/train/streams.cu - a block's input from the residual streams, forward and backward (streams.h).
//
// The streams are 40 KB a token, and every element-wise operator of PyTorch reads and writes them once more.  Here each pass over a row
// does all there is to do with it: a kernel's block is a row, its threads take the columns in turns.  The arithmetic of a value is
// written once, for the card and for the host.
#include "train/streams.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstring>
#include <vector>

#define HD __host__ __device__ __forceinline__

namespace {

struct Bf16 {
    uint16_t bits;
};
HD float get(const float* p, int64_t i) { return p[i]; }
HD float get(const Bf16* p, int64_t i) {
    const uint32_t u = (uint32_t) p[i].bits << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
HD void put(float* p, int64_t i, float v) { p[i] = v; }
HD void put(Bf16* p, int64_t i, float v) {   // to nearest, ties to even
    uint32_t u;
    memcpy(&u, &v, 4);
    p[i].bits = v != v ? (uint16_t) 0x7fc0 : (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
HD float inv_rms(float sum, int n, float eps) { return 1.0f / sqrtf(sum / (float) n + eps); }
HD float gate(float m) { return 1.0f / (1.0f + expf(-m)); }

/// What a pass does with a row: `Pass::sums` of stream s are added over its columns first, then `Pass::column` writes.
template <class V>
struct Args {
    int S, n;
    float eps;
    const float *h, *w;
    const V* mix;
    const float* g_read;
    const V *g_x0, *g_x1;
    void* out;
    HD float g_x(int64_t t, int s, int c) const {
        const int64_t i = (t * S + s) * (int64_t) n + c;
        return g_read[t * n + c] / (float) S * gate(get(mix, i)) + get(g_x0, i) + (g_x1 != nullptr ? get(g_x1, i) : 0.0f);
    }
};
template <class V>
struct Norm {
    static constexpr bool dot = false;
    static HD void column(const Args<V>& a, int64_t t, int c, const float* r, const float*) {
        for (int s = 0; s < a.S; ++s) {
            const int64_t k = (int64_t) s * a.n + c, i = t * a.S * a.n + k;
            put((V*) a.out, i, a.h[i] * r[s] * a.w[k]);
        }
    }
};
template <class V>
struct Read {
    static constexpr bool dot = false;
    static HD void column(const Args<V>& a, int64_t t, int c, const float* r, const float*) {
        float sum = 0.0f;
        for (int s = 0; s < a.S; ++s) {
            const int64_t k = (int64_t) s * a.n + c, i = t * a.S * a.n + k;
            sum += gate(get(a.mix, i)) * (a.h[i] * r[s] * a.w[k]);
        }
        ((float*) a.out)[t * a.n + c] = sum / (float) a.S;
    }
};
template <class V>
struct MixBack {
    static constexpr bool dot = false;
    static HD void column(const Args<V>& a, int64_t t, int c, const float* r, const float*) {
        const float g = a.g_read[t * a.n + c] / (float) a.S;
        for (int s = 0; s < a.S; ++s) {
            const int64_t k = (int64_t) s * a.n + c, i = t * a.S * a.n + k;
            const float m = gate(get(a.mix, i));
            put((V*) a.out, i, g * (a.h[i] * r[s] * a.w[k]) * ((1.0f - m) * m));
        }
    }
};
template <class V>
struct Back {   // d(h r) = r dh - h r^3 <h, dh> / n
    static constexpr bool dot = true;
    static HD void column(const Args<V>& a, int64_t t, int c, const float* r, const float* d) {
        for (int s = 0; s < a.S; ++s) {
            const int64_t k = (int64_t) s * a.n + c, i = t * a.S * a.n + k;
            ((float*) a.out)[i] = r[s] * (a.g_x(t, s, c) * a.w[k]) - a.h[i] * (r[s] * r[s] * r[s] * d[s] / (float) a.n);
        }
    }
};

constexpr int kMaxS = 8, kThreads = 128;

/// A block's sum of each thread's v[0..count), in a fixed order.
__device__ __forceinline__ void block_sums(float* v, int count, float* red) {
    for (int q = 0; q < count; ++q) {
        for (int d = 16; d > 0; d >>= 1) v[q] += __shfl_xor_sync(0xffffffffu, v[q], d);
        if ((threadIdx.x & 31) == 0) red[q * (kThreads / 32) + threadIdx.x / 32] = v[q];
    }
    __syncthreads();
    for (int q = 0; q < count; ++q) {
        v[q] = 0.0f;
        for (int i = 0; i < kThreads / 32; ++i) v[q] += red[q * (kThreads / 32) + i];
    }
}

template <class V, template <class> class Pass>
__global__ void __launch_bounds__(kThreads) row_kernel(const Args<V> a) {
    __shared__ float red[2 * kMaxS * (kThreads / 32)];
    const int64_t t = blockIdx.x;
    float v[2 * kMaxS];
    for (int s = 0; s < 2 * a.S; ++s) v[s] = 0.0f;
    for (int s = 0; s < a.S; ++s)
        for (int c = threadIdx.x; c < a.n; c += kThreads) {
            const int64_t k = (int64_t) s * a.n + c;
            const float h = a.h[t * a.S * a.n + k];
            v[s] += h * h;
            if constexpr (Pass<V>::dot) v[a.S + s] += h * (a.g_x(t, s, c) * a.w[k]);
        }
    block_sums(v, Pass<V>::dot ? 2 * a.S : a.S, red);
    for (int s = 0; s < a.S; ++s) v[s] = inv_rms(v[s], a.n, a.eps);
    for (int c = threadIdx.x; c < a.n; c += kThreads) Pass<V>::column(a, t, c, v, v + a.S);
}

template <class V, template <class> class Pass>
int run(const bt_rows& of, Args<V> a) {
    if (of.S < 1 || of.S > kMaxS || of.n < 1 || of.T < 1) return cudaErrorInvalidValue;
    a.S = of.S;
    a.n = of.n;
    a.eps = of.eps;
    if (of.device >= 0) {
        const cudaError_t e = cudaSetDevice(of.device);
        if (e != cudaSuccess) return e;
        row_kernel<V, Pass><<<(unsigned) of.T, kThreads, 0, (cudaStream_t) of.stream>>>(a);
        return cudaGetLastError();
    }
    for (int64_t t = 0; t < of.T; ++t) {
        float r[kMaxS], d[kMaxS];
        for (int s = 0; s < a.S; ++s) {
            double sum = 0, dot = 0;
            for (int c = 0; c < a.n; ++c) {
                const int64_t k = (int64_t) s * a.n + c;
                const float h = a.h[t * a.S * a.n + k];
                sum += (double) h * h;
                if constexpr (Pass<V>::dot) dot += (double) h * (a.g_x(t, s, c) * a.w[k]);
            }
            r[s] = inv_rms((float) sum, a.n, a.eps);
            d[s] = (float) dot;
        }
        for (int c = 0; c < a.n; ++c) Pass<V>::column(a, t, c, r, d);
    }
    return 0;
}

template <template <class> class Pass>
int either(const bt_rows* of, const float* h, const float* w, const void* mix, const float* g_read, const void* g_x0, const void* g_x1,
           void* out) {
    if (of->bf16)
        return run<Bf16, Pass>(*of, {0, 0, 0, h, w, (const Bf16*) mix, g_read, (const Bf16*) g_x0, (const Bf16*) g_x1, out});
    return run<float, Pass>(*of, {0, 0, 0, h, w, (const float*) mix, g_read, (const float*) g_x0, (const float*) g_x1, out});
}

}  // namespace

extern "C" {
int bt_streams_norm(const bt_rows* of, const float* h, const float* w, void* x) {
    return either<Norm>(of, h, w, nullptr, nullptr, nullptr, nullptr, x);
}
int bt_streams_read(const bt_rows* of, const float* h, const float* w, const void* mix, float* read) {
    return either<Read>(of, h, w, mix, nullptr, nullptr, nullptr, read);
}
int bt_streams_mix_back(const bt_rows* of, const float* h, const float* w, const void* mix, const float* g_read, void* g_mix) {
    return either<MixBack>(of, h, w, mix, g_read, nullptr, nullptr, g_mix);
}
int bt_streams_back(const bt_rows* of, const float* h, const float* w, const void* mix, const float* g_read, const void* g_x0,
                    const void* g_x1, float* g_h) {
    return either<Back>(of, h, w, mix, g_read, g_x0, g_x1, g_h);
}
}

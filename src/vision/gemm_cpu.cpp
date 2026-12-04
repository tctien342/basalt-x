// src/vision/gemm_cpu.cpp - see gemm_cpu.hpp. AVX2 + FMA blocked matrix products.
#include "gemm_cpu.hpp"

#include "basalt/platform/compiler.hpp"

#include <algorithm>
#include <cstring>
#include <immintrin.h>
#include <thread>
#include <type_traits>
#include <vector>

namespace basalt::vision {

namespace {

inline float bf16_round(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float hsum(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    a = _mm_add_ss(a, _mm_shuffle_ps(a, a, 1));
    return _mm_cvtss_f32(a);
}

// At most 12 accumulators, three X vectors and one W vector fit in the 16 AVX2 registers.
// Each output sees the original k+=8 FMA chain, horizontal sum, then scalar tail.
template <int Rows>
void tile(const float* x, const float* w, float* y, int nc, int N, int K) {
    const float* wc[4];
    for (int j = 0; j < 4; ++j) wc[j] = j < nc ? w + (size_t) j * K : w;
    __m256 acc[Rows][4];
    for (auto& r : acc) for (auto& a : r) a = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        __m256 xv[Rows];
        for (int i = 0; i < Rows; ++i) xv[i] = _mm256_loadu_ps(x + (size_t) i * K + k);
        for (int j = 0; j < 4; ++j) {
            const __m256 wv = _mm256_loadu_ps(wc[j] + k);
            for (int i = 0; i < Rows; ++i) acc[i][j] = _mm256_fmadd_ps(xv[i], wv, acc[i][j]);
        }
    }
    for (int i = 0; i < Rows; ++i)
        for (int j = 0; j < nc; ++j) {
            float s = hsum(acc[i][j]);
            for (int kk = k; kk < K; ++kk) s += x[(size_t) i * K + kk] * wc[j][kk];
            y[(size_t) i * N + j] = s;
        }
}

// Reuse an X row block across consecutive column tiles before moving on to the next block.
void panel(const float* X, const float* W, float* Y, int M, int N, int K, int ncols) {
    constexpr int MR = 3, NR = 4;
    constexpr size_t x_budget = 96 * 1024;  // leave room for W and Y in the 256 KiB Broadwell L2
    const int mb = MR * std::max(1, (int) (x_budget / (sizeof(float) * K * MR)));
    for (int m0 = 0; m0 < M; m0 += mb) {
        const int rows = std::min(mb, M - m0);
        for (int n = 0; n < ncols; n += NR) {
            const int nc = std::min(NR, ncols - n);
            const float* w = W + (size_t) n * K;
            const float* x = X + (size_t) m0 * K;
            float* y = Y + (size_t) m0 * N + n;
            int m = 0;
            for (; m + MR <= rows; m += MR)
                tile<MR>(x + (size_t) m * K, w, y + (size_t) m * N, nc, N, K);
            if (rows - m == 2) tile<2>(x + (size_t) m * K, w, y + (size_t) m * N, nc, N, K);
            if (rows - m == 1) tile<1>(x + (size_t) m * K, w, y + (size_t) m * N, nc, N, K);
        }
    }
}

template <class Weight>
void run(const float* X, const Weight* W, float* Y, int M, int N, int K, int threads) {
    if (K == 0) { std::fill_n(Y, (size_t) M * N, 0.0f); return; }
    constexpr int NR = 4;
    const int tiles = 1 + (N - 1) / NR;
    threads = std::max(1, std::min(threads, tiles));
    auto work = [&](int a, int b) {
        const int n0 = a * NR;
        const int cols = (b == tiles ? N : b * NR) - n0;
        if constexpr (std::is_same_v<Weight, float>) {
            panel(X, W + (size_t) n0 * K, Y + n0, M, N, K, cols);
        } else {
            // Expand each BF16 row once. Bound scratch per worker independently of N.
            constexpr size_t w_budget = 512 * 1024;
            const int nb = NR * std::max(1, (int) (w_budget / (sizeof(float) * K * NR)));
            std::vector<float> wf((size_t) std::min(nb, cols) * K);
            for (int n = 0; n < cols; n += nb) {
                const int nc = std::min(nb, cols - n);
                const uint16_t* w = W + (size_t) (n0 + n) * K;
                const size_t count = (size_t) nc * K;
                for (size_t i = 0; i < count; ++i) {
                    const uint32_t u = (uint32_t) w[i] << 16;
                    std::memcpy(wf.data() + i, &u, 4);
                }
                panel(X, wf.data(), Y + n0 + n, M, N, K, nc);
            }
        }
    };
    if (threads == 1) { work(0, tiles); return; }
    std::vector<std::thread> ts;
    ts.reserve(threads - 1);
    for (int t = 1; t < threads; ++t) {
        const int a = (int) ((int64_t) tiles * t / threads), b = (int) ((int64_t) tiles * (t + 1) / threads);
        ts.emplace_back(work, a, b);
    }
    work(0, tiles / threads);
    for (auto& t : ts) t.join();
}

}  // namespace

// Probed outside the AVX-512 translation unit so hosts without AVX-512 never enter EVEX-compiled code.
bool cpu_has_bf16() { return basalt::platform::cpu_has_avx512_bf16(); }

void gemm_bf16w(const float* X, const uint16_t* W, float* Y, int M, int N, int K, int threads, bool round_x) {
    if (M <= 0 || N <= 0 || K < 0) return;
    static const bool has_bf16 = cpu_has_bf16();
    if (round_x && has_bf16) { gemm_bf16_avx512(X, W, Y, M, N, K, threads); return; }
    std::vector<float> xr;
    if (round_x) {
        xr.resize((size_t) M * K);
        for (size_t i = 0; i < xr.size(); ++i) xr[i] = bf16_round(X[i]);
        X = xr.data();
    }
    run(X, W, Y, M, N, K, threads);
}

void gemm_f32w(const float* X, const float* W, float* Y, int M, int N, int K, int threads) {
    if (M <= 0 || N <= 0 || K < 0) return;
    run(X, W, Y, M, N, K, threads);
}

}  // namespace basalt::vision

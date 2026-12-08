// tests/models/qwen4exp/kernels/route_wide_parity.cpp - native_router_wide (max thinking) against native_router_multi and a CPU top-k.
//
//     build/route_wide_parity
//
// Random logits for windows of 1..64 rows at 256 experts top 8 (k_wide 9..15) and 512 experts top 10 (k_wide 11..23), each
// row wide or not at random, normalised and not.  A row that is not wide must equal native_router_multi's picks and weights
// bit for bit, padded with id -1 and weight 0 up to the stride; a wide row must pick the k_wide largest probabilities (ties to
// the lower id) in rank order, its weights the double-precision softmax of those picks (renormalised over them when `norm`).
#include "basalt/models/qwen4exp/kernels/native_router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::kernels;

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_wide_parity: no CUDA device, skipped\n");
        return 77;
    }
    constexpr int MAXT = 64, MAXE = 512, MAXKW = 23;
    std::mt19937 rng(20261208);
    cudaStream_t s;
    cudaStreamCreate(&s);
    float *d_l, *d_w, *d_wn;
    int32_t *d_i, *d_in;
    uint8_t* d_flag;
    cudaMalloc(&d_l, MAXT * MAXE * 4);
    cudaMalloc(&d_w, MAXT * MAXKW * 4);
    cudaMalloc(&d_i, MAXT * MAXKW * 4);
    cudaMalloc(&d_wn, MAXT * MAXKW * 4);
    cudaMalloc(&d_in, MAXT * MAXKW * 4);
    cudaMalloc(&d_flag, MAXT);
    long bad = 0, rows_wide = 0, rows_narrow = 0, windows = 0, unsupported = 0;
    struct Shape { int ne, k, kw0, kw1; };   // the built k_wide range of each shape (route_wide_fn)
    for (const Shape sh : {Shape{256, 8, 9, 15}, Shape{512, 10, 11, 23}}) {
        for (int kw = sh.kw0; kw <= sh.kw1; ++kw) {
            if (!native_router_wide_supported(sh.ne, sh.k, kw)) { ++unsupported; continue; }
            for (int it = 0; it < 120; ++it) {
                const bool norm = it % 2 == 0;
                const int nt = 1 + (int) (rng() % MAXT);
                std::vector<float> lg((size_t) nt * sh.ne);
                std::normal_distribution<float> nrm(0.0f, it % 3 == 0 ? 0.5f : 2.0f);
                for (auto& x : lg) x = nrm(rng);
                std::vector<uint8_t> flag((size_t) nt);
                for (auto& f : flag) f = (uint8_t) (rng() % 2);
                cudaMemcpy(d_l, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_flag, flag.data(), flag.size(), cudaMemcpyHostToDevice);
                cudaMemset(d_i, 0x77, MAXT * MAXKW * 4);
                cudaMemset(d_w, 0x77, MAXT * MAXKW * 4);
                native_router_wide(d_l, d_i, d_w, nt, sh.ne, sh.k, kw, d_flag, s, norm);
                native_router_multi(d_l, d_in, d_wn, nt, sh.ne, sh.k, s, norm);
                if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("route_wide_parity: CUDA error\n"); return 1; }
                std::vector<int32_t> ids((size_t) nt * kw), idn((size_t) nt * sh.k);
                std::vector<float> w((size_t) nt * kw), wn((size_t) nt * sh.k);
                cudaMemcpy(ids.data(), d_i, ids.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(w.data(), d_w, w.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(idn.data(), d_in, idn.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(wn.data(), d_wn, wn.size() * 4, cudaMemcpyDeviceToHost);
                ++windows;
                for (int t = 0; t < nt; ++t) {
                    const int32_t* ri = &ids[(size_t) t * kw];
                    const float* rw = &w[(size_t) t * kw];
                    bool ok = true;
                    if (!flag[(size_t) t]) {
                        ++rows_narrow;
                        ok = std::memcmp(ri, &idn[(size_t) t * sh.k], (size_t) sh.k * 4) == 0 &&
                             std::memcmp(rw, &wn[(size_t) t * sh.k], (size_t) sh.k * 4) == 0;
                        for (int r = sh.k; r < kw; ++r) ok = ok && ri[r] == -1 && rw[r] == 0.0f;
                    } else {
                        ++rows_wide;
                        const float* l = &lg[(size_t) t * sh.ne];
                        std::vector<int> ord((size_t) sh.ne);
                        std::iota(ord.begin(), ord.end(), 0);
                        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return l[a] > l[b]; });
                        double mx = l[ord[0]], z = 0.0, sel = 0.0;
                        for (int e = 0; e < sh.ne; ++e) z += std::exp((double) l[e] - mx);
                        for (int r = 0; r < kw; ++r) sel += std::exp((double) l[ord[(size_t) r]] - mx) / z;
                        for (int r = 0; r < kw; ++r) {
                            const double p = std::exp((double) l[ord[(size_t) r]] - mx) / z;
                            const double want = norm ? p / sel : p;
                            ok = ok && ri[r] == ord[(size_t) r] && std::fabs((double) rw[r] - want) <= 1e-5 * want + 1e-12;
                        }
                    }
                    if (!ok) {
                        if (bad < 5) std::printf("route_wide_parity: mismatch ne=%d k=%d kw=%d row=%d wide=%d norm=%d\n", sh.ne, sh.k, kw, t, (int) flag[(size_t) t], (int) norm);
                        ++bad;
                    }
                }
            }
        }
    }
    // an unbuilt pair is refused, not routed narrow
    const bool refuses = !native_router_wide_supported(512, 10, 10) && !native_router_wide_supported(512, 10, 24) &&
                         !native_router_wide_supported(256, 8, 8) && !native_router_wide_supported(256, 8, 16) && !native_router_wide_supported(384, 8, 12);
    std::printf("route_wide_parity: %ld windows, %ld wide rows, %ld narrow rows, %ld mismatches, unbuilt refused: %s\n", windows,
                rows_wide, rows_narrow, bad, refuses ? "yes" : "NO");
    return bad == 0 && refuses && unsupported == 0 ? 0 : 1;
}

// tests/kernels/expert_set_parity.cpp - a routed row of an expert set against a model that has only those experts.
//
//     build/expert_set_parity
//
// Random logits for windows of 1 to 32 rows, a set a row (0: all experts). After the mask the router must pick, for a row of set 0, bit for bit
// what it picks without the mask; for the others what it picks from logits where the set's experts alone are finite, made on the host.
#include "basalt/models/qwen4exp/kernels/expert_set.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("expert_set_parity: no CUDA device, skipped\n");
        return 77;
    }
    constexpr int NE = 512, K = 10, L = 3, ROWS = 32, SETS = 4;
    std::mt19937 rng(20261225);
    std::vector<std::vector<uint8_t>> keep(SETS + 1, std::vector<uint8_t>(L * NE, 1));
    for (int s = 1; s <= SETS; ++s) {
        for (int l = 0; l < L; ++l) {
            std::vector<int> o(NE);
            for (int e = 0; e < NE; ++e) o[e] = e;
            std::shuffle(o.begin(), o.end(), rng);
            for (int i = s == 1 ? 16 : 64 * s; i < NE; ++i) keep[s][l * NE + o[i]] = 0;
        }
        std::string err;
        if (!expert_set_put(s, keep[s].data(), L, NE, err)) { std::printf("FAIL put: %s\n", err.c_str()); return 1; }
    }
    float *d_l = nullptr, *d_w = nullptr;
    int32_t* d_i = nullptr;
    uint8_t* rows = nullptr;
    cudaMalloc(&d_l, ROWS * NE * 4);
    cudaMalloc(&d_w, ROWS * K * 4);
    cudaMalloc(&d_i, ROWS * K * 4);
    cudaHostAlloc(&rows, ROWS, cudaHostAllocMapped);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    const auto route = [&](const std::vector<float>& l, int n, int layer, bool mask, int all, std::vector<int32_t>& ids, std::vector<float>& w) {
        cudaMemcpy(d_l, l.data(), (size_t) n * NE * 4, cudaMemcpyHostToDevice);
        if (mask) expert_set_mask(d_l, all < 0 ? rows : nullptr, std::max(all, 0), layer, n, st);
        native_router_multi(d_l, d_i, d_w, n, NE, K, st, true);
        cudaStreamSynchronize(st);
        ids.resize(n * K); w.resize(n * K);
        cudaMemcpy(ids.data(), d_i, (size_t) n * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w.data(), d_w, (size_t) n * K * 4, cudaMemcpyDeviceToHost);
    };
    long bad = 0, outside = 0;
    for (int it = 0; it < 600; ++it) {
        const int n = 1 + (int) (rng() % ROWS), layer = (int) (rng() % L), all = it % 3 == 0 ? (int) (rng() % (SETS + 1)) : -1;
        std::vector<float> l(n * NE), cut;
        for (auto& v : l) v = std::normal_distribution<float>(0.0f, 2.0f)(rng);
        for (int t = 0; t < n; ++t) rows[t] = (uint8_t) (rng() % (SETS + 1));
        cut = l;
        for (int t = 0; t < n; ++t)
            for (int e = 0; e < NE; ++e)
                if (!keep[all < 0 ? rows[t] : all][layer * NE + e]) cut[t * NE + e] = -INFINITY;
        std::vector<int32_t> a, b;
        std::vector<float> wa, wb;
        route(l, n, layer, true, all, a, wa);
        route(cut, n, layer, false, 0, b, wb);
        bad += a != b || std::memcmp(wa.data(), wb.data(), wa.size() * 4) != 0;
        for (int t = 0; t < n; ++t) {
            float sum = 0;
            for (int k = 0; k < K; ++k) { outside += !keep[all < 0 ? rows[t] : all][layer * NE + a[t * K + k]]; sum += wa[t * K + k]; }
            bad += !(std::fabs(sum - 1.0f) < 1e-4f);
        }
    }
    std::printf("expert_set_parity: 600 windows, %ld differ, %ld picks outside their set\n", bad, outside);
    return bad == 0 && outside == 0 ? 0 : 1;
}

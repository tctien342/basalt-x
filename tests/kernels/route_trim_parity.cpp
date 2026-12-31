// tests/kernels/route_trim_parity.cpp - adaptive K's kernel against the rule written out on the host (kernels/route_trim.hpp), and the experts a set's rows ask for.
//
//     build/route_trim_parity
//
// Windows of 1 to 8 rows with 10 or 16 picks a row, some rows without adaptive K (word 0: bit for bit as the router left them), early and last layers.
#include "basalt/models/qwen4exp/kernels/expert_set.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/route_trim.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_trim_parity: no CUDA device, skipped\n");
        return 77;
    }
    constexpr int NE = 512, ROWS = 8, SLOTS = 6;
    std::mt19937 rng(20261226);
    std::string err;
    if (!route_trim_ready(err)) { std::printf("FAIL ready: %s\n", err.c_str()); return 1; }
    float *d_l = nullptr, *d_w = nullptr;
    int32_t* d_i = nullptr;
    uint16_t* rows = nullptr;
    cudaMalloc(&d_l, ROWS * NE * 4); cudaMalloc(&d_w, ROWS * 16 * 4); cudaMalloc(&d_i, ROWS * 16 * 4);
    cudaHostAlloc(&rows, ROWS * 2, cudaHostAllocMapped);
    uint8_t* all_wide = nullptr;
    cudaHostAlloc(&all_wide, ROWS, cudaHostAllocMapped);
    std::memset(all_wide, 1, ROWS);
    cudaStream_t st = nullptr;
    cudaStreamCreate(&st);
    std::vector<uint64_t> picks(SLOTS), seen(SLOTS);
    long bad = 0, near = 0, checked = 0;
    for (int it = 0; it < 800; ++it) {
        const int n = 1 + (int) (rng() % ROWS), K = it % 2 ? 16 : 10;
        const bool late = rng() % 2;
        std::vector<float> l(n * NE), w(n * K), w2(n * K);
        std::vector<int32_t> id(n * K), id2(n * K);
        const float wide = 0.5f + (float) (rng() % 30) / 10.0f;
        for (auto& v : l) v = std::normal_distribution<float>(0.0f, wide)(rng);
        if (it % 5 == 0) for (int e = 40; e < NE; ++e) l[e] = -INFINITY;   // a small set's row
        for (int t = 0; t < n; ++t) rows[t] = rng() % 4 == 0 ? (uint16_t) 0 : trim_word((int) (rng() % SLOTS), 10 + (int) (rng() % 7) + 32 * (int) (rng() % 2), rng() % 3 == 0 ? 2 : 0);
        cudaMemcpy(d_l, l.data(), l.size() * 4, cudaMemcpyHostToDevice);
        if (K == 10) native_router_multi(d_l, d_i, d_w, n, NE, K, st, true);
        else native_router_wide(d_l, d_i, d_w, n, NE, 10, K, all_wide, st, true);
        cudaStreamSynchronize(st);
        cudaMemcpy(id.data(), d_i, id.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(w.data(), d_w, w.size() * 4, cudaMemcpyDeviceToHost);
        route_trim(d_l, rows, late, kTrimRules, d_i, d_w, n, K, true, st);
        cudaStreamSynchronize(st);
        cudaMemcpy(id2.data(), d_i, id.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(w2.data(), d_w, w.size() * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < n; ++t) {
            const int32_t *a = &id[t * K], *b = &id2[t * K];
            const float *x = &w[t * K], *y = &w2[t * K];
            if (rows[t] == 0) { bad += std::memcmp(a, b, K * 4) != 0 || std::memcmp(x, y, K * 4) != 0; continue; }
            std::vector<float> v(l.begin() + t * NE, l.begin() + (t + 1) * NE);
            std::sort(v.begin(), v.end(), std::greater<float>());
            double sum = 0, before = 0, kept = 0;
            for (int k = 0; k < 16; ++k) sum += std::exp((double) v[k] - v[0]);
            const TrimRule rule = kTrimRules.of[(rows[t] >> 5) & 1];
            const int most = std::min(late ? rows[t] & 31 : 10, K);
            int stay = 0;
            bool edge = false;   // a cut within the rounding of the sums
            for (int k = 0; k < K; ++k) {
                const double q = std::exp((double) v[k] - v[0]) / sum;
                if (k >= rule.fewest && k < most) edge = edge || std::fabs(before - rule.share) < 1e-5;
                if (k < rule.fewest || (k < most && before < rule.share)) { ++stay; kept += q; }
                before += q;
            }
            const bool counted = !(rows[t] & kTrimUncounted);   // (a quality mode's kernel counts the others)
            if (counted) { picks[rows[t] >> 8] += stay; ++seen[rows[t] >> 8]; }
            ++checked;
            if (edge) { ++near; int m = 0; for (int k = 0; k < K; ++k) m += b[k] >= 0; if (counted) picks[rows[t] >> 8] += m - stay; continue; }
            for (int k = 0; k < K; ++k) {
                const double q = std::exp((double) v[k] - v[0]) / sum;
                bad += k < stay ? b[k] != a[k] || std::fabs(y[k] - q / kept) > 1e-5 : b[k] != -1 || y[k] != 0.0f;
            }
        }
    }
    long counts = 0;
    for (int s = 0; s < SLOTS; ++s) { uint64_t p = 0, r = 0; route_trim_counts(s, p, r); counts += p != picks[s] || r != seen[s]; route_trim_counts(s, p, r); counts += p != 0 || r != 0; }

    // what the rows of a slot's own set ask for among all experts: the ten best, their weights normalised, a row and layer
    constexpr int L = 3;
    const int place = kExpertSets + 1;
    std::vector<uint8_t> keep(L * NE, 1);
    for (int i = 0; i < L * NE; ++i) keep[i] = i % NE < 10 || rng() % 2;
    if (!expert_set_put(place, keep.data(), L, NE, err) || !expert_set_counts(place, nullptr, err)) { std::printf("FAIL set: %s\n", err.c_str()); return 1; }
    std::vector<double> want(L * NE);
    uint8_t* const of_set = all_wide;   // (a decode window's rows name their sets; a prompt's are not counted)
    std::memset(of_set, place, ROWS);
    for (int it = 0; it < 60; ++it) {
        const int n = 1 + (int) (rng() % ROWS), layer = it % L;
        std::vector<float> l(n * NE);
        for (auto& v : l) v = std::normal_distribution<float>(0.0f, 2.0f)(rng);
        cudaMemcpy(d_l, l.data(), l.size() * 4, cudaMemcpyHostToDevice);
        expert_set_mask(d_l, of_set, 0, layer, n, st);
        cudaStreamSynchronize(st);
        for (int t = 0; t < n; ++t) {
            std::vector<int> o(NE);
            std::iota(o.begin(), o.end(), 0);
            std::partial_sort(o.begin(), o.begin() + 10, o.end(), [&](int a, int b) { return l[t * NE + a] > l[t * NE + b]; });
            double sum = 0;
            for (int k = 0; k < 10; ++k) sum += std::exp((double) l[t * NE + o[k]] - l[t * NE + o[0]]);
            for (int k = 0; k < 10; ++k) want[layer * NE + o[k]] += std::exp((double) l[t * NE + o[k]] - l[t * NE + o[0]]) / sum;
        }
    }
    std::vector<float> got;
    if (!expert_set_counts(place, &got, err)) { std::printf("FAIL counts: %s\n", err.c_str()); return 1; }
    long asked = got.size() == want.size() ? 0 : 1;
    for (size_t i = 0; i < std::min(got.size(), want.size()); ++i) asked += std::fabs(got[i] - want[i]) > 1e-3;
    if (!expert_set_counts(place, &got, err)) return 1;
    for (const float v : got) asked += v != 0.0f;
    std::printf("route_trim_parity: %ld rows (%ld at an edge), %ld wrong; counts of slots %ld wrong; experts asked for %ld wrong\n", checked, near, bad, counts, asked);
    return bad == 0 && counts == 0 && asked == 0 && near < checked / 100 ? 0 : 1;
}

// tests/kernels/route_mode_parity.cpp - the quality modes' routing kernel against a plain CPU rule.
//
//     build/route_mode_parity [--bench]
//
// Random windows of 1 to kRouteModeRows rows (every fifth the widest) of ten picks out of 512 experts, a mode per row (0, 1 or 2), random rules and residency.
// A row of mode 0 must keep every bit whatever the rows beside it do; a missed expert may go only when every row that names
// it lets it go; every id and weight must be the reference's, bit for bit.
//
// --bench: one launch at 8 rows and at the widest window, timed over many launches.
#include "basalt/models/qwen4exp/kernels/route_mode.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {
constexpr int NE = 512, K = 10, kRows = kRouteModeRows;

struct Window {
    int rows = 0;
    std::vector<float> w;
    std::vector<int32_t> ids;
    std::vector<uint8_t> modes;
    std::vector<char> held = std::vector<char>(NE);
    RouteRules rules{};
};

// the rule as a person would say it: go through a row's missed experts from the lightest up, and let each go while the sum allows it
void reference(const Window& x, std::vector<int32_t>& ids, std::vector<float>& w, long& dropped, long& shared) {
    const int n = x.rows * K;
    std::vector<char> wish(n);
    for (int t = 0; t < x.rows; ++t) {
        if (x.modes[t] == 0) continue;
        std::vector<int> missed;
        for (int i = t * K; i < (t + 1) * K; ++i)
            if (!x.held[x.ids[i]]) missed.push_back(i);
        std::sort(missed.begin(), missed.end(), [&](int a, int b) { return x.w[a] != x.w[b] ? x.w[a] < x.w[b] : a > b; });
        float sum = 0;
        for (const int i : missed) {
            sum += x.w[i];
            if (sum > x.rules.leave[x.modes[t] - 1]) break;
            wish[i] = 1;
        }
    }
    ids = x.ids;
    w = x.w;
    for (int i = 0; i < n; ++i) {
        if (!wish[i]) continue;
        bool kept = false;
        for (int j = 0; j < n; ++j) kept |= x.ids[j] == x.ids[i] && !wish[j];
        if (kept) { ++shared; continue; }
        ids[i] = -2 - x.ids[i];
        w[i] = 0;
        ++dropped;
    }
}
}  // namespace

int main(int argc, char** argv) {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_mode_parity: no CUDA device, skipped\n");
        return 77;
    }
    std::mt19937 rng(20261223);
    const auto unit = [&] { return (float) (rng() % 100000) / 100000.0f; };
    int32_t *d_ids = nullptr, *d_tab[2] = {};
    float* d_w = nullptr;
    uint8_t* d_modes = nullptr;
    cudaMalloc(&d_ids, kRows * K * 4);
    cudaMalloc(&d_w, kRows * K * 4);
    cudaMalloc(&d_modes, kRows);
    for (auto& t : d_tab) cudaMalloc(&t, NE * 4);
    long bad_quality = 0, bad_ids = 0, bad_w = 0, dropped = 0, shared = 0;
    for (int it = 0; it < 6000; ++it) {
        Window x;
        x.rows = it % 5 == 0 ? kRows : 1 + (int) (rng() % kRows);
        const int n = x.rows * K;
        x.w.resize(n); x.ids.resize(n); x.modes.resize(x.rows);
        std::vector<int32_t> tab[2] = {std::vector<int32_t>(NE, -1), std::vector<int32_t>(NE, -1)};
        const unsigned share = 2 + rng() % 4;
        for (int e = 0; e < NE; ++e) {
            if (rng() % share == 0) tab[0][e] = e;
            else if (rng() % share == 0) tab[1][e] = e;
            x.held[e] = tab[0][e] >= 0 || tab[1][e] >= 0;
        }
        for (float& r : x.rules.leave) r = rng() % 3 == 0 ? 9.0f : std::floor(0.5f * unit() * 1024.0f) / 1024.0f;
        std::vector<float> common(NE);
        for (auto& v : common) v = 3.0f * unit();   // the rows lean to the same experts
        for (int t = 0; t < x.rows; ++t) {
            x.modes[t] = (uint8_t) (rng() % 3);
            std::vector<float> l(NE);
            for (int e = 0; e < NE; ++e) l[e] = 2.0f * common[e] + 2.0f * unit();
            std::vector<int32_t> order(NE);
            for (int e = 0; e < NE; ++e) order[e] = e;
            std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) { return l[a] > l[b]; });
            std::vector<float> w(K);
            for (auto& v : w) v = (float) (1 + rng() % 200) / 1024.0f;   // sums are exact: a threshold decides the same on both sides
            std::sort(w.begin(), w.end(), std::greater<float>());
            if (it % 7 == 0) w[4] = w[3];
            for (int k = 0; k < K; ++k) { x.ids[t * K + k] = order[k]; x.w[t * K + k] = w[k]; }
        }
        std::vector<int32_t> want_ids, ids(n);
        std::vector<float> want_w, w(n);
        reference(x, want_ids, want_w, dropped, shared);
        ResidentTabs held;
        for (int q = 0; q < 2; ++q) { cudaMemcpy(d_tab[q], tab[q].data(), NE * 4, cudaMemcpyHostToDevice); held.add(d_tab[q]); }
        cudaMemcpy(d_ids, x.ids.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, x.w.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_modes, x.modes.data(), x.rows, cudaMemcpyHostToDevice);
        route_mode(held, d_modes, x.rules, d_ids, d_w, x.rows, nullptr);
        if (cudaMemcpy(ids.data(), d_ids, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { std::printf("route_mode_parity: the kernel failed\n"); return 1; }
        cudaMemcpy(w.data(), d_w, n * 4, cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) {
            const bool id_ok = ids[i] == want_ids[i], w_ok = std::memcmp(&w[i], &want_w[i], 4) == 0;
            if (x.modes[i / K] == 0) bad_quality += !id_ok || !w_ok;
            else { bad_ids += !id_ok; bad_w += !w_ok; }
        }
    }
    std::printf("route_mode_parity: %ld missed experts left out, %ld kept for another row; wrong: mode-0 rows %ld, ids %ld, weights %ld\n",
                dropped, shared, bad_quality, bad_ids, bad_w);
    // one row more than the widest window is refused with a message, and nothing runs
    bool refused = false;
    try { route_mode(ResidentTabs{}, d_modes, kRouteRules, d_ids, d_w, kRows + 1, nullptr); }
    catch (const std::exception& e) { refused = true; std::printf("route_mode_parity: widest %d rows; one more: %s\n", kRows, e.what()); }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        cudaStream_t s;
        cudaEvent_t a, b;
        cudaStreamCreate(&s);
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        ResidentTabs held;
        for (auto* t : d_tab) held.add(t);
        std::vector<int32_t> ids(kRows * K);
        std::vector<float> w(kRows * K, 0.1f);
        for (int i = 0; i < kRows * K; ++i) ids[i] = (i * 7) % NE;
        cudaMemset(d_modes, 1, kRows);
        for (const int rows : {8, kRows}) {
            cudaMemcpy(d_ids, ids.data(), kRows * K * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, w.data(), kRows * K * 4, cudaMemcpyHostToDevice);
            constexpr int kRuns = 2000;
            cudaEventRecord(a, s);
            for (int i = 0; i < kRuns; ++i) route_mode(held, d_modes, kRouteRules, d_ids, d_w, rows, s);
            cudaEventRecord(b, s);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            std::printf("route_mode_parity: bench %d rows: %.2f us per launch\n", rows, 1000.0 * ms / kRuns);
        }
    }
    return refused && bad_quality + bad_ids + bad_w == 0 && dropped > 0 && shared > 0 ? 0 : 1;
}

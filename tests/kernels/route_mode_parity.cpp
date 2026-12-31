// tests/kernels/route_mode_parity.cpp - the kernel that leaves out light experts against a plain CPU rule.
//
//     build/route_mode_parity [--bench]
//
// Random windows of 1 to kRouteModeRows rows (every fifth the widest) of ten picks out of 512 experts, or of sixteen places as in a window at max thinking (a row's last six empty
// or not), a rule per row or none and a slot, random rules and residency.
// A row of none must keep every bit whatever the rows beside it do; a missed expert may go only when every row that names
// it lets it go; every id and weight must be the reference's, bit for bit, and the slots' counts of picks and rows too.
//
// --bench: one launch at 8 rows and at the widest window, timed over many launches.
#include "basalt/models/qwen4exp/kernels/route_mode.hpp"
#include "basalt/models/qwen4exp/kernels/route_trim.hpp"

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
constexpr int NE = 512, kRows = kRouteModeRows, kCells = kDmCap;

struct Window {
    int rows = 0, K = 10;
    std::vector<float> w;
    std::vector<int32_t> ids;
    std::vector<uint8_t> modes, slots;
    std::vector<char> held = std::vector<char>(NE);
    RouteRules rules{};
};

// the rule as a person would say it: what is too light goes, a missed expert by its own limit, never a row's best
void reference(const Window& x, std::vector<int32_t>& ids, std::vector<float>& w, long& dropped, long& light, long& shared) {
    const int K = x.K, n = x.rows * K;
    std::vector<char> wish(n);   // 1: too light wherever it lies, 2: because no card holds it
    for (int i = 0; i < n; ++i) {
        if (x.modes[i / K] == 0 || i % K == 0 || x.ids[i] < 0) continue;   // (the first is the best)
        const RouteRule& rule = x.rules.of[x.modes[i / K] - 1];
        wish[i] = x.w[i] < rule.held ? 1 : !x.held[x.ids[i]] && x.w[i] < rule.missed ? 2 : 0;
    }
    ids = x.ids;
    w = x.w;
    for (int i = 0; i < n; ++i) {
        if (!wish[i]) continue;
        bool kept = false;
        for (int j = 0; j < n && !x.held[x.ids[i]]; ++j) kept |= x.ids[j] == x.ids[i] && !wish[j];
        if (kept) { ++shared; continue; }
        ids[i] = wish[i] == 1 ? -1 : -2 - x.ids[i];
        w[i] = 0;
        ++(wish[i] == 1 ? light : dropped);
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
    cudaMalloc(&d_ids, kCells * 4);
    cudaMalloc(&d_w, kCells * 4);
    cudaMalloc(&d_modes, kRows);
    for (auto& t : d_tab) cudaMalloc(&t, NE * 4);
    std::string why;
    if (!route_trim_ready(why)) { std::printf("route_mode_parity: %s\n", why.c_str()); return 1; }
    long bad_quality = 0, bad_ids = 0, bad_w = 0, bad_counts = 0, dropped = 0, light = 0, shared = 0;
    uint64_t picks[6] = {}, rows[6] = {};
    for (int it = 0; it < 6000; ++it) {
        Window x;
        const int K = x.K = it % 3 == 0 ? 16 : 10, most = std::min(kRows, kCells / K);
        x.rows = it % 5 == 0 ? most : 1 + (int) (rng() % most);
        const int n = x.rows * K;
        x.w.resize(n); x.ids.resize(n); x.modes.resize(x.rows); x.slots.resize(x.rows);
        std::vector<int32_t> tab[2] = {std::vector<int32_t>(NE, -1), std::vector<int32_t>(NE, -1)};
        const unsigned share = 2 + rng() % 4;
        for (int e = 0; e < NE; ++e) {
            if (rng() % share == 0) tab[0][e] = e;
            else if (rng() % share == 0) tab[1][e] = e;
            x.held[e] = tab[0][e] >= 0 || tab[1][e] >= 0;
        }
        const auto part = [&](float most) { return rng() % 4 == 0 ? 0.0f : std::floor(most * unit() * 1024.0f) / 1024.0f; };
        for (RouteRule& r : x.rules.of) r = {part(0.1f), part(0.25f)};
        std::vector<float> common(NE);
        for (auto& v : common) v = 3.0f * unit();   // the rows lean to the same experts
        for (int t = 0; t < x.rows; ++t) {
            x.modes[t] = (uint8_t) (rng() % (kRouteModes + 1));
            x.slots[t] = (uint8_t) (rng() % 6);
            std::vector<float> l(NE);
            for (int e = 0; e < NE; ++e) l[e] = 2.0f * common[e] + 2.0f * unit();
            std::vector<int32_t> order(NE);
            for (int e = 0; e < NE; ++e) order[e] = e;
            std::partial_sort(order.begin(), order.begin() + K, order.end(), [&](int a, int b) { return l[a] > l[b]; });
            std::vector<float> w(K);
            for (auto& v : w) v = (float) (1 + rng() % 200) / 1024.0f;   // sums are exact: a threshold decides the same on both sides
            std::sort(w.begin(), w.end(), std::greater<float>());
            if (it % 7 == 0) w[4] = w[3];
            const int own = K == 16 && rng() % 2 ? 10 : K;
            for (int k = 0; k < K; ++k) { x.ids[t * K + k] = k < own ? order[k] : -1; x.w[t * K + k] = k < own ? w[k] : 0.0f; }
        }
        std::vector<int32_t> want_ids, ids(n);
        std::vector<float> want_w, w(n);
        reference(x, want_ids, want_w, dropped, light, shared);
        ResidentTabs held;
        for (int q = 0; q < 2; ++q) { cudaMemcpy(d_tab[q], tab[q].data(), NE * 4, cudaMemcpyHostToDevice); held.add(d_tab[q]); }
        cudaMemcpy(d_ids, x.ids.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, x.w.data(), n * 4, cudaMemcpyHostToDevice);
        std::vector<uint8_t> words(x.rows);
        for (int t = 0; t < x.rows; ++t) words[t] = x.modes[t] > 2 ? route_mode_word(x.slots[t], 2, 64 + 10) : route_mode_word(x.slots[t], x.modes[t], 0);
        cudaMemcpy(d_modes, words.data(), x.rows, cudaMemcpyHostToDevice);
        route_mode(held, d_modes, x.rules, d_ids, d_w, x.rows, K, nullptr);
        if (cudaMemcpy(ids.data(), d_ids, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { std::printf("route_mode_parity: the kernel failed\n"); return 1; }
        cudaMemcpy(w.data(), d_w, n * 4, cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) {
            const bool id_ok = ids[i] == want_ids[i], w_ok = std::memcmp(&w[i], &want_w[i], 4) == 0;
            if (x.modes[i / K] == 0) bad_quality += !id_ok || !w_ok;
            else { bad_ids += !id_ok; bad_w += !w_ok; picks[x.slots[i / K]] += want_ids[i] >= 0; rows[x.slots[i / K]] += i % K == 0; }
        }
    }
    for (int slot = 0; slot < 6; ++slot) {
        uint64_t p = 0, q = 0;
        route_trim_counts(slot, p, q);
        bad_counts += p != picks[slot] || q != rows[slot];
    }
    std::printf("route_mode_parity: %ld missed experts left out, %ld too light, %ld kept for another row; wrong: mode-0 rows %ld, ids %ld, weights %ld, slots' counts %ld\n",
                dropped, light, shared, bad_quality, bad_ids, bad_w, bad_counts);
    // one row more than the widest window is refused with a message, and nothing runs
    bool refused = false;
    try { route_mode(ResidentTabs{}, d_modes, kRouteRules, d_ids, d_w, kCells / 10 + 1, 10, nullptr); }
    catch (const std::exception& e) { refused = true; std::printf("route_mode_parity: widest %d rows; one more: %s\n", kCells / 10, e.what()); }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        cudaStream_t s;
        cudaEvent_t a, b;
        cudaStreamCreate(&s);
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        constexpr int K = 10;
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
            for (int i = 0; i < kRuns; ++i) route_mode(held, d_modes, kRouteRules, d_ids, d_w, rows, K, s);
            cudaEventRecord(b, s);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            std::printf("route_mode_parity: bench %d rows: %.2f us per launch\n", rows, 1000.0 * ms / kRuns);
        }
    }
    return refused && bad_quality + bad_ids + bad_w + bad_counts == 0 && dropped > 0 && light > 0 && shared > 0 ? 0 : 1;
}

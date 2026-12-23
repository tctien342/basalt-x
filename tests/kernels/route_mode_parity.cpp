// tests/kernels/route_mode_parity.cpp - the quality modes' routing kernel against a plain CPU rule.
//
//     build/route_mode_parity [--bench]
//
// Random windows of 1 to kRouteModeRows rows (every fifth the widest) of ten picks out of 512 experts, a mode per row (0, 1 or 2), random rules and residency.
// A row of mode 0 must keep every bit whatever the rows beside it do; a missed expert may go only when every row that names
// it lets it go; the weights that stay, the pads and the counters must match the reference.
//
// --bench: one launch at 8 rows, timed over many launches.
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
    std::vector<float> logits, w;
    std::vector<int32_t> ids;
    std::vector<uint8_t> modes;
    std::vector<char> held = std::vector<char>(NE);
    RouteRule rules[kRouteModes];
};

struct Expected {
    std::vector<int32_t> ids;
    std::vector<float> w;
    std::vector<double> score;   // what a boosted row ranks its experts by; 0 in the other rows
    unsigned long long picks = 0, missed = 0, out = 0, rows = 0, waiting = 0;
};

Expected reference(const Window& x) {
    Expected r{x.ids, x.w, std::vector<double>((size_t) x.rows * NE)};
    const int n = x.rows * K;
    std::vector<char> miss(n), wish(n), cut(n);
    const auto rule = [&](int t) { return x.modes[t] > 0 ? x.rules[x.modes[t] - 1] : RouteRule{}; };
    for (int t = 0; t < x.rows; ++t) {
        const RouteRule q = rule(t);
        int32_t* id = r.ids.data() + t * K;
        float* w = r.w.data() + t * K;
        if (x.modes[t] > 0 && q.boost > 0.0f) {
            const float* l = x.logits.data() + t * NE;
            const double top = *std::max_element(l, l + NE);
            std::vector<double> p(NE), s(NE);
            double all = 0, picked = 0;
            for (int e = 0; e < NE; ++e) all += p[e] = std::exp((double) l[e] - top);
            for (int e = 0; e < NE; ++e) s[e] = (p[e] /= all) * (x.held[e] ? std::exp((double) q.boost) : 1.0);
            std::copy(s.begin(), s.end(), r.score.begin() + t * NE);
            for (int k = 0; k < K; ++k) {
                id[k] = (int32_t) (std::max_element(s.begin(), s.end()) - s.begin());
                s[id[k]] = -1;
                picked += p[id[k]];
            }
            for (int k = 0; k < K; ++k) w[k] = (float) (p[id[k]] / picked);
        }
        for (int k = 0; k < K; ++k) miss[t * K + k] = !x.held[id[k]];
        for (int k = 0; k < K; ++k) {
            int rank = 0;
            float light = 0;
            for (int j = 0; j < K; ++j) {
                const bool before = w[j] > w[k] || (w[j] == w[k] && j < k);
                rank += before;
                if (!before && miss[t * K + j]) light += w[j];
            }
            const bool on = x.modes[t] > 0;
            cut[t * K + k] = on && q.keep > 0 && rank >= q.keep;
            wish[t * K + k] = cut[t * K + k] || (on && miss[t * K + k] && rank >= q.rank && w[k] < q.weight && light <= q.sum);
        }
    }
    const std::vector<int32_t> named = r.ids;
    for (int t = 0; t < x.rows; ++t) {
        if (x.modes[t] == 0) continue;
        float total = 0, left = 0;
        int n_miss = 0, n_out = 0;
        std::vector<char> out(K);
        for (int k = 0; k < K; ++k) {
            const int i = t * K + k;
            out[k] = wish[i];
            if (out[k] && !cut[i])
                for (int j = 0; j < n; ++j) if (named[j] == named[i] && !wish[j]) out[k] = 0;
            total += r.w[i];
            if (!out[k]) left += r.w[i];
            n_miss += miss[i];
            n_out += miss[i] && out[k];
        }
        const float scale = rule(t).renorm != 0 && left > 0 ? total / left : 1.0f;
        for (int k = 0; k < K; ++k) {
            const int i = t * K + k;
            if (out[k]) r.ids[i] = -2 - r.ids[i];
            r.w[i] = out[k] ? 0.0f : r.w[i] * scale;
        }
        r.picks += K; r.missed += n_miss; r.out += n_out; ++r.rows; r.waiting += n_miss > n_out;
    }
    return r;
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
    float *d_w = nullptr, *d_logits = nullptr;
    uint8_t* d_modes = nullptr;
    unsigned long long* d_cnt = nullptr;
    cudaMalloc(&d_ids, kRows * K * 4);
    cudaMalloc(&d_w, kRows * K * 4);
    cudaMalloc(&d_logits, kRows * NE * 4);
    cudaMalloc(&d_modes, kRows);
    cudaMalloc(&d_cnt, 8 * 8);
    for (auto& t : d_tab) cudaMalloc(&t, NE * 4);
    long bad_quality = 0, bad_ids = 0, bad_w = 0, bad_counts = 0, dropped = 0, shared = 0, boosted = 0, ties = 0;
    for (int it = 0; it < 6000; ++it) {
        Window x;
        x.rows = it % 5 == 0 ? kRows : 1 + (int) (rng() % kRows);
        const int n = x.rows * K;
        x.logits.resize(x.rows * NE); x.w.resize(n); x.ids.resize(n); x.modes.resize(x.rows);
        std::vector<int32_t> tab[2] = {std::vector<int32_t>(NE, -1), std::vector<int32_t>(NE, -1)};
        const unsigned share = 2 + rng() % 4;
        for (int e = 0; e < NE; ++e) {
            if (rng() % share == 0) tab[0][e] = e;
            else if (rng() % share == 0) tab[1][e] = e;
            x.held[e] = tab[0][e] >= 0 || tab[1][e] >= 0;
        }
        const bool boost = it % 3 == 0;
        for (auto& r : x.rules) {
            r.rank = (int) (rng() % 11);
            r.weight = rng() % 3 == 0 ? 9.0f : 0.3f * unit();
            r.sum = rng() % 3 == 0 ? 9.0f : std::floor(0.5f * unit() * 1024.0f) / 1024.0f;
            r.boost = boost ? 0.1f + 2.0f * unit() : 0.0f;
            r.keep = rng() % 4 == 0 ? 5 + (int) (rng() % 5) : 0;
            r.renorm = (int) (rng() % 2);
        }
        std::vector<float> common(NE);
        for (auto& v : common) v = 3.0f * unit();   // the rows lean to the same experts
        for (int t = 0; t < x.rows; ++t) {
            x.modes[t] = (uint8_t) (rng() % 3);
            float* l = x.logits.data() + t * NE;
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
        const Expected want = reference(x);
        ResidentTabs held;
        for (int q = 0; q < 2; ++q) { cudaMemcpy(d_tab[q], tab[q].data(), NE * 4, cudaMemcpyHostToDevice); held.add(d_tab[q]); }
        cudaMemcpy(d_ids, x.ids.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, x.w.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_logits, x.logits.data(), x.logits.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_modes, x.modes.data(), x.rows, cudaMemcpyHostToDevice);
        cudaMemset(d_cnt, 0, 8 * 8);
        route_mode(d_logits, held, d_modes, x.rules, d_ids, d_w, x.rows, d_cnt, nullptr);
        std::vector<int32_t> ids(n);
        std::vector<float> w(n);
        unsigned long long c[8] = {};
        if (cudaMemcpy(ids.data(), d_ids, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { std::printf("route_mode_parity: the kernel failed\n"); return 1; }
        cudaMemcpy(w.data(), d_w, n * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(c, d_cnt, sizeof c, cudaMemcpyDeviceToHost);
        for (int i = 0; i < n; ++i) {
            if (x.modes[i / K] == 0) { bad_quality += ids[i] != x.ids[i] || std::memcmp(&w[i], &x.w[i], 4) != 0; continue; }
            if (ids[i] != want.ids[i]) {   // two boosted experts equal to a float's rounding may change places, nothing else
                const auto name = [](int32_t e) { return e < -1 ? -2 - e : e; };
                const int a = name(ids[i]), b = name(want.ids[i]);
                const double* sc = want.score.data() + i / K * NE;
                const bool tie = a >= 0 && a < NE && (ids[i] < 0) == (want.ids[i] < 0) && x.held[a] == x.held[b] && sc[b] > 0 && std::fabs(sc[a] - sc[b]) <= 2e-6 * sc[b];
                std::printf("  window %d pick %d: %d for %d, scores %.9g and %.9g: %s\n", it, i, ids[i], want.ids[i], a >= 0 && a < NE ? sc[a] : -1.0, sc[b], tie ? "equal" : "WRONG");
                (tie ? ties : bad_ids) += 1;
            }
            bad_w += std::fabs(w[i] - want.w[i]) > 2e-5f * (1.0f + std::fabs(want.w[i]));
            shared += want.ids[i] >= 0 && !x.held[want.ids[i]];
        }
        bad_counts += c[0] != want.picks || c[1] != want.missed || c[2] != want.out || c[5] != want.rows || c[6] != want.waiting;
        dropped += (long) want.out;
        boosted += (long) c[4];
    }
    std::printf("route_mode_parity: %ld missed experts left out, %ld kept, %ld picks changed by the boost; wrong: mode-0 rows %ld, "
                "ids %ld (and %ld equal ones in another order), weights %ld, counters %ld\n", dropped, shared, boosted, bad_quality, bad_ids, ties, bad_w, bad_counts);
    // one row more than the widest window is refused with a message, and nothing runs
    bool refused = false;
    try { RouteRule none[kRouteModes]; route_mode(d_logits, ResidentTabs{}, d_modes, none, d_ids, d_w, kRows + 1, nullptr, nullptr); }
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
        for (const int rows : {8, kRows})
        for (const float boost : {0.0f, 1.0f}) {
            RouteRule rules[kRouteModes];
            for (auto& r : rules) { r.rank = 0; r.weight = 9.0f; r.sum = 0.1f; r.boost = boost; }
            cudaMemcpy(d_ids, ids.data(), kRows * K * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, w.data(), kRows * K * 4, cudaMemcpyHostToDevice);
            constexpr int kRuns = 2000;
            cudaEventRecord(a, s);
            for (int i = 0; i < kRuns; ++i) route_mode(d_logits, held, d_modes, rules, d_ids, d_w, rows, d_cnt, s);
            cudaEventRecord(b, s);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            std::printf("route_mode_parity: bench %d rows, boost %.0f: %.2f us per launch\n", rows, boost, 1000.0 * ms / kRuns);
        }
    }
    return refused && bad_quality + bad_ids + bad_w + bad_counts == 0 && dropped > 0 && boosted > 0 ? 0 : 1;
}

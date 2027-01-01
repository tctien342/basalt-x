// tests/kernels/route_swap_parity.cpp - route prior, row by row, against a plain CPU rule.
//
//     build/route_swap_parity [--bench]
//
// Random windows of 1 to kRouteSwapRows rows, of ten picks or of sixteen places as in a window at max thinking (a row's last six empty or not), a strength per row or none,
// random residency on two tables; masked experts (-inf), equal logits and NaN among them. The reference makes the top picks of logit + gain by sorting, twice: once to see
// which missed experts the window computes anyway. Ids, order and wishes must be the same, weights within 1e-5 of the row's sum; a row of none keeps every bit.
//
// --bench: one launch at 4 and 9 rows and at the widest window, every row with a strength, and with none.
#include "basalt/models/qwen4exp/kernels/route_swap.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {
constexpr int NE = 512;
constexpr float kInf = std::numeric_limits<float>::infinity();
float logit(const float* l, int e) { return std::isnan(l[e]) ? -kInf : l[e]; }

// the `n` best of logit + gain; on a tie what the router picked, then the heavier, then the lower number. One that is masked out comes in only as the router's own pick
std::vector<int> best(const float* l, const std::vector<char>& hand, float gain, const std::vector<int>& own, int n) {
    std::vector<int> o;
    std::vector<char> mine(NE);
    for (int e : own) mine[e] = 1;
    for (int e = 0; e < NE; ++e) if (mine[e] || logit(l, e) > -kInf) o.push_back(e);
    const auto s = [&](int e) { return hand[e] ? logit(l, e) + gain : logit(l, e); };
    std::sort(o.begin(), o.end(), [&](int a, int b) {
        if (s(a) != s(b)) return s(a) > s(b);
        if (mine[a] != mine[b]) return mine[a] > mine[b];
        return logit(l, a) != logit(l, b) ? logit(l, a) > logit(l, b) : a < b;
    });
    o.resize(n);
    return o;
}
}  // namespace

int main(int argc, char** argv) {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("route_swap_parity: no CUDA device, skipped\n");
        return 77;
    }
    constexpr int R = kRouteSwapRows, C = R * 16;
    std::mt19937 rng(20270101);
    float *d_l, *d_w;
    int32_t *d_ids, *d_wish, *d_tab[2];
    uint8_t* d_rows;
    cudaMalloc(&d_l, R * NE * 4); cudaMalloc(&d_w, C * 4); cudaMalloc(&d_ids, C * 4); cudaMalloc(&d_wish, C * 4); cudaMalloc(&d_rows, R);
    for (auto& t : d_tab) cudaMalloc(&t, NE * 4);
    long bad_plain = 0, bad_ids = 0, bad_w = 0, bad_wish = 0, swapped = 0, shared = 0, still = 0, masked = 0;
    for (int it = 0; it < 6000; ++it) {
        const int K = it % 3 == 0 ? 16 : 10, T = it % 5 == 0 ? R : 1 + (int) (rng() % R), n = T * K;
        const bool norm = it % 4 != 0, coarse = it % 7 == 0, holes = it % 6 == 0;
        std::normal_distribution<float> nrm(0.0f, 1.5f);
        std::vector<int32_t> tab[2] = {std::vector<int32_t>(NE, -1), std::vector<int32_t>(NE, -1)};
        std::vector<char> held(NE);
        const unsigned part = 2 + rng() % 4;
        for (int e = 0; e < NE; ++e) {
            if (rng() % part == 0) tab[0][e] = e; else if (rng() % part == 0) tab[1][e] = e;
            held[e] = tab[0][e] >= 0 || tab[1][e] >= 0;
        }
        std::vector<float> l((size_t) T * NE), w(n), common(NE);
        for (float& c : common) c = nrm(rng);
        std::vector<int32_t> ids(n, -1);
        std::vector<uint8_t> rows(T);
        std::vector<std::vector<int>> own(T);
        for (int t = 0; t < T; ++t) {
            float* const x = l.data() + (size_t) t * NE;
            for (int e = 0; e < NE; ++e) {
                x[e] = common[e] + 0.7f * nrm(rng);
                if (coarse) x[e] = std::round(x[e] * 8.0f) / 8.0f;                       // equal logits, and equal with the gain too
                if (holes && e % 3 != t % 2) x[e] = -kInf;                              // a list
                if (holes && rng() % 200 == 0) x[e] = std::numeric_limits<float>::quiet_NaN();
            }
            rows[t] = (uint8_t) (rng() % (kPriorSteps + 1));
            const int k = K == 16 && rng() % 2 ? 10 : K;
            own[t] = best(x, std::vector<char>(NE), 0.0f, {}, k);
            double all = 0;
            for (int e : own[t]) all += std::exp((double) logit(x, e) - logit(x, own[t][0]));
            for (int j = 0; j < k; ++j) { ids[t * K + j] = own[t][j]; w[t * K + j] = (float) (std::exp((double) logit(x, own[t][j]) - logit(x, own[t][0])) / all * (norm ? 1.0 : 0.6)); }
        }
        std::vector<char> hand = held;
        for (int t = 0; t < T; ++t)
            for (int e : rows[t] ? best(&l[(size_t) t * NE], held, kPriorGains.of[rows[t] - 1], own[t], (int) own[t].size()) : own[t]) hand[e] = 1;
        ResidentTabs tabs;
        for (int q = 0; q < 2; ++q) { cudaMemcpy(d_tab[q], tab[q].data(), NE * 4, cudaMemcpyHostToDevice); tabs.add(d_tab[q]); }
        cudaMemcpy(d_l, l.data(), l.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(d_ids, ids.data(), n * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), n * 4, cudaMemcpyHostToDevice); cudaMemcpy(d_rows, rows.data(), T, cudaMemcpyHostToDevice); cudaMemset(d_wish, 0x7f, n * 4);
        route_swap(d_l, tabs, d_rows, kPriorGains, d_ids, d_w, d_wish, T, K, norm, nullptr);
        std::vector<int32_t> gi(n), gs(n);
        std::vector<float> gw(n);
        if (cudaMemcpy(gi.data(), d_ids, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { std::printf("route_swap_parity: the kernel failed\n"); return 1; }
        cudaMemcpy(gw.data(), d_w, n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(gs.data(), d_wish, n * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < T; ++t) {
            const int32_t* const i0 = &ids[t * K]; const int32_t* const i1 = &gi[t * K]; const int32_t* const s1 = &gs[t * K];
            const float *w0 = &w[t * K], *w1 = &gw[t * K], *x = &l[(size_t) t * NE];
            const int k = (int) own[t].size();
            if (rows[t] == 0) {
                bad_plain += std::memcmp(i0, i1, K * 4) != 0 || std::memcmp(w0, w1, K * 4) != 0 || std::any_of(s1, s1 + K, [](int32_t s) { return s != 0x7f7f7f7f; });
                continue;
            }
            std::vector<int> want = best(x, hand, kPriorGains.of[rows[t] - 1], own[t], k), out, in;
            std::vector<char> is(NE), had(NE);
            for (int e : want) { is[e] = 1; shared += !held[e] && hand[e] && std::find(own[t].begin(), own[t].end(), e) == own[t].end(); masked += logit(x, e) == -kInf; }
            for (int e : own[t]) { had[e] = 1; if (!is[e]) out.push_back(e); }
            for (int e : want) if (!had[e]) in.push_back(e);
            if (in.empty()) { ++still; bad_plain += std::memcmp(i0, i1, K * 4) != 0 || std::memcmp(w0, w1, K * 4) != 0; for (int j = 0; j < K; ++j) bad_wish += s1[j] != -1; continue; }
            swapped += (long) in.size();
            double top = -kInf, all = 0, base = 0, sum = 0;
            for (int e : want) top = std::max(top, (double) logit(x, e));
            for (int e : want) all += std::exp(logit(x, e) - top);
            for (int e : own[t]) base += std::exp(logit(x, e) - top);
            for (int j = 0; j < k; ++j) sum += w0[j];
            std::vector<int> got(i1, i1 + k), a = got, b = want;
            std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
            bad_ids += a != b;
            for (int j = 0; j < K; ++j) {
                if (j >= k) { bad_ids += i1[j] != -1 || w1[j] != 0; bad_wish += s1[j] != -1; continue; }
                if (i1[j] < 0 || i1[j] >= NE) { ++bad_ids; continue; }
                if (j > 0) bad_ids += logit(x, i1[j]) > logit(x, i1[j - 1]);
                bad_w += std::fabs(w1[j] - std::exp(logit(x, i1[j]) - top) * sum / (norm ? all : base)) > 1e-5;
                bad_wish += had[i1[j]] ? s1[j] != -1 : std::find(out.begin(), out.end(), s1[j]) == out.end();
            }
            std::vector<int> told;
            for (int j = 0; j < k; ++j) if (s1[j] >= 0) told.push_back(s1[j]);
            std::sort(told.begin(), told.end()); std::sort(out.begin(), out.end());
            bad_wish += told != out;
        }
    }
    std::printf("route_swap_parity: %ld picks swapped (%ld for a missed expert the window computes anyway), %ld rows with nothing to swap, %ld masked picks kept; wrong: rows left alone %ld, ids %ld, weights %ld, wishes %ld\n",
                swapped, shared, still, masked, bad_plain, bad_ids, bad_w, bad_wish);
    bool refused = false;
    try { route_swap(d_l, ResidentTabs{}, d_rows, kPriorGains, d_ids, d_w, d_wish, R + 1, 10, true, nullptr); }
    catch (const std::exception& e) { refused = true; std::printf("route_swap_parity: one row too many: %s\n", e.what()); }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        cudaStream_t s;
        cudaEvent_t a, b;
        cudaStreamCreate(&s); cudaEventCreate(&a); cudaEventCreate(&b);
        std::normal_distribution<float> nrm(0.0f, 1.5f);
        std::vector<float> l((size_t) R * NE), w(R * 10, 0.1f);
        for (float& x : l) x = nrm(rng);
        std::vector<int32_t> ids(R * 10), tab(NE);
        for (int t = 0; t < R; ++t) { const auto o = best(&l[(size_t) t * NE], std::vector<char>(NE), 0.0f, {}, 10); std::copy(o.begin(), o.end(), &ids[t * 10]); }
        for (int e = 0; e < NE; ++e) tab[e] = rng() % 5 < 4 ? e : -1;
        cudaMemcpy(d_tab[0], tab.data(), NE * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_l, l.data(), l.size() * 4, cudaMemcpyHostToDevice);
        int32_t* d_from; cudaMalloc(&d_from, C * 4); cudaMemcpy(d_from, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice);
        ResidentTabs tabs; tabs.add(d_tab[0]); tabs.add(d_tab[0]);
        for (const int step : {0, 2}) for (const int T : {4, 9, R}) {
            float ms[2] = {};
            cudaMemset(d_rows, step, R);
            for (int pass = 0; pass < 2; ++pass) {   // the copy that gives the picks back, with the kernel and without
                cudaEventRecord(a, s);
                for (int i = 0; i < 2000; ++i) { cudaMemcpyAsync(d_ids, d_from, R * 40, cudaMemcpyDeviceToDevice, s); if (pass) route_swap(d_l, tabs, d_rows, kPriorGains, d_ids, d_w, d_wish, T, 10, true, s); }
                cudaEventRecord(b, s); cudaEventSynchronize(b); cudaEventElapsedTime(&ms[pass], a, b);
            }
            std::printf("route_swap_parity: bench %d rows of strength %d: %.2f us a launch\n", T, step, (ms[1] - ms[0]) / 2.0);
        }
    }
    return refused && bad_plain + bad_ids + bad_w + bad_wish == 0 && swapped > 0 && shared > 0 && still > 0 ? 0 : 1;
}

// tests/models/qwen4exp/prefill/prefill_combine_sum_test.cpp - moe_combine with a second card's rows given as their weighted sum a
// token (rows [sum0, sum1)) against the same rows given one by one, and against a double-precision reference. Without such rows
// the bits must be those of the call without the arguments.
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
float bf(uint16_t v) {
    const uint32_t u = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
template <class T> T* put(const std::vector<T>& v) {
    T* d = nullptr;
    if (cudaMalloc(&d, v.size() * sizeof(T)) != cudaSuccess || cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice) != cudaSuccess) std::exit(2);
    return d;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return 77;
    const auto& sh = basalt::models::qwen4exp::active_shape();
    const int64_t N = sh.embd, K = 10, T = 257;
    std::mt19937 g(7);
    std::normal_distribution<float> nd;
    std::vector<int32_t> slot((size_t) (T * K));
    for (size_t i = 0; i < slot.size(); ++i) slot[i] = (int32_t) i;
    std::shuffle(slot.begin(), slot.end(), g);
    std::vector<float> D((size_t) (T * K * N)), w((size_t) (T * K)), sg((size_t) T);
    std::vector<uint16_t> shared((size_t) (T * N));
    for (float& v : D) v = nd(g);
    for (float& v : w) v = std::abs(nd(g)) / 10;
    for (float& v : sg) v = nd(g);
    for (uint16_t& v : shared) { const float f = nd(g); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t) (u >> 16); }
    const int64_t s0 = 700, s1 = 700 + 3 * T;   // the block the sums replace
    std::vector<double> ref((size_t) (T * N));
    std::vector<float> S = D;
    std::fill(S.begin() + s0 * N, S.begin() + s1 * N, 1e30f);   // a row read by mistake shows
    for (int64_t t = 0; t < T; ++t)
        for (int64_t d = 0; d < N; ++d) {
            double all = 0, peer = 0;
            for (int64_t k = 0; k < K; ++k) {
                const int64_t r = slot[(size_t) (t * K + k)];
                const double v = (double) w[(size_t) (t * K + k)] * D[(size_t) (r * N + d)];
                all += v;
                if (r >= s0 && r < s1) peer += v;
            }
            S[(size_t) ((s0 + t) * N + d)] = (float) peer;
            ref[(size_t) (t * N + d)] = all + bf(shared[(size_t) (t * N + d)]) / (1 + std::exp(-(double) sg[(size_t) t]));
        }
    float *dD = put(D), *dS = put(S), *dw = put(w), *dsg = put(sg);
    int32_t* ds = put(slot);
    uint16_t *dsh = put(shared), *out = put(std::vector<uint16_t>((size_t) (T * N)));
    const auto run = [&](const float* rows, int64_t a, int64_t b) {
        basalt::prefill::moe_combine(rows, ds, dw, dsh, dsg, out, T, K, nullptr, a, b);
        std::vector<uint16_t> h((size_t) (T * N));
        if (cudaMemcpy(h.data(), out, h.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) std::exit(2);
        return h;
    };
    const std::vector<uint16_t> plain = run(dD, 0, 0), sum = run(dS, s0, s1);
    basalt::prefill::moe_combine(dD, ds, dw, dsh, dsg, out, T, K, nullptr);
    std::vector<uint16_t> def((size_t) (T * N));
    if (cudaMemcpy(def.data(), out, def.size() * 2, cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
    double ep = 0, es = 0;
    size_t other = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        ep = std::max(ep, std::abs(bf(plain[i]) - ref[i]));
        es = std::max(es, std::abs(bf(sum[i]) - ref[i]));
        other += plain[i] != sum[i];
    }
    const bool ok = def == plain && es <= ep * 1.05 && ep < 0.05;
    std::printf("moe_combine: largest error row by row %.6f, with the sums %.6f; %zu of %zu BF16 values differ; no sums: %s\n%s\n", ep, es, other,
                ref.size(), def == plain ? "the same bits" : "OTHER BITS", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

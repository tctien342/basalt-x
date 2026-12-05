// tests/models/qwen4exp/kernels/lora_head_parity.cpp - lora_head_apply against an FP64 host reference: every row's head
// adapters (by its mask) added to its logits, rows without one bit-identical, a layer adapter's bit ignored (GPU).
#include "basalt/models/qwen4exp/kernels/lora.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

static uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
static float from_bf16(uint16_t v) {
    const uint32_t u = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const int N = 2048, V = 50021, T = 6;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<LoraHeadHost> ad(2);
    const int bits[2] = {0, 3}, ranks[2] = {29, 16};
    const float scales[2] = {1.0f, 2.5f};
    for (int i = 0; i < 2; ++i) {
        ad[i].bit = bits[i];
        ad[i].rank = ranks[i];
        ad[i].scale = scales[i];
        ad[i].a.resize((size_t) ranks[i] * N);
        ad[i].b.resize((size_t) V * ranks[i]);
        for (auto& x : ad[i].a) x = to_bf16(0.02f * nd(rng));
        for (auto& x : ad[i].b) x = to_bf16(nd(rng));
    }
    std::string err;
    const std::vector<LoraHeadHost> host = ad;
    if (!lora_head_set(ad, N, V, err) || !lora_head_replicate(N, V, err)) {
        std::printf("FAIL setup: %s\n", err.c_str());
        return 1;
    }
    if (lora_head_mask() != 0x9u) { std::printf("FAIL mask\n"); return 1; }
    const uint32_t masks[T] = {0x0, 0x1, 0x8, 0x9, 0x2 /* a bit with no head module */, 0x1};
    std::vector<float> h((size_t) T * N), logits((size_t) T * V);
    for (auto& x : h) x = nd(rng);
    for (auto& x : logits) x = nd(rng);
    float *dh, *dl, *ds;
    uint32_t* dm;
    cudaMalloc(&dh, h.size() * 4);
    cudaMalloc(&dl, logits.size() * 4);
    cudaMalloc(&ds, (size_t) lora_head_scratch_floats(T) * 4);
    cudaMalloc(&dm, sizeof masks);
    cudaMemcpy(dh, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dl, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dm, masks, sizeof masks, cudaMemcpyHostToDevice);
    lora_head_apply(dl, dh, T, dm, ds, nullptr);
    std::vector<float> out(logits.size());
    if (cudaMemcpy(out.data(), dl, out.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL launch\n");
        return 1;
    }
    int failures = 0;
    double worst = 0.0;
    for (int t = 0; t < T; ++t) {
        std::vector<double> ref(logits.begin() + (size_t) t * V, logits.begin() + (size_t) (t + 1) * V);
        for (int i = 0; i < 2; ++i) {
            if (!((masks[t] >> host[i].bit) & 1u)) continue;
            std::vector<double> u((size_t) host[i].rank);
            for (int j = 0; j < host[i].rank; ++j) {
                double s = 0;
                for (int k = 0; k < N; ++k) s += (double) from_bf16(host[i].a[(size_t) j * N + k]) * h[(size_t) t * N + k];
                u[(size_t) j] = s * host[i].scale;
            }
            for (int v = 0; v < V; ++v) {
                double s = 0;
                for (int j = 0; j < host[i].rank; ++j) s += (double) from_bf16(host[i].b[(size_t) v * host[i].rank + j]) * u[(size_t) j];
                ref[(size_t) v] += s;
            }
        }
        const bool none = (masks[t] & 0x9u) == 0;
        for (int v = 0; v < V; ++v) {
            const float got = out[(size_t) t * V + v];
            if (none) {
                if (std::memcmp(&got, &logits[(size_t) t * V + v], 4) != 0) { ++failures; break; }
                continue;
            }
            const double e = std::fabs(got - ref[(size_t) v]) / (1.0 + std::fabs(ref[(size_t) v]));
            worst = std::max(worst, e);
        }
    }
    std::printf("%s   rows without a head adapter bit-identical\n", failures == 0 ? "ok" : "FAIL");
    const bool close = worst < 1e-4;
    std::printf("%s   adapter rows vs FP64: worst relative error %.3g (tolerance 1e-4)\n", close ? "ok" : "FAIL", worst);
    return failures == 0 && close ? 0 : 1;
}

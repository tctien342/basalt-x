// tests/models/qwen4exp/kernels/lora_head_parity.cpp - lora_head_apply and lora_apply against an FP64 host reference:
// every row's adapters (by its mask, or one uniform mask: a prefill chunk) added to the projection's rows, rows without
// one bit-identical, another module's bit ignored; FP32, FP16 and swiglu inputs (GPU).
#include "basalt/models/qwen4exp/kernels/lora.hpp"

#include <cuda_fp16.h>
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

// one layer module case: kind/layer of adapters `bits`, inputs of `input`, T rows; 0 when it matches.  With kind2,
// the pair (lora_apply_pair) of kind's and kind2's modules (mods2) on the same rows, each checked
static int layer_case(const char* name, int kind, int64_t layer, int input, int T, const uint32_t* masks, uint32_t uniform,
                      const std::vector<LoraModuleHost>& mods, std::mt19937& rng, int kind2 = -1,
                      const std::vector<LoraModuleHost>* mods2 = nullptr) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int N = mods[0].in, V = mods[0].out, V2 = mods2 ? (*mods2)[0].out : 0;
    std::vector<float> x((size_t) T * N), x2((size_t) T * N), y((size_t) T * V), xin((size_t) T * N);
    std::vector<float> y2((size_t) T * V2);
    for (auto& v : y2) v = nd(rng);
    std::vector<__half> xh((size_t) T * N);
    for (auto& v : x) v = nd(rng);
    for (auto& v : x2) v = nd(rng);
    for (auto& v : y) v = nd(rng);
    for (size_t i = 0; i < x.size(); ++i) {
        xh[i] = __float2half(x[i]);
        xin[i] = input == kLoraInF16 ? __half2float(xh[i]) : input == kLoraInSwiglu ? x[i] / (1.0f + std::exp(-x[i])) * x2[i] : x[i];
    }
    void *dx, *dx2, *dy, *dy2 = nullptr, *ds, *dm = nullptr;
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&dx2, x2.size() * 4);
    cudaMalloc(&dy, y.size() * 4);
    cudaMalloc(&ds, (size_t) std::max(lora_scratch_floats(T), lora_head_scratch_floats(T)) * 4);
    if (mods2) { cudaMalloc(&dy2, y2.size() * 4); cudaMemcpy(dy2, y2.data(), y2.size() * 4, cudaMemcpyHostToDevice); }
    if (input == kLoraInF16) cudaMemcpy(dx, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
    else cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dx2, x2.data(), x2.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice);
    if (masks) { cudaMalloc(&dm, (size_t) T * 4); cudaMemcpy(dm, masks, (size_t) T * 4, cudaMemcpyHostToDevice); }
    if (mods2)
        lora_apply_pair(kind, (float*) dy, kind2, (float*) dy2, layer, (const float*) dx, T, (const uint32_t*) dm, uniform,
                        (float*) ds, nullptr);
    else
        lora_apply(kind, layer, dx, (const float*) dx2, input, (float*) dy, T, (const uint32_t*) dm, uniform, (float*) ds,
                   nullptr);
    std::vector<float> out(y.size()), out2(y2.size());
    if (cudaMemcpy(out.data(), dy, out.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        (mods2 && cudaMemcpy(out2.data(), dy2, out2.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess)) {
        std::printf("FAIL %s launch\n", name);
        return 1;
    }
    cudaFree(dx); cudaFree(dx2); cudaFree(dy); cudaFree(ds); if (dm) cudaFree(dm); if (dy2) cudaFree(dy2);
    int same_fail = 0;
    double worst = 0.0;
    for (int pass = 0; pass < (mods2 ? 2 : 1); ++pass) {
    const std::vector<LoraModuleHost>& ms = pass == 0 ? mods : *mods2;
    const std::vector<float>& yin = pass == 0 ? y : y2;
    const std::vector<float>& yout = pass == 0 ? out : out2;
    const int Vp = pass == 0 ? V : V2;
    uint32_t all = 0;
    for (const auto& m : ms) all |= 1u << m.bit;
    for (int t = 0; t < T; ++t) {
        const uint32_t mt = (masks ? masks[t] : uniform) & all;
        std::vector<double> ref(yin.begin() + (size_t) t * Vp, yin.begin() + (size_t) (t + 1) * Vp);
        for (const auto& m : ms) {
            if (!((mt >> m.bit) & 1u)) continue;
            for (int j = 0; j < m.rank; ++j) {
                double s = 0;
                for (int k = 0; k < N; ++k) s += (double) from_bf16(m.a[(size_t) j * N + k]) * xin[(size_t) t * N + k];
                s *= m.scale;
                for (int v = 0; v < Vp; ++v) ref[(size_t) v] += (double) from_bf16(m.b[(size_t) v * m.rank + j]) * s;
            }
        }
        for (int v = 0; v < Vp; ++v) {
            const float got = yout[(size_t) t * Vp + v];
            if (mt == 0) { if (std::memcmp(&got, &yin[(size_t) t * Vp + v], 4) != 0) { ++same_fail; break; } continue; }
            worst = std::max(worst, std::fabs(got - ref[(size_t) v]) / (1.0 + std::fabs(ref[(size_t) v])));
        }
    }
    }
    const bool ok = same_fail == 0 && worst < 1e-4;
    std::printf("%s   %s: rows without the module bit-identical, worst relative error %.3g\n", ok ? "ok" : "FAIL", name, worst);
    return ok ? 0 : 1;
}

static int layer_modules() {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto make = [&](int kind, int layer, int bit, int rank, int in, int out, float scale) {
        LoraModuleHost m;
        m.kind = kind; m.layer = layer; m.bit = bit; m.rank = rank; m.in = in; m.out = out; m.scale = scale;
        m.a.resize((size_t) rank * in);
        m.b.resize((size_t) out * rank);
        for (auto& x : m.a) x = to_bf16(0.02f * nd(rng));
        for (auto& x : m.b) x = to_bf16(nd(rng));
        return m;
    };
    // GDN qkv of layer 0 in two adapters (bits 0, 3), o_proj of layer 3 (bit 3), shared down of layer 5 (bit 1); the
    // pairs: GDN z of layer 0 (bit 3, rank 12: the up kernel's scalar tail), k + v of layer 3 (bits 1, 3; v: bit 1 only)
    std::vector<LoraModuleHost> qkv = {make(5, 0, 0, 32, 2048, 8192, 2.0f), make(5, 0, 3, 16, 2048, 8192, 0.5f)};
    std::vector<LoraModuleHost> z = {make(6, 0, 3, 12, 2048, 4096, 1.5f)};
    std::vector<LoraModuleHost> o = {make(4, 3, 3, 32, 4096, 2048, 2.0f)};
    std::vector<LoraModuleHost> down = {make(12, 5, 1, 32, 512, 2048, 2.0f)};
    std::vector<LoraModuleHost> k = {make(2, 3, 1, 16, 2048, 512, 1.0f), make(2, 3, 3, 32, 2048, 512, 2.0f)};
    std::vector<LoraModuleHost> vv = {make(3, 3, 1, 16, 2048, 512, 1.0f)};
    std::vector<LoraModuleHost> all = qkv;
    for (const auto* g : {&z, &o, &down, &k, &vv}) all.insert(all.end(), g->begin(), g->end());
    std::string err;
    if (!lora_layer_set(all, err) || !lora_layer_replicate(0, 40, err)) { std::printf("FAIL layer setup: %s\n", err.c_str()); return 1; }
    const int gdn_kinds[] = {5, 6, 9};
    if (lora_layer_mask(0, 1) != 0x9u || lora_layer_mask(1, 4) != 0xAu || lora_kv_mask() != 0xBu || !lora_module_on(12, 5) ||
        lora_module_on(12, 4) || lora_kind_mask(gdn_kinds, 3, 0, 40) != 0x9u || lora_kind_mask(gdn_kinds, 3, 1, 40) != 0) {
        std::printf("FAIL layer masks\n");
        return 1;
    }
    const uint32_t m6[6] = {0x0, 0x1, 0x8, 0x9, 0x2, 0x4};
    std::vector<uint32_t> m40(64);
    for (int t = 0; t < 64; ++t) m40[(size_t) t] = (uint32_t) (t * 7) & 0xFu;
    int f = 0;
    f += layer_case("gdn qkv, FP32 rows, per-row masks", 5, 0, kLoraInF32, 6, m6, 0, qkv, rng);
    f += layer_case("gdn qkv, FP16 chunk of 40, uniform 0x9", 5, 0, kLoraInF16, 40, nullptr, 0x9, qkv, rng);
    f += layer_case("o_proj, FP32 rows, 40 per-row masks", 4, 3, kLoraInF32, 40, m40.data(), 0, o, rng);
    f += layer_case("shared down, swiglu rows", 12, 5, kLoraInSwiglu, 6, m6, 0, down, rng);
    f += layer_case("shared down, uniform without its bit", 12, 5, kLoraInSwiglu, 6, nullptr, 0x8, down, rng);
    f += layer_case("gdn qkv, FP16 chunk of 80 (row kernels)", 5, 0, kLoraInF16, 80, nullptr, 0x9, qkv, rng);
    f += layer_case("o_proj, FP32, 64 per-row masks", 4, 3, kLoraInF32, 64, m40.data() /* 40 + 24 */, 0, o, rng);
    f += layer_case("pair gdn qkv + z, FP32 rows, per-row masks", 5, 0, kLoraInF32, 6, m6, 0, qkv, rng, 6, &z);
    f += layer_case("pair k + v, 40 per-row masks", 2, 3, kLoraInF32, 40, m40.data(), 0, k, rng, 3, &vv);
    f += layer_case("pair gdn qkv + z, uniform 0x1 (z: none)", 5, 0, kLoraInF32, 3, nullptr, 0x1, qkv, rng, 6, &z);
    return f;
}

// --bench: the window kernels' time per hook of the production shapes (one layer of each kind, rank 32 and 16
// adapters on bits 1 and 3), T rows of one adapter, in microseconds per call (CUDA events over 500 calls)
static int bench() {
    std::mt19937 rng(5);
    std::vector<LoraModuleHost> all;
    auto add = [&](int kind, int layer, int in, int out) {
        for (int bit : {1, 3}) {
            LoraModuleHost m;
            m.kind = kind; m.layer = layer; m.bit = bit; m.rank = bit == 1 ? 32 : 16; m.in = in; m.out = out; m.scale = 1.0f;
            m.a.assign((size_t) m.rank * in, to_bf16(0.01f));
            m.b.assign((size_t) out * m.rank, to_bf16(0.01f));
            all.push_back(std::move(m));
        }
    };
    add(5, 0, 2048, 8192); add(6, 0, 2048, 4096); add(9, 0, 4096, 2048);                      // GDN qkv, z, out
    add(1, 3, 2048, 8192); add(2, 3, 2048, 512); add(3, 3, 2048, 512); add(4, 3, 4096, 2048);  // q, k, v, o
    add(10, 0, 2048, 512); add(11, 0, 2048, 512); add(12, 0, 512, 2048);                      // shared gate, up, down
    std::string err;
    if (!lora_layer_set(all, err) || !lora_layer_replicate(0, 40, err)) { std::printf("FAIL bench setup: %s\n", err.c_str()); return 1; }
    float *x, *x2, *y, *y2, *sc;
    uint32_t* dm;
    cudaMalloc(&x, 64 * 4096 * 4); cudaMalloc(&x2, 64 * 4096 * 4); cudaMalloc(&y, 64 * 8192 * 4); cudaMalloc(&y2, 64 * 8192 * 4);
    cudaMalloc(&sc, (size_t) lora_head_scratch_floats(64) * 4); cudaMalloc(&dm, 64 * 4);
    cudaMemset(x, 0, 64 * 4096 * 4); cudaMemset(x2, 0, 64 * 4096 * 4);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (uint32_t bit : {2u, 8u})
        for (int T : {1, 2, 3, 8}) {
            std::vector<uint32_t> masks(64, bit);
            cudaMemcpy(dm, masks.data(), 64 * 4, cudaMemcpyHostToDevice);
            struct Hook { const char* name; int k0, k1, layer, input; };
            const Hook hooks[] = {{"gdn qkv+z", 5, 6, 0, 0}, {"gdn out", 9, -1, 0, 0}, {"q", 1, -1, 3, 0}, {"k+v", 2, 3, 3, 0},
                                  {"o", 4, -1, 3, 0}, {"sh gate+up", 10, 11, 0, 0}, {"sh down", 12, -1, 0, 2}};
            std::printf("rank %d, T %d:", bit == 2u ? 32 : 16, T);
            for (const Hook& h : hooks) {
                auto call = [&] {
                    if (h.k1 >= 0) lora_apply_pair(h.k0, y, h.k1, y2, h.layer, x, T, dm, 0, sc, nullptr);
                    else lora_apply(h.k0, h.layer, x, x2, h.input, y, T, dm, 0, sc, nullptr);
                };
                for (int i = 0; i < 20; ++i) call();
                cudaEventRecord(e0);
                for (int i = 0; i < 500; ++i) call();
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                std::printf("  %s %.1f", h.name, ms * 1000.0f / 500);
            }
            std::printf(" us\n");
        }
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return bench();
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
    const int lf = layer_modules();
    return failures == 0 && close && lf == 0 ? 0 : 1;
}

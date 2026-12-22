// tests/models/qwen4exp/kernels/lora_head_parity.cpp - lora_head_apply and lora_apply against an FP64 host reference:
// every row's adapters (by its mask, or one uniform mask: a prefill chunk) added to the projection's rows, rows without
// one bit-identical, another module's bit ignored; FP32, FP16 and swiglu inputs (GPU).  Also the GDN in_proj_a/b and router
// modules: their deltas (the pair into lora_ab_delta, a strided y), the gate kernels (gdn_ab_multi, dec_gdn_gates) adding the
// deltas before softplus / sigmoid, FP64 references.  The same shapes with 8-bit tables (lora_file.hpp version 3), alone and beside
// BF16 adapters in one module, against the dequantized values; a BF16 adapter's rows in such a module keep their bits.
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/lora_file.hpp"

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
namespace lf = basalt::models::qwen4exp::lora;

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

// entry (j, k) of a module's A and (v, j) of its B (in N, out V) as the kernels must read them: BF16, or an 8-bit module's int8 x scale
template <class M>
static double av(const M& m, int N, int j, int k) {
    if (m.x.empty()) return (double) from_bf16(m.a[(size_t) j * N + k]);
    __half d;
    std::memcpy(&d, m.x.data() + lf::xrec_a_scales(m.rank, N) + 2 * ((size_t) j * (N / 32) + k / 32), 2);
    return (double) __half2float(d) * (int8_t) m.x[(size_t) j * N + k];
}
template <class M>
static double bv(const M& m, int N, int V, int v, int j) {
    if (m.x.empty()) return (double) from_bf16(m.b[(size_t) v * m.rank + j]);
    float d;
    std::memcpy(&d, m.x.data() + lf::q8_b_scales(m.rank, N, V) + 4 * (size_t) v, 4);
    return (double) d * (int8_t) m.x[lf::q8_b(m.rank, N) + (size_t) v * m.rank + j];
}
// the module at 8 bits: its BF16 values in the tables serve/engine/lora.py q8_tables writes
template <class M>
static void to_q8(M& m, int N, int V) {
    std::vector<uint8_t> x(lf::q8_bytes(m.rank, N, V), 0);
    const auto q = [](float v, float d) { return (uint8_t) (int8_t) (d > 0 ? std::clamp(std::nearbyint(v / d), -127.0f, 127.0f) : 0.0f); };
    for (int j = 0; j < m.rank; ++j)
        for (int k0 = 0; k0 < N; k0 += 32) {
            const uint16_t* a = m.a.data() + (size_t) j * N + k0;
            float mx = 0;
            for (int k = 0; k < 32; ++k) mx = std::max(mx, std::fabs(from_bf16(a[k])));
            const __half h = __float2half(mx / 127.0f);
            std::memcpy(x.data() + lf::xrec_a_scales(m.rank, N) + 2 * ((size_t) j * (N / 32) + k0 / 32), &h, 2);
            for (int k = 0; k < 32; ++k) x[(size_t) j * N + k0 + k] = q(from_bf16(a[k]), __half2float(h));
        }
    for (int v = 0; v < V; ++v) {
        const uint16_t* b = m.b.data() + (size_t) v * m.rank;
        float mx = 0;
        for (int j = 0; j < m.rank; ++j) mx = std::max(mx, std::fabs(from_bf16(b[j])));
        const float d = mx / 127.0f;
        std::memcpy(x.data() + lf::q8_b_scales(m.rank, N, V) + 4 * (size_t) v, &d, 4);
        for (int j = 0; j < m.rank; ++j) x[lf::q8_b(m.rank, N) + (size_t) v * m.rank + j] = q(from_bf16(b[j]), d);
    }
    m.x = std::move(x);
    m.a.clear();
    m.b.clear();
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
                for (int k = 0; k < N; ++k) s += av(m, N, j, k) * xin[(size_t) t * N + k];
                s *= m.scale;
                for (int v = 0; v < Vp; ++v) ref[(size_t) v] += bv(m, N, Vp, v, j) * s;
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

static double bf(uint16_t v) { return (double) from_bf16(v); }

// the delta of the modules `ms` of a row's mask `mt` on input row xr (N floats), FP64: scale * B (A x)
static std::vector<double> delta_ref(const std::vector<LoraModuleHost>& ms, uint32_t mt, const float* xr, int N, int V) {
    std::vector<double> d((size_t) V, 0.0);
    for (const auto& m : ms) {
        if (!((mt >> m.bit) & 1u)) continue;
        for (int j = 0; j < m.rank; ++j) {
            double s = 0;
            for (int k = 0; k < N; ++k) s += av(m, N, j, k) * xr[k];
            s *= m.scale;
            for (int v = 0; v < V; ++v) d[(size_t) v] += bv(m, N, V, v, j) * s;
        }
    }
    return d;
}

// in_proj_a/b: (1) the pair into lora_ab_delta's rows of a zeroed scratch, (2) a strided y (the prompt path's alpha | beta rows),
// (3) the gate kernels adding the deltas before softplus / sigmoid (gdn_ab_multi, dec_gdn_gates), against FP64
static int ab_cases(const std::vector<LoraModuleHost>& ga, const std::vector<LoraModuleHost>& gb, const uint32_t* m6,
                    const uint32_t* m40, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int N = 2560, HV = 48, L = ga[0].layer;
    int fails = 0;
    // (1) + (3): T rows, per-row masks
    for (int T : {6, 20}) {
        const uint32_t* masks = T == 6 ? m6 : m40;
        std::vector<float> x((size_t) T * N);
        for (auto& v : x) v = nd(rng);
        float *dx, *ds;
        uint32_t* dm;
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&ds, (size_t) lora_head_scratch_floats(T) * 4);
        cudaMalloc(&dm, (size_t) T * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dm, masks, (size_t) T * 4, cudaMemcpyHostToDevice);
        float* dd = lora_ab_delta(ds, T);
        if (dd + (size_t) 2 * T * HV > ds + lora_head_scratch_floats(T) || dd < ds + (size_t) T) {
            std::printf("FAIL lora_ab_delta outside the scratch\n");
            ++fails;
            continue;
        }
        cudaMemset(dd, 0, (size_t) 2 * T * HV * 4);
        lora_apply_pair(7, dd, 8, dd + (size_t) T * HV, L, dx, T, dm, 0, ds, nullptr);
        std::vector<float> got((size_t) 2 * T * HV);
        cudaMemcpy(got.data(), dd, got.size() * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        bool zero_ok = true;
        std::vector<std::vector<double>> ra(T), rb(T);
        for (int t = 0; t < T; ++t) {
            ra[t] = delta_ref(ga, masks[t], &x[(size_t) t * N], N, HV);
            rb[t] = delta_ref(gb, masks[t], &x[(size_t) t * N], N, HV);
            for (int v = 0; v < HV; ++v) {
                const float ga_ = got[(size_t) t * HV + v], gb_ = got[(size_t) (T + t) * HV + v];
                if (((masks[t] & 0x9u) == 0 && ga_ != 0.0f) || ((masks[t] & 0x8u) == 0 && gb_ != 0.0f)) zero_ok = false;
                worst = std::max({worst, std::fabs(ga_ - ra[t][(size_t) v]) / (1.0 + std::fabs(ra[t][(size_t) v])),
                                  std::fabs(gb_ - rb[t][(size_t) v]) / (1.0 + std::fabs(rb[t][(size_t) v]))});
            }
        }
        bool ok = zero_ok && worst < 1e-4;
        std::printf("%s   a/b deltas in the scratch, T %d: rows without the bit exactly zero, worst relative error %.3g\n",
                    ok ? "ok" : "FAIL", T, worst);
        fails += ok ? 0 : 1;
        // the gate kernels on those deltas
        std::vector<float> dt(HV), sa(HV);
        std::vector<uint16_t> wa((size_t) HV * N), wb((size_t) HV * N);
        for (auto& v : dt) v = 0.5f * nd(rng);
        for (auto& v : sa) v = -std::fabs(nd(rng)) - 0.1f;
        for (auto& v : wa) v = to_bf16(0.02f * nd(rng));
        for (auto& v : wb) v = to_bf16(0.02f * nd(rng));
        // a base sum large enough that the softplus' large-x branch is also taken for some heads
        for (int h = 0; h < 3; ++h) dt[(size_t) h] = 25.0f;
        float *ddt, *dsa, *gate, *beta, *gate0, *beta0, *gates;
        uint16_t *dwa, *dwb;
        cudaMalloc(&ddt, HV * 4); cudaMalloc(&dsa, HV * 4);
        cudaMalloc(&dwa, wa.size() * 2); cudaMalloc(&dwb, wb.size() * 2);
        cudaMalloc(&gate, (size_t) T * HV * 4); cudaMalloc(&beta, (size_t) T * HV * 4);
        cudaMalloc(&gate0, (size_t) T * HV * 4); cudaMalloc(&beta0, (size_t) T * HV * 4);
        cudaMalloc(&gates, (size_t) 2 * T * HV * 4);
        cudaMemcpy(ddt, dt.data(), HV * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dsa, sa.data(), HV * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dwa, wa.data(), wa.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dwb, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice);
        // the zero-delta buffers and the real ones: a gate with zero deltas is the gate without
        float* zeros;
        cudaMalloc(&zeros, (size_t) T * HV * 4);
        cudaMemset(zeros, 0, (size_t) T * HV * 4);
        gdn_ab_multi(dx, dwa, dwb, ddt, dsa, gate0, beta0, N, HV, T, nullptr);
        gdn_ab_multi(dx, dwa, dwb, ddt, dsa, gate, beta, N, HV, T, nullptr, zeros, zeros);
        std::vector<float> g0((size_t) T * HV), b0((size_t) T * HV), g1((size_t) T * HV), b1((size_t) T * HV);
        cudaMemcpy(g0.data(), gate0, g0.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(b0.data(), beta0, b0.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(g1.data(), gate, g1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(b1.data(), beta, b1.size() * 4, cudaMemcpyDeviceToHost);
        const bool same0 = std::memcmp(g0.data(), g1.data(), g0.size() * 4) == 0 && std::memcmp(b0.data(), b1.data(), b0.size() * 4) == 0;
        gdn_ab_multi(dx, dwa, dwb, ddt, dsa, gate, beta, N, HV, T, nullptr, dd, dd + (size_t) T * HV);
        cudaMemcpy(g1.data(), gate, g1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(b1.data(), beta, b1.size() * 4, cudaMemcpyDeviceToHost);
        // dec_gdn_gates (the batch window's gate kernel, alpha rows then beta rows)
        DecRecArgs a;
        a.x = dx; a.w_alpha = dwa; a.w_beta = dwb; a.dt = ddt; a.ssm_a = dsa; a.n_embd = N; a.h_v = HV; a.h_k = 16;
        cudaStream_t s;
        cudaStreamCreate(&s);
        dec_gdn_gates(a, T, gates, s);
        std::vector<float> gg0((size_t) 2 * T * HV), gg1((size_t) 2 * T * HV);
        cudaStreamSynchronize(s);
        cudaMemcpy(gg0.data(), gates, gg0.size() * 4, cudaMemcpyDeviceToHost);
        a.ab_da = dd; a.ab_db = dd + (size_t) T * HV;
        dec_gdn_gates(a, T, gates, s);
        cudaStreamSynchronize(s);
        cudaMemcpy(gg1.data(), gates, gg1.size() * 4, cudaMemcpyDeviceToHost);
        a.ab_da = zeros; a.ab_db = zeros;
        dec_gdn_gates(a, T, gates, s);
        cudaStreamSynchronize(s);
        std::vector<float> gg2((size_t) 2 * T * HV);
        cudaMemcpy(gg2.data(), gates, gg2.size() * 4, cudaMemcpyDeviceToHost);
        const bool same1 = std::memcmp(gg0.data(), gg2.data(), gg0.size() * 4) == 0;
        // FP64 reference of the gate, from the same BF16 weights, the row's input and the delta
        double w1 = 0, w2 = 0;
        bool rows_same = true;
        for (int t = 0; t < T; ++t)
            for (int h = 0; h < HV; ++h) {
                double sa_ = 0, sb_ = 0;
                for (int k = 0; k < N; ++k) {
                    sa_ += bf(wa[(size_t) h * N + k]) * x[(size_t) t * N + k];
                    sb_ += bf(wb[(size_t) h * N + k]) * x[(size_t) t * N + k];
                }
                const double vv = sa_ + ra[t][(size_t) h] + dt[(size_t) h];
                const double rg = (vv > 20.0 ? vv : std::log1p(std::exp(vv))) * sa[(size_t) h];
                const double rbeta = 1.0 / (1.0 + std::exp(-(sb_ + rb[t][(size_t) h])));
                const size_t i = (size_t) t * HV + h;
                w1 = std::max({w1, std::fabs(g1[i] - rg) / (1.0 + std::fabs(rg)), std::fabs(b1[i] - rbeta) / (1.0 + std::fabs(rbeta))});
                w2 = std::max({w2, std::fabs(gg1[i] - rg) / (1.0 + std::fabs(rg)),
                               std::fabs(gg1[(size_t) T * HV + i] - rbeta) / (1.0 + std::fabs(rbeta))});
                // a row without any adapter bit: the gate as without deltas, bit for bit
                if ((masks[t] & 0x9u) == 0 && (std::memcmp(&g1[i], &g0[i], 4) != 0 || std::memcmp(&b1[i], &b0[i], 4) != 0 ||
                                               std::memcmp(&gg1[i], &gg0[i], 4) != 0 ||
                                               std::memcmp(&gg1[(size_t) T * HV + i], &gg0[(size_t) T * HV + i], 4) != 0))
                    rows_same = false;
            }
        ok = same0 && same1 && rows_same && w1 < 2e-4 && w2 < 2e-4;
        std::printf("%s   gate kernels with a/b deltas, T %d: zero deltas = none (%d, %d), unmasked rows unchanged (%d), "
                    "gdn_ab_multi %.3g, dec_gdn_gates %.3g vs FP64\n",
                    ok ? "ok" : "FAIL", T, (int) same0, (int) same1, (int) rows_same, w1, w2);
        fails += ok ? 0 : 1;
        cudaStreamDestroy(s);
        for (void* p : {(void*) dx, (void*) ds, (void*) dm, (void*) ddt, (void*) dsa, (void*) dwa, (void*) dwb, (void*) gate,
                        (void*) beta, (void*) gate0, (void*) beta0, (void*) gates, (void*) zeros})
            cudaFree(p);
    }
    // (2) the prompt path's strided y: alpha onto columns [0, 48) and beta onto [48, 96) of 96-float rows, FP16 inputs
    for (int T : {40, 90}) {   // (the window kernels, the row kernels)
        std::vector<float> x((size_t) T * N), y((size_t) T * 2 * HV);
        std::vector<__half> xh((size_t) T * N);
        for (size_t i = 0; i < x.size(); ++i) { xh[i] = __float2half(nd(rng)); x[i] = __half2float(xh[i]); }
        for (auto& v : y) v = nd(rng);
        void *dx, *ds, *dy;
        cudaMalloc(&dx, xh.size() * 2); cudaMalloc(&dy, y.size() * 4);
        cudaMalloc(&ds, (size_t) lora_head_scratch_floats(T) * 4);
        cudaMemcpy(dx, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice);
        lora_apply(7, L, dx, nullptr, kLoraInF16, (float*) dy, T, nullptr, 0x9, (float*) ds, nullptr, false, 2 * HV);
        lora_apply(8, L, dx, nullptr, kLoraInF16, (float*) dy + HV, T, nullptr, 0x9, (float*) ds, nullptr, false, 2 * HV);
        std::vector<float> out(y.size());
        cudaMemcpy(out.data(), dy, out.size() * 4, cudaMemcpyDeviceToHost);
        double worst = 0;
        const std::vector<double> da = delta_ref(ga, 0x9, &x[0], N, HV), db = delta_ref(gb, 0x9, &x[0], N, HV);
        for (int t : {0, T / 2, T - 1}) {
            const std::vector<double> ra = delta_ref(ga, 0x9, &x[(size_t) t * N], N, HV),
                                      rb = delta_ref(gb, 0x9, &x[(size_t) t * N], N, HV);
            for (int v = 0; v < HV; ++v) {
                const double wa_ = y[(size_t) t * 2 * HV + v] + ra[(size_t) v], wb_ = y[(size_t) t * 2 * HV + HV + v] + rb[(size_t) v];
                worst = std::max({worst, std::fabs(out[(size_t) t * 2 * HV + v] - wa_) / (1.0 + std::fabs(wa_)),
                                  std::fabs(out[(size_t) t * 2 * HV + HV + v] - wb_) / (1.0 + std::fabs(wb_))});
            }
        }
        (void) da; (void) db;
        const bool ok = worst < 1e-4;
        std::printf("%s   a/b onto alpha|beta rows (ldy %d), T %d: worst relative error %.3g\n", ok ? "ok" : "FAIL", 2 * HV, T, worst);
        fails += ok ? 0 : 1;
        cudaFree(dx); cudaFree(dy); cudaFree(ds);
    }
    return fails;
}

// kind/layer's output for T fixed rows under one uniform mask, onto zeros
static std::vector<float> uniform_rows(int kind, int layer, int N, int V, int T, uint32_t uniform) {
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * N), out((size_t) T * V);
    for (auto& v : x) v = nd(rng);
    float *dx, *dy, *ds;
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&dy, out.size() * 4);
    cudaMalloc(&ds, (size_t) lora_head_scratch_floats(T) * 4);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0, out.size() * 4);
    lora_apply(kind, layer, dx, nullptr, kLoraInF32, dy, T, nullptr, uniform, ds, nullptr);
    cudaMemcpy(out.data(), dy, out.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dx); cudaFree(dy); cudaFree(ds);
    return out;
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
    // FN's shapes: in_proj_a/b of layer 6 (in 2560, out 48 value heads; a: bits 0, 3, b: bit 3 only, rank 12), the router of
    // layer 7 (out 512 expert logits; bits 0, 3)
    std::vector<LoraModuleHost> ga = {make(7, 6, 0, 16, 2560, 48, 2.0f), make(7, 6, 3, 16, 2560, 48, 0.5f)};
    std::vector<LoraModuleHost> gb = {make(8, 6, 3, 12, 2560, 48, 1.5f)};
    std::vector<LoraModuleHost> rt = {make(13, 7, 0, 16, 2560, 512, 2.0f), make(13, 7, 3, 8, 2560, 512, 1.0f)};
    // rank 256 (bit 6) beside rank 64 (bit 2) in one module: the packed rank 320 (the scratch, the down grid's columns, the up tiles)
    std::vector<LoraModuleHost> wide = {make(4, 9, 6, 256, 4096, 2048, 0.5f), make(4, 9, 2, 64, 4096, 2048, 1.5f)};
    // the same shapes 20 layers up with the adapters of `q8` at 8 bits (the module's others stay BF16), and gdn qkv all 8-bit at layer 30
    auto eight = [](std::vector<LoraModuleHost> ms, uint32_t q8, int layer) {
        for (auto& m : ms) {
            m.layer = layer;
            if ((q8 >> m.bit) & 1u) to_q8(m, m.in, m.out);
        }
        return ms;
    };
    auto qkv8 = eight(qkv, 0x8, 20), z8 = eight(z, 0x8, 20), o8 = eight(o, 0x8, 23), down8 = eight(down, 0x2, 25);
    auto k8 = eight(k, 0x2, 23), vv8 = eight(vv, 0x2, 23), ga8 = eight(ga, 0x9, 26), gb8 = eight(gb, 0x8, 26);
    auto rt8 = eight(rt, 0x9, 27), wide8 = eight(wide, 0x44, 29), qkvA = eight(qkv, 0x9, 30);
    std::vector<LoraModuleHost> all = qkv;
    for (const auto* g : {&z, &o, &down, &k, &vv, &ga, &gb, &rt, &wide, &qkv8, &z8, &o8, &down8, &k8, &vv8, &ga8, &gb8, &rt8, &wide8, &qkvA})
        all.insert(all.end(), g->begin(), g->end());
    std::string err;
    if (!lora_layer_set(all, err) || !lora_layer_replicate(0, 40, err)) { std::printf("FAIL layer setup: %s\n", err.c_str()); return 1; }
    const int gdn_kinds[] = {5, 6, 9};
    if (lora_layer_mask(0, 1) != 0x9u || lora_layer_mask(1, 4) != 0xAu || lora_kv_mask() != 0x4Fu || !lora_module_on(12, 5) ||
        lora_module_on(12, 4) || lora_kind_mask(gdn_kinds, 3, 0, 40) != 0x9u || lora_kind_mask(gdn_kinds, 3, 1, 20) != 0) {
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
    f += layer_case("pair gdn a + b, FP32 rows, per-row masks", 7, 6, kLoraInF32, 6, m6, 0, ga, rng, 8, &gb);
    f += layer_case("pair gdn a + b, 40 per-row masks", 7, 6, kLoraInF32, 40, m40.data(), 0, ga, rng, 8, &gb);
    f += layer_case("pair gdn a + b, 80 rows uniform 0x9 (row kernels)", 7, 6, kLoraInF32, 80, nullptr, 0x9, ga, rng, 8, &gb);
    f += layer_case("gdn a alone, FP16 chunk of 40, uniform 0x8", 7, 6, kLoraInF16, 40, nullptr, 0x8, ga, rng);
    f += layer_case("gdn b alone, FP16 chunk of 90, uniform 0x8", 8, 6, kLoraInF16, 90, nullptr, 0x8, gb, rng);
    f += layer_case("router, FP32 rows, per-row masks", 13, 7, kLoraInF32, 6, m6, 0, rt, rng);
    f += layer_case("router, 40 per-row masks", 13, 7, kLoraInF32, 40, m40.data(), 0, rt, rng);
    f += layer_case("router, 64 per-row masks", 13, 7, kLoraInF32, 64, m40.data(), 0, rt, rng);
    f += layer_case("router, FP16 chunk of 40, uniform 0x9", 13, 7, kLoraInF16, 40, nullptr, 0x9, rt, rng);
    f += layer_case("router, FP16 chunk of 200, uniform 0x8 (row kernels)", 13, 7, kLoraInF16, 200, nullptr, 0x8, rt, rng);
    f += layer_case("router, uniform without its bits", 13, 7, kLoraInF32, 6, nullptr, 0x2, rt, rng);
    const uint32_t mw[6] = {0x0, 0x40, 0x4, 0x44, 0x1, 0x40};
    std::vector<uint32_t> mw40(64);
    for (int t = 0; t < 64; ++t) mw40[(size_t) t] = ((t % 3) == 0 ? 0x40u : 0u) | ((t % 4) == 1 ? 0x4u : 0u) | ((t % 5) == 0 ? 0x1u : 0u);
    f += layer_case("rank 256 + 64 o_proj, FP32 rows, per-row masks", 4, 9, kLoraInF32, 6, mw, 0, wide, rng);
    f += layer_case("rank 256 + 64 o_proj, 40 per-row masks", 4, 9, kLoraInF32, 40, mw40.data(), 0, wide, rng);
    f += layer_case("rank 256 + 64 o_proj, FP16 chunk of 40, uniform 0x44", 4, 9, kLoraInF16, 40, nullptr, 0x44, wide, rng);
    f += layer_case("rank 256 + 64 o_proj, FP16 chunk of 90 (row kernels), uniform 0x40", 4, 9, kLoraInF16, 90, nullptr, 0x40, wide, rng);
    f += ab_cases(ga, gb, m6, m40.data(), rng);
    f += layer_case("8-bit beside BF16: gdn qkv, FP32 rows, per-row masks", 5, 20, kLoraInF32, 6, m6, 0, qkv8, rng);
    f += layer_case("8-bit beside BF16: gdn qkv, FP16 chunk of 40, uniform 0x9", 5, 20, kLoraInF16, 40, nullptr, 0x9, qkv8, rng);
    f += layer_case("8-bit beside BF16: gdn qkv, FP16 chunk of 80 (row kernels)", 5, 20, kLoraInF16, 80, nullptr, 0x9, qkv8, rng);
    f += layer_case("8-bit o_proj, FP32 rows, 40 per-row masks", 4, 23, kLoraInF32, 40, m40.data(), 0, o8, rng);
    f += layer_case("8-bit o_proj, FP32 rows, 64 per-row masks", 4, 23, kLoraInF32, 64, m40.data(), 0, o8, rng);
    f += layer_case("8-bit shared down, swiglu rows", 12, 25, kLoraInSwiglu, 6, m6, 0, down8, rng);
    f += layer_case("8-bit pair gdn qkv + z (rank 12), FP32 rows", 5, 20, kLoraInF32, 6, m6, 0, qkv8, rng, 6, &z8);
    f += layer_case("8-bit beside BF16: pair k + v, 40 per-row masks", 2, 23, kLoraInF32, 40, m40.data(), 0, k8, rng, 3, &vv8);
    f += layer_case("8-bit pair gdn a + b, 40 per-row masks", 7, 26, kLoraInF32, 40, m40.data(), 0, ga8, rng, 8, &gb8);
    f += layer_case("8-bit pair gdn a + b, 80 rows uniform 0x9 (row kernels)", 7, 26, kLoraInF32, 80, nullptr, 0x9, ga8, rng, 8, &gb8);
    f += layer_case("8-bit gdn b alone, FP16 chunk of 90, uniform 0x8", 8, 26, kLoraInF16, 90, nullptr, 0x8, gb8, rng);
    f += layer_case("8-bit router (ranks 16, 8), 64 per-row masks", 13, 27, kLoraInF32, 64, m40.data(), 0, rt8, rng);
    f += layer_case("8-bit router, FP16 chunk of 200, uniform 0x8 (row kernels)", 13, 27, kLoraInF16, 200, nullptr, 0x8, rt8, rng);
    f += layer_case("8-bit rank 256 + 64 o_proj, 40 per-row masks", 4, 29, kLoraInF32, 40, mw40.data(), 0, wide8, rng);
    f += layer_case("8-bit rank 256 + 64 o_proj, FP16 chunk of 90 (row kernels), uniform 0x40", 4, 29, kLoraInF16, 90, nullptr, 0x40, wide8, rng);
    f += layer_case("8-bit gdn qkv, both adapters, FP32 rows, per-row masks", 5, 30, kLoraInF32, 6, m6, 0, qkvA, rng);
    f += layer_case("8-bit gdn qkv, both adapters, FP16 chunk of 90 (row kernels)", 5, 30, kLoraInF16, 90, nullptr, 0x9, qkvA, rng);
    f += ab_cases(ga8, gb8, m6, m40.data(), rng);
    for (int T : {6, 80}) {   // (the BF16 adapter of a module with an 8-bit one: the bits of the all-BF16 module)
        const auto a = uniform_rows(5, 0, 2048, 8192, T, 0x1), b = uniform_rows(5, 20, 2048, 8192, T, 0x1);
        const bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        std::printf("%s   BF16 adapter beside an 8-bit one, T %d: bit-identical to the all-BF16 module\n", same ? "ok" : "FAIL", T);
        f += same ? 0 : 1;
    }
    return f;
}


// ---- the pool (`--lora-lazy`): run as `lora_head_parity --pool`, its own process (the pool is chosen before any adapter is set).
// load -> apply -> unload -> reload -> apply is bit-identical; a captured graph survives the unload and the reload (the tables' addresses
// never change); a hot ADD changes the layouts (the old adapters' rows stay bit-identical, the new one is exact, a graph captured again
// matches the eager launch); a forgotten bit is reused by another adapter; rows whose masks lack a bit never touch its (unmapped) tables.
namespace {
struct PoolRun {
    int N, V, T;
    std::vector<float> x, y;
    float *dx = nullptr, *dy = nullptr, *ds = nullptr;
    uint32_t* dm = nullptr;
    PoolRun(int n, int v, int t, uint32_t seed, const std::vector<uint32_t>& masks) : N(n), V(v), T(t) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        x.resize((size_t) T * N);
        y.resize((size_t) T * V);
        for (auto& e : x) e = nd(rng);
        for (auto& e : y) e = nd(rng);
        cudaMalloc(&dx, x.size() * 4);
        cudaMalloc(&dy, y.size() * 4);
        cudaMalloc(&ds, (size_t) std::max(lora_scratch_floats(T), lora_head_scratch_floats(T)) * 4);
        cudaMalloc(&dm, (size_t) T * 4);
        cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dm, masks.data(), (size_t) T * 4, cudaMemcpyHostToDevice);
    }
    ~PoolRun() { cudaFree(dx); cudaFree(dy); cudaFree(ds); cudaFree(dm); }
    void reset() { cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice); }
    std::vector<float> out() {
        std::vector<float> o(y.size());
        cudaMemcpy(o.data(), dy, o.size() * 4, cudaMemcpyDeviceToHost);
        return o;
    }
    std::vector<float> eager(int kind, int layer) {
        reset();
        lora_apply(kind, layer, dx, nullptr, kLoraInF32, dy, T, dm, 0, ds, nullptr);
        cudaDeviceSynchronize();
        return out();
    }
    cudaGraphExec_t capture(int kind, int layer) {
        cudaStream_t st;
        cudaStreamCreate(&st);
        cudaGraph_t gr;
        cudaGraphExec_t ex = nullptr;
        cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
        lora_apply(kind, layer, dx, nullptr, kLoraInF32, dy, T, dm, 0, ds, st);
        cudaStreamEndCapture(st, &gr);
        cudaGraphInstantiate(&ex, gr, 0);
        cudaGraphDestroy(gr);
        cudaStreamDestroy(st);
        return ex;
    }
    std::vector<float> replay(cudaGraphExec_t ex) {
        reset();
        cudaGraphLaunch(ex, nullptr);
        cudaDeviceSynchronize();
        return out();
    }
};
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}
}  // namespace

static int pool_cases() {
    std::mt19937 rng(23);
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
    const int N = 2048, V = 3072, HV = 4096;
    std::string err;
    int f = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%s   pool: %s\n", ok ? "ok" : "FAIL", what);
        f += ok ? 0 : 1;
    };
    lora_pool_enable(256, 48);
    std::vector<LoraModuleHost> qkv = {make(5, 0, 0, 32, N, V, 2.0f), make(5, 0, 3, 16, N, V, 0.5f)};
    std::vector<LoraModuleHost> all = qkv;
    all.push_back(make(4, 3, 0, 16, 4096, N, 1.0f));
    LoraHeadHost hd;
    hd.bit = 0; hd.rank = 16; hd.scale = 1.5f;
    hd.a.resize((size_t) 16 * N);
    hd.b.resize((size_t) HV * 16);
    for (auto& x : hd.a) x = to_bf16(0.02f * nd(rng));
    for (auto& x : hd.b) x = to_bf16(nd(rng));
    if (!lora_head_set({hd}, N, HV, err) || !lora_layer_set(all, err)) { std::printf("FAIL pool setup: %s\n", err.c_str()); return 1; }
    lora_pool_boot(0);
    lora_pool_seal();
    int dev = 0;
    cudaGetDevice(&dev);
    if (!lora_head_replicate(N, HV, err) || !lora_layer_replicate(0, 40, err)) { std::printf("FAIL pool replicate: %s\n", err.c_str()); return 1; }
    auto mapped = [&](int bit) {
        uint64_t m = 0;
        for (const auto& d : lora_pool_devices(bit)) m += d.mapped;
        return m;
    };
    check(!lora_pool_devices(0).empty() && lora_pool_devices(0)[0].bytes > 0 && mapped(0) == 0 && mapped(3) == 0, "nothing is backed after the start (bytes known, 0 mapped)");
    check(lora_pool_map(0, dev, err) && lora_pool_map(3, dev, err) && mapped(0) > 0 && mapped(3) > 0, "load bits 0 and 3");
    const std::vector<uint32_t> masks = {0x0, 0x1, 0x8, 0x9, 0x2, 0x1};
    const int T = 6;
    f += layer_case("pooled gdn qkv vs FP64, per-row masks", 5, 0, kLoraInF32, T, masks.data(), 0, qkv, rng);
    PoolRun run(N, V, T, 5, masks);
    const std::vector<float> first = run.eager(5, 0);
    cudaGraphExec_t ex = run.capture(5, 0);
    check(same_bits(run.replay(ex), first), "a captured graph replays the eager result");
    std::string e2;
    check(lora_pool_unmap(0, dev, e2) && mapped(0) == 0, "unload bit 0 (VRAM back)");
    // (bit 3 rows only: nothing reads bit 0's tables)
    PoolRun only3(N, V, T, 6, {0x8, 0x8, 0x0, 0x8, 0x0, 0x8});
    check(cudaDeviceSynchronize() == cudaSuccess && same_bits(only3.eager(5, 0), only3.eager(5, 0)) && cudaGetLastError() == cudaSuccess,
          "rows without bit 0 run with its tables unmapped (no fault)");
    check(lora_pool_map(0, dev, err) && mapped(0) > 0, "reload bit 0");
    check(same_bits(run.eager(5, 0), first), "load -> apply -> unload -> reload -> apply: bit-identical");
    check(same_bits(run.replay(ex), first), "the graph captured before the unload still replays it after the reload (fixed addresses)");
    // the head's tables (bit 0) come and go the same way
    {
        PoolRun h(N, HV, T, 9, masks);
        const auto apply = [&](PoolRun& r) {
            r.reset();
            lora_head_apply(r.dy, r.dx, T, r.dm, r.ds, nullptr);
            cudaDeviceSynchronize();
            return r.out();
        };
        const std::vector<float> a = apply(h);
        PoolRun no0(N, HV, T, 10, {0x8, 0x2, 0x0, 0x8, 0x2, 0x0});   // (rows without bit 0)
        check(lora_pool_unmap(0, dev, err) && mapped(0) == 0, "unload bit 0 (layers and head)");
        const std::vector<float> n1 = apply(no0);
        check(cudaGetLastError() == cudaSuccess && same_bits(n1, no0.y), "head rows without bit 0 stay as they were with its tables unmapped");
        check(lora_pool_map(0, dev, err), "reload bit 0 (layers and head)");
        check(same_bits(apply(h), a), "head: load -> apply -> unload -> reload -> apply: bit-identical");
    }
    // hot ADD: a new adapter with a module in the same projection (the layouts change)
    std::vector<LoraModuleHost> add = {make(5, 0, 5, 24, N, V, 1.25f)};
    std::vector<LoraModuleHost> add_copy = add;
    bool changed = false;
    check(lora_pool_add(add, 5, err, changed) && changed, "ADD bit 5 (a module in layer 0's qkv: the layout changes)");
    check(lora_pool_map(5, dev, err), "load bit 5");
    std::vector<LoraModuleHost> three = qkv;
    three.push_back(add_copy[0]);
    const std::vector<uint32_t> masks5 = {0x0, 0x1, 0x20, 0x29, 0x2, 0x21};
    f += layer_case("after ADD, gdn qkv of three adapters vs FP64", 5, 0, kLoraInF32, T, masks5.data(), 0, three, rng);
    check(same_bits(run.eager(5, 0), first), "after ADD the old adapters' rows are bit-identical");
    cudaGraphExec_t ex2 = run.capture(5, 0);
    PoolRun r5(N, V, T, 5, masks5);
    check(same_bits(r5.replay(r5.capture(5, 0)), r5.eager(5, 0)), "a graph captured after the ADD matches the eager launch (bit 5 rows included)");
    cudaGraphExecDestroy(ex);
    cudaGraphExecDestroy(ex2);
    // retire bit 3 and give the bit to another adapter
    lora_pool_unmap(3, dev, err);
    lora_pool_forget(3);
    std::vector<LoraModuleHost> re = {make(5, 0, 3, 8, N, V, 3.0f)};
    std::vector<LoraModuleHost> re_copy = re;
    check(lora_pool_add(re, 3, err, changed) && changed && lora_pool_map(3, dev, err), "bit 3 reused by another adapter");
    std::vector<LoraModuleHost> reuse = {qkv[0], re_copy[0], add_copy[0]};
    f += layer_case("after the bit's reuse, gdn qkv vs FP64", 5, 0, kLoraInF32, T, masks5.data(), 0, reuse, rng);
    // an 8-bit adapter (a layer and a head module) beside them
    {
        std::vector<LoraModuleHost> q = {make(5, 0, 7, 16, N, V, 1.5f), make(0, -1, 7, 24, N, HV, 1.0f)};
        for (auto& m : q) to_q8(m, m.in, m.out);
        check(lora_pool_add(q, 7, err, changed) && changed && lora_pool_map(7, dev, err) && mapped(7) > 0, "ADD and load an 8-bit adapter (bit 7)");
        const std::vector<uint32_t> masks7 = {0x0, 0x80, 0x1, 0x81, 0xA0, 0x88};
        std::vector<LoraModuleHost> four = reuse, heads = {make(0, -1, 0, 16, N, HV, 1.5f), q[1]};
        four.push_back(q[0]);
        heads[0].a = hd.a;
        heads[0].b = hd.b;
        f += layer_case("pooled 8-bit beside BF16, gdn qkv vs FP64", 5, 0, kLoraInF32, T, masks7.data(), 0, four, rng);
        f += layer_case("pooled 8-bit head beside BF16 vs FP64", 0, -1, kLoraInF32, T, masks7.data(), 0, heads, rng);
        PoolRun r7(N, V, T, 7, masks7);
        const std::vector<float> a7 = r7.eager(5, 0);
        check(lora_pool_unmap(7, dev, err) && mapped(7) == 0 && lora_pool_map(7, dev, err) && same_bits(r7.eager(5, 0), a7),
              "the 8-bit adapter: unload -> reload -> apply is bit-identical");
        lora_pool_unmap(7, dev, err);
    }
    // a module on a layer no device runs
    check(!lora_pool_add({make(2, 40, 8, 8, N, 512, 1.0f)}, 8, err, changed) && !changed, "ADD of a module on a layer no device runs is refused, nothing changes");
    for (uint32_t b : {0u, 3u, 5u}) lora_pool_unmap((int) b, dev, err);
    check(cudaDeviceSynchronize() == cudaSuccess, "all unloaded");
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
    if (argc > 1 && std::strcmp(argv[1], "--pool") == 0) return pool_cases() == 0 ? 0 : 1;
    const int N = 2048, V = 50021, T = 11, NA = 5;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<LoraHeadHost> ad(NA);
    // (256: styletune's lm_head variant, the widest rank; bits 9 and 12 are 8-bit, 29 x 50021 leaving B unaligned before its scales)
    const int bits[NA] = {0, 3, 6, 9, 12}, ranks[NA] = {29, 16, 256, 29, 16};
    const float scales[NA] = {1.0f, 2.5f, 0.75f, 1.5f, 2.0f};
    for (int i = 0; i < NA; ++i) {
        ad[i].bit = bits[i];
        ad[i].rank = ranks[i];
        ad[i].scale = scales[i];
        ad[i].a.resize((size_t) ranks[i] * N);
        ad[i].b.resize((size_t) V * ranks[i]);
        for (auto& x : ad[i].a) x = to_bf16(0.02f * nd(rng));
        for (auto& x : ad[i].b) x = to_bf16(nd(rng));
    }
    for (int i = 3; i < NA; ++i) to_q8(ad[(size_t) i], N, V);
    std::string err;
    const std::vector<LoraHeadHost> host = ad;
    if (!lora_head_set(ad, N, V, err) || !lora_head_replicate(N, V, err)) {
        std::printf("FAIL setup: %s\n", err.c_str());
        return 1;
    }
    if (lora_head_mask() != 0x1249u) { std::printf("FAIL mask\n"); return 1; }
    const uint32_t masks[T] = {0x0, 0x1, 0x8, 0x9, 0x2 /* a bit with no head module */, 0x1, 0x40, 0x49, 0x200, 0x1000, 0x1201};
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
        for (int i = 0; i < NA; ++i) {
            if (!((masks[t] >> host[i].bit) & 1u)) continue;
            std::vector<double> u((size_t) host[i].rank);
            for (int j = 0; j < host[i].rank; ++j) {
                double s = 0;
                for (int k = 0; k < N; ++k) s += av(host[i], N, j, k) * h[(size_t) t * N + k];
                u[(size_t) j] = s * host[i].scale;
            }
            for (int v = 0; v < V; ++v) {
                double s = 0;
                for (int j = 0; j < host[i].rank; ++j) s += bv(host[i], N, V, v, j) * u[(size_t) j];
                ref[(size_t) v] += s;
            }
        }
        const bool none = (masks[t] & 0x1249u) == 0;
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
    // Per-slot adapter weights (q4n-lorawt): slot 0 = bit 0 x1.5, bit 3 off (0.0), bit 6 x1; slot 1 = bit 0 x0.7,
    // bit 3 x2.0, bit 6 x1.  Rows alternate slots; changing the table rows needs no new launch/capture.
    basalt::model::LoraWeights w0, w1;
    w0.w[0] = 1.5f; w0.w[3] = 0.0f;
    w1.w[0] = 0.7f; w1.w[3] = 2.0f;
    const bool wset = lora_weight_set(0, w0.w.data()) && lora_weight_set(1, w1.w.data());
    std::vector<uint32_t> slots(T);
    for (int t = 0; t < T; ++t) slots[(size_t) t] = (uint32_t) (t & 1);
    uint32_t* dslots = nullptr;
    cudaMalloc(&dslots, slots.size() * 4);
    cudaMemcpy(dslots, slots.data(), slots.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dl, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
    lora_head_apply(dl, dh, T, dm, ds, nullptr, dslots);
    std::vector<float> wout(logits.size());
    const bool wcopy = cudaMemcpy(wout.data(), dl, wout.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
    double wworst = 0.0;
    for (int t = 0; t < T && wset && wcopy; ++t) {
        const basalt::model::LoraWeights& lw = slots[(size_t) t] == 0 ? w0 : w1;
        std::vector<double> ref(logits.begin() + (size_t) t * V, logits.begin() + (size_t) (t + 1) * V);
        for (int i = 0; i < NA; ++i) {
            if (!((masks[t] >> host[i].bit) & 1u)) continue;
            const double w = (double) lw.w[(size_t) host[i].bit];
            if (w == 0.0) continue;   // weight 0: adapter off
            std::vector<double> u((size_t) host[i].rank);
            for (int j = 0; j < host[i].rank; ++j) {
                double s = 0;
                for (int k = 0; k < N; ++k) s += av(host[i], N, j, k) * h[(size_t) t * N + k];
                u[(size_t) j] = s * host[i].scale * w;
            }
            for (int v = 0; v < V; ++v) {
                double s = 0;
                for (int j = 0; j < host[i].rank; ++j) s += bv(host[i], N, V, v, j) * u[(size_t) j];
                ref[(size_t) v] += s;
            }
        }
        for (int v = 0; v < V; ++v) {
            const float got = wout[(size_t) t * V + v];
            const double e = std::fabs(got - ref[(size_t) v]) / (1.0 + std::fabs(ref[(size_t) v]));
            wworst = std::max(wworst, e);
        }
    }
    const bool wok = wset && wcopy && wworst < 1e-4;
    std::printf("%s   per-slot weights (1.5/0.0, mixed slots) vs FP64: worst relative error %.3g (tolerance 1e-4)\n",
                wok ? "ok" : "FAIL", wworst);
    cudaFree(dslots);
    const int lf = layer_modules();
    return failures == 0 && close && wok && lf == 0 ? 0 : 1;
}

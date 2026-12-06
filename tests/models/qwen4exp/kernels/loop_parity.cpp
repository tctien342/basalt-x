// tests/models/qwen4exp/kernels/loop_parity.cpp - the Looped-Qwen4 loop ops (loop.hpp) against an FP64 host reference: a
// synthetic `.bsltloop` (random weights of realistic scale) uploaded through loop_upload, then the entry (every pass),
// every mixer (every pass) and LoopCD on random states of T = 1, 2, 3, 8, 64 and 300 rows, in the pending form (bo != null)
// and the flushed one (bo null), R in place, bo zeroed afterwards (GPU, synthetic, no model); T = 600 (two slabs) against
// the same rows in two calls, bitwise; the B2+ pullback (split max) on random pending states at T = 1, 3, 8 with HanaLLM's
// coefficients and with zeros against the FP64 reference (<= 1e-6), c = 0 equal to the flush bitwise.  The reference rounds the low-rank input, intermediate and result to bf16 as MLX
// does; entry and mixer are checked stage by stage (run_lr_case) because a bf16 rounding that differs between the FP32
// kernel and the FP64 reference flips a whole element.
//   loop_parity                       synthetic cases
//   loop_parity --fixture FIX ENGINE  the fixture tools/looped/loop_ref.py writes for the engine file ENGINE
//   loop_parity --bench               microseconds per op at T = 1, 2, 8
#include "basalt/models/qwen4exp/kernels/loop.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int HC = 4, N = 2048, H = HC * N, RK = 128;
constexpr double kEps = 1e-6, kTol = 1e-4;
const uint32_t kMixLayers[4] = {15, 19, 23, 27};

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
float from_bf16(uint16_t v) {
    const uint32_t u = (uint32_t) v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
double rbf(double x) { return from_bf16(to_bf16((float) x)); }

// ---- the loop weights: random, in the engine file's layout ----
struct Mixer {
    std::vector<float> norm, gamma, opd;
    std::vector<uint16_t> a, b;
};
struct Weights {
    int passes = 3;
    float omega = 0.15f;
    std::vector<float> norm_s, norm_a, gs, gm;
    std::vector<uint16_t> ea, eb;
    Mixer mix[4];
};

Weights make_weights(int passes, float omega, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> sg(-1.0f, 1.0f), op(0.5f, 1.5f);
    Weights w;
    w.passes = passes;
    w.omega = omega;
    auto norms = [&](std::vector<float>& v) {
        v.resize(H);
        for (auto& x : v) x = 1.0f + 0.1f * nd(rng);
    };
    auto mat = [&](std::vector<uint16_t>& v, size_t n) {
        v.resize(n);
        for (auto& x : v) x = to_bf16(0.02f * nd(rng));
    };
    auto gates = [&](std::vector<float>& v, bool one) {
        v.resize((size_t) (passes - 1) * H);
        for (auto& x : v) x = one ? op(rng) : sg(rng);
    };
    norms(w.norm_s);
    norms(w.norm_a);
    mat(w.ea, (size_t) 2 * H * RK);
    mat(w.eb, (size_t) RK * H);
    gates(w.gs, false);
    gates(w.gm, false);
    for (auto& m : w.mix) {
        norms(m.norm);
        mat(m.a, (size_t) H * RK);
        mat(m.b, (size_t) RK * H);
        gates(m.gamma, false);
        gates(m.opd, true);
    }
    return w;
}

std::vector<uint8_t> serialize(const Weights& w) {
    std::vector<uint8_t> b;
    auto put = [&](const void* p, size_t n) { b.insert(b.end(), (const uint8_t*) p, (const uint8_t*) p + n); };
    auto pad = [&] { b.resize((b.size() + 63) / 64 * 64, 0); };
    put("BSLTLOOP", 8);
    const uint32_t h[9] = {1, (uint32_t) w.passes, 12, 28, HC, N, RK, RK, 4};
    put(h, sizeof h);
    put(kMixLayers, sizeof kMixLayers);
    const uint32_t tail[4] = {0, 0, 0, 0};
    put(&w.omega, 4);
    put(tail, 12);
    auto f = [&](const std::vector<float>& v) { pad(); put(v.data(), v.size() * 4); };
    auto u = [&](const std::vector<uint16_t>& v) { pad(); put(v.data(), v.size() * 2); };
    f(w.norm_s); f(w.norm_a); u(w.ea); u(w.eb); f(w.gs); f(w.gm);
    for (const auto& m : w.mix) { f(m.norm); u(m.a); u(m.b); f(m.gamma); f(m.opd); }
    const uint64_t total = b.size() + 8;
    put(&total, 8);
    return b;
}

// ---- the FP64 reference ----
using Vec = std::vector<double>;

double rms(const double* v) {
    double s = 0;
    for (int i = 0; i < N; ++i) s += v[i] * v[i];
    return std::sqrt(s / N + kEps);
}
// the true state of a pending write [T][H]; bo null: R
Vec flush_ref(const float* R, const float* bo, const float* inj, int T) {
    Vec o((size_t) T * H);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < HC; ++c) {
            const double g = bo ? 2.0 / (1.0 + std::exp(-(double) inj[t * HC + c] / 4.0)) : 0.0;
            for (int i = 0; i < N; ++i)
                o[(size_t) t * H + c * N + i] = R[(size_t) t * H + c * N + i] + (bo ? bo[(size_t) t * N + i] * g : 0.0);
        }
    return o;
}
Vec norm_ref(const Vec& s, const std::vector<float>& w, int T) {   // per stream: s / rms(s) * w
    Vec o(s.size());
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < HC; ++c) {
            const double* v = &s[(size_t) t * H + c * N];
            const double r = rms(v);
            for (int i = 0; i < N; ++i) o[(size_t) t * H + c * N + i] = v[i] / r * w[c * N + i];
        }
    return o;
}
Vec rms_match_ref(const Vec& src, const Vec& ref, int T) {
    Vec o(src.size());
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < HC; ++c) {
            const size_t at = (size_t) t * H + c * N;
            const double f = rms(&ref[at]) / rms(&src[at]);
            for (int i = 0; i < N; ++i) o[at + i] = src[at + i] * f;
        }
    return o;
}
// z = bf16(x) @ A, FP64 and unrounded; x [T][K], A [K][128]
Vec down_ref(const Vec& x, const std::vector<uint16_t>& A, int K, int T) {
    std::vector<double> Ad(A.size());
    for (size_t i = 0; i < A.size(); ++i) Ad[i] = from_bf16(A[i]);
    Vec z((size_t) T * RK);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            const double u = rbf(x[(size_t) t * K + k]);
            for (int j = 0; j < RK; ++j) z[(size_t) t * RK + j] += u * Ad[(size_t) k * RK + j];
        }
    return z;
}
// zr @ B, FP64 and unrounded; zr [T][128] (already rounded to bf16), B [128][H]
Vec up_ref(const Vec& zr, const std::vector<uint16_t>& B, int T) {
    std::vector<double> Bd(B.size());
    for (size_t i = 0; i < B.size(); ++i) Bd[i] = from_bf16(B[i]);
    Vec o((size_t) T * H);
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < RK; ++j) {
            const double zj = zr[(size_t) t * RK + j];
            double* d = &o[(size_t) t * H];
            for (int v = 0; v < H; ++v) d[v] += zj * Bd[(size_t) j * H + v];
        }
    return o;
}
Vec rounded(Vec v) {
    for (auto& x : v) x = rbf(x);
    return v;
}
// (bf16(x) @ A) @ B with the intermediate and the result rounded to bf16 as MLX; z kept unrounded for the diagnostics
struct Low {
    Vec z;       // [T][128] unrounded
    Vec delta;   // [T][H] rounded
};
Low lowrank_ref(const Vec& x, const std::vector<uint16_t>& A, const std::vector<uint16_t>& B, int K, int T) {
    Low l;
    l.z = down_ref(x, A, K, T);
    l.delta = rounded(up_ref(rounded(l.z), B, T));
    return l;
}
// the entry's and a mixer's low-rank deltas (pass independent)
Low entry_delta(const Weights& w, const Vec& anchor, const Vec& s, int T) {
    const Vec ns = norm_ref(s, w.norm_s, T), na = norm_ref(anchor, w.norm_a, T);
    Vec cat((size_t) T * 2 * H);
    for (int t = 0; t < T; ++t) {
        std::copy(ns.begin() + (size_t) t * H, ns.begin() + (size_t) (t + 1) * H, cat.begin() + (size_t) t * 2 * H);
        std::copy(na.begin() + (size_t) t * H, na.begin() + (size_t) (t + 1) * H, cat.begin() + (size_t) t * 2 * H + H);
    }
    return lowrank_ref(cat, w.ea, w.eb, 2 * H, T);
}
Vec entry_ref(const Weights& w, int p, const Vec& anchor, const Vec& s, const Vec& delta, int T) {
    const Vec ns = norm_ref(s, w.norm_s, T), sh = rms_match_ref(ns, anchor, T), dm = rms_match_ref(delta, anchor, T);
    Vec o(anchor.size());
    for (int t = 0; t < T; ++t)
        for (int v = 0; v < H; ++v) {
            const size_t e = (size_t) t * H + v, g = (size_t) (p - 1) * H + v;
            o[e] = anchor[e] + w.gs[g] * (sh[e] - anchor[e]) + w.gm[g] * dm[e];
        }
    return o;
}
Low mixer_delta(const Mixer& m, const Vec& s, int T) { return lowrank_ref(norm_ref(s, m.norm, T), m.a, m.b, H, T); }
Vec mixer_ref(const Mixer& m, int p, const Vec& x, const Vec& delta, int T) {
    const Vec dm = rms_match_ref(delta, x, T);
    Vec o(x.size());
    for (int t = 0; t < T; ++t)
        for (int v = 0; v < H; ++v) {
            const size_t e = (size_t) t * H + v, g = (size_t) (p - 1) * H + v;
            o[e] = m.opd[g] * x[e] + m.gamma[g] * dm[e];
        }
    return o;
}
Vec cd_ref(const Vec& res, const Vec& s0, double omega, int T) {
    Vec v(res.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = res[i] + omega * (res[i] - s0[i]);
    return rms_match_ref(v, res, T);
}

// the worst per-(row, stream) relative L2 error of got against ref
double worst_err(const float* got, const double* ref, int T) {
    double worst = 0;
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < HC; ++c) {
            double d = 0, n = 0;
            for (int i = 0; i < N; ++i) {
                const size_t e = (size_t) t * H + c * N + i;
                d += (got[e] - ref[e]) * (got[e] - ref[e]);
                n += ref[e] * ref[e];
            }
            worst = std::max(worst, std::sqrt(d / std::max(n, 1e-300)));
        }
    return worst;
}

// ---- device buffers ----
template <class V>
float* upload(const V& v) {
    float* d = nullptr;
    cudaMalloc(&d, v.size() * 4);
    cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice);
    return d;
}
std::vector<float> download(const float* d, size_t n) {
    std::vector<float> h(n);
    cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost);
    return h;
}
std::vector<float> to_f32(const Vec& v) { return std::vector<float>(v.begin(), v.end()); }

struct Report {
    int failures = 0;
    // the flip diagnostic's summary (entry / mixer cases): end-to-end error against the FP64 reference, by whether any bf16
    // rounding of z or delta differs between the GPU and the reference
    int n_flip = 0, n_clean = 0;
    double flip_e2e = 0, flip_chain = 0, clean_e2e = 0;
    void check(const char* what, int T, bool pending, double err, bool bo_zero) {
        const bool ok = err <= kTol && bo_zero && std::isfinite(err);
        std::printf("%s   T=%-3d %-8s %-22s worst relative L2 error %.3g%s\n", ok ? "ok  " : "FAIL", T,
                    pending ? "pending" : "flushed", what, err, bo_zero ? "" : "  (bo not zeroed)");
        failures += ok ? 0 : 1;
    }
};

// one op case: R (state in), bo/inj (null/ignored for the flushed form), the op, then R is compared with ref, bo with 0
template <class Op>
void run_case(Report& rep, const char* what, int T, const std::vector<float>& R, const std::vector<float>& bo,
              const std::vector<float>& inj, bool pending, const Vec& ref, Op op) {
    float* dR = upload(R);
    float* dbo = pending ? upload(bo) : nullptr;
    float* dinj = upload(inj);
    cudaDeviceSynchronize();
    op(dR, dbo, dinj);
    const cudaError_t st = cudaDeviceSynchronize();
    if (st != cudaSuccess) {
        std::printf("FAIL   T=%d %s: %s\n", T, what, cudaGetErrorString(st));
        ++rep.failures;
        return;
    }
    const std::vector<float> got = download(dR, (size_t) T * H);
    bool bo_zero = true;
    if (pending) {
        for (float v : download(dbo, (size_t) T * N)) bo_zero = bo_zero && v == 0.0f;
        cudaFree(dbo);
    }
    rep.check(what, T, pending, worst_err(got.data(), ref.data(), T), bo_zero);
    cudaFree(dR);
    cudaFree(dinj);
}

// the scratch layout of one slab (loop.cu: zp [rows][32][128], then delta [rows][H]); T <= 512 here
size_t scratch_delta_off(int T) { return ((size_t) T * 32 * RK * 4 + 255) / 256 * 256; }

// worst per-row relative L2 error of got against ref, both [T][width]
double row_err(const Vec& got, const Vec& ref, int T, int width) {
    double worst = 0;
    for (int t = 0; t < T; ++t) {
        double d = 0, n = 0;
        for (int i = 0; i < width; ++i) {
            const size_t e = (size_t) t * width + i;
            d += (got[e] - ref[e]) * (got[e] - ref[e]);
            n += ref[e] * ref[e];
        }
        worst = std::max(worst, std::sqrt(d / std::max(n, 1e-300)));
    }
    return worst;
}

// An entry / mixer case with the stages checked separately (the low-rank product rounds z and delta to bf16, and an FP32
// accumulation that lands on the other side of a rounding boundary than the FP64 reference flips one element by a whole
// bf16 step: end to end that can exceed 1e-4 with gates of magnitude ~1, and is not a kernel error).  From the scratch the
// op leaves behind (the down partials and delta):
//   down     unrounded z (sum of the GPU's partials) against FP64 z, per row relative L2          <= 1e-4
//   up       the GPU's delta against the FP64 product of the GPU's own rounded z: every element within half a bf16 step
//            (+ 1e-6 of the stream rms) of the unrounded value, i.e. correctly rounded up to FP32 accumulation
//   combine  R against the reference combine of the GPU's own delta                              <= 1e-4
//   end to end against the full FP64 reference: required <= 1e-4 only when no z / delta element rounds differently
//            (flips == 0); otherwise reported next to the same error with the GPU's z and delta (informational).
template <class Op, class Comb>
void run_lr_case(Report& rep, const char* what, int T, int nchunk, const std::vector<float>& R, const std::vector<float>& bo,
                 const std::vector<float>& inj, bool pending, const Vec& ref_full, const Low& low,
                 const std::vector<uint16_t>& B, void* scratch, Comb combine, Op op) {
    float* dR = upload(R);
    float* dbo = pending ? upload(bo) : nullptr;
    float* dinj = upload(inj);
    cudaDeviceSynchronize();
    op(dR, dbo, dinj);
    const cudaError_t st = cudaDeviceSynchronize();
    if (st != cudaSuccess) {
        std::printf("FAIL   T=%d %s: %s\n", T, what, cudaGetErrorString(st));
        ++rep.failures;
        return;
    }
    const std::vector<float> got = download(dR, (size_t) T * H);
    bool bo_zero = true;
    if (pending) {
        for (float v : download(dbo, (size_t) T * N)) bo_zero = bo_zero && v == 0.0f;
        cudaFree(dbo);
    }
    cudaFree(dR);
    cudaFree(dinj);
    const std::vector<float> zp = download((const float*) scratch, (size_t) T * nchunk * RK);
    const std::vector<float> dg = download((const float*) ((const uint8_t*) scratch + scratch_delta_off(T)), (size_t) T * H);
    // the GPU's z: loop_up sums chunks g, g + 4, ... per group g in order, then the four groups left to right
    Vec zu((size_t) T * RK), zr((size_t) T * RK);
    int zflips = 0;
    for (int t = 0; t < T; ++t)
        for (int j = 0; j < RK; ++j) {
            float g4[4] = {0, 0, 0, 0};
            for (int g = 0; g < 4; ++g)
                for (int ch = g; ch < nchunk; ch += 4) g4[g] += zp[((size_t) t * nchunk + ch) * RK + j];
            const float z = ((g4[0] + g4[1]) + g4[2]) + g4[3];
            zu[(size_t) t * RK + j] = z;
            zr[(size_t) t * RK + j] = rbf(z);
            if (zr[(size_t) t * RK + j] != rbf(low.z[(size_t) t * RK + j])) ++zflips;
        }
    const double e_down = row_err(zu, low.z, T, RK);
    const Vec du = up_ref(zr, B, T);
    int dflips = 0;
    double viol = 0;
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < HC; ++c) {
            const double rs = rms(&du[(size_t) t * H + c * N]);
            for (int i = 0; i < N; ++i) {
                const size_t e = (size_t) t * H + c * N + i;
                if ((double) dg[e] != rbf(du[e])) ++dflips;
                int ex = 0;
                std::frexp(std::fabs(du[e]), &ex);
                const double bound = (du[e] == 0.0 ? 0.0 : std::ldexp(1.0, ex - 9)) + 1e-6 * rs;
                viol = std::max(viol, std::fabs(dg[e] - du[e]) / bound);
            }
        }
    const Vec dgd(dg.begin(), dg.end());
    const double e_comb = worst_err(got.data(), combine(dgd).data(), T);
    const double e_chain = worst_err(got.data(), combine(rounded(du)).data(), T);
    const double e_full = worst_err(got.data(), ref_full.data(), T);
    const bool flips = zflips + dflips > 0;
    const bool ok = e_down <= kTol && viol <= 1.0 && e_comb <= kTol && bo_zero && (flips || e_full <= kTol) &&
                    std::isfinite(e_full + e_comb + e_down + viol);
    std::printf("%s   T=%-3d %-8s %-18s down %.2g  up %.2f ulp/2  combine %.2g | flips z %d delta %d | end to end %.2g (GPU z/delta: %.2g)%s\n",
                ok ? "ok  " : "FAIL", T, pending ? "pending" : "flushed", what, e_down, viol, e_comb, zflips, dflips, e_full,
                e_chain, bo_zero ? "" : "  (bo not zeroed)");
    rep.failures += ok ? 0 : 1;
    if (flips) {
        ++rep.n_flip;
        rep.flip_e2e = std::max(rep.flip_e2e, e_full);
        rep.flip_chain = std::max(rep.flip_chain, e_chain);
    } else {
        ++rep.n_clean;
        rep.clean_e2e = std::max(rep.clean_e2e, e_full);
    }
}

// loop ops over slabs: T = 600 (512 + 88 rows) must be bitwise what the two calls on their own rows give
int slab_check(const LoopDev& dev, std::mt19937& rng) {
    constexpr int T = 600, T0 = 512;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rnd = [&](size_t n, float s) {
        std::vector<float> v(n);
        for (auto& x : v) x = s * nd(rng);
        return v;
    };
    const std::vector<float> R = rnd((size_t) T * H, 0.5f), bo = rnd((size_t) T * N, 0.5f), inj = rnd((size_t) T * HC, 1.0f);
    float* d_anchor = upload(rnd((size_t) T * H, 1.0f));
    float* d_sprev = upload(rnd((size_t) T * H, 1.0f));
    float* d_s0 = upload(rnd((size_t) T * H, 1.0f));
    void* scratch = nullptr;
    cudaMalloc(&scratch, loop_scratch_bytes(T));
    int failures = 0;
    for (int which = 0; which < 3; ++which) {
        std::vector<float> outR[2], outS[2], outB[2];
        for (int split = 0; split < 2; ++split) {
            float* dR = upload(R);
            float* dbo = upload(bo);
            float* dinj = upload(inj);
            float* ds = nullptr;
            cudaMalloc(&ds, (size_t) T * H * 4);
            cudaMemset(ds, 0, (size_t) T * H * 4);
            auto call = [&](int t0, int n) {
                const size_t r = (size_t) t0 * H;
                if (which == 0)
                    loop_entry(dR + r, dbo + (size_t) t0 * N, dinj + (size_t) t0 * HC, d_anchor + r, ds + r, 1, n, dev, scratch, nullptr);
                else if (which == 1)
                    loop_mixer(dR + r, dbo + (size_t) t0 * N, dinj + (size_t) t0 * HC, d_sprev + r, 0, 1, n, dev, scratch, nullptr);
                else
                    loop_cd(dR + r, dbo + (size_t) t0 * N, dinj + (size_t) t0 * HC, d_s0 + r, n, dev, scratch, nullptr);
            };
            if (split) { call(0, T0); call(T0, T - T0); }
            else call(0, T);
            cudaDeviceSynchronize();
            outR[split] = download(dR, (size_t) T * H);
            outS[split] = download(ds, (size_t) T * H);
            outB[split] = download(dbo, (size_t) T * N);
            cudaFree(dR); cudaFree(dbo); cudaFree(dinj); cudaFree(ds);
        }
        const bool same = outR[0] == outR[1] && outS[0] == outS[1] && outB[0] == outB[1];
        std::printf("%s   T=%d in one call == 512 + 88 rows in two (bitwise): %s\n", same ? "ok  " : "FAIL", T,
                    which == 0 ? "entry" : which == 1 ? "mixer 0" : "loop_cd");
        failures += same ? 0 : 1;
    }
    cudaFree(d_anchor); cudaFree(d_sprev); cudaFree(d_s0); cudaFree(scratch);
    return failures;
}

// the B2+ pullback R <- (1 + c) * res - c * s0 per stream: FP32 elementwise against FP64 (tolerance 1e-6), bo zeroed; c = 0 is
// exactly the flush (pending and flushed forms)
int pullback_check(const LoopDev& dev, std::mt19937& rng) {
    constexpr double kPullTol = 1e-6;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rnd = [&](size_t n, float s) {
        std::vector<float> v(n);
        for (auto& x : v) x = s * nd(rng);
        return v;
    };
    const float hana[4] = {-0.380894f, -0.435584f, -0.400372f, -0.216942f}, zero[4] = {0, 0, 0, 0};
    int failures = 0;
    for (const int T : {1, 3, 8}) {
        const std::vector<float> R = rnd((size_t) T * H, 0.5f), bo = rnd((size_t) T * N, 0.5f), inj = rnd((size_t) T * HC, 1.0f);
        const std::vector<float> s0 = rnd((size_t) T * H, 1.0f);
        const Vec res = flush_ref(R.data(), bo.data(), inj.data(), T);
        float* d_s0 = upload(s0);
        float* dinj = upload(inj);
        float* d_flush = nullptr;
        cudaMalloc(&d_flush, (size_t) T * H * 4);
        for (const bool pend : {true, false}) {
            const std::vector<float> in = pend ? R : to_f32(res);   // (flushed form: the state itself)
            for (const float* c : {hana, zero}) {
                Vec ref((size_t) T * H);
                for (int t = 0; t < T; ++t)
                    for (int s = 0; s < HC; ++s)
                        for (int i = 0; i < N; ++i) {
                            const size_t e = (size_t) t * H + s * N + i;
                            ref[e] = (1.0 + c[s]) * res[e] - (double) c[s] * s0[e];
                        }
                float* dR = upload(in);
                float* dbo = pend ? upload(bo) : nullptr;
                loop_pullback(dR, dbo, dinj, d_s0, c, T, dev, nullptr);
                const cudaError_t st = cudaDeviceSynchronize();
                if (st != cudaSuccess) {
                    std::printf("FAIL   T=%d pullback: %s\n", T, cudaGetErrorString(st));
                    return failures + 1;
                }
                const std::vector<float> got = download(dR, (size_t) T * H);
                bool bo_zero = true;
                if (pend) {
                    for (float v : download(dbo, (size_t) T * N)) bo_zero = bo_zero && v == 0.0f;
                    cudaFree(dbo);
                }
                const double err = worst_err(got.data(), ref.data(), T);
                bool ok = err <= kPullTol && bo_zero && std::isfinite(err);
                std::printf("%s   T=%-3d %-8s pullback c=%-7s worst relative L2 error %.3g%s\n", ok ? "ok  " : "FAIL", T,
                            pend ? "pending" : "flushed", c == hana ? "hana" : "0", err, bo_zero ? "" : "  (bo not zeroed)");
                failures += ok ? 0 : 1;
                if (c == zero) {   // c = 0: exactly flush(R, bo, inj)
                    float* dF = upload(in);
                    float* dFb = pend ? upload(bo) : nullptr;
                    loop_flush(dF, dFb, dinj, d_flush, T, dev, nullptr);
                    cudaDeviceSynchronize();
                    const bool same = got == download(d_flush, (size_t) T * H);
                    std::printf("%s   T=%-3d %-8s pullback c=0 == flush (bitwise)\n", same ? "ok  " : "FAIL", T, pend ? "pending" : "flushed");
                    failures += same ? 0 : 1;
                    cudaFree(dF);
                    if (dFb) cudaFree(dFb);
                }
                cudaFree(dR);
            }
        }
        cudaFree(d_s0); cudaFree(dinj); cudaFree(d_flush);
    }
    return failures;
}

int synthetic() {
    std::mt19937 rng(20261205);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Report rep;
    for (const int passes : {3, 2}) {
        const Weights w = make_weights(passes, passes == 3 ? 0.15f : 0.20f, rng);
        const std::vector<uint8_t> file = serialize(w);
        LoopDev dev;
        std::string err;
        if (!loop_upload(file.data(), file.size(), dev, err)) {
            std::printf("FAIL   upload (passes %d): %s\n", passes, err.c_str());
            return 1;
        }
        std::printf("== passes %d, omega %g ==\n", passes, dev.omega);
        std::vector<uint8_t> bad = file;
        bad[bad.size() - 1] ^= 1;
        LoopDev junk;
        if (loop_upload(bad.data(), bad.size(), junk, err)) {
            std::printf("FAIL   a corrupted size check was accepted\n");
            ++rep.failures;
        }
        for (const int T : passes == 3 ? std::vector<int>{1, 2, 3, 8, 64, 300} : std::vector<int>{1, 8, 64}) {
            auto rnd = [&](size_t n, float s) {
                std::vector<float> v(n);
                for (auto& x : v) x = s * nd(rng);
                return v;
            };
            void* scratch = nullptr;
            cudaMalloc(&scratch, loop_scratch_bytes(T));
            // pending states: the in-flight x, the res of LoopCD; flushed: anchor, s_prev, s0
            const std::vector<float> xR = rnd((size_t) T * H, 0.5f), xbo = rnd((size_t) T * N, 0.5f), xinj = rnd((size_t) T * HC, 1.0f);
            const std::vector<float> sR = rnd((size_t) T * H, 0.5f), sbo = rnd((size_t) T * N, 0.5f), sinj = rnd((size_t) T * HC, 1.0f);
            const std::vector<float> anchor = rnd((size_t) T * H, 1.0f), s_prev = rnd((size_t) T * H, 1.0f), s0 = rnd((size_t) T * H, 1.0f);
            const Vec xt = flush_ref(xR.data(), xbo.data(), xinj.data(), T);
            const Vec st = flush_ref(sR.data(), sbo.data(), sinj.data(), T);
            const std::vector<float> xtf = to_f32(xt), stf = to_f32(st);
            const Vec anc(anchor.begin(), anchor.end()), sp(s_prev.begin(), s_prev.end()), s0d(s0.begin(), s0.end());
            float* d_anchor = upload(anchor);
            float* d_sprev = upload(s_prev);
            float* d_s0 = upload(s0);
            float* d_out = nullptr;
            cudaMalloc(&d_out, (size_t) T * H * 4);

            // flush
            for (const bool pend : {true, false}) {
                float* dR = upload(pend ? xR : xtf);
                float* dbo = pend ? upload(xbo) : nullptr;
                float* dinj = upload(xinj);
                loop_flush(dR, dbo, dinj, d_out, T, dev, nullptr);
                cudaDeviceSynchronize();
                const std::vector<float> got = download(d_out, (size_t) T * H);
                rep.check("flush", T, pend, worst_err(got.data(), xt.data(), T), true);
                cudaFree(dR);
                if (dbo) cudaFree(dbo);
                cudaFree(dinj);
            }
            // entry: s_prev arrives pending (sR, sbo, sinj) or flushed (stf)
            const Low le = entry_delta(w, anc, st, T);
            for (int p = 1; p < passes; ++p)
                for (const bool pend : {true, false}) {
                    const Vec ref = entry_ref(w, p, anc, st, le.delta, T);
                    char name[32];
                    std::snprintf(name, sizeof name, "entry p%d", p);
                    cudaMemset(d_out, 0, (size_t) T * H * 4);
                    run_lr_case(rep, name, T, 2 * H / 512, pend ? sR : stf, sbo, sinj, pend, ref, le, w.eb, scratch,
                                [&](const Vec& d) { return entry_ref(w, p, anc, st, d, T); },
                                [&](float* R, float* bo, float* inj) {
                                    loop_entry(R, bo, inj, d_anchor, d_out, p, T, dev, scratch, nullptr);
                                });
                    cudaDeviceSynchronize();
                    const std::vector<float> sout = download(d_out, (size_t) T * H);
                    rep.check("entry s_prev out", T, pend, worst_err(sout.data(), st.data(), T), true);
                }
            // mixers: x pending or flushed, s_prev flushed
            for (int m = 0; m < 4; ++m) {
                const Low lm = mixer_delta(w.mix[m], sp, T);
                for (int p = 1; p < passes; ++p)
                    for (const bool pend : {true, false}) {
                        const Vec ref = mixer_ref(w.mix[m], p, xt, lm.delta, T);
                        char name[32];
                        std::snprintf(name, sizeof name, "mixer %d (L%u) p%d", m, kMixLayers[m], p);
                        run_lr_case(rep, name, T, H / 512, pend ? xR : xtf, xbo, xinj, pend, ref, lm, w.mix[m].b, scratch,
                                    [&](const Vec& d) { return mixer_ref(w.mix[m], p, xt, d, T); },
                                    [&](float* R, float* bo, float* inj) {
                                        loop_mixer(R, bo, inj, d_sprev, m, p, T, dev, scratch, nullptr);
                                    });
                    }
            }
            // LoopCD: res pending or flushed, s0 flushed
            for (const bool pend : {true, false})
                run_case(rep, "loop_cd", T, pend ? sR : stf, sbo, sinj, pend, cd_ref(st, s0d, dev.omega, T),
                         [&](float* R, float* bo, float* inj) { loop_cd(R, bo, inj, d_s0, T, dev, scratch, nullptr); });
            cudaFree(d_anchor); cudaFree(d_sprev); cudaFree(d_s0); cudaFree(d_out); cudaFree(scratch);
        }
        if (passes == 3) rep.failures += slab_check(dev, rng);
        if (passes == 3) rep.failures += pullback_check(dev, rng);
        loop_free(dev);
    }
    std::printf("flip diagnostic: %d cases with a z/delta rounding that differs from FP64: worst end to end %.2g, worst with the\n"
                "GPU's own z and delta %.2g; %d cases without: worst end to end %.2g\n",
                rep.n_flip, rep.flip_e2e, rep.flip_chain, rep.n_clean, rep.clean_e2e);
    std::printf("%s   %d failing checks (tolerance %g)\n", rep.failures == 0 ? "ok  " : "FAIL", rep.failures, kTol);
    return rep.failures == 0 ? 0 : 1;
}

// ---- the fixture of tools/looped/loop_ref.py ----
struct Cursor {
    std::vector<uint8_t> b;
    size_t at = 0;
    bool ok = true;
    uint32_t u32() {
        uint32_t v = 0;
        if (at + 4 > b.size()) { ok = false; return 0; }
        std::memcpy(&v, &b[at], 4);
        at += 4;
        return v;
    }
    std::vector<float> f32(size_t n) {
        std::vector<float> v(n);
        if (at + n * 4 > b.size()) { ok = false; return v; }
        std::memcpy(v.data(), &b[at], n * 4);
        at += n * 4;
        return v;
    }
};
std::vector<uint8_t> read_file(const char* path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

int fixture(const char* fix_path, const char* engine_path) {
    const std::vector<uint8_t> eng = read_file(engine_path);
    LoopDev dev;
    std::string err;
    if (!loop_upload(eng.data(), eng.size(), dev, err)) {
        std::printf("FAIL   engine file: %s\n", err.c_str());
        return 1;
    }
    Cursor cur;
    cur.b = read_file(fix_path);
    if (cur.b.size() < 52 || std::memcmp(cur.b.data(), "BSLTLFIX", 8) != 0) {
        std::printf("FAIL   %s is not a loop fixture\n", fix_path);
        return 1;
    }
    cur.at = 8;
    const uint32_t version = cur.u32(), passes = cur.u32(), cases = cur.u32();
    cur.at += 32;   // the engine file's sha256 (not checked here)
    if (version != 1 || (int) passes != dev.passes) {
        std::printf("FAIL   fixture version %u passes %u against an engine file of %d passes\n", version, passes, dev.passes);
        return 1;
    }
    Report rep;
    for (uint32_t cs = 0; cs < cases && cur.ok; ++cs) {
        const int T = (int) cur.u32();
        struct In { std::vector<float> R, bo, inj; } in[8];   // anchor, s_prev, s0, res, x15, x19, x23, x27
        for (auto& x : in) {
            x.R = cur.f32((size_t) T * H);
            x.bo = cur.f32((size_t) T * N);
            x.inj = cur.f32((size_t) T * HC);
        }
        std::vector<std::vector<float>> ent, mix;
        for (uint32_t p = 1; p < passes; ++p) ent.push_back(cur.f32((size_t) T * H));
        for (uint32_t p = 1; p < passes; ++p)
            for (int m = 0; m < 4; ++m) mix.push_back(cur.f32((size_t) T * H));
        const std::vector<float> cd = cur.f32((size_t) T * H);
        if (!cur.ok) break;
        auto flushed = [&](const In& x) { return to_f32(flush_ref(x.R.data(), x.bo.data(), x.inj.data(), T)); };
        const std::vector<float> anchor = flushed(in[0]), s_prev = flushed(in[1]), s0 = flushed(in[2]);
        float* d_anchor = upload(anchor);
        float* d_sprev = upload(s_prev);
        float* d_s0 = upload(s0);
        float* d_out = nullptr;
        cudaMalloc(&d_out, (size_t) T * H * 4);
        void* scratch = nullptr;
        cudaMalloc(&scratch, loop_scratch_bytes(T));
        auto ref_of = [](const std::vector<float>& v) { return Vec(v.begin(), v.end()); };
        for (uint32_t p = 1; p < passes; ++p) {
            char name[32];
            std::snprintf(name, sizeof name, "fixture entry p%u", p);
            run_case(rep, name, T, in[1].R, in[1].bo, in[1].inj, true, ref_of(ent[p - 1]),
                     [&](float* R, float* bo, float* inj) { loop_entry(R, bo, inj, d_anchor, d_out, (int) p, T, dev, scratch, nullptr); });
            for (int m = 0; m < 4; ++m) {
                std::snprintf(name, sizeof name, "fixture mixer L%u p%u", kMixLayers[m], p);
                const In& x = in[4 + m];
                run_case(rep, name, T, x.R, x.bo, x.inj, true, ref_of(mix[(p - 1) * 4 + m]),
                         [&](float* R, float* bo, float* inj) { loop_mixer(R, bo, inj, d_sprev, m, (int) p, T, dev, scratch, nullptr); });
            }
        }
        run_case(rep, "fixture loop_cd", T, in[3].R, in[3].bo, in[3].inj, true, ref_of(cd),
                 [&](float* R, float* bo, float* inj) { loop_cd(R, bo, inj, d_s0, T, dev, scratch, nullptr); });
        cudaFree(d_anchor); cudaFree(d_sprev); cudaFree(d_s0); cudaFree(d_out); cudaFree(scratch);
    }
    if (!cur.ok) {
        std::printf("FAIL   fixture truncated\n");
        return 1;
    }
    loop_free(dev);
    std::printf("%s   fixture: %d failing checks (tolerance %g)\n", rep.failures == 0 ? "ok  " : "FAIL", rep.failures, kTol);
    return rep.failures == 0 ? 0 : 1;
}

// ---- --bench: microseconds per op (CUDA events over 200 calls) ----
int bench() {
    std::mt19937 rng(5);
    const Weights w = make_weights(3, 0.15f, rng);
    const std::vector<uint8_t> file = serialize(w);
    LoopDev dev;
    std::string err;
    if (!loop_upload(file.data(), file.size(), dev, err)) {
        std::printf("FAIL   bench setup: %s\n", err.c_str());
        return 1;
    }
    const int Tmax = 8;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        return v;
    };
    float* R = upload(rnd((size_t) Tmax * H));
    float* bo = upload(rnd((size_t) Tmax * N));
    float* inj = upload(rnd((size_t) Tmax * HC));
    float* anchor = upload(rnd((size_t) Tmax * H));
    float* sp = upload(rnd((size_t) Tmax * H));
    float* out = nullptr;
    cudaMalloc(&out, (size_t) Tmax * H * 4);
    void* scratch = nullptr;
    cudaMalloc(&scratch, loop_scratch_bytes(Tmax));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (const int T : {1, 2, 8}) {
        std::printf("T %d:", T);
        auto time = [&](const char* name, auto call) {
            for (int i = 0; i < 20; ++i) call();
            cudaEventRecord(e0);
            for (int i = 0; i < 200; ++i) call();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  %s %.1f", name, ms * 1000.0f / 200);
        };
        time("entry", [&] { loop_entry(R, bo, inj, anchor, out, 1, T, dev, scratch, nullptr); });
        time("mixer", [&] { loop_mixer(R, bo, inj, sp, 0, 1, T, dev, scratch, nullptr); });
        time("cd", [&] { loop_cd(R, bo, inj, sp, T, dev, scratch, nullptr); });
        time("flush", [&] { loop_flush(R, bo, inj, out, T, dev, nullptr); });
        std::printf(" us\n");
    }
    loop_free(dev);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    try {
        if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return bench();
        if (argc > 3 && std::strcmp(argv[1], "--fixture") == 0) return fixture(argv[2], argv[3]);
        if (argc > 1) {
            std::printf("usage: loop_parity [--bench | --fixture FIXTURE ENGINE_FILE]\n");
            return 2;
        }
        return synthetic();
    } catch (const std::exception& e) {
        std::printf("FAIL   %s\n", e.what());
        return 1;
    }
}

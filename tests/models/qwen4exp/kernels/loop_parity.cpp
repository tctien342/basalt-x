// tests/models/qwen4exp/kernels/loop_parity.cpp - the Looped-Qwen4 loop ops (loop.hpp) against an FP64 host reference: a
// synthetic `.bsltloop` (random weights of realistic scale) uploaded through loop_upload, then the entry (every pass),
// every mixer (every pass) and LoopCD on random states of T = 1, 2, 3, 8, 64 and 300 rows, in the pending form (bo != null)
// and the flushed one (bo null), R in place, bo zeroed afterwards (GPU, synthetic, no model); T = 600 (two slabs) against
// the same rows in two calls, bitwise.  The reference rounds the low-rank input, intermediate and result to bf16 as MLX
// does; entry and mixer are checked stage by stage (run_lr_case) because a bf16 rounding that differs between the FP32
// kernel and the FP64 reference flips a whole element.
//
// Semantics 2 (Looped FN v3: n 2560, 16 mixers, FP32 math on bf16 weights, no rms_match): the entry, the batched mixer deltas
// (loop_mix_deltas) and every mixer's apply (loop_mix_apply) against an FP64 reference on the same bf16 weights at T = 1, 2, 8,
// 70 (two slabs of the 8-row path) and 300 (the GEMM path), relative L2 per (row, stream) <= 1e-5; T = 1 against the rows of T = 8 (bitwise); the GEMM path
// (100, 130, 300, 512, 4096 rows) against 32-row calls of the 8-row-tile path (<= 1e-5) and loop_mix_delta against loop_mix_deltas
// (bitwise); apply with gamma 0, opd 1 is the identity (flush).
//
// loop_exit (Adaptive-Looped-Qwen4: per-row exit select by the hc syndrome, semantics 1 with omega 0; loop_exit_setup): exit modes 1
// (select, the vllm thresholds and others) and 2 (measure), 2 and 3 passes, pending and flushed R, T = 1, 3, 8, 64, 600 rows.  Each
// row of s0 / s1 is built with a chosen syndrome (streams sharing a common part) so that the picks s0, s1 and the last pass all
// occur, kept 1e-3 from the thresholds and 10% of a bin from a bin edge so FP32 and the FP64 reference agree on every pick and
// bin.  R must equal the picked state (<= 1e-6), bo is zeroed, and the syndrome histogram (both sources) equals the FP64 bins.
//   loop_parity                       the synthetic cases of both semantics and loop_exit
//   loop_parity --v1 | --v2           the synthetic cases of one semantics
//   loop_parity --exit                the loop_exit cases only (see below)
//   loop_parity --fixture FIX ENGINE  the fixture tools/looped/loop_ref.py writes for the (version 1) engine file ENGINE
//   loop_parity --fixture-v2 FIX ENGINE   the same for a version 2 engine file and a BSLTLFIX version 2 fixture
//   loop_parity --bench               microseconds per op at T = 1, 2, 8 (--bench-v2: semantics 2)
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
#include <stdexcept>
#include <string>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int HC = 4, N = 2048, H = HC * N, RK = 128;
constexpr int N2 = 2560, H2 = HC * N2, MIX2 = 16;   // semantics 2
constexpr double kEps = 1e-6, kTol = 1e-4, kTol2 = 1e-5;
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
    int sem = 1;   // 1: n 2048, 4 mixers (file version 1); 2: n 2560, 16 mixers (file version 2)
    int passes = 3;
    bool every = false;   // semantics 2: the gates of every depth 2 .. passes
    float omega = 0.15f;
    std::vector<float> norm_s, norm_a, gs, gm;
    std::vector<uint16_t> ea, eb;
    std::vector<Mixer> mix;
};

Weights make_weights(int passes, float omega, std::mt19937& rng, int sem = 1, bool every = false) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> sg(-1.0f, 1.0f), op(0.5f, 1.5f);
    Weights w;
    w.sem = sem;
    w.passes = passes;
    w.omega = omega;
    w.every = every;
    const int h = sem == 1 ? H : H2;
    w.mix.resize(sem == 1 ? 4 : MIX2);
    auto norms = [&](std::vector<float>& v) {
        v.resize(h);
        for (auto& x : v) x = 1.0f + 0.1f * nd(rng);
    };
    auto mat = [&](std::vector<uint16_t>& v, size_t n) {
        v.resize(n);
        for (auto& x : v) x = to_bf16(0.02f * nd(rng));
    };
    auto gates = [&](std::vector<float>& v, bool one) {
        v.resize((size_t) (every ? passes * (passes - 1) / 2 : passes - 1) * h);
        for (auto& x : v) x = one ? op(rng) : sg(rng);
    };
    norms(w.norm_s);
    norms(w.norm_a);
    mat(w.ea, (size_t) 2 * h * RK);
    mat(w.eb, (size_t) RK * h);
    gates(w.gs, false);
    gates(w.gm, false);
    for (auto& m : w.mix) {
        norms(m.norm);
        mat(m.a, (size_t) h * RK);
        mat(m.b, (size_t) RK * h);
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
    const bool v2 = w.sem == 2;
    const uint32_t h[9] = {v2 ? 2u : 1u, (uint32_t) w.passes, v2 ? 16u : 12u, v2 ? 32u : 28u, HC, (uint32_t) (v2 ? N2 : N), RK, RK,
                           (uint32_t) w.mix.size()};
    put(h, sizeof h);
    uint32_t layers[MIX2];
    for (uint32_t m = 0; m < w.mix.size(); ++m) layers[m] = v2 ? 16 + m : kMixLayers[m];
    put(layers, w.mix.size() * 4);
    const uint32_t tail[3] = {v2 ? 2u : 0u, w.every ? 1u : 0u, 0};   // reserved[0] = semantics, reserved[1]: every depth's gates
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

double rms(const double* v, int n = N) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += v[i] * v[i];
    return std::sqrt(s / n + kEps);
}
// the true state of a pending write [T][H]; bo null: R
Vec flush_ref(const float* R, const float* bo, const float* inj, int T, int n = N) {
    const size_t h = (size_t) HC * n;
    Vec o((size_t) T * h);
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < HC; ++c) {
            const double g = bo ? 2.0 / (1.0 + std::exp(-(double) inj[t * HC + c] / 4.0)) : 0.0;
            for (int i = 0; i < n; ++i)
                o[(size_t) t * h + c * n + i] = R[(size_t) t * h + c * n + i] + (bo ? bo[(size_t) t * n + i] * g : 0.0);
        }
    return o;
}
Vec norm_ref(const Vec& s, const std::vector<float>& w, int T, int n = N) {   // per stream: s / rms(s) * w
    const size_t h = (size_t) HC * n;
    Vec o(s.size());
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < HC; ++c) {
            const double* v = &s[(size_t) t * h + c * n];
            const double r = rms(v, n);
            for (int i = 0; i < n; ++i) o[(size_t) t * h + c * n + i] = v[i] / r * w[c * n + i];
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
double worst_err(const float* got, const double* ref, int T, int width = N) {
    double worst = 0;
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < HC; ++c) {
            double d = 0, n = 0;
            for (int i = 0; i < width; ++i) {
                const size_t e = ((size_t) t * HC + c) * width + i;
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
    double tol = kTol;
    bool quiet = false;   // print failing checks only (the totals below still count)
    int n_checks = 0;
    double worst_seen = 0;
    void check(const char* what, int T, bool pending, double err, bool bo_zero) {
        const bool ok = err <= tol && bo_zero && std::isfinite(err);
        ++n_checks;
        worst_seen = std::max(worst_seen, err);
        if (!ok || !quiet)
        std::printf("%s   T=%-3d %-8s %-22s worst relative L2 error %.3g%s\n", ok ? "ok  " : "FAIL", T,
                    pending ? "pending" : "flushed", what, err, bo_zero ? "" : "  (bo not zeroed)");
        failures += ok ? 0 : 1;
    }
};

// one op case: R (state in), bo/inj (null/ignored for the flushed form), the op, then R is compared with ref, bo with 0
template <class Op>
void run_case(Report& rep, const char* what, int T, const std::vector<float>& R, const std::vector<float>& bo,
              const std::vector<float>& inj, bool pending, const Vec& ref, Op op, int n = N) {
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
    const std::vector<float> got = download(dR, (size_t) T * HC * n);
    bool bo_zero = true;
    if (pending) {
        for (float v : download(dbo, (size_t) T * n)) bo_zero = bo_zero && v == 0.0f;
        cudaFree(dbo);
    }
    rep.check(what, T, pending, worst_err(got.data(), ref.data(), T, n), bo_zero);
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
        loop_free(dev);
    }
    std::printf("flip diagnostic: %d cases with a z/delta rounding that differs from FP64: worst end to end %.2g, worst with the\n"
                "GPU's own z and delta %.2g; %d cases without: worst end to end %.2g\n",
                rep.n_flip, rep.flip_e2e, rep.flip_chain, rep.n_clean, rep.clean_e2e);
    std::printf("%s   %d failing checks (tolerance %g)\n", rep.failures == 0 ? "ok  " : "FAIL", rep.failures, kTol);
    return rep.failures == 0 ? 0 : 1;
}

// ---- semantics 2 (Looped FN v3): FP64 reference on the same bf16 weights, no rounding of activations ----
// (x @ A) @ B, x [T][K], A [K][128], B [128][H2]
Vec lowrank2_ref(const Vec& x, const std::vector<uint16_t>& A, const std::vector<uint16_t>& B, int K, int T) {
    std::vector<double> Ad(A.size()), Bd(B.size());
    for (size_t i = 0; i < A.size(); ++i) Ad[i] = from_bf16(A[i]);
    for (size_t i = 0; i < B.size(); ++i) Bd[i] = from_bf16(B[i]);
    Vec z((size_t) T * RK), o((size_t) T * H2);
    for (int t = 0; t < T; ++t) {
        double* zt = &z[(size_t) t * RK];
        for (int k = 0; k < K; ++k) {
            const double u = x[(size_t) t * K + k];
            const double* a = &Ad[(size_t) k * RK];
            for (int j = 0; j < RK; ++j) zt[j] += u * a[j];
        }
        double* d = &o[(size_t) t * H2];
        for (int j = 0; j < RK; ++j) {
            const double* b = &Bd[(size_t) j * H2];
            for (int v = 0; v < H2; ++v) d[v] += zt[j] * b[v];
        }
    }
    return o;
}
Vec entry2_delta(const Weights& w, const Vec& anchor, const Vec& s, int T) {
    const Vec ns = norm_ref(s, w.norm_s, T, N2), na = norm_ref(anchor, w.norm_a, T, N2);
    Vec cat((size_t) T * 2 * H2);
    for (int t = 0; t < T; ++t) {
        std::copy(ns.begin() + (size_t) t * H2, ns.begin() + (size_t) (t + 1) * H2, cat.begin() + (size_t) t * 2 * H2);
        std::copy(na.begin() + (size_t) t * H2, na.begin() + (size_t) (t + 1) * H2, cat.begin() + (size_t) t * 2 * H2 + H2);
    }
    return lowrank2_ref(cat, w.ea, w.eb, 2 * H2, T);
}
// out = anchor + gs * (ns * rms(anchor) - anchor) + gm * delta
Vec entry2_ref(const Weights& w, int p, const Vec& anchor, const Vec& s, const Vec& delta, int T) {
    const Vec ns = norm_ref(s, w.norm_s, T, N2);
    Vec o(anchor.size());
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < HC; ++c) {
            const double ra = rms(&anchor[(size_t) t * H2 + c * N2], N2);
            for (int i = 0; i < N2; ++i) {
                const size_t v = (size_t) c * N2 + i, e = (size_t) t * H2 + v, g = (size_t) (p - 1) * H2 + v;
                o[e] = anchor[e] + w.gs[g] * (ns[e] * ra - anchor[e]) + w.gm[g] * delta[e];
            }
        }
    return o;
}
Vec mix2_delta(const Mixer& m, const Vec& mprev, int T) { return lowrank2_ref(norm_ref(mprev, m.norm, T, N2), m.a, m.b, H2, T); }
Vec mix2_ref(const Mixer& m, int p, const Vec& x, const Vec& delta, int T) {
    Vec o(x.size());
    for (int t = 0; t < T; ++t)
        for (int v = 0; v < H2; ++v) {
            const size_t e = (size_t) t * H2 + v, g = (size_t) (p - 1) * H2 + v;
            o[e] = m.opd[g] * x[e] + m.gamma[g] * delta[e];
        }
    return o;
}

// ---- device runs from host arrays (the row-independence and slab checks compare their bits) ----
struct EntryOut {
    std::vector<float> R, s, bo;
};
EntryOut run_entry2(const LoopDev& dev, int p, int T, const float* R, const float* bo, const float* inj, const float* anchor) {
    auto up = [](const float* h, size_t n) {
        float* d = nullptr;
        cudaMalloc(&d, n * 4);
        cudaMemcpy(d, h, n * 4, cudaMemcpyHostToDevice);
        return d;
    };
    float *dR = up(R, (size_t) T * H2), *dbo = up(bo, (size_t) T * N2), *dinj = up(inj, (size_t) T * HC);
    float* da = up(anchor, (size_t) T * H2);
    float* ds = nullptr;
    cudaMalloc(&ds, (size_t) T * H2 * 4);
    void* scratch = nullptr;
    cudaMalloc(&scratch, loop_scratch_bytes(T, dev));
    loop_entry(dR, dbo, dinj, da, ds, p, T, dev, scratch, nullptr);
    cudaDeviceSynchronize();
    EntryOut o{download(dR, (size_t) T * H2), download(ds, (size_t) T * H2), download(dbo, (size_t) T * N2)};
    for (void* d : {(void*) dR, (void*) dbo, (void*) dinj, (void*) da, (void*) ds, scratch}) cudaFree(d);
    return o;
}
// deltas [n_mix][T][H2]
std::vector<float> run_deltas2(const LoopDev& dev, int T, const float* mprev) {
    float* dm = nullptr;
    cudaMalloc(&dm, (size_t) T * H2 * 4);
    cudaMemcpy(dm, mprev, (size_t) T * H2 * 4, cudaMemcpyHostToDevice);
    float* dd = nullptr;
    cudaMalloc(&dd, loop_deltas_bytes(T));
    void* scratch = nullptr;
    cudaMalloc(&scratch, loop_scratch_bytes(T, dev));
    loop_mix_deltas(dm, 1, T, dev, dd, scratch, nullptr);
    cudaDeviceSynchronize();
    std::vector<float> o = download(dd, (size_t) dev.n_mix * T * H2);
    cudaFree(dm); cudaFree(dd); cudaFree(scratch);
    return o;
}
std::vector<float> rows_of(const std::vector<float>& v, size_t t0, size_t t1, size_t width) {
    return std::vector<float>(v.begin() + t0 * width, v.begin() + t1 * width);
}

// worst per-(row, stream) relative L2 error of got against ref, both float
double worst_err_ff(const float* got, const float* ref, int T) {
    double worst = 0;
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < HC; ++c) {
            double d = 0, n = 0;
            for (int i = 0; i < N2; ++i) {
                const size_t e = ((size_t) t * HC + c) * N2 + i;
                d += ((double) got[e] - ref[e]) * ((double) got[e] - ref[e]);
                n += (double) ref[e] * ref[e];
            }
            worst = std::max(worst, std::sqrt(d / std::max(n, 1e-300)));
        }
    return worst;
}

// T rows through the GEMM path where T is at or above its threshold (entry kLoopBigTEntry, loop_mix_deltas / loop_mix_delta kLoopBigTMix) against the same rows in calls of 32 rows (the
// 8-row-tile path), relative L2 per (row, stream) <= kTol2; the single-mixer call equals the batched slice to <= kTol2 (the GEMM path splits K by the batch size, so not bitwise).
int big_vs_small(const LoopDev& dev, int T, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rnd = [&](size_t n, float sc) {
        std::vector<float> v(n);
        for (auto& x : v) x = sc * nd(rng);
        return v;
    };
    const int p = dev.passes - 1, CH = 32;
    const std::vector<float> R = rnd((size_t) T * H2, 0.5f), bo = rnd((size_t) T * N2, 0.5f), inj = rnd((size_t) T * HC, 1.0f);
    const std::vector<float> anchor = rnd((size_t) T * H2, 1.0f), mprev = rnd((size_t) T * H2, 1.0f);
    int fails = 0;
    // entry
    const EntryOut big = run_entry2(dev, p, T, R.data(), bo.data(), inj.data(), anchor.data());
    double e_R = 0, e_s = 0;
    bool bo_zero = true;
    for (const float v : big.bo) bo_zero = bo_zero && v == 0.0f;
    for (int t0 = 0; t0 < T; t0 += CH) {
        const int n = std::min(CH, T - t0);
        const EntryOut sm = run_entry2(dev, p, n, &R[(size_t) t0 * H2], &bo[(size_t) t0 * N2], &inj[(size_t) t0 * HC],
                                       &anchor[(size_t) t0 * H2]);
        e_R = std::max(e_R, worst_err_ff(&big.R[(size_t) t0 * H2], sm.R.data(), n));
        e_s = std::max(e_s, worst_err_ff(&big.s[(size_t) t0 * H2], sm.s.data(), n));
    }
    // deltas
    float *d_m = nullptr, *d_big = nullptr, *d_one = nullptr;
    void* scratch = nullptr;
    void* scratch_small = nullptr;
    if (cudaMalloc(&d_m, (size_t) T * H2 * 4) != cudaSuccess || cudaMalloc(&d_big, loop_deltas_bytes(T)) != cudaSuccess ||
        cudaMalloc(&d_one, (size_t) T * H2 * 4) != cudaSuccess || cudaMalloc(&scratch, loop_scratch_bytes(T, dev)) != cudaSuccess ||
        cudaMalloc(&scratch_small, loop_scratch_bytes(CH, dev)) != cudaSuccess) {
        std::printf("FAIL   T=%d: no device memory for the delta buffers (%zu MiB)\n", T, loop_deltas_bytes(T) >> 20);
        return 1;
    }
    cudaMemcpy(d_m, mprev.data(), (size_t) T * H2 * 4, cudaMemcpyHostToDevice);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    loop_mix_deltas(d_m, 1, T, dev, d_big, scratch, nullptr);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0;
    cudaEventElapsedTime(&ms, e0, e1);
    double e_d = 0;
    std::vector<float> small((size_t) MIX2 * CH * H2);
    float* d_small = nullptr;
    cudaMalloc(&d_small, loop_deltas_bytes(CH));
    for (int t0 = 0; t0 < T; t0 += CH) {
        const int n = std::min(CH, T - t0);
        loop_mix_deltas(d_m + (size_t) t0 * H2, 1, n, dev, d_small, scratch_small, nullptr);
        cudaMemcpy(small.data(), d_small, (size_t) MIX2 * n * H2 * 4, cudaMemcpyDeviceToHost);
        std::vector<float> got((size_t) n * H2);
        for (int m = 0; m < MIX2; ++m) {
            cudaMemcpy(got.data(), d_big + ((size_t) m * T + t0) * H2, (size_t) n * H2 * 4, cudaMemcpyDeviceToHost);
            e_d = std::max(e_d, worst_err_ff(got.data(), &small[(size_t) m * n * H2], n));
        }
    }
    double e_single = 0;
    for (const int m : {0, 7, 15}) {
        loop_mix_delta(d_m, m, 1, T, dev, d_one, scratch, nullptr);
        cudaDeviceSynchronize();
        const std::vector<float> a = download(d_one, (size_t) T * H2), b = download(d_big + (size_t) m * T * H2, (size_t) T * H2);
        e_single = std::max(e_single, worst_err_ff(a.data(), b.data(), T));
    }
    const cudaError_t st = cudaDeviceSynchronize();
    const bool ok = st == cudaSuccess && e_R <= kTol2 && e_s <= kTol2 && e_d <= kTol2 && bo_zero && e_single <= kTol2 && std::isfinite(e_R + e_s + e_d + e_single);
    std::printf("%s   T=%-4d GEMM path vs 32-row calls: entry R %.3g, s_prev_out %.3g, 16 mixer deltas %.3g (tolerance %g)%s%s; "
                "single-mixer vs batched slice %.3g; loop_mix_deltas %.2f ms%s\n",
                ok ? "ok  " : "FAIL", T, e_R, e_s, e_d, kTol2, bo_zero ? "" : ", bo not zeroed", "", e_single, ms,
                st == cudaSuccess ? "" : (std::string("  ") + cudaGetErrorString(st)).c_str());
    fails += ok ? 0 : 1;
    for (void* d : {(void*) d_m, (void*) d_big, (void*) d_one, scratch, scratch_small, (void*) d_small}) cudaFree(d);
    return fails;
}

int synthetic_v2() {
    std::mt19937 rng(20261209);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Report rep;
    rep.tol = kTol2;
    auto rnd = [&](size_t n, float s) {
        std::vector<float> v(n);
        for (auto& x : v) x = s * nd(rng);
        return v;
    };
    for (const int passes : {3, 2}) {
        const Weights w = make_weights(passes, 0.0f, rng, 2);
        const std::vector<uint8_t> file = serialize(w);
        LoopDev dev;
        std::string err;
        if (!loop_upload(file.data(), file.size(), dev, err)) {
            std::printf("FAIL   v2 upload (passes %d): %s\n", passes, err.c_str());
            return 1;
        }
        std::printf("== semantics 2, passes %d, %d mixers, n %d (file %zu MiB) ==\n", passes, dev.n_mix, dev.n, file.size() >> 20);
        if (dev.semantics != 2 || dev.n != N2 || dev.n_mix != MIX2 || dev.core_start != 16 || dev.core_end != 32 || dev.mix_layer[15] != 31) {
            std::printf("FAIL   v2 header fields\n");
            ++rep.failures;
        }
        std::vector<uint8_t> bad = file;
        bad[bad.size() - 1] ^= 1;
        LoopDev junk;
        if (loop_upload(bad.data(), bad.size(), junk, err)) {
            std::printf("FAIL   a corrupted size check was accepted\n");
            ++rep.failures;
        }
        bad = file;
        bad[8 + 36 + MIX2 * 4 + 4] = 0;   // reserved[0] (semantics) 2 -> 0
        if (loop_upload(bad.data(), bad.size(), junk, err)) {
            std::printf("FAIL   a version 2 file without semantics 2 was accepted\n");
            ++rep.failures;
        }
        for (const int T : passes == 3 ? std::vector<int>{1, 2, 8, 70, 300} : std::vector<int>{1, 8}) {
            void* scratch = nullptr;
            cudaMalloc(&scratch, loop_scratch_bytes(T, dev));
            float* d_deltas = nullptr;
            cudaMalloc(&d_deltas, loop_deltas_bytes(T));
            // pending states: the in-flight x (mixers), s_prev (entry); flushed: anchor, m_prev
            const std::vector<float> xR = rnd((size_t) T * H2, 0.5f), xbo = rnd((size_t) T * N2, 0.5f), xinj = rnd((size_t) T * HC, 1.0f);
            const std::vector<float> sR = rnd((size_t) T * H2, 0.5f), sbo = rnd((size_t) T * N2, 0.5f), sinj = rnd((size_t) T * HC, 1.0f);
            const std::vector<float> anchor = rnd((size_t) T * H2, 1.0f), m_prev = rnd((size_t) T * H2, 1.0f);
            const Vec xt = flush_ref(xR.data(), xbo.data(), xinj.data(), T, N2);
            const Vec st = flush_ref(sR.data(), sbo.data(), sinj.data(), T, N2);
            const std::vector<float> xtf = to_f32(xt), stf = to_f32(st);
            const Vec anc(anchor.begin(), anchor.end()), mp(m_prev.begin(), m_prev.end());
            float* d_anchor = upload(anchor);
            float* d_mprev = upload(m_prev);
            float* d_out = nullptr;
            cudaMalloc(&d_out, (size_t) T * H2 * 4);

            for (const bool pend : {true, false}) {
                float* dR = upload(pend ? xR : xtf);
                float* dbo = pend ? upload(xbo) : nullptr;
                float* dinj = upload(xinj);
                loop_flush(dR, dbo, dinj, d_out, T, dev, nullptr);
                cudaDeviceSynchronize();
                const std::vector<float> got = download(d_out, (size_t) T * H2);
                rep.check("flush", T, pend, worst_err(got.data(), xt.data(), T, N2), true);
                cudaFree(dR);
                if (dbo) cudaFree(dbo);
                cudaFree(dinj);
            }
            // entry: s_prev arrives pending or flushed
            const Vec ed = entry2_delta(w, anc, st, T);
            for (int p = 1; p < passes; ++p)
                for (const bool pend : {true, false}) {
                    char name[32];
                    std::snprintf(name, sizeof name, "entry p%d", p);
                    cudaMemset(d_out, 0, (size_t) T * H2 * 4);
                    run_case(rep, name, T, pend ? sR : stf, sbo, sinj, pend, entry2_ref(w, p, anc, st, ed, T),
                             [&](float* R, float* bo, float* inj) { loop_entry(R, bo, inj, d_anchor, d_out, p, T, dev, scratch, nullptr); }, N2);
                    cudaDeviceSynchronize();
                    const std::vector<float> sout = download(d_out, (size_t) T * H2);
                    rep.check("entry s_prev out", T, pend, worst_err(sout.data(), st.data(), T, N2), true);
                }
            // the 16 mixers' deltas in one batched call, then every mixer's apply
            loop_mix_deltas(d_mprev, 1, T, dev, d_deltas, scratch, nullptr);
            cudaDeviceSynchronize();
            const cudaError_t dst = cudaGetLastError();
            if (dst != cudaSuccess) {
                std::printf("FAIL   T=%d mix_deltas: %s\n", T, cudaGetErrorString(dst));
                ++rep.failures;
                return 1;
            }
            std::vector<Vec> rd(MIX2);
            double worst_delta = 0;
            for (int i = 0; i < MIX2; ++i) {
                rd[i] = mix2_delta(w.mix[i], mp, T);
                const std::vector<float> got = download(d_deltas + (size_t) i * T * H2, (size_t) T * H2);
                worst_delta = std::max(worst_delta, worst_err(got.data(), rd[i].data(), T, N2));
            }
            rep.check("mix_deltas (16 mixers)", T, false, worst_delta, true);
            for (const bool pend : {true, false}) {
                rep.quiet = true;
                rep.worst_seen = 0;
                rep.n_checks = 0;
                for (int i = 0; i < MIX2; ++i)
                    for (int p = 1; p < passes; ++p) {
                        char name[32];
                        std::snprintf(name, sizeof name, "mix %d p%d", i, p);
                        run_case(rep, name, T, pend ? xR : xtf, xbo, xinj, pend, mix2_ref(w.mix[i], p, xt, rd[i], T),
                                 [&](float* R, float* bo, float* inj) {
                                     loop_mix_apply(R, bo, inj, d_deltas + (size_t) i * T * H2, i, p, T, dev, nullptr);
                                 }, N2);
                    }
                rep.quiet = false;
                std::printf("ok     T=%-3d %-8s mix_apply: %d cases (%d mixers x %d passes), worst relative L2 error %.3g\n", T,
                            pend ? "pending" : "flushed", rep.n_checks, MIX2, passes - 1, rep.worst_seen);
            }
            cudaFree(d_anchor); cudaFree(d_mprev); cudaFree(d_out); cudaFree(d_deltas); cudaFree(scratch);

            // T = 8: every row equals the same row run alone (bitwise)
            if (T == 8) {
                bool same = true;
                const EntryOut full = run_entry2(dev, 1, T, sR.data(), sbo.data(), sinj.data(), anchor.data());
                const std::vector<float> dfull = run_deltas2(dev, T, m_prev.data());
                for (int t = 0; t < T; ++t) {
                    const EntryOut one = run_entry2(dev, 1, 1, &sR[(size_t) t * H2], &sbo[(size_t) t * N2], &sinj[(size_t) t * HC],
                                                    &anchor[(size_t) t * H2]);
                    same = same && one.R == rows_of(full.R, t, t + 1, H2) && one.s == rows_of(full.s, t, t + 1, H2) &&
                           one.bo == rows_of(full.bo, t, t + 1, N2);
                    const std::vector<float> d1 = run_deltas2(dev, 1, &m_prev[(size_t) t * H2]);
                    for (int i = 0; i < MIX2; ++i)
                        same = same && std::equal(d1.begin() + (size_t) i * H2, d1.begin() + (size_t) (i + 1) * H2,
                                                  dfull.begin() + ((size_t) i * T + t) * H2);
                }
                std::printf("%s   T=8: entry and the 16 mixer deltas of each row == the row alone at T=1 (bitwise)\n", same ? "ok  " : "FAIL");
                rep.failures += same ? 0 : 1;
            }
        }
        // the GEMM path against the 8-row path on the same rows (and FP64 at T = 300)
        if (passes == 3)
            for (const int T : {100, 130, 300, 512, 4096}) rep.failures += big_vs_small(dev, T, rng);
        loop_free(dev);
    }

    // apply with gamma 0 and opd 1 is the identity (flush), whatever the deltas hold
    {
        Weights w = make_weights(2, 0.0f, rng, 2);
        for (auto& m : w.mix) {
            std::fill(m.gamma.begin(), m.gamma.end(), 0.0f);
            std::fill(m.opd.begin(), m.opd.end(), 1.0f);
        }
        const std::vector<uint8_t> file = serialize(w);
        LoopDev dev;
        std::string err;
        if (!loop_upload(file.data(), file.size(), dev, err)) {
            std::printf("FAIL   identity upload: %s\n", err.c_str());
            return 1;
        }
        const int T = 8;
        const std::vector<float> R = rnd((size_t) T * H2, 0.5f), bo = rnd((size_t) T * N2, 0.5f), inj = rnd((size_t) T * HC, 1.0f);
        const Vec ft = flush_ref(R.data(), bo.data(), inj.data(), T, N2);
        float* d_delta = upload(rnd((size_t) T * H2, 3.0f));
        float *d_flush = nullptr;
        cudaMalloc(&d_flush, (size_t) T * H2 * 4);
        for (const bool pend : {true, false}) {
            const std::vector<float> Rin = pend ? R : to_f32(ft);
            float* dR = upload(Rin);
            float* dbo = pend ? upload(bo) : nullptr;
            float* dinj = upload(inj);
            loop_flush(dR, dbo, dinj, d_flush, T, dev, nullptr);
            loop_mix_apply(dR, dbo, dinj, d_delta, 7, 1, T, dev, nullptr);
            cudaDeviceSynchronize();
            const std::vector<float> got = download(dR, (size_t) T * H2), fl = download(d_flush, (size_t) T * H2);
            bool bo_zero = true;
            if (pend) {
                for (float v : download(dbo, (size_t) T * N2)) bo_zero = bo_zero && v == 0.0f;
                cudaFree(dbo);
            }
            const bool same = got == fl;
            std::printf("%s   apply with gamma 0, opd 1 == flush (bitwise), %s%s\n", same && bo_zero ? "ok  " : "FAIL",
                        pend ? "pending" : "flushed", bo_zero ? "" : ", bo not zeroed");
            rep.failures += same && bo_zero ? 0 : 1;
            cudaFree(dR);
            cudaFree(dinj);
        }
        cudaFree(d_delta); cudaFree(d_flush);
        loop_free(dev);
    }
    std::printf("%s   semantics 2: %d failing checks (tolerance %g)\n", rep.failures == 0 ? "ok  " : "FAIL", rep.failures, rep.tol);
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

// the fixture of tools/looped/loop_ref.py for a version 2 engine file (BSLTLFIX version 2, little-endian, float32, C order):
//   char magic[8]; u32 version = 2; u32 passes; u32 n_cases; u8 engine_sha256[32]
//   per case: u32 T; inputs in the PENDING form, each R [T][4][2560], bo [T][2560], inj [T][4], in this order:
//     anchor, s_prev, x_0 .. x_{n_mix-1}   (x_i: the in-flight state entering mixer i; its source m_prev is s_prev, flushed)
//   outputs (flushed [T][4][2560]): entry_out[p] for p = 1..passes-1, then mixer_out[p][i] for p = 1..passes-1, i = 0..n_mix-1
int fixture_v2(const char* fix_path, const char* engine_path) {
    const std::vector<uint8_t> eng = read_file(engine_path);
    LoopDev dev;
    std::string err;
    if (!loop_upload(eng.data(), eng.size(), dev, err) || dev.semantics != 2) {
        std::printf("FAIL   engine file: %s\n", err.empty() ? "not a version 2 file" : err.c_str());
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
    cur.at += 32;
    if (version != 2 || (int) passes != dev.passes) {
        std::printf("FAIL   fixture version %u passes %u against an engine file of %d passes\n", version, passes, dev.passes);
        return 1;
    }
    Report rep;
    rep.tol = kTol2;
    const int nm = dev.n_mix;
    for (uint32_t cs = 0; cs < cases && cur.ok; ++cs) {
        const int T = (int) cur.u32();
        struct In { std::vector<float> R, bo, inj; };
        std::vector<In> in((size_t) 2 + nm);   // anchor, s_prev, x_0 ..
        for (auto& x : in) {
            x.R = cur.f32((size_t) T * H2);
            x.bo = cur.f32((size_t) T * N2);
            x.inj = cur.f32((size_t) T * HC);
        }
        std::vector<std::vector<float>> ent, mix;
        for (uint32_t p = 1; p < passes; ++p) ent.push_back(cur.f32((size_t) T * H2));
        for (uint32_t p = 1; p < passes; ++p)
            for (int i = 0; i < nm; ++i) mix.push_back(cur.f32((size_t) T * H2));
        if (!cur.ok) break;
        auto flushed = [&](const In& x) { return to_f32(flush_ref(x.R.data(), x.bo.data(), x.inj.data(), T, N2)); };
        float* d_anchor = upload(flushed(in[0]));
        float* d_sprev = upload(flushed(in[1]));
        float* d_out = nullptr;
        cudaMalloc(&d_out, (size_t) T * H2 * 4);
        float* d_deltas = nullptr;
        cudaMalloc(&d_deltas, loop_deltas_bytes(T));
        void* scratch = nullptr;
        cudaMalloc(&scratch, loop_scratch_bytes(T, dev));
        auto ref_of = [](const std::vector<float>& v) { return Vec(v.begin(), v.end()); };
        loop_mix_deltas(d_sprev, 1, T, dev, d_deltas, scratch, nullptr);
        for (uint32_t p = 1; p < passes; ++p) {
            char name[40];
            std::snprintf(name, sizeof name, "fixture entry p%u", p);
            run_case(rep, name, T, in[1].R, in[1].bo, in[1].inj, true, ref_of(ent[p - 1]),
                     [&](float* R, float* bo, float* inj) { loop_entry(R, bo, inj, d_anchor, d_out, (int) p, T, dev, scratch, nullptr); }, N2);
            for (int i = 0; i < nm; ++i) {
                std::snprintf(name, sizeof name, "fixture mixer %d (L%d) p%u", i, dev.mix_layer[i], p);
                const In& x = in[2 + i];
                run_case(rep, name, T, x.R, x.bo, x.inj, true, ref_of(mix[(p - 1) * nm + i]),
                         [&](float* R, float* bo, float* inj) {
                             loop_mix_apply(R, bo, inj, d_deltas + (size_t) i * T * H2, i, (int) p, T, dev, nullptr);
                         }, N2);
            }
        }
        cudaFree(d_anchor); cudaFree(d_sprev); cudaFree(d_out); cudaFree(d_deltas); cudaFree(scratch);
    }
    if (!cur.ok) {
        std::printf("FAIL   fixture truncated\n");
        return 1;
    }
    loop_free(dev);
    std::printf("%s   fixture v2: %d failing checks (tolerance %g)\n", rep.failures == 0 ? "ok  " : "FAIL", rep.failures, rep.tol);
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

// ---- --bench-v2: microseconds per op, cold L2 (a 128 MiB memset before every call), mean of 50 calls ----
int bench_v2() {
    std::mt19937 rng(5);
    const Weights w = make_weights(2, 0.0f, rng, 2);
    const std::vector<uint8_t> file = serialize(w);
    LoopDev dev;
    std::string err;
    if (!loop_upload(file.data(), file.size(), dev, err)) {
        std::printf("FAIL   bench setup: %s\n", err.c_str());
        return 1;
    }
    const int Tmax = 4096;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        return v;
    };
    float* R = upload(rnd((size_t) Tmax * H2));
    float* bo = upload(rnd((size_t) Tmax * N2));
    float* inj = upload(rnd((size_t) Tmax * HC));
    float* anchor = upload(rnd((size_t) Tmax * H2));
    float* sp = upload(rnd((size_t) Tmax * H2));
    float *out = nullptr, *deltas = nullptr;
    cudaMalloc(&out, (size_t) Tmax * H2 * 4);
    cudaMalloc(&deltas, loop_deltas_bytes(Tmax));
    void* scratch = nullptr;
    cudaMalloc(&scratch, loop_scratch_bytes(Tmax, dev));
    void* flusher = nullptr;
    const size_t fl = 128u << 20;
    cudaMalloc(&flusher, fl);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    for (const int T : {1, 2, 8, 32, 64, 96, 128, 192, 256, 512, 4096}) {
        std::printf("T %d:", T);
        const int iters = T >= 512 ? 10 : 50;
        auto time = [&](const char* name, auto call) {
            float total = 0;
            for (int i = 0; i < iters + 5; ++i) {
                cudaMemset(flusher, i, fl);
                cudaEventRecord(e0);
                call();
                cudaEventRecord(e1);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                if (i >= 5) total += ms;
            }
            std::printf("  %s %.1f", name, total * 1000.0f / iters);
        };
        time("entry", [&] { loop_entry(R, bo, inj, anchor, out, 1, T, dev, scratch, nullptr); });
        time("mix_deltas(16)", [&] { loop_mix_deltas(sp, 1, T, dev, deltas, scratch, nullptr); });
        time("mix_delta(1)", [&] { loop_mix_delta(sp, 3, 1, T, dev, deltas, scratch, nullptr); });
        time("mix_apply", [&] { loop_mix_apply(R, bo, inj, deltas, 3, 1, T, dev, nullptr); });
        time("flush", [&] { loop_flush(R, bo, inj, out, T, dev, nullptr); });
        std::printf(" us\n");
    }
    loop_free(dev);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
}

// ---- Adaptive-Looped exit (loop_exit, semantics 1, omega 0): the hc syndrome picks s0 / s1 / the last pass per row ----
// FP64 syndrome of a flushed row x [HC][N]: syn(x) = 4 - |sum_a u_a|^2 / 4, u_a = x_a / (|x_a| + 1e-8)
double syn_ref(const float* x) {
    std::vector<double> sum(N, 0.0);
    for (int c = 0; c < HC; ++c) {
        double nn = 0;
        for (int i = 0; i < N; ++i) nn += (double) x[c * N + i] * (double) x[c * N + i];
        const double d = std::sqrt(nn) + 1e-8;
        for (int i = 0; i < N; ++i) sum[i] += x[c * N + i] / d;
    }
    double s = 0;
    for (const double v : sum) s += v * v;
    return 4.0 - s / 4.0;
}
int syn_bin_ref(double s) {
    const int b = (int) std::floor(s * (kLoopSynBins / 4.0));
    return std::min(std::max(b, 0), kLoopSynBins - 1);
}
// a flushed row whose syndrome is near `target`: the streams share a common part of weight rho (so <u_a, u_b> ~ rho and
// syn ~ 3 (1 - rho), +-0.03 from the noise), each with its own scale (the syndrome does not depend on it)
void syn_row(double target, std::mt19937& rng, float* out) {
    std::normal_distribution<double> nd(0.0, 1.0);
    std::uniform_real_distribution<double> ls(std::log(0.2), std::log(5.0));
    const double rho = std::min(std::max(1.0 - target / 3.0, 0.0), 0.999);
    std::vector<double> common(N);
    for (auto& v : common) v = nd(rng);
    for (int c = 0; c < HC; ++c) {
        const double sc = std::exp(ls(rng));
        for (int i = 0; i < N; ++i) out[c * N + i] = (float) (sc * (std::sqrt(rho) * common[i] + std::sqrt(1.0 - rho) * nd(rng)));
    }
}
// FP32 against FP64 must not flip a pick or a bin: a syndrome is clear when it is 1e-3 from both thresholds and 10% of a bin
// width from a bin edge
bool syn_clear(double s, double tau1, double tau2) {
    const double f = s * (kLoopSynBins / 4.0), fr = f - std::floor(f);
    return s >= 0.0 && s < 4.0 && std::fabs(s - tau1) > 1e-3 && std::fabs(s - tau2) > 1e-3 && fr > 0.1 && fr < 0.9;
}
double syn_row_clear(double target, std::mt19937& rng, float* out, double tau1, double tau2) {
    for (int k = 0; k < 200; ++k) {
        syn_row(target, rng, out);
        const double s = syn_ref(out);
        if (syn_clear(s, tau1, tau2)) return s;
    }
    throw std::runtime_error("loop_exit: no row with a clear syndrome near the target");
}

struct ExitCfg {
    int mode;
    float tau1, tau2;
};

int exit_synthetic() {
    std::mt19937 rng(20261220);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Report rep;
    rep.tol = 1e-6;
    auto expect = [&](bool ok, const char* what) {
        std::printf("%s   %s\n", ok ? "ok  " : "FAIL", what);
        rep.failures += ok ? 0 : 1;
    };
    const size_t hist_n = (size_t) 2 * kLoopSynBins * kLoopSynBins;
    // the vllm thresholds, other thresholds, and measure only (every row keeps the last pass, the thresholds unused)
    const std::vector<ExitCfg> cfgs = {{1, 2.536153f, 2.607781f}, {1, 1.0f, 1.7f}, {2, 1.0f, 1.7f}};
    int picks[3] = {0, 0, 0}, n_case = 0;
    for (const int passes : {3, 2}) {
        const Weights w = make_weights(passes, 0.0f, rng);
        const std::vector<uint8_t> file = serialize(w);
        LoopDev dev;
        std::string err;
        if (!loop_upload(file.data(), file.size(), dev, err)) {
            std::printf("FAIL   upload (passes %d): %s\n", passes, err.c_str());
            return 1;
        }
        std::printf("== loop_exit, passes %d ==\n", passes);
        for (const ExitCfg& cfg : cfgs) {
            if (!loop_exit_setup(dev, cfg.mode, cfg.tau1, cfg.tau2, true, err)) {
                std::printf("FAIL   loop_exit_setup mode %d: %s\n", cfg.mode, err.c_str());
                return 1;
            }
            const double t1 = cfg.tau1, t2 = cfg.tau2;
            for (const int T : {1, 3, 8, 64, 600})
                for (const bool pend : {true, false}) {
                    const int id = n_case++, source = id & 1;
                    std::vector<float> s0((size_t) T * H), s1((size_t) T * H), R((size_t) T * H), bo((size_t) T * N), inj((size_t) T * HC);
                    for (auto& x : R) x = 0.5f * nd(rng);
                    for (auto& x : bo) x = 0.5f * nd(rng);
                    for (auto& x : inj) x = nd(rng);
                    Vec syn1(T), syn2(T);
                    std::vector<int> pick(T);
                    for (int t = 0; t < T; ++t) {
                        // class 0: s0 is the exit; 1: s1 would be (passes 3); 2: the last pass. Rows of each class cycle with t and id.
                        const int k = (t + id) % 3;
                        auto below = [&](double tau) { return std::uniform_real_distribution<double>(0.15, tau - 0.1)(rng); };
                        auto above = [&](double tau) { return std::uniform_real_distribution<double>(tau + 0.1, 3.0)(rng); };
                        const double a1 = k == 0 ? below(t1) : above(t1);
                        const double a2 = k == 0 ? std::uniform_real_distribution<double>(0.15, 3.0)(rng) : (k == 1 ? below(t2) : above(t2));
                        syn1[t] = syn_row_clear(a1, rng, &s0[(size_t) t * H], t1, t2);
                        syn2[t] = syn_row_clear(a2, rng, &s1[(size_t) t * H], t1, t2);
                        pick[t] = cfg.mode != 1 ? 2 : (syn1[t] <= t1 ? 0 : (passes >= 3 && syn2[t] <= t2 ? 1 : 2));
                        if (cfg.mode == 1) ++picks[pick[t]];
                    }
                    // the reference state: s0 / s1 as they are, the last pass flushed (bo null: R is the state)
                    Vec ref = flush_ref(R.data(), pend ? bo.data() : nullptr, inj.data(), T);
                    for (int t = 0; t < T; ++t) {
                        const std::vector<float>* src = pick[t] == 0 ? &s0 : (pick[t] == 1 ? &s1 : nullptr);
                        if (src != nullptr)
                            for (size_t i = 0; i < (size_t) H; ++i) ref[(size_t) t * H + i] = (*src)[(size_t) t * H + i];
                    }
                    float* dR = upload(R);
                    float* dbo = pend ? upload(bo) : nullptr;
                    float* dinj = upload(inj);
                    float* d0 = upload(s0);
                    float* d1 = upload(s1);
                    cudaMemset(dev.syn_hist, 0, hist_n * sizeof(unsigned));
                    loop_exit(dR, dbo, dinj, d0, d1, T, dev, source, nullptr);
                    const cudaError_t st = cudaDeviceSynchronize();
                    if (st != cudaSuccess) {
                        std::printf("FAIL   loop_exit T=%d: %s\n", T, cudaGetErrorString(st));
                        return 1;
                    }
                    const std::vector<float> got = download(dR, (size_t) T * H);
                    bool bo_zero = true;
                    if (pend)
                        for (const float v : download(dbo, (size_t) T * N)) bo_zero = bo_zero && v == 0.0f;
                    char name[48];
                    std::snprintf(name, sizeof name, "loop_exit m%d tau%.2g src%d", cfg.mode, cfg.tau1, source);
                    rep.check(name, T, pend, worst_err(got.data(), ref.data(), T), bo_zero);
                    // the histogram: one count per row at [source][bin(syn s0)][bin(syn s1) | 0 at 2 passes], nothing elsewhere
                    std::vector<unsigned long long> acc(hist_n, 0), want(hist_n, 0);
                    if (!loop_syn_hist_add(dev, acc.data())) {
                        std::printf("FAIL   loop_syn_hist_add returned false\n");
                        return 1;
                    }
                    for (int t = 0; t < T; ++t)
                        ++want[((size_t) source * kLoopSynBins + syn_bin_ref(syn1[t])) * kLoopSynBins + (passes >= 3 ? syn_bin_ref(syn2[t]) : 0)];
                    size_t bad = 0;
                    for (size_t i = 0; i < hist_n; ++i) bad += acc[i] != want[i];
                    ++rep.n_checks;
                    std::printf("%s   T=%-3d %-8s %-22s histogram, %zu bins differ\n", bad == 0 ? "ok  " : "FAIL", T,
                                pend ? "pending" : "flushed", name, bad);
                    rep.failures += bad == 0 ? 0 : 1;
                    cudaFree(dR);
                    if (dbo != nullptr) cudaFree(dbo);
                    cudaFree(dinj);
                    cudaFree(d0);
                    cudaFree(d1);
                }
        }
        loop_free(dev);
    }
    std::printf("exit mode 1 picks: s0 %d, s1 %d, last pass %d\n", picks[0], picks[1], picks[2]);
    expect(picks[0] > 0 && picks[1] > 0 && picks[2] > 0, "every pick (s0, s1, last pass) occurred");

    // setup refusals, the unset state
    {
        const Weights wc = make_weights(3, 0.15f, rng);   // a LoopCD file (omega != 0)
        const std::vector<uint8_t> fc = serialize(wc);
        LoopDev dc;
        std::string err;
        expect(loop_upload(fc.data(), fc.size(), dc, err), "upload of a LoopCD file");
        expect(!loop_exit_setup(dc, 1, 2.5f, 2.6f, true, err) && dc.exit_mode == 0, "loop_exit_setup refuses omega != 0");
        expect(!loop_exit_setup(dc, 3, 2.5f, 2.6f, true, err) && !loop_exit_setup(dc, -1, 2.5f, 2.6f, true, err), "loop_exit_setup refuses a mode outside 0..2");
        expect(loop_exit_setup(dc, 0, 2.5f, 2.6f, true, err) && dc.exit_mode == 0 && dc.syn_hist == nullptr, "mode 0 keeps LoopCD, no histogram");
        unsigned long long one = 0;
        expect(!loop_syn_hist_add(dc, &one), "loop_syn_hist_add is false without a histogram");
        bool threw = false;
        try {
            loop_exit(nullptr, nullptr, nullptr, nullptr, nullptr, 1, dc, 0, nullptr);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect(threw, "loop_exit throws at exit_mode 0");
        loop_free(dc);
        const Weights w2 = make_weights(2, 0.0f, rng, 2);   // semantics 2
        const std::vector<uint8_t> f2 = serialize(w2);
        LoopDev d2;
        expect(loop_upload(f2.data(), f2.size(), d2, err), "upload of a semantics-2 file");
        expect(!loop_exit_setup(d2, 1, 2.5f, 2.6f, true, err) && d2.exit_mode == 0, "loop_exit_setup refuses semantics 2");
        loop_free(d2);
    }
    std::printf("%s   %d failing checks (tolerance %g)\n", rep.failures == 0 ? "ok  " : "FAIL", rep.failures, rep.tol);
    return rep.failures == 0 ? 0 : 1;
}

}  // namespace

// A file of every depth: rows of two and three passes in one call take their own gates, with the bits each depth's own file gives alone.
int depths_synthetic() {
    std::mt19937 rng(20270101);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const auto rnd = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng);
        return v;
    };
    const Weights all = make_weights(3, 0.0f, rng, 2, true);
    LoopDev dev, own[2];   // own[d - 2]: the file of depth d alone
    std::string err;
    std::vector<uint8_t> file = serialize(all);
    bool up = loop_upload(file.data(), file.size(), dev, err);
    for (const int d : {2, 3}) {
        Weights w = all;
        w.passes = d;
        w.every = false;
        const auto cut = [&](std::vector<float>& v) { v = std::vector<float>(v.begin() + (ptrdiff_t) (d == 2 ? 0 : 1) * H2, v.begin() + (ptrdiff_t) (d == 2 ? 1 : 3) * H2); };
        cut(w.gs);
        cut(w.gm);
        for (auto& m : w.mix) { cut(m.gamma); cut(m.opd); }
        file = serialize(w);
        up = up && loop_upload(file.data(), file.size(), own[d - 2], err);
    }
    if (!up || !dev.all_depths || dev.passes != 3 || own[1].all_depths || loop_gate_row(dev, 2, 1) != 0 || loop_gate_row(dev, 3, 2) != 2) {
        std::printf("FAIL   a file of every depth: upload or header (%s)\n", err.c_str());
        return 1;
    }
    int bad = 0, done = 0;
    const int T = 8;
    const std::vector<float> R = rnd((size_t) T * H2), bo = rnd((size_t) T * N2), inj = rnd((size_t) T * HC), anchor = rnd((size_t) T * H2), prev = rnd((size_t) T * H2);
    void* scratch = nullptr;
    float *d_deltas = nullptr, *d_out = upload(prev), *d_anchor = upload(anchor), *d_prev = upload(prev), *d_inj = upload(inj);
    cudaMalloc(&scratch, loop_scratch_bytes(T, dev));
    cudaMalloc(&d_deltas, loop_deltas_bytes(T));
    // the state after an op (the entry: mixer -1) by `L`, each row with its own gate row or all with pass p's
    const auto run = [&](const LoopDev& L, int mixer, int p, const int32_t* rows) {
        float *dR = upload(R), *dbo = upload(bo);
        if (mixer < 0) loop_entry(dR, dbo, d_inj, d_anchor, d_out, p, T, L, scratch, nullptr, rows);
        else loop_mix_apply(dR, dbo, d_inj, d_deltas + (size_t) mixer * T * H2, mixer, p, T, L, nullptr, rows);
        cudaDeviceSynchronize();
        const std::vector<float> got = download(dR, (size_t) T * H2);
        cudaFree(dR);
        cudaFree(dbo);
        return got;
    };
    loop_mix_deltas(d_prev, 1, T, dev, d_deltas, scratch, nullptr);
    for (const int p : {1, 2}) {
        int32_t rows[T], depth[T];
        for (int t = 0; t < T; ++t) depth[t] = p == 2 || t % 3 != 1 ? 3 : 2, rows[t] = loop_gate_row(dev, depth[t], p);
        int32_t* d_rows = nullptr;
        cudaMalloc(&d_rows, sizeof rows);
        cudaMemcpy(d_rows, rows, sizeof rows, cudaMemcpyHostToDevice);
        for (int m = -1; m < MIX2; ++m) {
            const std::vector<float> mixed = run(dev, m, p, d_rows);
            for (const int d : {2, 3}) {
                if (p >= d) continue;
                const std::vector<float> alone = run(own[d - 2], m, p, nullptr), view = run(loop_at_depth(dev, d), m, p, nullptr);
                bad += std::memcmp(alone.data(), view.data(), alone.size() * 4) != 0;
                for (int t = 0; t < T; ++t)
                    if (depth[t] == d) bad += std::memcmp(mixed.data() + (size_t) t * H2, alone.data() + (size_t) t * H2, H2 * 4) != 0, ++done;
            }
        }
        cudaFree(d_rows);
    }
    bool refused = false;   // without the rows' gates an all-depth file must not run
    try { (void) run(dev, 0, 1, nullptr); } catch (const std::invalid_argument&) { refused = true; }
    std::printf("== every depth in one file: %d rows of mixed calls against their own file, %d differ%s ==\n", done, bad, refused ? "" : "; NOT refused without gate rows");
    for (float* x : {d_deltas, d_out, d_anchor, d_prev, d_inj}) cudaFree(x);
    cudaFree(scratch);
    loop_free(dev);
    for (LoopDev& o : own) loop_free(o);
    return bad != 0 || done == 0 || !refused ? 1 : 0;
}

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    try {
        if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return bench();
        if (argc > 1 && std::strcmp(argv[1], "--bench-v2") == 0) return bench_v2();
        if (argc > 3 && std::strcmp(argv[1], "--fixture") == 0) return fixture(argv[2], argv[3]);
        if (argc > 3 && std::strcmp(argv[1], "--fixture-v2") == 0) return fixture_v2(argv[2], argv[3]);
        if (argc == 2 && std::strcmp(argv[1], "--v1") == 0) return synthetic();
        if (argc == 2 && std::strcmp(argv[1], "--v2") == 0) return synthetic_v2();
        if (argc == 2 && std::strcmp(argv[1], "--exit") == 0) return exit_synthetic();
        if (argc == 2 && std::strcmp(argv[1], "--depths") == 0) return depths_synthetic();
        if (argc > 1) {
            std::printf("usage: loop_parity [--v1 | --v2 | --exit | --depths | --bench | --bench-v2 | --fixture FIX ENGINE | --fixture-v2 FIX ENGINE]\n");
            return 2;
        }
        const int a = synthetic(), b = synthetic_v2(), c = exit_synthetic(), d = depths_synthetic();
        return a != 0 || b != 0 || c != 0 || d != 0 ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("FAIL   %s\n", e.what());
        return 1;
    }
}

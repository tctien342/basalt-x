// tests/models/qwen4exp/prefill/xlora_prefill_parity.cpp - the prompt path's routed-expert LoRA launches (prefill/xlora_prefill.cu) against the
// per-entry device functions of the decode tiers (kernels/xlora_dev.cuh, via xl_test_gu / xl_test_dy) and the CPU twins (GPU, synthetic, no model).
//
// One MMQ group of 5 experts (rows 0..199: expert 0 has 40, expert 1 none, expert 2 has 50, expert 3 (no slice) 60, expert 4 has 50), random Q8 slices
// (rank 16; H 2048, I 512 as the filmmaker adapter, and Flash-Next's 2560, 640), 70 tokens.  Checks:
//   quantize_tokens: every block's scale is the fp16 of amax / 127 (one half ulp for the device's approximate division), its codes the
//       host's round(x / d) (one step for the same division), and q * d_fp16 within 0.57 d of x (the code's half step plus 127 half ulps of the
//       stored scale: the codes are formed against the f32 scale, the dot reads the fp16 one);
//   gu: the rows' gate / up are bit-for-bit what xl_test_gu gives the same slice and q8_1 row; a row of the expert without a slice is untouched;
//       the f32 CPU twin (xl_gu_entry_cpu on the unquantised row) within 3e-2 of the largest delta;
//   dn: dm' = dm + dy bit-for-bit (xl_test_dy), the no-slice rows untouched; the CPU twin within 2e-5;
//   with NVFP4 experts' scales {s_gate, s_up, s_down}: the same against a reference whose rows were scaled first, and dy without s_down;
//   a second launch of a different grouping of the same rows (one expert per group) gives the same bits (a row does not depend on its group).
#include "xlora_prefill.hpp"
#include "basalt/models/qwen4exp/kernels/xlora.hpp"
#include "basalt/models/qwen4exp/lora_file.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;
namespace lf = basalt::models::qwen4exp::lora;
namespace xp = basalt::prefill::xlpf;

constexpr int R = 16, T = 70, NE = 5;
static int H = 2048, I = 512;   // the case's widths
static std::mt19937 rng(7);
static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

static std::vector<uint8_t> make_slice() {
    std::vector<uint8_t> s(xl_slice_bytes(R, H, I), 0);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> ad(0.0005f, 0.02f), bd(1e-4f, 4e-3f);
    auto record = [&](uint8_t* r, int in, int out) {
        for (size_t i = 0; i < (size_t) R * in; ++i) r[i] = (uint8_t) (int8_t) qd(rng);
        for (size_t i = 0; i < (size_t) R * (in / 32); ++i) {
            const __half h = __float2half(ad(rng));
            std::memcpy(r + lf::xrec_a_scales(R, in) + 2 * i, &h, 2);
        }
        for (size_t i = 0; i < (size_t) out * R; ++i) r[lf::xrec_b(R, in) + i] = (uint8_t) (int8_t) qd(rng);
        for (size_t i = 0; i < (size_t) out; ++i) {
            const float d = bd(rng);
            std::memcpy(r + lf::xrec_b_scales(R, in, out) + 4 * i, &d, 4);
        }
    };
    record(s.data(), H, 2 * I);
    record(s.data() + xl_gu_bytes(R, H, I), I, H);
    return s;
}

static long ulps(float a, float b) {
    int32_t x, y;
    std::memcpy(&x, &a, 4);
    std::memcpy(&y, &b, 4);
    if (x < 0) x = INT32_MIN - x;
    if (y < 0) y = INT32_MIN - y;
    return std::labs((long) x - (long) y);
}

template <class V> static auto* up(const V& v) {
    using E = typename V::value_type;
    E* d = nullptr;
    cudaMalloc((void**) &d, std::max<size_t>(v.size() * sizeof(E), 4));
    cudaMemcpy(d, v.data(), v.size() * sizeof(E), cudaMemcpyHostToDevice);
    return d;
}
template <class E> static std::vector<E> down(const E* d, size_t n) {
    std::vector<E> v(n);
    cudaMemcpy(v.data(), d, n * sizeof(E), cudaMemcpyDeviceToHost);
    return v;
}

static void run(int h_dim, int i_dim, bool scaled) {
    H = h_dim, I = i_dim;
    std::printf("---- H %d, I %d%s\n", H, I, scaled ? ", with NVFP4 scales" : "");
    const size_t SB = xl_slice_bytes(R, H, I);
    const int cnt[NE] = {40, 0, 50, 60, 50};
    int rel[NE + 1] = {};
    for (int q = 0; q < NE; ++q) rel[q + 1] = rel[q] + cnt[q];
    const int nr = rel[NE];
    std::vector<uint8_t> host(SB * NE);
    for (int q = 0; q < NE; ++q) { const auto s = make_slice(); std::memcpy(host.data() + q * SB, s.data(), SB); }
    uint8_t* slices = up(host);
    const bool has[NE] = {true, true, true, false, true};
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) T * H), gu0((size_t) nr * 2 * I), h((size_t) nr * I), dm0((size_t) nr * H);
    for (auto* v : {&x, &gu0, &h, &dm0}) for (auto& e : *v) e = nd(rng);
    std::vector<int32_t> src(nr);
    for (auto& s : src) s = (int32_t) (rng() % T);
    float *x_d = up(x), *gu_d = up(gu0), *h_d = up(h), *dm_d = up(dm0);
    int32_t* src_d = up(src);
    void* xq_d = nullptr;
    cudaMalloc(&xq_d, (size_t) T * (H / 32) * 36);
    check(xp::quantize_tokens(x_d, xq_d, T, H, nullptr), "quantize_tokens launch");
    const auto xq = down((const uint8_t*) xq_d, (size_t) T * (H / 32) * 36);
    bool qok = true;
    for (int t = 0; t < T && qok; ++t)
        for (int b = 0; b < H / 32 && qok; ++b) {
            const uint8_t* blk = xq.data() + ((size_t) t * (H / 32) + b) * 36;
            const float* xb = &x[(size_t) t * H + b * 32];
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
            const float d32 = amax / 127.0f;
            uint16_t hb, hw;
            const __half dref = __float2half(d32);
            std::memcpy(&hw, &dref, 2);
            std::memcpy(&hb, blk, 2);
            if (std::abs((int) hb - (int) hw) > 1) qok = false;
            __half dh;
            std::memcpy(&dh, blk, 2);
            const float d = __half2float(dh);
            for (int i = 0; i < 32; ++i) {
                const int q = (int8_t) blk[4 + i], qr = (int) std::lround(xb[i] / d32);
                if (std::abs(q - qr) > 1 || std::fabs((float) q * d - xb[i]) > 0.57f * d32) qok = false;
            }
        }
    check(qok, "quantize_tokens: scale, codes and dequantised values match the host's q8_1");

    xp::Slices g;
    g.n = NE;
    for (int q = 0; q <= NE; ++q) g.rel[q] = rel[q];
    for (int q = 0; q < NE; ++q) g.slice[q] = has[q] ? slices + q * SB : nullptr;
    const float s_gu = 2.0f, s_dn = 2.0f;
    std::vector<float> sc((size_t) NE * 4, 1.0f);   // {s_gate, s_up, s_down, 0}; expert 4's s_down is 0: its H holds nothing
    if (scaled) {
        std::uniform_real_distribution<float> sd(0.2f, 3.0f);
        for (int q = 0; q < NE; ++q) for (int i = 0; i < 4; ++i) sc[(size_t) q * 4 + i] = i == 3 || (i == 2 && q == NE - 1) ? 0.0f : sd(rng);
        g.scales = up(sc);
    }
    std::vector<float> gu_in = gu0;   // the rows as `gu` leaves them without a delta

    // references: the decode tiers' device functions on each entry's own slice and q8_1 row
    std::vector<uint64_t> eaddr(nr);
    std::vector<uint8_t> exq((size_t) nr * (H / 32) * 36);
    std::vector<float> gate0((size_t) nr * I), upv0((size_t) nr * I);
    for (int r = 0, q = 0; r < nr; ++r) {
        while (r >= rel[q + 1]) ++q;
        eaddr[r] = (uint64_t) (slices + q * SB);
        std::memcpy(exq.data() + (size_t) r * (H / 32) * 36, xq.data() + (size_t) src[r] * (H / 32) * 36, (size_t) (H / 32) * 36);
        // (two plain loops: one with sc[4 q + (i >= I)] lost the up rows' scale in g++ 14 -O3's code)
        const float sg = sc[(size_t) q * 4], su = sc[(size_t) q * 4 + 1];
        for (int i = 0; i < I; ++i) gu_in[(size_t) r * 2 * I + i] *= sg;
        for (int i = I; i < 2 * I; ++i) gu_in[(size_t) r * 2 * I + i] *= su;
        std::memcpy(&gate0[(size_t) r * I], &gu_in[(size_t) r * 2 * I], I * 4);
        std::memcpy(&upv0[(size_t) r * I], &gu_in[(size_t) r * 2 * I + I], I * 4);
    }
    uint64_t* ea_d = up(eaddr);
    uint8_t* exq_d = up(exq);
    float *gate_d = up(gate0), *upv_d = up(upv0), *z_d = nullptr, *dy_d = nullptr;
    cudaMalloc((void**) &z_d, (size_t) nr * R * 4);
    cudaMalloc((void**) &dy_d, (size_t) nr * H * 4);
    xl_test_gu(ea_d, exq_d, gate_d, upv_d, s_gu, H, I, R, z_d, nr, 256, nullptr);
    const auto gate_ref = down(gate_d, (size_t) nr * I), up_ref = down(upv_d, (size_t) nr * I);
    cudaMemcpy(dy_d, dm0.data(), 0, cudaMemcpyHostToDevice);
    std::vector<float> dy_ref((size_t) nr * H);
    for (int q = 0; q < NE; ++q) {   // (an expert at a time: its own s_down)
        if (cnt[q] == 0 || sc[(size_t) q * 4 + 2] == 0.0f) continue;
        xl_test_dy(ea_d + rel[q], h_d + (size_t) rel[q] * I, dy_d, s_dn / sc[(size_t) q * 4 + 2], H, I, R, z_d, cnt[q], 256, nullptr);
        const auto part = down(dy_d, (size_t) cnt[q] * H);
        std::copy(part.begin(), part.end(), dy_ref.begin() + (size_t) rel[q] * H);
    }

    // the prompt launches
    check(xp::gu(g, xq_d, src_d, gu_d, nr, s_gu, H, I, R, nullptr), "gu launch");
    check(xp::dn(g, h_d, dm_d, nr, s_dn, H, I, R, nullptr), "dn launch");
    cudaDeviceSynchronize();
    const auto gu1 = down(gu_d, (size_t) nr * 2 * I), dm1 = down(dm_d, (size_t) nr * H);
    bool gu_bits = true, dn_bits = true, untouched = true;
    long gu_diff = 0, gu_ulp = 0;   // gate/up values that differ from the reference, and the largest distance in float ulps
    double cpu_gu = 0, cpu_dn = 0, mx_gu = 0, mx_dn = 0;
    std::vector<float> cg(I), cu(I), cdy(H);
    for (int r = 0, q = 0; r < nr; ++r) {
        while (r >= rel[q + 1]) ++q;
        for (int i = 0; i < I; ++i) {
            const float eg = has[q] ? gate_ref[(size_t) r * I + i] : gate0[(size_t) r * I + i];
            const float eu = has[q] ? up_ref[(size_t) r * I + i] : upv0[(size_t) r * I + i];
            const float gg = gu1[(size_t) r * 2 * I + i], gv = gu1[(size_t) r * 2 * I + I + i];
            if (std::memcmp(&eg, &gg, 4) || std::memcmp(&eu, &gv, 4)) {
                gu_bits = false;
                ++gu_diff;
                gu_ulp = std::max({gu_ulp, ulps(eg, gg), ulps(eu, gv)});
            }
        }
        for (int o = 0; o < H; ++o) {
            const float e = has[q] ? dm0[(size_t) r * H + o] + dy_ref[(size_t) r * H + o] : dm0[(size_t) r * H + o];
            if (std::memcmp(&e, &dm1[(size_t) r * H + o], 4)) dn_bits = false;
        }
        if (!has[q]) {
            for (int i = 0; i < 2 * I; ++i) if (gu1[(size_t) r * 2 * I + i] != gu_in[(size_t) r * 2 * I + i]) untouched = false;
            for (int o = 0; o < H; ++o) if (dm1[(size_t) r * H + o] != dm0[(size_t) r * H + o]) untouched = false;
            continue;
        }
        if (r % 7 != 0) continue;   // the CPU twins on a sample of rows
        const uint8_t* sl = host.data() + q * SB;
        cg.assign(gu_in.begin() + (size_t) r * 2 * I, gu_in.begin() + (size_t) r * 2 * I + I);
        cu.assign(gu_in.begin() + (size_t) r * 2 * I + I, gu_in.begin() + (size_t) (r + 1) * 2 * I);
        std::vector<float> g0 = cg, u0 = cu;
        xl_gu_entry_cpu(sl, &x[(size_t) src[r] * H], cg.data(), cu.data(), s_gu, H, I, R);
        for (int i = 0; i < I; ++i) {
            mx_gu = std::max({mx_gu, (double) std::fabs(cg[i] - g0[i]), (double) std::fabs(cu[i] - u0[i])});
            cpu_gu = std::max({cpu_gu, (double) std::fabs(cg[i] - gu1[(size_t) r * 2 * I + i]), (double) std::fabs(cu[i] - gu1[(size_t) r * 2 * I + I + i])});
        }
        const float folded = sc[(size_t) q * 4 + 2];
        if (folded == 0.0f) continue;
        xl_dy_entry_cpu(sl, &h[(size_t) r * I], cdy.data(), s_dn / folded, H, I, R);
        for (int o = 0; o < H; ++o) {
            mx_dn = std::max(mx_dn, (double) std::fabs(cdy[o]));
            cpu_dn = std::max(cpu_dn, (double) std::fabs(dm0[(size_t) r * H + o] + cdy[o] - dm1[(size_t) r * H + o]));
        }
    }
    bool moved = false;   // the reference changed something: a no-op xl_gu_entry would pass the bit comparison vacuously
    for (int r = 0; r < nr; ++r)
        for (int i = 0; i < I; ++i)
            if (gate_ref[(size_t) r * I + i] != gate0[(size_t) r * I + i] || up_ref[(size_t) r * I + i] != upv0[(size_t) r * I + i]) moved = true;
    check(moved, "gu: the decode function's delta is not zero");
    std::printf("     gu vs xl_test_gu: %ld of %d values differ, max %ld ulp\n", gu_diff, nr * 2 * I, gu_ulp);
    check(gu_bits, "gu: bit-for-bit the decode tiers' xl_gu_entry on the same slice and q8_1 row");
    check(dn_bits, "dn: dm' = dm + dy bit-for-bit (xl_dy_entry)");
    check(untouched, "rows of an expert without a slice are untouched");
    std::printf("     gu vs CPU twin on the f32 row: max diff %.3e of max delta %.3e\n", cpu_gu, mx_gu);
    std::printf("     dn vs CPU twin: max diff %.3e of max delta %.3e\n", cpu_dn, mx_dn);
    check(cpu_gu <= 3e-2 * mx_gu, "gu within 3e-2 of the CPU twin (q8_1 activation error)");
    check(cpu_dn <= 2e-5 * mx_dn + 1e-7, "dn within 2e-5 of the CPU twin");

    // the same rows, one expert a group: the same bits
    std::vector<float> gu2 = gu0, dm2 = dm0;
    float *gu2_d = up(gu2), *dm2_d = up(dm2);
    bool group_ok = true;
    for (int q = 0; q < NE; ++q) {
        xp::Slices one;
        one.n = 1;
        one.rel[0] = 0;
        one.rel[1] = cnt[q];
        one.slice[0] = g.slice[q];
        one.scales = g.scales != nullptr ? g.scales + 4 * q : nullptr;
        group_ok = group_ok && xp::gu(one, xq_d, src_d + rel[q], gu2_d + (size_t) rel[q] * 2 * I, cnt[q], s_gu, H, I, R, nullptr) &&
                   xp::dn(one, h_d + (size_t) rel[q] * I, dm2_d + (size_t) rel[q] * H, cnt[q], s_dn, H, I, R, nullptr);
    }
    cudaDeviceSynchronize();
    check(group_ok && down(gu2_d, gu2.size()) == gu1 && down(dm2_d, dm2.size()) == dm1, "grouping does not change a row's bits");
    check(cudaGetLastError() == cudaSuccess, "no CUDA error");
}

int main() {
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
    for (const bool scaled : {false, true}) {
        run(2048, 512, scaled);
        run(2560, 640, scaled);
    }
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}

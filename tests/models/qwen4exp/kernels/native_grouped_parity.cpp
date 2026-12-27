// tests/models/qwen4exp/kernels/native_grouped_parity.cpp - native_expert_grouped's group stride (grid_groups) and its fused SwiGLU +
// q8_1 pass, against the launches before them (native_grouped_set_v1: a block row per possible group, SwiGLU and the
// q8_1 quantization as two kernels over all cap_entries).  Synthetic blobs, no model.
//
//     build/native_grouped_parity           the checks (a ctest; needs the GPU)
//     build/native_grouped_parity --bench   the checks, then v1/new timings of 48 calls in a graph (a window's layers)
//     build/native_grouped_parity --glue    dec_moe_glue vs native_expert_grouped, every covered format pair, T 1..8
//                                           (--glue-t/--bench-gu/-down/-ff pick one configuration and time it)
//     build/native_grouped_parity --xl      the routed-expert LoRA hooks (dec_moe.hpp DmXl): glue launch vs the peer window's items vs a CPU reference
//     --gu2 also checks the gate/up pair kernel; --bench-gu/-down/-ff/-t/-gy/-phase/-sizes/-ab shape the timings
//
// Every gate/up format with every down format; calls of 0..cap groups of 1..T entries each (an empty call is what the
// verify window's PCIe call usually is), entries from 0 and from past 0 (the PCIe call's follow the VRAM call's),
// scattered destinations, stale scratch, grid_groups 0 (= cap), 1, 2, 3, 4 and above cap: the output must be BITWISE
// equal to v1's, the rows the call must not write included (both start from the same NaN pattern). NVFP4 (its down rows)
// and MXFP8 at 2304 x 1152 sum in their own fixed order: check_invariant holds them to their own bits at every grouping,
// and to v1 within rounding.
//
// Random bytes are valid codes for every format here (every grid index is in range); only the fp16 block scales are
// set, small enough that the SwiGLU outputs keep a finite fp16 q8_1 scale.
// Every grouped call in check() also reruns with native_grouped_set_dependents(false); the plain launch must match
// the dependent launch bit for bit over the same plan and rows.
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template<typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}

const char* name_of(int t) {
    switch (t) {
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 29: return "IQ1_M";
        case 42: return "Q2_0";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 7: return "Q5_1";
        case 6: return "Q5_0";
        case 8: return "Q8_0";
        case 40: return "NVFP4";
        case 46: return "MXFP8";
        default: return "?";
    }
}
int block_values(int t) { return t == 20 || t == 7 || t == 6 || t == 8 ? 32 : t == 42 || t == 40 ? 64 : t == 46 ? 128 : 256; }
// NVFP4 experts end in {s_gate, s_up, s_down, 0}: FP32 scales in 0.5 .. 2
void append_nvfp4_tail(std::vector<uint8_t>& b, std::mt19937& rng) {
    std::uniform_real_distribution<float> u(0.5f, 2.0f);
    const float t[4] = {u(rng), u(rng), u(rng), 0.0f};
    const uint8_t* p = (const uint8_t*) t;
    b.insert(b.end(), p, p + sizeof t);
}


// `rows` rows of `n` values of format t: random bytes, then a finite fp16 scale in every block
std::vector<uint8_t> random_rows(int t, int64_t rows, int64_t n, std::mt19937& rng) {
    const size_t rb = k::iq_row_bytes(t, n), bs = k::iq_row_bytes(t, block_values(t));
    std::vector<uint8_t> w((size_t) rows * rb);
    std::uniform_int_distribution<int> byte(0, 255), ex(2, 8), man(0, 1023), sgn(0, 1);
    for (auto& b : w) b = (uint8_t) byte(rng);
    for (size_t o = 0; o < w.size(); o += bs) {
        if (t == 40) {
            // NVFP4: four UE4M3 sub-block scales, exponent 1..4: 2^-7 .. 2^-4 as ggml decodes them
            for (int j = 0; j < 4; ++j) w[o + j] = (uint8_t) (((1 + byte(rng) % 4) << 3) | (byte(rng) & 7));
        } else if (t == 46) {
            for (int j = 0; j < 4; ++j) w[o + j] = (uint8_t) (115 + byte(rng) % 6);
            for (int j = 0; j < 128; ++j)
                if ((w[o + 4 + j] & 0x7Fu) == 0x7Fu) w[o + 4 + j] ^= 0x01u;
        } else if (t == 29) {
            // IQ1_M: the fp16 scale is the top nibbles of its four scale words (bytes 48..55), the sign and the
            // exponent's top bits in the last: 0x1 / 0x2 there (0x9 / 0xA negative) keeps it in 2^-11 .. 2^-3
            const uint8_t nib = (uint8_t) ((sgn(rng) ? 0x8 : 0x0) | (1 + (byte(rng) & 1)));
            w[o + 55] = (uint8_t) ((w[o + 55] & 0x0F) | (nib << 4));
        } else if (t == 10 || t == 11) {
            // Q2_K {d, dmin} at offset 80, Q3_K {d} at 108: the fp16 scales end the block, 2^-14 .. 2^-11
            const size_t at = t == 10 ? 80 : 108;
            for (int j = 0; j < (t == 10 ? 2 : 1); ++j) {
                const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng) % 4) << 10) | man(rng));
                std::memcpy(&w[o + at + 2 * j], &h, 2);
            }
        } else if (t == 14) {
            // Q6_K: the fp16 scale ends the block (offset 208); the codes and the int8 sub-scales stay random
            const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | ((1 + ex(rng) % 4) << 10) | man(rng));
            std::memcpy(&w[o + 208], &h, 2);
        } else {   // the other formats start their block with the fp16 scale: 2^-13 .. 2^-6
            // (Q4_K / Q5_K: 2^-14 .. 2^-11, their 6-bit sub-scales multiply it by up to 63)
            const int e = (t == 12 || t == 13) ? 1 + ex(rng) % 4 : ex(rng);
            const uint16_t h = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (e << 10) | man(rng));
            std::memcpy(&w[o], &h, 2);
            if (t == 12 || t == 13 || t == 7) {   // Q4_K / Q5_K: dmin, Q5_1: m - the second fp16, as small
                const int em = (t == 7) ? ex(rng) : 1 + ex(rng) % 4;
                const uint16_t m = (uint16_t) ((sgn(rng) ? 0x8000 : 0) | (em << 10) | man(rng));
                std::memcpy(&w[o + 2], &m, 2);
            }
        }
    }
    return w;
}

// one window's worth of expert calls on one format pair: blobs, T tokens' q8_1 activations, cap = T * K entries
struct Setup {
    k::NativeExpertLayout L;
    int T = 0, K = 0, cap = 0, n_blobs = 0;
    size_t slot = 0;
    uint8_t* blobs = nullptr;
    uint8_t* xq = nullptr;
    uint8_t* scr = nullptr;
    size_t scr_bytes = 0;
    float* out = nullptr;
    size_t out_floats = 0;
    unsigned long long* ptr = nullptr;
    int32_t *start = nullptr, *n = nullptr, *dst = nullptr, *tok = nullptr;

    // `up`: the up rows' format (-1: gu's)
    Setup(int gu, int dt, int64_t H, int64_t FF, int tokens, int k_per_token, int blobs_n, std::mt19937& rng,
          cudaStream_t s, int up = -1) {
        L = k::native_expert_layout(gu, dt, H, FF, 0.0f, up);
        T = tokens; K = k_per_token; cap = T * K; n_blobs = blobs_n;
        slot = (L.bytes + 255) & ~(size_t) 255;
        blobs = dalloc<uint8_t>(slot * (size_t) n_blobs);
        for (int b = 0; b < n_blobs; ++b) {
            // gate rows | up rows (format gu, or up, H values each) | down rows (format dt, FF values each)
            auto blob = random_rows(gu, up < 0 ? 2 * FF : FF, H, rng);
            if (up >= 0) {
                const auto u = random_rows(up, FF, H, rng);
                blob.insert(blob.end(), u.begin(), u.end());
            }
            const auto down = random_rows(dt, H, FF, rng);
            blob.insert(blob.end(), down.begin(), down.end());
            if (gu == 40) append_nvfp4_tail(blob, rng);
            if (blob.size() != L.bytes) { std::fprintf(stderr, "blob %zu != %zu bytes\n", blob.size(), L.bytes); std::exit(2); }
            ck(cudaMemcpy(blobs + slot * (size_t) b, blob.data(), blob.size(), cudaMemcpyHostToDevice), "blob");
        }
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> x((size_t) T * H);
        for (auto& v : x) v = nd(rng);
        float* dx = dalloc<float>(x.size());
        ck(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
        xq = dalloc<uint8_t>((size_t) T * (H / 32) * 36);
        k::quantize_q8_1_rows(dx, T, H, xq, s);
        ck(cudaStreamSynchronize(s), "quantize");
        cudaFree(dx);
        scr_bytes = k::native_expert_scratch_bytes(cap, FF);
        scr = dalloc<uint8_t>(scr_bytes);
        out_floats = (size_t) cap * H;
        out = dalloc<float>(out_floats);
        ptr = dalloc<unsigned long long>(cap);
        start = dalloc<int32_t>(cap + 1);
        n = dalloc<int32_t>(1);
        dst = dalloc<int32_t>(cap);
        tok = dalloc<int32_t>(cap);
    }
    ~Setup() {
        cudaFree(blobs); cudaFree(xq); cudaFree(scr); cudaFree(out);
        cudaFree(ptr); cudaFree(start); cudaFree(n); cudaFree(dst); cudaFree(tok);
    }
    // a plan: `groups` groups of 1..T entries from entry `base` on (as many as fit in cap)
    int plan(int groups, int base, std::mt19937& rng) {
        std::uniform_int_distribution<int> size(1, T);
        std::vector<int> sizes;
        int used = base;
        for (int g = 0; g < groups; ++g) {
            const int m = std::min(size(rng), cap - used);
            if (m <= 0) break;
            sizes.push_back(m);
            used += m;
        }
        return plan_sizes(sizes, base, rng);
    }
    // groups of these sizes from entry `base` on, each its own blob (as long as there are enough: a window's groups
    // are different experts); scattered destinations, random tokens
    int plan_sizes(const std::vector<int>& sizes, int base, std::mt19937& rng) {
        std::uniform_int_distribution<int> tk(0, T - 1);
        std::vector<int> order(n_blobs);
        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), rng);
        std::vector<unsigned long long> p;
        std::vector<int32_t> st(1, base), tk_v, ds(cap);
        for (const int m : sizes) {
            p.push_back((unsigned long long) (blobs + slot * (size_t) order[p.size() % order.size()]));
            st.push_back(st.back() + m);
        }
        if (st.back() > cap) { std::fprintf(stderr, "plan: %d entries > cap %d\n", st.back(), cap); std::exit(2); }
        const int ng = (int) p.size();
        std::iota(ds.begin(), ds.end(), 0);
        std::shuffle(ds.begin(), ds.end(), rng);                  // scattered rows of `out`
        for (int e = 0; e < cap; ++e) tk_v.push_back(tk(rng));
        if (ng) ck(cudaMemcpy(ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
        ck(cudaMemcpy(start, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "start");
        ck(cudaMemcpy(n, &ng, 4, cudaMemcpyHostToDevice), "n");
        ck(cudaMemcpy(dst, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice), "dst");
        ck(cudaMemcpy(tok, tk_v.data(), tk_v.size() * 4, cudaMemcpyHostToDevice), "tok");
        return ng;
    }
    // groups on these blobs with these sizes from entry `base` on, the entries' tokens and destinations as given
    void plan_exact(const std::vector<int>& blob, const std::vector<int>& sizes, const std::vector<int32_t>& tk_v,
                    const std::vector<int32_t>& ds, int base) {
        std::vector<unsigned long long> p;
        if (base + (int) tk_v.size() > cap) { std::fprintf(stderr, "plan: %d entries > cap %d\n", base + (int) tk_v.size(), cap); std::exit(2); }
        std::vector<int32_t> st(1, base), tk_all(cap, 0), ds_all(cap, 0);
        for (size_t g = 0; g < sizes.size(); ++g) {
            p.push_back((unsigned long long) (blobs + slot * (size_t) blob[g]));
            st.push_back(st.back() + sizes[g]);
        }
        for (size_t e = 0; e < tk_v.size(); ++e) { tk_all[(size_t) base + e] = tk_v[e]; ds_all[(size_t) base + e] = ds[e]; }
        const int ng = (int) p.size();
        if (ng) ck(cudaMemcpy(ptr, p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
        ck(cudaMemcpy(start, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "start");
        ck(cudaMemcpy(n, &ng, 4, cudaMemcpyHostToDevice), "n");
        ck(cudaMemcpy(dst, ds_all.data(), ds_all.size() * 4, cudaMemcpyHostToDevice), "dst");
        ck(cudaMemcpy(tok, tk_all.data(), tk_all.size() * 4, cudaMemcpyHostToDevice), "tok");
    }
    void call(int64_t grid_groups, cudaStream_t s) {   // the groups at most as the engines bound them: the entries, or the experts
        k::native_expert_grouped(L, ptr, start, n, dst, tok, std::min(cap, n_blobs), cap, xq, scr, out, s, grid_groups);
    }
    // `out` after one call from the NaN pattern, the scratch holding `junk` (what earlier calls left there)
    std::vector<uint32_t> result(bool v1, int64_t grid_groups, int junk, cudaStream_t s) {
        ck(cudaMemset(out, 0xFF, out_floats * 4), "memset");
        ck(cudaMemset(scr, junk, scr_bytes), "memset");
        k::native_grouped_set_v1(v1);
        call(grid_groups, s);
        k::native_grouped_set_v1(false);
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<uint32_t> o(out_floats);
        ck(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost), "out");
        return o;
    }
};

// native_expert_hidden's rows are the ones the call's down product read: that product again from them, entry by entry
void check_hidden(int gu, int dt, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng) {
    constexpr int kT = 4, kCap = 24, kBlobs = 6;
    Setup S(gu, dt, H, FF, kT, kCap, kBlobs, rng, s);
    std::vector<int> blob, sizes;
    std::vector<int32_t> tk, ds;
    for (int e = 0; e < kCap; ++e) { tk.push_back((int32_t) (rng() % kT)); ds.push_back(kCap - 1 - e); }
    for (int b = 0; b < kBlobs; ++b) { blob.push_back(kBlobs - 1 - b); sizes.push_back(kCap / kBlobs); }
    S.plan_exact(blob, sizes, tk, ds, 0);
    const size_t row = (size_t) (FF / 32) * 36;
    uint8_t* hq = dalloc<uint8_t>((size_t) kCap * row);
    float* y = dalloc<float>((size_t) kCap * H);
    double worst = 0;
    for (const bool v1 : {true, false}) {
        k::native_grouped_set_v1(v1);
        S.call(0, s);
        k::native_grouped_set_v1(false);
        const float* h = k::native_expert_hidden(S.L, S.scr, S.cap, s);
        if (h == nullptr) { std::printf("hidden rows %s/%s: none  FAIL\n", name_of(gu), name_of(dt)); ++g_fail; break; }
        k::quantize_q8_1_rows(h, kCap, FF, hq, s);
        for (int e = 0; e < kCap; ++e)
            k::native_mmvq(dt, S.blobs + S.slot * (size_t) blob[(size_t) (e / (kCap / kBlobs))] + S.L.down_off, hq + (size_t) e * row,
                           y + (size_t) ds[(size_t) e] * H, (int) FF, (int) H, 1, s);
        ck(cudaStreamSynchronize(s), "hidden");
        std::vector<float> a((size_t) kCap * H), b(a.size());
        ck(cudaMemcpy(a.data(), S.out, a.size() * 4, cudaMemcpyDeviceToHost), "out");
        ck(cudaMemcpy(b.data(), y, b.size() * 4, cudaMemcpyDeviceToHost), "again");
        double d2 = 0, r2 = 0;
        for (size_t i = 0; i < a.size(); ++i) { d2 += ((double) a[i] - b[i]) * ((double) a[i] - b[i]); r2 += (double) a[i] * a[i]; }
        worst = std::max(worst, r2 > 0 ? std::sqrt(d2 / r2) : 1.0);
    }
    const bool ok = worst < 1e-5;
    std::printf("hidden rows %s/%s %lldx%lld: the down product from them, rms diff / rms %.1e%s\n", name_of(gu), name_of(dt), (long long) H,
                (long long) FF, worst, ok ? "" : "  FAIL");
    g_fail += !ok;
    cudaFree(hq);
    cudaFree(y);
}

// the largest |got - ref| / |ref| over the floats both have finite (ref != 0), to tell rounding from a wrong result
double max_rel(const std::vector<uint32_t>& ref, const std::vector<uint32_t>& got) {
    double m = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float a, b;
        std::memcpy(&a, &ref[i], 4);
        std::memcpy(&b, &got[i], 4);
        if (!std::isfinite(a) || !std::isfinite(b) || a == 0.0f) continue;
        m = std::max(m, std::fabs((double) b - (double) a) / std::fabs((double) a));
    }
    return m;
}

void check(int gu, int dt, int64_t H, int64_t FF, cudaStream_t s, std::mt19937& rng, int tokens = 6) {
    Setup S(gu, dt, H, FF, tokens, 4, 9, rng, s);   // T tokens x 4 experts: cap 4T entries, groups of 1..T
    int calls = 0, bad = 0;
    size_t written = 0;
    for (const int base : {0, 7}) {
        for (const int groups : {0, 1, 2, 3, 5, 8, 24}) {
            const int ng = S.plan(groups, base, rng);
            const auto ref = S.result(true, 0, 0x00, s);
            size_t w = 0;
            for (const uint32_t v : ref) w += v != 0xFFFFFFFFu;
            written += w;
            for (const int64_t gy : {(int64_t) 0, (int64_t) 1, (int64_t) 2, (int64_t) 3, (int64_t) 4, (int64_t) S.cap + 3}) {
                const int junk = (calls & 1) ? 0x7F : 0x00;
                const auto got = S.result(false, gy, junk, s);
                ++calls;
                size_t diff = 0;
                for (size_t i = 0; i < ref.size(); ++i) diff += ref[i] != got[i];
                if (diff) {
                    std::printf("  %-8s/%-7s base %d, %d groups, grid_groups %lld: %zu of %zu floats differ (max rel "
                                "%.3g)  FAIL\n", name_of(gu), name_of(dt), base, ng, (long long) gy, diff, ref.size(),
                                max_rel(ref, got));
                    ++bad;
                }
                // the plain grouped launch (no programmatic dependents) must match the dependent one bit for bit
                const bool dep_prev = k::native_grouped_set_dependents(false);
                const auto plain = S.result(false, gy, junk, s);
                k::native_grouped_set_dependents(dep_prev);
                size_t pdiff = 0;
                for (size_t i = 0; i < ref.size(); ++i) pdiff += got[i] != plain[i];
                if (pdiff) {
                    std::printf("  %-8s/%-7s base %d, %d groups, grid_groups %lld: dependents off differs in %zu floats  FAIL\n",
                                name_of(gu), name_of(dt), base, ng, (long long) gy, pdiff);
                    ++bad;
                }
            }
        }
    }
    std::printf("%-8s/%-7s %5lld x %4lld  T %2d  %d calls: %s (%zu output floats written in all)\n", name_of(gu),
                name_of(dt), (long long) H, (long long) FF, S.T, calls, bad ? "FAIL" : "bitwise equal to v1", written);
    if (written == 0) { std::printf("  nothing was written: the check checked nothing  FAIL\n"); ++bad; }
    g_fail += bad;
}

// the RMS of got - ref over the RMS of ref, on the first n floats (a SwiGLU output that rounds to the next q8_1 step
// moves its down sums by a whole weight, so the largest difference is no measure)
double diff_over_rms(const std::vector<uint32_t>& ref, const std::vector<uint32_t>& got, size_t n) {
    double ss = 0, dd = 0;
    for (size_t i = 0; i < n; ++i) {
        float a, b;
        std::memcpy(&a, &ref[i], 4);
        std::memcpy(&b, &got[i], 4);
        ss += (double) a * a;
        dd += ((double) a - (double) b) * ((double) a - (double) b);
    }
    return std::sqrt(dd / ss);
}

// A format with its own fixed summation order (MXFP8 at 2304 x 1152): T tokens x 8 of 24 experts in groups of up to T
// entries. Every entry's output row must be BITWISE the same as when it runs alone (one group of one entry) and when the
// pairs are grouped another way (each group reversed, from a later entry on, the groups in reverse order); against v1 it must
// agree within float rounding (the RMS of the difference over the RMS of v1's output).
void check_invariant(int type, int64_t H, int64_t FF, int tokens, cudaStream_t s, std::mt19937& rng) {
    constexpr int kTop = 8, kBlobs = 24;
    Setup S(type, type, H, FF, tokens, kTop + 1, kBlobs, rng, s);   // room for the regrouped call's leading entries
    const int pairs = tokens * kTop;
    std::vector<int> ids((size_t) pairs), ord(kBlobs);
    for (int r = 0; r < tokens; ++r) {
        std::iota(ord.begin(), ord.end(), 0);
        std::shuffle(ord.begin(), ord.end(), rng);
        for (int j = 0; j < kTop; ++j) ids[(size_t) r * kTop + j] = ord[(size_t) j];
    }
    // groups in expert order, entries by token; pair i = token i / 8, destination row i
    std::vector<int> blob, sizes;
    std::vector<int32_t> tk, ds;
    for (int e = 0; e < kBlobs; ++e) {
        int m = 0;
        for (int i = 0; i < pairs; ++i)
            if (ids[(size_t) i] == e) { tk.push_back(i / kTop); ds.push_back(i); ++m; }
        if (m) { blob.push_back(e); sizes.push_back(m); }
    }
    const auto run = [&](bool v1) {
        ck(cudaMemset(S.out, 0xFF, S.out_floats * 4), "memset");
        k::native_grouped_set_v1(v1);
        S.call(0, s);
        k::native_grouped_set_v1(false);
        ck(cudaStreamSynchronize(s), "sync");
        std::vector<uint32_t> o(S.out_floats);
        ck(cudaMemcpy(o.data(), S.out, o.size() * 4, cudaMemcpyDeviceToHost), "out");
        return o;
    };
    S.plan_exact(blob, sizes, tk, ds, 0);
    const auto ref = run(true), got = run(false);
    const double rel = diff_over_rms(ref, got, (size_t) pairs * (size_t) H);
    int bad = rel > 1e-4 || !std::isfinite(rel);
    // regrouped: each group reversed, in reverse order, from entry `tokens` on (the call writes the same destinations)
    {
        std::vector<int> b2(blob.rbegin(), blob.rend()), s2(sizes.rbegin(), sizes.rend());
        std::vector<int32_t> t2, d2;
        int at = (int) tk.size();
        for (size_t g = sizes.size(); g-- > 0;) {
            at -= sizes[g];
            for (int j = sizes[g] - 1; j >= 0; --j) { t2.push_back(tk[(size_t) (at + j)]); d2.push_back(ds[(size_t) (at + j)]); }
        }
        S.plan_exact(b2, s2, t2, d2, tokens);
        const auto re = run(false);
        size_t diff = 0;
        for (size_t i = 0; i < re.size(); ++i) diff += re[i] != got[i];
        if (diff) { std::printf("  regrouped: %zu floats differ  FAIL\n", diff); ++bad; }
    }
    // alone: one group of one entry, for every 7th pair
    size_t alone_diff = 0;
    int alone = 0;
    {
        int at = 0;
        for (size_t g = 0; g < sizes.size(); ++g) {
            for (int j = 0; j < sizes[g]; ++j, ++at) {
                if (at % 7) continue;
                S.plan_exact({blob[g]}, {1}, {tk[(size_t) at]}, {ds[(size_t) at]}, 0);
                const auto one = run(false);
                const size_t row = (size_t) ds[(size_t) at] * (size_t) H;
                for (size_t c = 0; c < (size_t) H; ++c) alone_diff += one[row + c] != got[row + c];
                ++alone;
            }
        }
    }
    if (alone_diff) { std::printf("  alone: %zu floats differ  FAIL\n", alone_diff); ++bad; }
    std::printf("%-8s/%-7s %5lld x %4lld  T %2d  %zu groups: vs v1 rms diff / rms %.2g, regrouped and %d pairs alone %s\n",
                name_of(type), name_of(type), (long long) H, (long long) FF, tokens, sizes.size(), rel, alone,
                bad ? "FAIL" : "bitwise equal");
    g_fail += bad;
}

// ------------------------------------------------------------------------------------------------ --bench
// A window's 48 calls, one per layer, each with ITS OWN experts as the layers have: copies of the Setup's blobs in one
// arena, so the weights stream from DRAM as in the engine.  (48 calls re-reading the same few experts would read part of them
// from L2; the engine's layers share none.)
struct Layers {
    uint8_t* arena = nullptr;
    std::vector<unsigned long long*> ptr;           // per layer: its groups' blobs (device)
    Layers(Setup& S, int ng) {
        const int per = std::max(ng, 1);
        arena = dalloc<uint8_t>(S.slot * (size_t) (48 * per));
        for (int l = 0; l < 48; ++l) {
            std::vector<unsigned long long> p;
            for (int j = 0; j < per; ++j) {
                uint8_t* d = arena + S.slot * (size_t) (l * per + j);
                ck(cudaMemcpy(d, S.blobs + S.slot * (size_t) ((l * per + j) % S.n_blobs), S.L.bytes,
                              cudaMemcpyDeviceToDevice), "blob copy");
                p.push_back((unsigned long long) d);
            }
            unsigned long long* dp = dalloc<unsigned long long>(p.size());
            ck(cudaMemcpy(dp, p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
            ptr.push_back(dp);
        }
    }
    Layers(const Layers&) = delete;
    Layers& operator=(const Layers&) = delete;
    ~Layers() {
        for (auto* p : ptr) cudaFree(p);
        cudaFree(arena);
    }
};

// the 48 calls of one variant captured in one graph
cudaGraphExec_t make_graph(cudaStream_t s, Setup& S, const Layers& Ls, bool v1, int64_t gy, int gu2 = -1) {
    k::native_grouped_set_v1(v1);
    if (gu2 >= 0) k::native_grouped_set_gu2(gu2);
    cudaGraph_t g;
    cudaGraphExec_t ge;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
    for (int l = 0; l < 48; ++l)
        k::native_expert_grouped(S.L, Ls.ptr[l], S.start, S.n, S.dst, S.tok, S.cap, S.cap, S.xq, S.scr, S.out, s, gy);
    ck(cudaStreamEndCapture(s, &g), "capture");
    ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
    ck(cudaGraphDestroy(g), "graph");
    k::native_grouped_set_v1(false);
    return ge;
}

// one launch of the graph: microseconds per call
float launch_us(cudaStream_t s, cudaGraphExec_t ge, cudaEvent_t e0, cudaEvent_t e1) {
    ck(cudaEventRecord(e0, s), "record");
    ck(cudaGraphLaunch(ge, s), "launch");
    ck(cudaEventRecord(e1, s), "record");
    ck(cudaEventSynchronize(e1), "bench");
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
    return 1e3f * ms / 48.0f;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// The two variants' launches ALTERNATE (v1-new, new-v1, ...) after a warm-up, and each reports its median: a card
// under sustained load steps its clock down after a fraction of a second (a gate/up call can slow by over 10%
// within one run), and whichever variant ran before the step would look faster.
constexpr int kWarmPairs = 20, kPairs = 40;

// the shape and variants --bench measures; each has a command-line flag (--bench-gu N, ...)
struct BenchOptions {
    int gu = 21, down = 23, ff = 768, t = 4, gy = 0, phase = 0;
    std::string sizes;    // another window's group sizes, e.g. "6,6,5,3,1"
    std::string ab;       // "gu2": A / B of the new launches without / with the gate/up pair kernel
};

void bench(cudaStream_t s, std::mt19937& rng, const BenchOptions& bo) {
    std::printf("\n--bench: microseconds per call, a window's 48 calls in a graph, each layer with its own experts (the\n"
                "weights stream from DRAM as in the engine); v1 / new (grid_groups): medians of %d launches each,\n"
                "alternating, after %d warm-up pairs - idle GPU assumed\n", kPairs, kWarmPairs);
    // a verify window's shape: 4 tokens x 10 experts, 2560 x 768 IQ3_S / IQ4_XS experts (--bench-gu / --bench-down /
    // --bench-ff for other formats: 18 / 20 / 640 is IQ3_XXS with IQ4_NL down projections)
    Setup S(bo.gu, bo.down, 2560, bo.ff, bo.t, 10, 32, rng, s);
    std::vector<int> vram(16, 1);
    vram.insert(vram.end(), 12, 2);                                   // 28 groups, 40 entries
    if (!bo.sizes.empty()) {
        vram.clear();
        for (const char* q = bo.sizes.c_str(); *q;) { vram.push_back(std::atoi(q)); while (*q && *q != ',') ++q; if (*q) ++q; }
    }
    const struct { const char* what; std::vector<int> sizes; int64_t gy; } rows[] = {
        {"no group (the PCIe call at pcie_frac 0)", {}, 4},
        {"1 group of 2 entries (a PCIe call)", {2}, 4},
        {"28 groups, 40 entries (a VRAM call)", vram, bo.gy},
    };
    const bool ab_gu2 = bo.ab == "gu2";
    k::native_expert_set_mode(-1, bo.phase);   // 1: gate/up + SwiGLU only, 2: down only
    if (ab_gu2) std::printf("  A / B: the new launches without / with the gate/up pair kernel\n");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    for (const auto& r : rows) {
        const int ng = S.plan_sizes(r.sizes, 0, rng);
        const Layers Ls(S, ng);                                       // 48 layers of experts, as the engine has
        // --bench-ab gu2: the new launches without / with native_gu2_kernel instead of v1 / new
        cudaGraphExec_t ga = ab_gu2 ? make_graph(s, S, Ls, false, r.gy, 0) : make_graph(s, S, Ls, true, 0);
        cudaGraphExec_t gb = make_graph(s, S, Ls, false, r.gy, ab_gu2 ? 1 : -1);
        std::vector<float> ta, tb;
        for (int i = 0; i < kWarmPairs + kPairs; ++i) {
            const bool a_first = i % 2 == 0;
            const float x = launch_us(s, a_first ? ga : gb, e0, e1), y = launch_us(s, a_first ? gb : ga, e0, e1);
            if (i < kWarmPairs) continue;
            ta.push_back(a_first ? x : y);
            tb.push_back(a_first ? y : x);
        }
        ck(cudaGraphExecDestroy(ga), "graph");
        ck(cudaGraphExecDestroy(gb), "graph");
        std::printf("  %-42s %8.2f / %8.2f us (grid_groups %lld)\n", r.what, median(ta), median(tb), (long long) r.gy);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
}

// ------------------------------------------------------------------------------------------------ --wide
// A batch window's experts at Inkling's shape (2304 x 1152 NVFP4 or MXFP8, 128 experts a layer, top 8): R rows routed to 8 distinct
// experts each, so about 128 * (1 - (120/128)^R) groups a call. 12 layers' own copies of the experts (the calls cycle
// through them, so the weights stream from DRAM), the call's output checked bitwise against v1, then the 48 calls
// timed against v1 in a graph, alternating as in --bench. Prints the weight bytes a call reads and the rate.
void bench_wide(cudaStream_t s, std::mt19937& rng, int R, int type, int phase) {
    constexpr int kExperts = 128, kTop = 8, kLayers = 12;
    Setup S(type, type, 2304, 1152, R, kTop, kExperts, rng, s);
    std::vector<int> ids((size_t) R * kTop), ord(kExperts);
    for (int r = 0; r < R; ++r) {
        std::iota(ord.begin(), ord.end(), 0);
        std::shuffle(ord.begin(), ord.end(), rng);
        for (int j = 0; j < kTop; ++j) ids[(size_t) r * kTop + j] = ord[j];
    }
    // the plan moe_plan makes: groups in expert order, entries by row
    std::vector<int32_t> st(1, 0), tk, ds;
    std::vector<int> grp;
    for (int e = 0; e < kExperts; ++e) {
        int m = 0;
        for (int i = 0; i < R * kTop; ++i)
            if (ids[(size_t) i] == e) { tk.push_back(i / kTop); ds.push_back(i); ++m; }
        if (m) { grp.push_back(e); st.push_back(st.back() + m); }
    }
    const int ng = (int) grp.size();
    uint8_t* arena = dalloc<uint8_t>(S.slot * (size_t) kLayers * kExperts);
    std::vector<unsigned long long*> lptr;
    for (int l = 0; l < kLayers; ++l) {
        std::vector<unsigned long long> p;
        for (int g = 0; g < ng; ++g) {
            uint8_t* d = arena + S.slot * (size_t) (l * kExperts + grp[(size_t) g]);
            ck(cudaMemcpy(d, S.blobs + S.slot * (size_t) grp[(size_t) g], S.L.bytes, cudaMemcpyDeviceToDevice), "blob copy");
            p.push_back((unsigned long long) d);
        }
        lptr.push_back(dalloc<unsigned long long>(p.size()));
        ck(cudaMemcpy(lptr.back(), p.data(), p.size() * 8, cudaMemcpyHostToDevice), "ptr");
    }
    ck(cudaMemcpy(S.start, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "start");
    ck(cudaMemcpy(S.n, &ng, 4, cudaMemcpyHostToDevice), "n");
    ck(cudaMemcpy(S.dst, ds.data(), ds.size() * 4, cudaMemcpyHostToDevice), "dst");
    ck(cudaMemcpy(S.tok, tk.data(), tk.size() * 4, cudaMemcpyHostToDevice), "tok");
    ck(cudaMemcpy(S.ptr, lptr[0], (size_t) ng * 8, cudaMemcpyDeviceToDevice), "ptr");
    const auto ref = S.result(true, 0, 0x00, s), got = S.result(false, 0, 0x7F, s);
    {   // its own order: within rounding of v1 (check_invariant holds its bits)
        const double rel = diff_over_rms(ref, got, (size_t) R * kTop * 2304);
        std::printf("wide %s 2304 x 1152, %d rows x top %d of %d: %d groups, output vs v1: rms diff / rms %.2g%s\n", name_of(type), R,
                    kTop, kExperts, ng, rel, rel > 1e-4 || !std::isfinite(rel) ? "  FAIL" : "");
        g_fail += rel > 1e-4 || !std::isfinite(rel);
    }
    auto graph = [&](bool v1) {
        k::native_grouped_set_v1(v1);
        cudaGraph_t g;
        cudaGraphExec_t ge;
        ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
        for (int c = 0; c < 48; ++c)
            k::native_expert_grouped(S.L, lptr[(size_t) (c % kLayers)], S.start, S.n, S.dst, S.tok, std::min(S.cap, S.n_blobs), S.cap, S.xq, S.scr,
                                     S.out, s);
        ck(cudaStreamEndCapture(s, &g), "capture");
        ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
        ck(cudaGraphDestroy(g), "graph");
        k::native_grouped_set_v1(false);
        return ge;
    };
    k::native_expert_set_mode(-1, phase);   // 1: gate/up + SwiGLU only, 2: down only
    cudaGraphExec_t ga = graph(true), gb = graph(false);
    k::native_expert_set_mode(-1, 0);
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    std::vector<float> ta, tb;
    for (int i = 0; i < kWarmPairs + kPairs; ++i) {
        const bool a_first = i % 2 == 0;
        const float x = launch_us(s, a_first ? ga : gb, e0, e1), y = launch_us(s, a_first ? gb : ga, e0, e1);
        if (i < kWarmPairs) continue;
        ta.push_back(a_first ? x : y);
        tb.push_back(a_first ? y : x);
    }
    const double mb = (double) ng * (double) (S.L.bytes) / 1e6;
    std::printf("  us per call v1 / new: %.1f / %.1f; %.1f MB of weights a call: %.0f / %.0f GB/s\n", median(ta), median(tb), mb,
                mb / median(ta) * 1e3, mb / median(tb) * 1e3);
    ck(cudaGraphExecDestroy(ga), "graph");
    ck(cudaGraphExecDestroy(gb), "graph");
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    for (auto* p : lptr) cudaFree(p);
    cudaFree(arena);
}

// ------------------------------------------------------------------------------------------------ --glue
// dec_moe_glue (the engine's gate/up + SwiGLU + down launches with the plan built inside) on synthetic experts: T tokens
// route to top-10 experts drawn from a pool of `pool` (so about `pool` distinct experts a window), 48 layers each with its
// own copies of the pool's blobs.  Checks every layer's rows bitwise against native_expert_grouped on the plan the glue
// wrote, then times the 48 calls in a graph.  The launches cover n_ff 640 and the down formats IQ4_NL / Q2_0
// (dec_moe_formats_ok); NVFP4 2048 x 512 is covered too. Any other shape is refused.
void glue_bench(cudaStream_t s, std::mt19937& rng, int gu, int dt, int ff, int T, int pool, int rounds,
                bool mess = false, int up = -1, int64_t hidden = 2560) {
    const int64_t H = hidden;
    if (!k::dec_moe_formats_ok(gu, dt, H, ff, up)) {
        std::printf("glue %s/%s ff %d: not a shape the glue launches cover  FAIL\n", name_of(gu), name_of(dt), ff);
        ++g_fail;
        return;
    }
    const int KK = 10, NEXP = 256, NL = 48;
    Setup S(gu, dt, H, ff, T, KK, pool, rng, s, up);
    std::vector<int32_t> ids((size_t) T * KK);
    {
        std::vector<int> ord(pool);
        for (int t = 0; t < T; ++t) {
            std::iota(ord.begin(), ord.end(), 0);
            std::shuffle(ord.begin(), ord.end(), rng);
            for (int j = 0; j < KK; ++j) ids[(size_t) t * KK + j] = ord[j % pool] * 3 + 1;   // expert id e = 3 * blob + 1
            if (mess) {   // repeats within the token, ids outside the table, ids no blob holds
                int32_t* r = &ids[(size_t) t * KK];
                r[2] = r[1];
                r[5] = r[0];
                r[6] = NEXP + 3;
                r[8] = -1;
                if (t % 2) r[9] = r[3];
                if (t > 0) r[4] = ids[(size_t) (t - 1) * KK + 4];   // the same id in two tokens
                if (t % 3 == 2) r[7] = 2;   // not a blob's id
            }
        }
    }
    int32_t* d_ids = dalloc<int32_t>(ids.size());
    ck(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    uint8_t* arena = dalloc<uint8_t>(S.slot * (size_t) NL * pool);
    std::vector<unsigned long long*> ptab(NL);
    for (int l = 0; l < NL; ++l) {
        std::vector<unsigned long long> p(NEXP, 0ull);
        for (int b = 0; b < pool; ++b) {
            uint8_t* d = arena + S.slot * (size_t) (l * pool + b);
            ck(cudaMemcpy(d, S.blobs + S.slot * (size_t) b, S.L.bytes, cudaMemcpyDeviceToDevice), "blob copy");
            if (b % 5 != 4) p[b * 3 + 1] = (unsigned long long) d;   // every fifth expert is not resident (its entries are skipped)
        }
        ptab[l] = dalloc<unsigned long long>(NEXP);
        ck(cudaMemcpy(ptab[l], p.data(), NEXP * 8, cudaMemcpyHostToDevice), "ptab");
    }
    k::DmPlan* plan = dalloc<k::DmPlan>(1);
    const int n = T * KK;
    float* out = dalloc<float>((size_t) k::kDmCap * H);
    float* ref = dalloc<float>((size_t) k::kDmCap * H);
    auto glue = [&](int l) {
        k::DmGlueArgs a;
        a.ids = d_ids; a.ptab = ptab[l]; a.n_tok = T; a.k = KK; a.n_expert = NEXP; a.plan = plan; a.xq = S.xq;
        k::dec_moe_glue(S.L, a, S.scr, out, n, s);
    };
    std::vector<uint32_t> h_out((size_t) n * H), h_ref((size_t) n * H);
    size_t bad = 0;
    int ngroups = 0;
    for (int l = 0; l < NL; l += 7) {
        ck(cudaMemset(out, 0xFF, (size_t) n * H * 4), "memset");
        ck(cudaMemset(ref, 0xFF, (size_t) n * H * 4), "memset");
        glue(l);
        ck(cudaStreamSynchronize(s), "glue");
        k::DmPlan P;
        ck(cudaMemcpy(&P, plan, sizeof P, cudaMemcpyDeviceToHost), "plan");
        ngroups = P.counts[0];
        {   // the plan against the plain grouping: groups in order of first appearance, entries in routing order
            std::vector<int> gid;
            std::vector<std::vector<int>> mem;
            std::vector<unsigned long long> ptr_h(NEXP);
            ck(cudaMemcpy(ptr_h.data(), ptab[l], NEXP * 8, cudaMemcpyDeviceToHost), "ptab");
            int nvalid = 0;
            for (int i = 0; i < n; ++i) {
                if (ids[i] < 0 || ids[i] >= NEXP || ptr_h[ids[i]] == 0) continue;
                bool again = false;   // a repeat within the token is skipped
                for (int j = i / KK * KK; j < i; ++j) again |= ids[j] == ids[i];
                if (again) continue;
                ++nvalid;
                size_t g = 0;
                while (g < gid.size() && gid[g] != ids[i]) ++g;
                if (g == gid.size()) { gid.push_back(ids[i]); mem.emplace_back(); }
                mem[g].push_back(i);
            }
            size_t pbad = P.counts[0] != (int) gid.size() || P.counts[1] != nvalid;
            int pos = 0;
            for (size_t g = 0; g < gid.size() && !pbad; ++g) {
                pbad += P.start[g] != pos || P.ptr[g] != ptr_h[gid[g]];
                for (int i : mem[g]) { pbad += P.dst[pos] != i || P.tok[pos] != i / KK; ++pos; }
            }
            if (pbad) { std::printf("  plan differs from the plain grouping at layer %d  FAIL\n", l); ++g_fail; }
        }
        k::native_expert_grouped(S.L, plan->ptr, plan->start, (const int32_t*) plan, plan->dst, plan->tok, n, n, S.xq,
                                 S.scr, ref, s);
        ck(cudaStreamSynchronize(s), "ref");
        ck(cudaMemcpy(h_out.data(), out, h_out.size() * 4, cudaMemcpyDeviceToHost), "out");
        ck(cudaMemcpy(h_ref.data(), ref, h_ref.size() * 4, cudaMemcpyDeviceToHost), "ref");
        for (int e = 0; e < P.counts[1]; ++e)
            for (int64_t c = 0; c < H; ++c) bad += h_out[(size_t) P.dst[e] * H + c] != h_ref[(size_t) P.dst[e] * H + c];
    }
    std::printf("glue %s%s%s/%s T %d pool %d (%d groups): rows vs native_expert_grouped: %s (%zu differ)\n", name_of(gu),
                up >= 0 ? "+" : "", up >= 0 ? name_of(up) : "", name_of(dt), T, pool, ngroups, bad ? "FAIL" : "bitwise equal",
                bad);
    g_fail += bad != 0;
    cudaGraph_t g;
    cudaGraphExec_t ge;
    ck(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal), "capture");
    for (int l = 0; l < NL; ++l) glue(l);
    ck(cudaStreamEndCapture(s, &g), "capture");
    ck(cudaGraphInstantiate(&ge, g, 0), "instantiate");
    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event");
    ck(cudaEventCreate(&e1), "event");
    std::vector<float> t;
    for (int i = 0; i < 20 + rounds; ++i) {
        const float us = launch_us(s, ge, e0, e1);
        if (i >= 20) t.push_back(us);
    }
    const double bytes = (double) ngroups * S.L.bytes;
    const float md = median(t);
    std::printf("  glue bench: %.2f us per call (median of %d graphs of 48; %d groups, %.1f MB of experts, %.0f GB/s)\n", md,
                rounds, ngroups, bytes / 1e6, bytes / md / 1e3);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    for (auto* p : ptab) cudaFree(p);
    cudaFree(arena); cudaFree(d_ids); cudaFree(plan); cudaFree(out); cudaFree(ref);
}

// ------------------------------------------------------------------------------------------------ --xl
// Routed-expert LoRA (dec_moe.hpp DmXl, xlora.hpp slices) on synthetic experts and synthetic slices, in glue_bench's window (T tokens x
// top-10 of a pool): rows 1 in 3 without the adapter's bit, one expert in 7 without a slice, the table's layer 2 of 3.  Checks:
//   - the glue launch with the adapter: an entry without the adapter (its row's mask, or no slice) has its output row BITWISE the base
//     launch's and its dy row untouched; a flagged entry's gate/up are the base's plus the slice's delta (a CPU fp64 reference of the
//     slice math on the same q8_1 row, 1e-3 of the row's scale) and its dy row is the fp64 reference of the slice's down delta of
//     silu(g) * u (the adapted g and u), its output row differs from the base's;
//   - the slices in mapped host memory instead of device memory, and native_expert_grouped with the gu hook (dec_moe_xl_gu_hook:
//     the layers the glue chain does not cover) on the glue launch's plan: the same bits;
//   - the peer window's items (dec_moe_peer_math_test with the same DmXl): every entry's output row and every dy row bitwise the glue's,
//     the heat counters equal to the glue's and, summed, to the number of flagged entries;
//   - dec_moe_xl_add: base output + sum_j w * dy over the flagged entries (the combine's kernel order, within 1e-5 relative).
uint16_t f32_to_f16(float v) {
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int e = (int) ((u >> 23) & 0xff) - 127 + 15;
    if (e <= 0) return (uint16_t) sign;
    if (e >= 31) return (uint16_t) (sign | 0x7bffu);
    return (uint16_t) (sign | ((uint32_t) e << 10) | ((u >> 13) & 0x3ffu));
}
double f16_to_f32(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp((double) m, -24) : e == 31 ? INFINITY : std::ldexp((double) (m | 1024), e - 25);
    return (h & 0x8000) ? -v : v;
}

constexpr int kXlRank = 16;
size_t xl_gu_bytes(int r, int H, int I) { return (size_t) r * H + (size_t) r * (H / 32) * 2 + (size_t) 2 * I * r + (size_t) 2 * I * 4; }
size_t xl_dn_bytes(int r, int H, int I) { return (size_t) r * I + (size_t) r * (I / 32) * 2 + (size_t) H * r + (size_t) H * 4; }

// one slice: gate_up record (A int8 [r][H] | A f16 [r][H/32] | B int8 [2I][r] | B f32 [2I]) then the down record (in I, out H)
std::vector<uint8_t> xl_make_slice(std::mt19937& rng, int r, int H, int I) {
    std::vector<uint8_t> v(xl_gu_bytes(r, H, I) + xl_dn_bytes(r, H, I));
    size_t o = 0;
    auto rec = [&](int in, int out) {
        for (size_t i = 0; i < (size_t) r * in; ++i) v[o + i] = (uint8_t) (int8_t) ((int) (rng() % 61) - 30);
        o += (size_t) r * in;
        for (size_t i = 0; i < (size_t) r * (in / 32); ++i) {
            const uint16_t h = f32_to_f16(0.002f + 0.008f * (float) (rng() % 1000) / 1000.f);
            std::memcpy(&v[o + 2 * i], &h, 2);
        }
        o += (size_t) r * (in / 32) * 2;
        for (size_t i = 0; i < (size_t) out * r; ++i) v[o + i] = (uint8_t) (int8_t) ((int) (rng() % 61) - 30);
        o += (size_t) out * r;
        for (int i = 0; i < out; ++i) {
            const float b = 0.001f + 0.003f * (float) (rng() % 1000) / 1000.f;
            std::memcpy(&v[o + 4 * (size_t) i], &b, 4);
        }
        o += (size_t) out * 4;
    };
    rec(H, 2 * I);
    rec(I, H);
    return v;
}

// the slice math in fp64 (xlora_dev.cuh's contract): gate / up deltas of a q8_1 row, and the down delta of an f32 h
void xl_ref_gu(const uint8_t* sl, const uint8_t* xrow, double s, int r, int H, int I, std::vector<double>& dg, std::vector<double>& du) {
    const int nb = H / 32;
    const int8_t* aq = (const int8_t*) sl;
    const uint8_t* as = sl + (size_t) r * H;
    const int8_t* bq = (const int8_t*) (as + (size_t) r * nb * 2);
    const uint8_t* bs = (const uint8_t*) (bq + (size_t) 2 * I * r);
    std::vector<double> z(r, 0.0);
    for (int k = 0; k < r; ++k)
        for (int b = 0; b < nb; ++b) {
            uint16_t a16, d16;
            std::memcpy(&a16, as + 2 * ((size_t) k * nb + b), 2);
            std::memcpy(&d16, xrow + (size_t) b * 36, 2);   // q8_1: half d, half s, int8 qs[32]
            long dot = 0;
            for (int i = 0; i < 32; ++i) dot += (long) aq[(size_t) k * H + b * 32 + i] * (long) (int8_t) xrow[(size_t) b * 36 + 4 + i];
            z[k] += f16_to_f32(a16) * f16_to_f32(d16) * (double) dot;
        }
    dg.assign(I, 0.0);
    du.assign(I, 0.0);
    for (int o = 0; o < 2 * I; ++o) {
        float sb;
        std::memcpy(&sb, bs + 4 * (size_t) o, 4);
        double a = 0.0;
        for (int k = 0; k < r; ++k) a += (double) bq[(size_t) o * r + k] * z[k];
        (o < I ? dg[o] : du[o - I]) = s * sb * a;
    }
}
void xl_ref_dy(const uint8_t* sl, const std::vector<double>& h, double s, int r, int H, int I, std::vector<double>& dy) {
    const uint8_t* dn = sl + xl_gu_bytes(r, H, I);
    const int nb = I / 32;
    const int8_t* aq = (const int8_t*) dn;
    const uint8_t* as = dn + (size_t) r * I;
    const int8_t* bq = (const int8_t*) (as + (size_t) r * nb * 2);
    const uint8_t* bs = (const uint8_t*) (bq + (size_t) H * r);
    std::vector<double> z(r, 0.0);
    for (int k = 0; k < r; ++k)
        for (int b = 0; b < nb; ++b) {
            uint16_t a16;
            std::memcpy(&a16, as + 2 * ((size_t) k * nb + b), 2);
            double dot = 0.0;
            for (int i = 0; i < 32; ++i) dot += (double) aq[(size_t) k * I + b * 32 + i] * h[b * 32 + i];
            z[k] += f16_to_f32(a16) * dot;
        }
    dy.assign(H, 0.0);
    for (int o = 0; o < H; ++o) {
        float sb;
        std::memcpy(&sb, bs + 4 * (size_t) o, 4);
        double a = 0.0;
        for (int k = 0; k < r; ++k) a += (double) bq[(size_t) o * r + k] * z[k];
        dy[o] = s * sb * a;
    }
}

void xl_check(cudaStream_t s, std::mt19937& rng, int gu, int dt, int ff, int T, int pool, int64_t hidden = 2560) {
    const int H = (int) hidden, I = ff, r = kXlRank;
    if (!k::dec_moe_formats_ok(gu, dt, H, ff, -1)) {
        std::printf("xl %s/%s ff %d: not a shape the glue launches cover  FAIL\n", name_of(gu), name_of(dt), ff);
        ++g_fail;
        return;
    }
    const int KK = 10, NEXP = 256, n = T * KK, LAYER = 2, NLAY = 3;
    Setup S(gu, dt, H, ff, T, KK, pool, rng, s);
    std::vector<int32_t> ids(k::kDmCap, -1);
    {
        std::vector<int> ord(pool);
        for (int t = 0; t < T; ++t) {
            std::iota(ord.begin(), ord.end(), 0);
            std::shuffle(ord.begin(), ord.end(), rng);
            for (int j = 0; j < KK; ++j) ids[(size_t) t * KK + j] = ord[j % pool] * 3 + 1;
        }
    }
    int32_t* d_ids = dalloc<int32_t>(ids.size());
    ck(cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    std::vector<unsigned long long> p(NEXP, 0ull);
    for (int b = 0; b < pool; ++b)
        if (b % 5 != 4) p[b * 3 + 1] = (unsigned long long) (S.blobs + S.slot * (size_t) b);
    unsigned long long* ptab = dalloc<unsigned long long>(NEXP);
    ck(cudaMemcpy(ptab, p.data(), NEXP * 8, cudaMemcpyHostToDevice), "ptab");
    k::DmPlan* plan = dalloc<k::DmPlan>(1);
    // The layers the glue chain does not cover (the prod formats: Q5_K / Q6_K at ff 512) run native_expert_grouped on a plan the glue launch
    // would have made: built here on the host (CUDA0's resident entries grouped by expert, in expert order; the others are in no group).
    const bool via_glue = k::dec_moe_glue_ok(S.L);
    if (!via_glue) {
        k::DmPlan hp;
        std::memset(&hp, 0, sizeof hp);
        for (int i = 0; i < k::kDmCap; ++i) hp.kind[i] = -2;
        int g = 0, e = 0;
        for (int id = 0; id < NEXP; ++id) {
            if (p[id] == 0ull) continue;
            const int e0 = e;
            for (int ent = 0; ent < n; ++ent)
                if (ids[ent] == id) { hp.dst[e] = ent; hp.tok[e] = ent / KK; hp.kind[ent] = 0; ++e; }
            if (e == e0) continue;
            hp.ptr[g] = p[id];
            hp.start[g] = e0;
            ++g;
        }
        hp.start[g] = e;
        hp.counts[0] = g;
        hp.counts[1] = e;
        ck(cudaMemcpy(plan, &hp, sizeof hp, cudaMemcpyHostToDevice), "plan");
    }
    // slices: per pool expert one (device copy and a mapped host copy), expert b*3+1; every seventh has none
    const size_t sbytes = xl_gu_bytes(r, H, I) + xl_dn_bytes(r, H, I), sslot = (sbytes + 255) & ~(size_t) 255;
    std::vector<std::vector<uint8_t>> slices;
    uint8_t* sl_dev = dalloc<uint8_t>(sslot * pool);
    uint8_t* sl_host = nullptr;
    ck(cudaHostAlloc((void**) &sl_host, sslot * pool, cudaHostAllocMapped | cudaHostAllocPortable), "slices");
    std::vector<uint64_t> tab_dev((size_t) NLAY * NEXP, 0ull), tab_host((size_t) NLAY * NEXP, 0ull);
    for (int b = 0; b < pool; ++b) {
        slices.push_back(xl_make_slice(rng, r, H, I));
        ck(cudaMemcpy(sl_dev + sslot * b, slices.back().data(), sbytes, cudaMemcpyHostToDevice), "slice");
        std::memcpy(sl_host + sslot * b, slices.back().data(), sbytes);
        if (b % 7 == 3) continue;   // no slice
        tab_dev[(size_t) LAYER * NEXP + b * 3 + 1] = (uint64_t) (sl_dev + sslot * b);
        tab_host[(size_t) LAYER * NEXP + b * 3 + 1] = (uint64_t) (sl_host + sslot * b);
    }
    uint64_t *xtab_dev = dalloc<uint64_t>(tab_dev.size()), *xtab_host = dalloc<uint64_t>(tab_host.size());
    ck(cudaMemcpy(xtab_dev, tab_dev.data(), tab_dev.size() * 8, cudaMemcpyHostToDevice), "xtab");
    ck(cudaMemcpy(xtab_host, tab_host.data(), tab_host.size() * 8, cudaMemcpyHostToDevice), "xtab");
    uint32_t* rm = nullptr;
    ck(cudaHostAlloc((void**) &rm, 4 * 64, cudaHostAllocMapped | cudaHostAllocPortable), "row mask");
    const uint32_t MASK = 8u;
    for (int t = 0; t < T; ++t) rm[t] = t % 3 == 1 ? 0u : MASK | (t % 2 ? 1u : 0u);
    const size_t zh_floats = (size_t) k::kDmCap * (k::kDmXlMaxRank + ff);
    // the split form's fork stream and events (DmXl::fork_*): the hook's down-delta kernel on a second stream, joined before the host syncs
    cudaStream_t aux = nullptr;
    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    ck(cudaStreamCreateWithFlags(&aux, cudaStreamNonBlocking), "aux");
    ck(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming), "ev");
    ck(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming), "ev");
    auto mk = [&](const uint64_t* xt, float* dy, uint32_t* hit, uint32_t flags = 0, uint32_t* hdev = nullptr, bool fork = false) {
        k::DmXl x;
        x.xtab = xt; x.row_mask = rm; x.mask = MASK; x.s_gu = 2.0f; x.s_dn = 1.5f; x.n_expert = NEXP; x.rank = r; x.layer = LAYER;
        x.flags = flags; x.hdev = hdev; x.n_layers = NLAY;
        if (fork) { x.fork_stream = aux; x.fork_ev = ev_fork; x.join_ev = ev_join; }
        float* zh = dalloc<float>(zh_floats);
        ck(cudaMemset(zh, 0, zh_floats * 4), "zh");
        x.dy = dy; x.z = zh; x.xh = zh + (size_t) k::kDmCap * k::kDmXlMaxRank; x.xhit = hit;
        return x;
    };
    auto hit_alloc = [&]() {
        uint32_t* h = nullptr;
        ck(cudaHostAlloc((void**) &h, 4 * (size_t) NLAY * NEXP, cudaHostAllocMapped | cudaHostAllocPortable), "xhit");
        std::memset(h, 0, 4 * (size_t) NLAY * NEXP);
        return h;
    };
    const size_t dyn = (size_t) k::kDmCap * H;
    float *dy_g = dalloc<float>(dyn), *dy_h = dalloc<float>(dyn), *dy_p = dalloc<float>(dyn);
    for (float* d : {dy_g, dy_h, dy_p}) ck(cudaMemset(d, 0xFF, dyn * 4), "dy");
    uint32_t *hit_g = hit_alloc(), *hit_h = hit_alloc(), *hit_p = hit_alloc();
    float *out0 = dalloc<float>((size_t) k::kDmCap * H), *outx = dalloc<float>((size_t) k::kDmCap * H),
          *outh = dalloc<float>((size_t) k::kDmCap * H), *outp = dalloc<float>((size_t) k::kDmCap * H);
    const size_t fa = ((size_t) n * ff * 4 + 255) & ~(size_t) 255;
    // CUDA0's launch sequence of the layer: dec_moe_glue, or native_expert_grouped with the adapter's gu hook on the host-built plan
    auto glue = [&](float* out, const k::DmXl* xl) {
        ck(cudaMemset(out, 0xFF, (size_t) n * H * 4), "memset");
        if (via_glue) {
            k::DmGlueArgs a;
            a.ids = d_ids; a.ptab = ptab; a.n_tok = T; a.k = KK; a.n_expert = NEXP; a.plan = plan; a.xq = S.xq;
            if (xl != nullptr) a.xl = *xl;
            k::dec_moe_glue(S.L, a, S.scr, out, n, s);
            if (xl != nullptr) k::dec_moe_xl_join(*xl, s);
        } else {
            k::DmXlHook hk;
            if (xl != nullptr) { hk.xl = *xl; hk.plan = plan; hk.ids = d_ids; hk.xq = S.xq; hk.n_embd = H; hk.n_ff = ff; hk.cap = n; }
            const k::NativeGuHook prev = k::native_grouped_set_gu_hook(xl != nullptr ? k::NativeGuHook{&k::dec_moe_xl_gu_hook, &hk} : k::NativeGuHook{});
            k::native_expert_grouped(S.L, plan->ptr, plan->start, (const int32_t*) plan, plan->dst, plan->tok, n, n, S.xq, S.scr, out, s);
            k::native_grouped_set_gu_hook(prev);
            if (xl != nullptr) k::dec_moe_xl_join(*xl, s);
        }
        ck(cudaStreamSynchronize(s), "glue");
    };
    auto fetch = [&](const float* d, size_t cnt) {
        std::vector<uint32_t> h(cnt);
        ck(cudaMemcpy(h.data(), d, cnt * 4, cudaMemcpyDeviceToHost), "fetch");
        return h;
    };
    auto fetchf = [&](const uint8_t* d, size_t cnt) {
        std::vector<float> h(cnt);
        ck(cudaMemcpy(h.data(), d, cnt * 4, cudaMemcpyDeviceToHost), "fetch");
        return h;
    };
    glue(out0, nullptr);
    k::DmPlan P;
    ck(cudaMemcpy(&P, plan, sizeof P, cudaMemcpyDeviceToHost), "plan");
    const int ne = P.counts[1];
    const auto g0 = fetchf(S.scr, (size_t) n * ff), u0 = fetchf(S.scr + fa, (size_t) n * ff);
    const auto b0 = fetch(out0, (size_t) n * H);
    const k::DmXl xg = mk(xtab_dev, dy_g, hit_g);
    glue(outx, &xg);
    const auto g1 = fetchf(S.scr, (size_t) n * ff), u1 = fetchf(S.scr + fa, (size_t) n * ff);
    const auto bx = fetch(outx, (size_t) n * H);
    const k::DmXl xh = mk(xtab_host, dy_h, hit_h);
    glue(outh, &xh);
    const auto bh = fetch(outh, (size_t) n * H);
    // the first form (one block an entry, kXlPerEntry): the same bits as the grouped form
    float *dy_e = dalloc<float>(dyn), *oute = dalloc<float>((size_t) k::kDmCap * H);
    ck(cudaMemset(dy_e, 0xFF, dyn * 4), "dy");
    uint32_t* hit_e = hit_alloc();
    {
        const k::DmXl xe = mk(xtab_dev, dy_e, hit_e, k::kXlPerEntry);
        glue(oute, &xe);
    }
    const auto be = fetch(oute, (size_t) n * H);
    const auto de = fetch(dy_e, dyn);
    // the split form (K1 / K2 on a fork stream) on the same launch path: the same rows, dy rows and heat as the single kernel
    float *dy_f = dalloc<float>(dyn), *outf = dalloc<float>((size_t) k::kDmCap * H);
    ck(cudaMemset(dy_f, 0xFF, dyn * 4), "dy");
    uint32_t* hit_f = hit_alloc();
    {
        const k::DmXl xf = mk(xtab_dev, dy_f, hit_f, 0, nullptr, true);
        glue(outf, &xf);
    }
    const auto bf = fetch(outf, (size_t) n * H);
    const auto df = fetch(dy_f, dyn);
    // native_expert_grouped with the gu hook (the layers the glue chain does not cover) on the plan the glue launch left
    float *dy_k = dalloc<float>(dyn), *outk = dalloc<float>((size_t) k::kDmCap * H);
    ck(cudaMemset(dy_k, 0xFF, dyn * 4), "dy");
    ck(cudaMemset(outk, 0xFF, (size_t) n * H * 4), "memset");
    uint32_t* hit_k = hit_alloc();
    uint32_t* hdev_k = dalloc<uint32_t>((size_t) NLAY * NEXP);   // the grouped hook counts in device memory (DmXl::hdev)
    {
        const k::DmXl xk = mk(xtab_dev, dy_k, hit_k, 0, hdev_k);
        k::DmXlHook hk;
        hk.xl = xk; hk.plan = plan; hk.ids = d_ids; hk.xq = S.xq; hk.n_embd = H; hk.n_ff = ff; hk.cap = n;
        const k::NativeGuHook prev = k::native_grouped_set_gu_hook({&k::dec_moe_xl_gu_hook, &hk});
        k::native_expert_grouped(S.L, plan->ptr, plan->start, (const int32_t*) plan, plan->dst, plan->tok, n, n, S.xq, S.scr, outk, s);
        k::native_grouped_set_gu_hook(prev);
        ck(cudaStreamSynchronize(s), "grouped hook");
    }
    const auto bk = fetch(outk, (size_t) n * H);
    const auto dk = fetch(dy_k, dyn);
    // the grouped hook, split
    float *dy_kf = dalloc<float>(dyn), *outkf = dalloc<float>((size_t) k::kDmCap * H);
    ck(cudaMemset(dy_kf, 0xFF, dyn * 4), "dy");
    ck(cudaMemset(outkf, 0xFF, (size_t) n * H * 4), "memset");
    uint32_t* hit_kf = hit_alloc();
    {
        const k::DmXl xkf = mk(xtab_dev, dy_kf, hit_kf, 0, nullptr, true);
        k::DmXlHook hk;
        hk.xl = xkf; hk.plan = plan; hk.ids = d_ids; hk.xq = S.xq; hk.n_embd = H; hk.n_ff = ff; hk.cap = n;
        const k::NativeGuHook prev = k::native_grouped_set_gu_hook({&k::dec_moe_xl_gu_hook, &hk});
        k::native_expert_grouped(S.L, plan->ptr, plan->start, (const int32_t*) plan, plan->dst, plan->tok, n, n, S.xq, S.scr, outkf, s);
        k::native_grouped_set_gu_hook(prev);
        k::dec_moe_xl_join(xkf, s);
        ck(cudaStreamSynchronize(s), "grouped hook split");
    }
    const auto bkf = fetch(outkf, (size_t) n * H);
    const auto dkf = fetch(dy_kf, dyn);
    // the peer window's items over the same groups
    std::vector<unsigned long long> g_ptr(P.ptr, P.ptr + P.counts[0]);
    std::vector<int32_t> g_start(P.start, P.start + P.counts[0] + 1);
    unsigned long long* d_gptr = dalloc<unsigned long long>(g_ptr.size() + 1);
    int32_t *d_start = dalloc<int32_t>(g_start.size()), *d_tok = dalloc<int32_t>(k::kDmCap), *d_dst = dalloc<int32_t>(k::kDmCap);
    ck(cudaMemcpy(d_gptr, g_ptr.data(), g_ptr.size() * 8, cudaMemcpyHostToDevice), "gptr");
    ck(cudaMemcpy(d_start, g_start.data(), g_start.size() * 4, cudaMemcpyHostToDevice), "gstart");
    ck(cudaMemcpy(d_tok, P.tok, k::kDmCap * 4, cudaMemcpyHostToDevice), "gtok");
    ck(cudaMemcpy(d_dst, P.dst, k::kDmCap * 4, cudaMemcpyHostToDevice), "gdst");
    const size_t pbytes = (size_t) k::kDmCap * ff * 2 * 4 + 4096;
    uint8_t* pscr = dalloc<uint8_t>(pbytes);
    ck(cudaMemset(pscr, 0, pbytes), "pscr");
    const k::DmXl xp = mk(xtab_dev, dy_p, hit_p);
    float *dy_pe = dalloc<float>(dyn), *outpe = dalloc<float>((size_t) k::kDmCap * H);
    ck(cudaMemset(dy_pe, 0xFF, dyn * 4), "dy");
    uint32_t* hit_pe = hit_alloc();
    const k::DmXl xpe = mk(xtab_dev, dy_pe, hit_pe, k::kXlPerEntry);
    ck(cudaMemset(outp, 0xFF, (size_t) n * H * 4), "memset");
    k::dec_moe_peer_math_test(S.L, d_gptr, d_start, (int) g_ptr.size(), d_tok, d_dst, S.xq, pscr, outp, s, false, &xp, d_ids);
    ck(cudaStreamSynchronize(s), "peer");
    const auto bp = fetch(outp, (size_t) n * H);
    ck(cudaMemset(outpe, 0xFF, (size_t) n * H * 4), "memset");
    k::dec_moe_peer_math_test(S.L, d_gptr, d_start, (int) g_ptr.size(), d_tok, d_dst, S.xq, pscr, outpe, s, false, &xpe, d_ids);
    ck(cudaStreamSynchronize(s), "peer per-entry");
    const auto bpe = fetch(outpe, (size_t) n * H);
    const auto dpe = fetch(dy_pe, dyn);
    const auto dg = fetch(dy_g, dyn), dh = fetch(dy_h, dyn), dpp = fetch(dy_p, dyn);
    std::vector<uint8_t> xq_h((size_t) T * (H / 32) * 36);
    ck(cudaMemcpy(xq_h.data(), S.xq, xq_h.size(), cudaMemcpyDeviceToHost), "xq");
    size_t bad_plain = 0, bad_gu = 0, bad_dy = 0, bad_tier = 0, bad_dy_untouched = 0, same_as_base = 0, nflag = 0, nplain = 0;
    for (int e = 0; e < ne; ++e) {
        const int ent = P.dst[e], tok = ent / KK, eid = ids[ent];
        const uint64_t sl = tab_dev[(size_t) LAYER * NEXP + eid];
        const bool fl = (rm[tok] & MASK) != 0u && sl != 0ull;
        (fl ? nflag : nplain) += 1;
        bool differs = false;
        for (int c = 0; c < H; ++c) {
            const size_t i = (size_t) ent * H + c;
            bad_tier += (bx[i] != bh[i]) + (bx[i] != bp[i]) + (bx[i] != bk[i]) + (bx[i] != be[i]) + (bp[i] != bpe[i]) + (bx[i] != bf[i]) + (bk[i] != bkf[i]);
            if (!fl) bad_plain += bx[i] != b0[i];
            differs |= bx[i] != b0[i];
        }
        for (int c = 0; c < H; ++c) {
            const size_t i = (size_t) ent * H + c;
            bad_tier += (dg[i] != dh[i]) + (dg[i] != dpp[i]) + (dg[i] != dk[i]) + (dg[i] != de[i]) + (dpp[i] != dpe[i]) + (dg[i] != df[i]) + (dk[i] != dkf[i]);
            if (!fl) bad_dy_untouched += dg[i] != 0xFFFFFFFFu;
        }
        if (!fl) continue;
        same_as_base += !differs;
        const uint8_t* slh = slices[(size_t) (eid - 1) / 3].data();
        std::vector<double> rg, ru, hh(ff), rdy;
        xl_ref_gu(slh, xq_h.data() + (size_t) tok * (H / 32) * 36, 2.0, r, H, I, rg, ru);
        double scale = 0.0;
        for (int i = 0; i < ff; ++i) scale = std::max(scale, std::fabs((double) g0[(size_t) e * ff + i]) + std::fabs((double) u0[(size_t) e * ff + i]));
        for (int i = 0; i < ff; ++i) {
            const size_t q = (size_t) e * ff + i;
            bad_gu += std::fabs((double) g1[q] - ((double) g0[q] + rg[i])) > 1e-3 * scale ||
                      std::fabs((double) u1[q] - ((double) u0[q] + ru[i])) > 1e-3 * scale;
            const double g = g1[q], u = u1[q];
            hh[i] = g / (1.0 + std::exp(-g)) * u;
        }
        xl_ref_dy(slh, hh, 1.5, r, H, I, rdy);
        double dmax = 0.0;
        for (int c = 0; c < H; ++c) dmax = std::max(dmax, std::fabs(rdy[c]));
        for (int c = 0; c < H; ++c) {
            float v;
            std::memcpy(&v, &dg[(size_t) ent * H + c], 4);
            bad_dy += std::fabs((double) v - rdy[c]) > 1e-3 * dmax;
        }
    }
    size_t hit_sum_g = 0, bad_hit = 0;
    for (size_t i = 0; i < (size_t) NLAY * NEXP; ++i) {
        hit_sum_g += hit_g[i];
        bad_hit += (hit_g[i] != hit_h[i]) + (hit_g[i] != hit_p[i]) + (hit_g[i] != hit_e[i]) + (hit_g[i] != hit_pe[i]) + (hit_g[i] != hit_f[i]) + (hit_g[i] != hit_kf[i]);
    }
    {   // the grouped hook's device counters equal the glue launch's mapped ones
        std::vector<uint32_t> hk((size_t) NLAY * NEXP);
        ck(cudaMemcpy(hk.data(), hdev_k, hk.size() * 4, cudaMemcpyDeviceToHost), "hdev");
        for (size_t i = 0; i < hk.size(); ++i) bad_hit += hk[i] != hit_g[i];
    }
    // dec_moe_xl_add on CUDA0's rows: kinds 0 for the planned entries, -2 for the others
    size_t bad_add = 0;
    {
        k::DmPlan P2 = P;
        for (int i = 0; i < k::kDmCap; ++i) P2.kind[i] = -2;
        for (int e = 0; e < ne; ++e) P2.kind[P.dst[e]] = 0;
        k::DmPlan* plan2 = dalloc<k::DmPlan>(1);
        ck(cudaMemcpy(plan2, &P2, sizeof P2, cudaMemcpyHostToDevice), "plan2");
        std::vector<float> w(k::kDmCap, 0.f), base((size_t) T * H);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& v : w) v = 0.1f + 0.1f * nd(rng);
        for (auto& v : base) v = nd(rng);
        float *d_w = dalloc<float>(w.size()), *d_o = dalloc<float>(base.size());
        ck(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice), "w");
        ck(cudaMemcpy(d_o, base.data(), base.size() * 4, cudaMemcpyHostToDevice), "base");
        k::dec_moe_xl_add(xg, plan2, d_ids, d_w, nullptr, d_o, H, KK, T, s);
        ck(cudaStreamSynchronize(s), "xl_add");
        // the programmatic-dependent form (the engine's, PDL windows): the same bits
        float* d_o2 = dalloc<float>(base.size());
        ck(cudaMemcpy(d_o2, base.data(), base.size() * 4, cudaMemcpyHostToDevice), "base");
        k::dec_moe_xl_add(xg, plan2, d_ids, d_w, nullptr, d_o2, H, KK, T, s, true);
        ck(cudaStreamSynchronize(s), "xl_add dep");
        std::vector<float> got2(base.size());
        ck(cudaMemcpy(got2.data(), d_o2, got2.size() * 4, cudaMemcpyDeviceToHost), "got2");
        std::vector<float> got(base.size());
        ck(cudaMemcpy(got.data(), d_o, got.size() * 4, cudaMemcpyDeviceToHost), "got");
        bad_add += std::memcmp(got.data(), got2.data(), got.size() * 4) != 0;
        std::vector<float> dyf(dyn);
        ck(cudaMemcpy(dyf.data(), dy_g, dyn * 4, cudaMemcpyDeviceToHost), "dyf");
        std::vector<int> planned(k::kDmCap, 0);
        for (int e = 0; e < ne; ++e) planned[P.dst[e]] = 1;
        for (int t = 0; t < T; ++t)
            for (int c = 0; c < H; ++c) {
                double sum = 0.0, mag = 0.0;
                bool any = false;
                for (int j = 0; j < KK; ++j) {
                    const int ent = t * KK + j;
                    if (!planned[ent] || !(rm[t] & MASK) || tab_dev[(size_t) LAYER * NEXP + ids[ent]] == 0ull) continue;
                    sum += (double) w[ent] * dyf[(size_t) ent * H + c];
                    mag += std::fabs((double) w[ent] * dyf[(size_t) ent * H + c]);
                    any = true;
                }
                const double want = (double) base[(size_t) t * H + c] + sum;
                bad_add += std::fabs((double) got[(size_t) t * H + c] - want) > 1e-5 * (std::fabs((double) base[(size_t) t * H + c]) + mag) + 1e-30 ||
                           (!any && got[(size_t) t * H + c] != base[(size_t) t * H + c]);
            }
    }
    const bool bad = bad_plain || bad_gu || bad_dy || bad_tier || bad_dy_untouched || same_as_base || bad_hit || bad_add ||
                     nflag == 0 || (nplain == 0 && T > 1) || hit_sum_g != nflag;   // (T 1: all entries may be flagged)
    std::printf("xl %s/%s ff %d T %d pool %d: %d entries (%zu flagged): plain rows %zu differ, dy of plain %zu written, gate/up vs ref %zu, "
                "dy vs ref %zu, tiers (host slices, peer items, grouped hook, the per-entry form of glue and peer, the split form of glue and the grouped hook) %zu differ, heat %zu/%zu (%zu), flagged rows equal to base %zu, xl_add %zu: %s\n",
                name_of(gu), name_of(dt), ff, T, pool, ne, nflag, bad_plain, bad_dy_untouched, bad_gu, bad_dy, bad_tier, hit_sum_g,
                nflag, bad_hit, same_as_base, bad_add, bad ? "FAIL" : "ok");
    g_fail += bad;
}

}  // namespace

constexpr int kGlueBenchRows = 12;   // the window rows the glue bench times (1 .. this)

int main(int argc, char** argv) {
    bool do_bench = false, gu2 = false, do_glue = false, glue_one = false, do_xl = false;
    int glue_t = 3, glue_pool = 22, wide = 0, wide_type = 40, wide_phase = 0;
    BenchOptions bo;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--glue") { bo.down = 20; bo.ff = 640; }   // the shape the glue launches cover
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto num = [&](int& dst) { if (i + 1 < argc) dst = std::atoi(argv[++i]); };
        if (a == "--bench") do_bench = true;
        else if (a == "--wide") num(wide);
        else if (a == "--wide-type") num(wide_type);   // 40 NVFP4, 46 MXFP8
        else if (a == "--wide-phase") num(wide_phase);   // 1 gate/up + SwiGLU, 2 down
        else if (a == "--glue") do_glue = true;
        else if (a == "--xl") do_xl = true;
        else if (a == "--glue-t") { num(glue_t); glue_one = true; }
        else if (a == "--glue-pool") num(glue_pool);
        else if (a == "--exp" && i + 1 < argc) {   // --exp NAME=V
            const std::string kv = argv[++i];
            const size_t eq = kv.find('=');
            if (eq != std::string::npos) basalt::core::diagnostics().exp[kv.substr(0, eq)] = std::atof(kv.c_str() + eq + 1);
        }
        else if (a == "--gu2") gu2 = true;   // also check the gate/up pair kernel (2560-value rows only)
        else if (a == "--bench-gu") { num(bo.gu); glue_one = true; }
        else if (a == "--bench-down") { num(bo.down); glue_one = true; }
        else if (a == "--bench-ff") { num(bo.ff); glue_one = true; }
        else if (a == "--bench-t") num(bo.t);
        else if (a == "--bench-gy") num(bo.gy);
        else if (a == "--bench-phase") num(bo.phase);
        else if (a == "--bench-sizes" && i + 1 < argc) bo.sizes = argv[++i];
        else if (a == "--bench-ab" && i + 1 < argc) bo.ab = argv[++i];
        else {
            std::printf("usage: native_grouped_parity [--wide ROWS [--wide-type 40|46] [--wide-phase 1|2]] [--gu2] [--glue [--glue-t N] [--glue-pool N]] [--xl] [--bench [--bench-gu N] "
                        "[--bench-down N] [--bench-ff N] [--bench-t N] [--bench-gy N] [--bench-phase N] [--bench-sizes LIST] [--bench-ab gu2]]\n");
            return 2;
        }
    }
    cudaStream_t s;
    ck(cudaStreamCreate(&s), "stream");
    std::mt19937 rng(316);
    if (wide > 0) {   // only the wide batch call: its bits against v1 and its timing
        bench_wide(s, rng, wide, wide_type, wide_phase);
        std::printf("native_grouped_parity: %d failures\n", g_fail);
        return g_fail ? 1 : 0;
    }
    if (do_xl) {   // only the routed-expert LoRA hooks: the glue launch and the peer window's items, flagged and plain entries
        for (int gu : {16, 21, 22})
            for (int dt : {20, 42})
                for (int T : {1, 3, 8, 12}) xl_check(s, rng, gu, dt, 640, T, glue_pool);
        // the prod formats (Qwen4-35B-A3B Q5_K_XL: Q5_K gate/up + Q6_K down; the last layers Q6_K / Q6_K), n_embd 2048, ff 512: no glue chain
        for (int gu : {13, 14})
            for (int T : {1, 3, 8, 12}) xl_check(s, rng, gu, 14, 512, T, glue_pool, 2048);
        std::printf("native_grouped_parity: %d failures\n", g_fail);
        return g_fail ? 1 : 0;
    }
    if (do_glue) {   // only the engine-shaped glue call: no format sweep
        if (glue_one) {   // one configuration, as the options give it
            glue_bench(s, rng, bo.gu, bo.down, bo.ff, glue_t, glue_pool, 60);
        } else {   // every format pair the launches cover, every window width
            for (int gu : {16, 17, 18, 21, 22, 42})
                for (int dt : {20, 42, 6})
                    for (int T = 1; T <= kGlueBenchRows; ++T) glue_bench(s, rng, gu, dt, 640, T, glue_pool, 20);
            for (int T = 1; T <= kGlueBenchRows; ++T) glue_bench(s, rng, 21, 20, 640, T, glue_pool, 20, true);   // odd ids
            // a layer of IQ2_S gate with IQ2_XXS up (UD-IQ1_S)
            for (int T = 1; T <= kGlueBenchRows; ++T) glue_bench(s, rng, 22, 42, 640, T, glue_pool, 20, T == 5, 16);
            for (int T : {1, 3, 8, 12}) glue_bench(s, rng, 40, 40, 512, T, glue_pool, 20, false, -1, 2048);
        }
        std::printf("native_grouped_parity: %d failures\n", g_fail);
        return g_fail ? 1 : 0;
    }
    for (int gu : {16, 17, 18, 21, 22, 23, 29, 42, 10, 11, 12, 13, 14, 8})        // GU_FMTS
        for (int dt : {20, 23, 42, 7, 6, 8, 10, 11, 13, 18}) check(gu, dt, 512, 256, s, rng);   // D_FMTS; 256-value blocks: n_ff % 256
    check(14, 8, 2560, 640, s, rng);                                    // Q6_K gate/up, a model's shape
    for (int gu : {22, 18, 23}) check(gu, 6, 2560, 640, s, rng);        // Q5_0 down at a model's shape
    for (int dt : {10, 11, 18, 22, 16, 17, 19}) check(19, dt, 5120, 2304, s, rng);   // 5120 x 2304 experts: IQ1_S gate/up, K-quant / i-quant down
    for (int gu : {16, 17, 18, 21, 22, 42}) check(gu, 10, 5120, 2304, s, rng);   // the gate/up pair kernel at 5120-value rows
    check(40, 40, 512, 256, s, rng);                                    // NVFP4: its own pair, with the scale tail
    check(21, 20, 2560, 640, s, rng);                                   // a model's shapes
    check(40, 40, 2560, 640, s, rng);
    for (const int ty : {40, 46})   // NVFP4's (down) and MXFP8's own order at Inkling's shape
        for (const int t : {1, 3, 64}) check_invariant(ty, 2304, 1152, t, s, rng);
    for (const auto& [gu, dt] : {std::pair{21, 20}, {12, 8}, {22, 42}}) check_hidden(gu, dt, 2560, 640, s, rng);
    check(21, 23, 2560, 768, s, rng);
    check(18, 20, 2560, 640, s, rng);
    check(18, 20, 512, 256, s, rng, 12);                                // groups of more than 8 entries
    {   // --gu2: the new launches take native_gu2_kernel (2560-value rows only), v1 the multi kernel
        if (gu2) {
            for (int gu : {16, 17, 18, 21, 22, 42})
                for (int dt : {20, 42, 6}) check(gu, dt, 2560, 640, s, rng, gu == 18 ? 8 : 6);
            check(22, 20, 2560, 512, s, rng, 3);
        }
    }
    if (do_bench) bench(s, rng, bo);
    std::printf("native_grouped_parity: %d failures\n", g_fail);
    cudaStreamDestroy(s);
    return g_fail ? 1 : 0;
}

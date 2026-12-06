// tests/models/qwen4exp/kernels/expert_ff_slice_parity.cpp - the routed-expert decode tiles at ff 256 on the halves of an expert
// (decode/expert_ff_slice.hpp) against the whole expert's tiles at ff 512, on one card.
//
//     build/expert_ff_slice_parity
//
// Synthetic NVFP4 experts at the real widths (hidden 2048, ff 512; random codes and scales, 64 of them, 8 used per token), random
// activations, T = 1, 4, 8, 64 and 128 token rows (pairs 8 to 1024: every gate/up and down shape of moe_tile.cu).  Per T: the ff 512
// tiles on the whole experts give parts_full [pair][hidden]; every expert cut into its two halves, the ff 256 tiles run once on each
// half's table give parts_h0 and parts_h1.  Checks:
//   - max |full - (h0 + h1)| relative to max |full| under 1e-3 (the halves' sums are the whole's up to the order the fp32 sums add);
//   - each half's h (the SwiGLU output) is bitwise the whole expert's h rows [h * 256, + 256);
//   - the ff 512 path against double with the activations rounded to f16 as the kernels read them (T = 4, a few pairs): h
//     (2e-3 of max |h|) and y from the kernel's h (1e-4 of max |y|), the tolerances of moe_ffn_parity.
// Exits 77 without a GPU.
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/expert_rows.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/models/qwen4exp/decode/expert_ff_slice.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace moe = basalt::kernels::moe;
namespace core = basalt::core;

namespace {
constexpr int H = 2048, F = 512, FH = 256, E = 64, K = 8;
std::mt19937 rng(21);
int fails = 0;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

template <class T> T* up(const std::vector<T>& h) {
    T* d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}
template <class T> std::vector<T> down_(const T* d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

double ue4m3(unsigned c) {
    const unsigned e = c >> 3, m = c & 7;
    return e == 0 ? m / 512.0 : (8 + m) * std::ldexp(1.0, (int) e - 10);
}
const double kE2m1[16] = {0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6};

// value (r, c) of a row-major NVFP4 matrix of `cols` columns at p (blocks of 64: four group scales, then 32 code bytes where group s
// keeps value j in the low nibble of byte 8 s + j and value j + 8 in the high one)
double at(const uint8_t* p, int cols, int r, int c) {
    const uint8_t* blk = p + ((size_t) r * (size_t) (cols / 64) + (size_t) (c / 64)) * 36;
    const int sub = (c % 64) / 16, j = c % 16;
    const uint8_t b = blk[4 + 8 * sub + (j % 8)];
    return kE2m1[j < 8 ? b & 15 : b >> 4] * ue4m3(blk[sub]);
}

// One run of the tiles at width ff over the experts at `base` (blob bytes apart): parts [pair][hidden] and h by pair [pair][ff]
// (unscrambled out of the entry order and xh_pos)
struct Run {
    std::vector<float> y, h;
};
struct Bufs {
    uint16_t *xh, *th;
    float* ty;
    unsigned long long* ptr;
    int32_t *st, *ng, *dst, *tok;
};
Bufs make_bufs(int pairs, int rows, int ff) {
    Bufs b{};
    CK(cudaMalloc(&b.xh, (size_t) rows * H * 2));
    CK(cudaMalloc(&b.th, (size_t) pairs * ff * 2));
    CK(cudaMalloc(&b.ty, (size_t) pairs * H * 4));
    CK(cudaMalloc(&b.ptr, (size_t) pairs * 8));
    CK(cudaMalloc(&b.st, (size_t) (pairs + 2) * 4));
    CK(cudaMalloc(&b.ng, 4));
    CK(cudaMalloc(&b.dst, (size_t) pairs * 4));
    CK(cudaMalloc(&b.tok, (size_t) pairs * 4));
    return b;
}
void free_bufs(const Bufs& b) {
    cudaFree(b.xh); cudaFree(b.th); cudaFree(b.ty); cudaFree(b.ptr); cudaFree(b.st); cudaFree(b.ng); cudaFree(b.dst); cudaFree(b.tok);
}

Run run(const uint8_t* dbase, size_t blob, int ff, const float* dx, int rows, const int32_t* dgi, const Bufs& b) {
    std::vector<unsigned long long> tb(E);
    for (int e = 0; e < E; ++e) tb[(size_t) e] = (unsigned long long) (uintptr_t) (dbase + (size_t) e * blob);
    unsigned long long* dtb = up(tb);
    const int pairs = rows * K;
    basalt::kernels::moe_plan(dgi, rows, K, E, dtb, b.ptr, b.st, b.ng, b.dst, b.tok, nullptr);
    const moe::Experts ex{dbase, blob, E, H, ff};
    const moe::TilePlan tp{b.ptr, b.st, b.ng, b.dst, b.tok, pairs};
    moe::gate_up_tile(ex, tp, dx, rows, b.xh, b.th, nullptr);
    moe::down_tile(ex, tp, b.th, b.ty, nullptr);
    CK(cudaDeviceSynchronize());
    cudaFree(dtb);
    Run r;
    r.y = down_(b.ty, (size_t) pairs * H);
    const auto h16 = down_(b.th, (size_t) pairs * ff);
    const auto dst = down_(b.dst, (size_t) pairs);
    r.h.assign((size_t) pairs * ff, 0.0f);
    for (int en = 0; en < pairs; ++en)
        for (int c = 0; c < ff; ++c)
            r.h[(size_t) dst[(size_t) en] * ff + c] = __half2float(__ushort_as_half(h16[(size_t) en * ff + basalt::kernels::xt::xh_pos(c)]));
    return r;
}
}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("no GPU\n");
        return 77;
    }
    const size_t blob = moe::blob_bytes(H, F), hblob = moe::blob_bytes(H, FH), tail_at = moe::tail_offset(H, F);
    std::printf("expert_ff_slice_parity: hidden %d, ff %d -> 2 x %d, %d experts, %d used; blob %zu, half blob %zu bytes\n", H, F, FH, E, K, blob,
                hblob);
    if (blob != core::expert_blob_bytes(H, F) || hblob != core::expert_ff_slice_bytes(H, F) || tail_at != core::expert_tail_offset(H, F) ||
        moe::tail_offset(H, FH) != core::expert_tail_offset(H, FH)) {
        std::printf("FAIL: the host slicer's sizes differ from moe_ffn's\n");
        return 1;
    }

    // ---- the experts, whole and in halves (a table per half, one blob each)
    std::vector<uint8_t> hfull((size_t) E * blob, 0), hh0((size_t) E * hblob, 0), hh1((size_t) E * hblob, 0);
    for (int e = 0; e < E; ++e) {
        uint8_t* b = &hfull[(size_t) e * blob];
        for (size_t k = 0; k < tail_at / 36; ++k) {
            uint8_t* blk = b + k * 36;
            for (int s = 0; s < 4; ++s) blk[s] = (uint8_t) (40 + rng() % 70);   // moderate scales, none the NaN code
            for (int i = 4; i < 36; ++i) blk[i] = (uint8_t) rng();
        }
        const float tail[4] = {1e-3f * (0.5f + (rng() % 1000) / 1000.0f), 1e-3f * (0.5f + (rng() % 1000) / 1000.0f),
                               1e-3f * (0.5f + (rng() % 1000) / 1000.0f), 0.0f};
        std::memcpy(b + tail_at, tail, 16);
        if (!core::expert_ff_slice(b, H, F, 0, &hh0[(size_t) e * hblob]) || !core::expert_ff_slice(b, H, F, 1, &hh1[(size_t) e * hblob])) {
            std::printf("FAIL: expert_ff_slice refused\n");
            return 1;
        }
    }
    uint8_t* dfull = up(hfull);
    uint8_t* dh0 = up(hh0);
    uint8_t* dh1 = up(hh1);

    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (const int T : {1, 4, 8, 64, 128}) {
        const int pairs = T * K;
        std::vector<float> x((size_t) T * H);
        for (float& v : x) v = nd(rng);
        for (int t = 0; t < T; ++t) x[(size_t) t * H + rng() % H] *= 12.0f;   // a few outliers, as real activations have
        std::vector<int32_t> gi((size_t) pairs);
        for (int t = 0; t < T; ++t) {
            std::vector<int> all(E);
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.end(), rng);
            for (int k = 0; k < K; ++k) gi[(size_t) t * K + k] = all[(size_t) k];
        }
        float* dx = up(x);
        int32_t* dgi = up(gi);
        const Bufs bf = make_bufs(pairs, T, F), bh = make_bufs(pairs, T, FH);
        const Run full = run(dfull, blob, F, dx, T, dgi, bf);
        const Run r0 = run(dh0, hblob, FH, dx, T, dgi, bh);
        const Run r1 = run(dh1, hblob, FH, dx, T, dgi, bh);

        double max_full = 0, max_diff = 0;
        for (size_t i = 0; i < full.y.size(); ++i) {
            max_full = std::max(max_full, (double) std::fabs(full.y[i]));
            max_diff = std::max(max_diff, std::fabs((double) full.y[i] - ((double) r0.y[i] + (double) r1.y[i])));
        }
        size_t h_bad = 0;
        for (int p = 0; p < pairs; ++p)
            for (int c = 0; c < FH; ++c) {
                h_bad += std::memcmp(&full.h[(size_t) p * F + c], &r0.h[(size_t) p * FH + c], 4) != 0;
                h_bad += std::memcmp(&full.h[(size_t) p * F + FH + c], &r1.h[(size_t) p * FH + c], 4) != 0;
            }
        const double rel = max_diff / std::max(max_full, 1e-30);
        const bool ok = rel < 1e-3 && h_bad == 0;
        std::printf("RESULT T %3d (%4d pairs): max|full| %.4e  max|full-(h0+h1)| %.3e  rel %.3e  h halves bitwise: %s  %s\n", T, pairs,
                    max_full, max_diff, rel, h_bad == 0 ? "equal" : "DIFFER", ok ? "ok" : "FAIL");
        fails += ok ? 0 : 1;

        if (T == 4) {   // the ff 512 path against double, as moe_ffn_parity checks it
            double hmax = 0, ymax = 0, hd = 0, yd = 0;
            for (int p = 0; p < pairs; p += 3) {
                const int t = p / K, e = gi[(size_t) p];
                const uint8_t* b = &hfull[(size_t) e * blob];
                const uint8_t* ug = b + (size_t) F * (H / 64) * 36;
                const uint8_t* dn = ug + (size_t) F * (H / 64) * 36;
                float tail[4];
                std::memcpy(tail, b + tail_at, 16);
                std::vector<double> xr(H);
                for (int c = 0; c < H; ++c) xr[(size_t) c] = __half2float(__float2half_rn(x[(size_t) t * H + c]));
                for (int r = 0; r < F; ++r) {
                    double g = 0, u = 0;
                    for (int c = 0; c < H; ++c) {
                        g += at(b, H, r, c) * xr[(size_t) c];
                        u += at(ug, H, r, c) * xr[(size_t) c];
                    }
                    g *= tail[0];
                    u *= tail[1];
                    const double ref = g / (1 + std::exp(-g)) * u;
                    hmax = std::max(hmax, std::fabs(ref));
                    hd = std::max(hd, std::fabs(full.h[(size_t) p * F + r] - ref));
                }
                for (int c = 0; c < H; c += 3) {
                    double a = 0;
                    for (int r = 0; r < F; ++r) a += at(dn, F, c, r) * tail[2] * full.h[(size_t) p * F + r];
                    ymax = std::max(ymax, std::fabs(a));
                    yd = std::max(yd, std::fabs(full.y[(size_t) p * H + c] - a));
                }
            }
            const bool hok = hd / hmax <= 2e-3, yok = yd / ymax <= 1e-4;
            std::printf("RESULT ff 512 vs double (T 4): h max rel to max|ref| %.3e (tol 2e-3) %s; y max rel %.3e (tol 1e-4) %s\n", hd / hmax,
                        hok ? "ok" : "FAIL", yd / ymax, yok ? "ok" : "FAIL");
            fails += (hok ? 0 : 1) + (yok ? 0 : 1);
        }
        free_bufs(bf);
        free_bufs(bh);
        cudaFree(dx);
        cudaFree(dgi);
    }
    std::printf("%s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}

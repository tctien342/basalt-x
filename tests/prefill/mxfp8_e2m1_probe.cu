// tests/prefill/mxfp8_e2m1_probe.cu - F8 of the prefill track: can the block-scaled MMA take FP4 weights as they are?
// prefill/moe_mxfp8.cu widens every MXFP4 stage to E4M3 codes before `mma ... kind::mxf8f6f4 ... e4m3.e4m3`; the instruction
// also has an `.e2m1` operand type (4-bit codes in 8-bit containers). This probe finds where in the byte the code must sit
// and whether the products are bit for bit the widened path's. One warp, m16n8k32, UE8M0 scales of 1.
//   phase 1: every E2M1 code at every shift 0..4 in all of B (A all ones): D must be 32 x the code's value;
//   phase 2: random E4M3 A and random E2M1 B: D(e4m3.e2m1 at a shift) == D(e4m3.e4m3 on the widened codes), bit for bit.
//   phase 3: random MXFP4 experts (8..16, uneven row bounds with empty experts, GATHER ids and not): mxfp8::run with the
//            widened E4M3 path vs the direct E2M1 path (Product::w4_direct), dst bit for bit;
//   phase 4: the up product + relu2 kernel + quantize_tokens vs the fused relu2 epilogue (Product::relu2_cap), the MXFP8
//            activation planes bit for bit, for both the widened and the direct operand path;
//   timing:  both at 8192 tokens x 10 of 512 experts (mistral5's 768 -> 4096 up and 4096 -> 768 down, MXFP4).
// Prints one line per shift and exits 0 when some shift passes phases 1-2 (the answer) and phases 3-4 pass, 1 otherwise, 77
// without a GPU. Phases 3-4 and the timing need the prefill_mxfp8 library: they are compiled in when its header is on the
// include path (link the target with prefill_mxfp8); without it the probe prints that and exits 1.
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#if __has_include("basalt/prefill/moe_mxfp8.hpp")
#include "basalt/prefill/moe_mxfp8.hpp"
#define PROBE_HAS_MXFP8 1
#else
#define PROBE_HAS_MXFP8 0
#endif

namespace {

__device__ __forceinline__ void mma_e4m3(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    const unsigned sf = 0x7f7f7f7fu;
    const unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sf), "h"(z), "h"(z), "r"(sf), "h"(z), "h"(z));
}
__device__ __forceinline__ void mma_e2m1(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    const unsigned sf = 0x7f7f7f7fu;
    const unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sf), "h"(z), "h"(z), "r"(sf), "h"(z), "h"(z));
}

// a: [16][32] E4M3 bytes; b: [32 k][8 n] bytes, B's code of (k, n) at b[n * 32 + k] (E4M3 for `wide`, else a 4-bit code << shift)
// d: [32 lanes][4]
template <bool WIDE>
__global__ void probe(const uint8_t* a, const uint8_t* b, float* d) {
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3;
    unsigned af[4];
    auto ld4 = [&](const uint8_t* p) { unsigned v; std::memcpy(&v, p, 4); return v; };
    af[0] = ld4(a + g * 32 + 4 * t);
    af[1] = ld4(a + (g + 8) * 32 + 4 * t);
    af[2] = ld4(a + g * 32 + 16 + 4 * t);
    af[3] = ld4(a + (g + 8) * 32 + 16 + 4 * t);
    const unsigned b0 = ld4(b + g * 32 + 4 * t), b1 = ld4(b + g * 32 + 16 + 4 * t);
    float c[4] = {0, 0, 0, 0};
    if (WIDE) mma_e4m3(c, af, b0, b1);
    else mma_e2m1(c, af, b0, b1);
    for (int i = 0; i < 4; ++i) d[lane * 4 + i] = c[i];
}

const double kMag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
const uint8_t kE4m3[8] = {0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C};   // the same magnitudes as E4M3 codes
double e2m1_value(int c) { return (c & 8 ? -1.0 : 1.0) * kMag[c & 7]; }
uint8_t widen(int c) { return (uint8_t) (kE4m3[c & 7] | (c & 8 ? 0x80 : 0)); }

bool ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess) return true;
    std::fprintf(stderr, "mxfp8_e2m1_probe: %s: %s\n", what, cudaGetErrorString(e));
    return false;
}

#if PROBE_HAS_MXFP8
namespace mx = basalt::prefill::mxfp8;

// MXFP4 expert bytes (blocks of a UE8M0 scale then 16 bytes of pairs, 17 bytes a block): the scale bytes around 2^-8..2^5
// (and now and then 0xFF, the NaN scale both paths map to 0), the pairs anything.
__global__ void fill_mxfp4(uint8_t* p, size_t n, uint32_t seed) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t) i * 2654435761u ^ seed * 0x9E3779B9u;
        h ^= h >> 15;
        h *= 0x85EBCA6Bu;
        h ^= h >> 13;
        h *= 0xC2B2AE35u;
        h ^= h >> 16;
        p[i] = i % 17 == 0 ? (uint8_t) ((h & 63u) == 0 ? 0xFFu : 119u + (h >> 8) % 14u) : (uint8_t) (h >> 8);
    }
}
// Activations: mostly +-2, an outlier a block.
__global__ void fill_act(float* x, size_t n, uint32_t seed) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t) i * 2246822519u ^ seed * 0x9E3779B9u;
        h ^= h >> 15;
        h *= 0x2C1B3C6Du;
        h ^= h >> 12;
        h *= 0x297A2D39u;
        h ^= h >> 15;
        float v = ((float) (h & 0xFFFFu) / 32768.0f - 1.0f) * 2.0f;
        if ((h >> 16) % 61 == 0) v *= 8.0f;
        x[i] = v;
    }
}
// A local copy of mistral5's relu2 kernel (src/models/mistral5/kernels/ops.cu relu2_kernel): the reference of phase 4.
__global__ void relu2_ref(const float* __restrict__ x, float* __restrict__ y, int64_t n, float cap) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = fmaxf(cap * tanhf(x[i] / cap), 0.0f);
        y[i] = v * v;
    }
}

template <typename T> struct Dev {
    T* p = nullptr;
    size_t n = 0;
    bool alloc(size_t count) {
        n = count;
        return ok(cudaMalloc((void**) &p, count * sizeof(T)), "alloc");
    }
    ~Dev() { cudaFree(p); }
};

// One MoE problem: n experts of w_rows x w_cols MXFP4, `pairs` rows over them by `counts`; the activations (tokens x w_cols
// FP32 -> MXFP8 planes: tokens rows with GATHER, pairs rows without).
struct Moe {
    int n = 0;
    int64_t w_rows = 0, w_cols = 0, tokens = 0, pairs = 0;
    bool gather = false;
    Dev<uint8_t> w, act;
    Dev<float> x;
    Dev<int32_t> bounds, blk_off, ids;
    size_t stride = 0;
    mx::Product prod() const {
        mx::Product p;
        p.base = w.p;
        p.stride = stride;
        p.w_rows = w_rows;
        p.w_cols = w_cols;
        p.n = n;
        p.act = act.p;
        p.act_rows = gather ? tokens : pairs;
        p.bounds = bounds.p;
        p.blk_off = blk_off.p;
        p.blocks = mx::max_blocks(pairs, n);
        p.ids = gather ? ids.p : nullptr;
        p.w_mxfp4 = true;
        return p;
    }
};

// counts[j] rows per expert (uneven, empty ones); ids = random tokens. `uniform`: a token's experts are distinct (the model's).
bool make_moe(Moe& m, int n, int64_t w_rows, int64_t w_cols, int64_t tokens, int topk, bool gather, uint32_t seed,
              bool spread) {
    std::mt19937 rng(seed);
    m.n = n;
    m.w_rows = w_rows;
    m.w_cols = w_cols;
    m.tokens = tokens;
    m.gather = gather;
    std::vector<std::vector<int32_t>> by(n);
    if (spread) {   // each token picks `topk` distinct experts
        for (int64_t t = 0; t < tokens; ++t) {
            int picked[16];
            for (int k = 0; k < topk; ++k) {
                int e;
                bool dup;
                do {
                    e = (int) (rng() % (uint32_t) n);
                    dup = false;
                    for (int q = 0; q < k; ++q) dup |= picked[q] == e;
                } while (dup);
                picked[k] = e;
                by[(size_t) e].push_back((int32_t) t);
            }
        }
    } else {   // skewed: some experts empty, some many rows
        for (int64_t i = 0; i < tokens * topk; ++i) {
            const int e = (int) (rng() % (uint32_t) n);
            if (e % 4 == 3) continue;   // every 4th expert stays empty
            by[(size_t) e].push_back((int32_t) (rng() % (uint32_t) tokens));
        }
    }
    std::vector<int32_t> bounds(n + 1, 0), ids;
    for (int j = 0; j < n; ++j) {
        bounds[(size_t) j + 1] = bounds[(size_t) j] + (int32_t) by[(size_t) j].size();
        ids.insert(ids.end(), by[(size_t) j].begin(), by[(size_t) j].end());
    }
    m.pairs = bounds[(size_t) n];
    m.stride = (size_t) w_rows * (size_t) (w_cols / 32) * 17;
    const int64_t arows = gather ? tokens : m.pairs;
    if (!m.w.alloc(m.stride * (size_t) n) || !m.act.alloc(mx::act_bytes(arows, w_cols)) ||
        !m.x.alloc((size_t) arows * (size_t) w_cols) || !m.bounds.alloc((size_t) n + 1) || !m.blk_off.alloc((size_t) n + 1) ||
        !m.ids.alloc(std::max<size_t>(ids.size(), 1)))
        return false;
    fill_mxfp4<<<4096, 256>>>(m.w.p, m.w.n, seed);
    fill_act<<<4096, 256>>>(m.x.p, m.x.n, seed + 1);
    cudaMemcpy(m.bounds.p, bounds.data(), (size_t) (n + 1) * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(m.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    mx::quantize_tokens(m.x.p, arows, w_cols, w_cols, m.act.p, nullptr);
    mx::plan_blocks(m.bounds.p, n, m.blk_off.p, nullptr);
    return ok(cudaDeviceSynchronize(), "make_moe");
}

template <typename F> float time_ms(F&& f, int warm = 3, int iters = 10) {
    for (int i = 0; i < warm; ++i) f();
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) f();
    cudaEventRecord(b);
    cudaEventSynchronize(b);
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / (float) iters;
}

// Phase 3: dst of the widened and the direct path, bit for bit (and every row written).
bool phase3() {
    int bad_total = 0;
    for (int trial = 0; trial < 6; ++trial) {
        std::mt19937 rng(100 + trial);
        const int n = 8 + (int) (rng() % 9);
        const bool gather = trial % 2 == 0;
        const int64_t w_rows = 128 * (1 + (int64_t) (rng() % 3)), w_cols = 128 * (1 + (int64_t) (rng() % 3));
        Moe m;
        if (!make_moe(m, n, w_rows, w_cols, 150 + (int64_t) (rng() % 200), 4, gather, 300 + trial, trial >= 4)) return false;
        const size_t cnt = (size_t) m.pairs * (size_t) w_rows;
        Dev<uint32_t> d0, d1;
        if (!d0.alloc(std::max<size_t>(cnt, 1)) || !d1.alloc(std::max<size_t>(cnt, 1))) return false;
        cudaMemset(d0.p, 0xFF, d0.n * 4);
        cudaMemset(d1.p, 0xFF, d1.n * 4);
        mx::Product p = m.prod();
        p.ld_dst = w_rows;
        p.dst = reinterpret_cast<float*>(d0.p);
        p.w4_direct = 0;
        mx::run(p, nullptr);
        p.dst = reinterpret_cast<float*>(d1.p);
        p.w4_direct = 1;
        mx::run(p, nullptr);
        if (!ok(cudaDeviceSynchronize(), "phase 3")) return false;
        std::vector<uint32_t> h0(cnt), h1(cnt);
        cudaMemcpy(h0.data(), d0.p, cnt * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(h1.data(), d1.p, cnt * 4, cudaMemcpyDeviceToHost);
        size_t diff = 0, unwritten = 0;
        for (size_t i = 0; i < cnt; ++i) {
            diff += h0[i] != h1[i];
            unwritten += h0[i] == 0xFFFFFFFFu || h1[i] == 0xFFFFFFFFu;
        }
        std::printf("phase 3 trial %d: n=%d %s [%lld x %lld] pairs=%lld: %zu words differ, %zu unwritten\n", trial, n,
                    gather ? "gather" : "rows  ", (long long) w_rows, (long long) w_cols, (long long) m.pairs, diff, unwritten);
        // where they differ and by how much: ulps apart (a sum's order) or far (a wrong operand)
        {
            int64_t most = 0;
            int shown = 0;
            std::set<int64_t> pairs_hit, cols_hit;
            for (size_t i = 0; i < cnt; ++i) {
                if (h0[i] == h1[i] || h0[i] == 0xFFFFFFFFu || h1[i] == 0xFFFFFFFFu) continue;
                const int64_t a = (int32_t) h0[i] < 0 ? (int64_t) 0x80000000u - (int64_t) h0[i] : (int64_t) h0[i];
                const int64_t b = (int32_t) h1[i] < 0 ? (int64_t) 0x80000000u - (int64_t) h1[i] : (int64_t) h1[i];
                const int64_t ulp = a > b ? a - b : b - a;
                most = std::max(most, ulp);
                pairs_hit.insert((int64_t) (i / (size_t) w_rows));
                cols_hit.insert((int64_t) (i % (size_t) w_rows));
                if (shown++ < 6) {
                    float x, y;
                    std::memcpy(&x, &h0[i], 4);
                    std::memcpy(&y, &h1[i], 4);
                    std::printf("  pair %lld col %lld (col %% 128 = %lld): widen %.9g direct %.9g, %lld ulp\n", (long long) (i / (size_t) w_rows),
                                (long long) (i % (size_t) w_rows), (long long) (i % (size_t) w_rows % 128), x, y, (long long) ulp);
                }
            }
            if (diff)
                std::printf("  most %lld ulp; %zu pairs, %zu columns hit\n", (long long) most, pairs_hit.size(), cols_hit.size());
        }
        bad_total += (diff != 0) + (unwritten != 0) + (cnt == 0);
    }
    std::printf("phase 3: %s\n", bad_total ? "FAIL" : "ok");
    return bad_total == 0;
}

// Phase 4: up product + relu2 + quantize_tokens vs the fused epilogue: the activation planes, bit for bit.
bool phase4() {
    int bad_total = 0;
    for (int trial = 0; trial < 6; ++trial) {
        std::mt19937 rng(200 + trial);
        const int n = 8 + (int) (rng() % 9);
        const int64_t w_rows = 128 * (1 + (int64_t) (rng() % 4)), w_cols = 128 * (1 + (int64_t) (rng() % 3));
        const float cap = trial % 2 ? 1.5f : 12.0f;
        const bool direct = trial % 3 != 0;
        Moe m;
        if (!make_moe(m, n, w_rows, w_cols, 150 + (int64_t) (rng() % 200), 4, true, 500 + trial, trial >= 4)) return false;
        const size_t floats = (size_t) m.pairs * (size_t) w_rows, abytes = mx::act_bytes(m.pairs, w_rows);
        Dev<float> h, h2;
        Dev<uint8_t> ref, fused;
        if (!h.alloc(std::max<size_t>(floats, 1)) || !h2.alloc(std::max<size_t>(floats, 1)) || !ref.alloc(abytes) ||
            !fused.alloc(abytes))
            return false;
        cudaMemset(ref.p, 0, abytes);
        cudaMemset(fused.p, 0, abytes);
        mx::Product p = m.prod();
        p.w4_direct = direct ? 1 : 0;
        p.ld_dst = w_rows;
        p.dst = h.p;
        mx::run(p, nullptr);
        relu2_ref<<<4096, 256>>>(h.p, h2.p, (int64_t) floats, cap);
        mx::quantize_tokens(h2.p, m.pairs, w_rows, w_rows, ref.p, nullptr);
        p.dst = nullptr;
        p.relu2_cap = cap;
        p.dst_act = fused.p;
        p.dst_act_rows = m.pairs;
        mx::run(p, nullptr);
        if (!ok(cudaDeviceSynchronize(), "phase 4")) return false;
        std::vector<uint8_t> hr(abytes), hf(abytes);
        cudaMemcpy(hr.data(), ref.p, abytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(hf.data(), fused.p, abytes, cudaMemcpyDeviceToHost);
        size_t diff = 0, nz = 0;
        for (size_t i = 0; i < abytes; ++i) {
            diff += hr[i] != hf[i];
            nz += hr[i] != 0;
        }
        std::printf("phase 4 trial %d: n=%d %s [%lld x %lld] cap=%.1f pairs=%lld: %zu bytes differ (%zu nonzero of %zu)\n", trial,
                    n, direct ? "direct" : "widen ", (long long) w_rows, (long long) w_cols, (double) cap,
                    (long long) m.pairs, diff, nz, abytes);
        bad_total += (diff != 0) + (nz == 0);
    }
    std::printf("phase 4: %s\n", bad_total ? "FAIL" : "ok");
    return bad_total == 0;
}

// Timing at 8192 tokens x 10 of 512 experts: the up (768 -> 4096) and the down (4096 -> 768) product, MXFP4.
bool timing() {
    constexpr int kExperts = 512;
    const int64_t tokens = 8192;
    const float cap = 10.0f;
    Moe up;
    if (!make_moe(up, kExperts, 4096, 768, tokens, 10, true, 900, true)) return false;
    const int64_t pairs = up.pairs;
    Moe down;
    if (!make_moe(down, kExperts, 768, 4096, tokens, 10, false, 901, true)) return false;
    if (down.pairs != pairs) {
        std::printf("timing: pair counts differ\n");
        return false;
    }
    Dev<float> h;
    Dev<uint8_t> hact;
    if (!h.alloc((size_t) pairs * 4096) || !hact.alloc(mx::act_bytes(pairs, 4096))) return false;
    Dev<float> o;
    if (!o.alloc((size_t) pairs * 768)) return false;
    const double up_top = 2.0 * (double) pairs * 4096 * 768 / 1e12, down_top = 2.0 * (double) pairs * 768 * 4096 / 1e12;
    std::printf("timing: %lld tokens x 10 of %d experts = %lld pairs (up %d x %d, down %d x %d, MXFP4, mean of 10 runs)\n",
                (long long) tokens, kExperts, (long long) pairs, 4096, 768, 768, 4096);
    for (int direct = 0; direct <= 1; ++direct) {
        mx::Product p = up.prod();
        p.w4_direct = direct;
        p.ld_dst = 4096;
        p.dst = h.p;
        const float ms = time_ms([&] { mx::run(p, nullptr); });
        std::printf("timing up   %-6s: %7.3f ms (%5.1f TOP/s)\n", direct ? "direct" : "widen", (double) ms, up_top / (ms / 1e3));
        const float ms3 = time_ms([&] {
            mx::run(p, nullptr);
            relu2_ref<<<8192, 256>>>(h.p, h.p, (int64_t) pairs * 4096, cap);
            mx::quantize_tokens(h.p, pairs, 4096, 4096, hact.p, nullptr);
        });
        std::printf("timing up   %-6s + relu2 + quantize (3 kernels): %7.3f ms\n", direct ? "direct" : "widen", (double) ms3);
        p.dst = nullptr;
        p.relu2_cap = cap;
        p.dst_act = hact.p;
        p.dst_act_rows = pairs;
        const float msf = time_ms([&] { mx::run(p, nullptr); });
        std::printf("timing up   %-6s fused relu2 + quantize epilogue : %7.3f ms\n", direct ? "direct" : "widen", (double) msf);
    }
    mx::quantize_tokens(h.p, pairs, 4096, 4096, down.act.p, nullptr);   // the down's input rows: [pairs][4096]
    for (int direct = 0; direct <= 1; ++direct) {
        mx::Product p = down.prod();
        p.w4_direct = direct;
        p.ld_dst = 768;
        p.dst = o.p;
        const float ms = time_ms([&] { mx::run(p, nullptr); });
        std::printf("timing down %-6s: %7.3f ms (%5.1f TOP/s)\n", direct ? "direct" : "widen", (double) ms,
                    down_top / (ms / 1e3));
    }
    return ok(cudaDeviceSynchronize(), "timing");
}
#endif

}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("mxfp8_e2m1_probe: no GPU\n");
        return 77;
    }
    uint8_t *da = nullptr, *db = nullptr;
    float* dd = nullptr;
    if (!ok(cudaMalloc((void**) &da, 512), "alloc") || !ok(cudaMalloc((void**) &db, 256), "alloc") ||
        !ok(cudaMalloc((void**) &dd, 128 * 4), "alloc"))
        return 1;
    std::vector<uint8_t> a(512), b(256);
    std::vector<float> d(128);
    std::mt19937 rng(7);
    int passing = 0;
    for (int shift = 0; shift <= 4; ++shift) {
        int bad1 = 0, bad2 = 0;
        // phase 1: one code everywhere
        std::fill(a.begin(), a.end(), (uint8_t) 0x38);   // 1.0
        for (int code = 0; code < 16; ++code) {
            std::fill(b.begin(), b.end(), (uint8_t) (code << shift));
            cudaMemcpy(da, a.data(), 512, cudaMemcpyHostToDevice);
            cudaMemcpy(db, b.data(), 256, cudaMemcpyHostToDevice);
            probe<false><<<1, 32>>>(da, db, dd);
            if (!ok(cudaDeviceSynchronize(), "probe e2m1")) return 1;
            cudaMemcpy(d.data(), dd, 128 * 4, cudaMemcpyDeviceToHost);
            for (float v : d) bad1 += std::fabs((double) v - 32.0 * e2m1_value(code)) > 1e-4;
        }
        // phase 2: random operands against the widened path
        for (int trial = 0; trial < 200; ++trial) {
            for (auto& x : a) {   // finite E4M3 of modest size: exponent field 5..9
                x = (uint8_t) (((5 + rng() % 5) << 3) | (rng() & 7) | ((rng() & 1) << 7));
            }
            std::vector<uint8_t> bw(256), bn(256);
            for (int i = 0; i < 256; ++i) {
                const int c = (int) (rng() & 15);
                bw[(size_t) i] = widen(c);
                bn[(size_t) i] = (uint8_t) (c << shift);
            }
            std::vector<float> dw(128);
            cudaMemcpy(da, a.data(), 512, cudaMemcpyHostToDevice);
            cudaMemcpy(db, bw.data(), 256, cudaMemcpyHostToDevice);
            probe<true><<<1, 32>>>(da, db, dd);
            cudaMemcpy(dw.data(), dd, 128 * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(db, bn.data(), 256, cudaMemcpyHostToDevice);
            probe<false><<<1, 32>>>(da, db, dd);
            if (!ok(cudaDeviceSynchronize(), "probe")) return 1;
            cudaMemcpy(d.data(), dd, 128 * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < 128; ++i) {
                uint32_t x, y;
                std::memcpy(&x, &d[(size_t) i], 4);
                std::memcpy(&y, &dw[(size_t) i], 4);
                bad2 += x != y;
            }
        }
        std::printf("shift %d: phase 1 %s (%d wrong), phase 2 %s (%d words differ)\n", shift, bad1 ? "FAIL" : "ok", bad1,
                    bad2 ? "FAIL" : "ok", bad2);
        if (!bad1 && !bad2) ++passing;
    }
    std::printf("mxfp8_e2m1_probe: %s\n", passing ? "a shift takes the codes as they are" : "no shift works");
    // phase 2b (information): one MMA again, the codes at bit 2, A over the whole E4M3 range (exponent field 1..14): the sums
    // of products far apart in size are where the hardware's adder could treat the two operand kinds differently
    {
        int bad = 0;
        int64_t most = 0;
        for (int trial = 0; trial < 200; ++trial) {
            for (auto& x : a) x = (uint8_t) (((1 + rng() % 14) << 3) | (rng() & 7) | ((rng() & 1) << 7));
            std::vector<uint8_t> bw(256), bn(256);
            for (int i = 0; i < 256; ++i) {
                const int c = (int) (rng() & 15);
                bw[(size_t) i] = widen(c);
                bn[(size_t) i] = (uint8_t) (c << 2);
            }
            std::vector<float> dw(128);
            cudaMemcpy(da, a.data(), 512, cudaMemcpyHostToDevice);
            cudaMemcpy(db, bw.data(), 256, cudaMemcpyHostToDevice);
            probe<true><<<1, 32>>>(da, db, dd);
            cudaMemcpy(dw.data(), dd, 128 * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(db, bn.data(), 256, cudaMemcpyHostToDevice);
            probe<false><<<1, 32>>>(da, db, dd);
            if (!ok(cudaDeviceSynchronize(), "probe 2b")) return 1;
            cudaMemcpy(d.data(), dd, 128 * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < 128; ++i) {
                int32_t x, y;
                std::memcpy(&x, &d[(size_t) i], 4);
                std::memcpy(&y, &dw[(size_t) i], 4);
                if (x == y) continue;
                ++bad;
                const int64_t ox = x < 0 ? (int64_t) INT32_MIN - x : x, oy = y < 0 ? (int64_t) INT32_MIN - y : y;
                most = std::max(most, ox > oy ? ox - oy : oy - ox);
            }
        }
        std::printf("phase 2b (wide A, information): %d of %d words differ, most %lld ulp\n", bad, 200 * 128, (long long) most);
    }
#if PROBE_HAS_MXFP8
    const bool p3 = phase3(), p4 = phase4();
    const bool tm = timing();
    const bool all = passing && p3 && p4 && tm;
    std::printf("mxfp8_e2m1_probe: phases 1-2 %s, phase 3 %s, phase 4 %s, timing %s: %s\n", passing ? "ok" : "FAIL",
                p3 ? "ok" : "FAIL", p4 ? "ok" : "FAIL", tm ? "ok" : "FAIL", all ? "PASS" : "FAIL");
    return all ? 0 : 1;
#else
    std::printf("mxfp8_e2m1_probe: phases 3-4 and the timing are not built: link the target with prefill_mxfp8\n");
    return 1;
#endif
}

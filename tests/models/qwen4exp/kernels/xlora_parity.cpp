// tests/models/qwen4exp/kernels/xlora_parity.cpp - the routed-expert LoRA's per-entry device functions (kernels/xlora_dev.cuh), their CPU twins
// and the slice store / device tables / VRAM slice cache of the pool (lora.cu, lora_xl_*) against an FP64 host reference of the same
// dequantised Q8 records (GPU).
//
// Records: random Q8 slices (E 256, rank 16, H 2048, I 512 as the filmmaker adapter).  Checks:
//   device functions: xl_gu_entry on the entry's q8_1 row (gate / up += delta) and xl_dy_entry on an f32 h within 2e-5 of the entry's max |value|
//     of the FP64 reference of the dequantised records and q8_1 row; the same bits for a slice in a VRAM slot and in mapped host memory, and for
//     block sizes 64 / 128 / 256 (the peer kernel's block differs from CUDA0's); the CPU twins within 2e-5 on the f32 row.
//   pool: lora_xl_args tables (host addresses = the slices laid per (layer, expert): gu record then dn record; a record the file lacks is zero),
//     hit counters -> lora_xl_prepare / lora_xl_apply promote the hot slices (table entry = slot address, slot = a copy of the slice) and evict the
//     idle; unload puts the tables back on the host addresses.
//   xlora_parity               store, tables, device functions (no pool)
//   xlora_parity --pool        the same through the pool (`--lora-lazy`): load / promote / unload / reload
//   xlora_parity --bench       time one entry's functions in a 256-thread block over 640 entries (K 10 x 64 rows), slots vs host addresses
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/kernels/xlora.hpp"
#include "basalt/models/qwen4exp/lora_file.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

using namespace basalt::kernels;
namespace lf = basalt::models::qwen4exp::lora;

constexpr int E = 256, R = 16, H = 2048, I = 512;
static std::mt19937 rng(11);
static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// a module of E random records (rank R): int8 in [-127, 127], A scales f16 ~ 0.0005..0.02, B scales f32 ~ 1e-4..4e-3
static LoraModuleHost make_module(int kind, int layer, int bit, int in, int out, float scale) {
    LoraModuleHost m;
    m.kind = kind; m.layer = layer; m.bit = bit; m.rank = R; m.in = in; m.out = out; m.scale = scale; m.n_expert = E;
    const size_t rb = lf::xrecord_bytes(R, in, out);
    m.x.assign(rb * E, 0);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> ad(0.0005f, 0.02f), bd(1e-4f, 4e-3f);
    for (int e = 0; e < E; ++e) {
        uint8_t* r = m.x.data() + rb * e;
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
    }
    return m;
}

// ---- FP64 reference of one record on a vector v (in values): s * (Bq Bd) ((Aq Ad) v)
static std::vector<double> ref_delta(const uint8_t* r, int in, int out, float s, const std::vector<double>& v) {
    std::vector<double> z(R, 0.0), o(out, 0.0);
    for (int k = 0; k < R; ++k)
        for (int i = 0; i < in; ++i) {
            __half h;
            std::memcpy(&h, r + lf::xrec_a_scales(R, in) + 2 * ((size_t) k * (in / 32) + i / 32), 2);
            z[k] += (double) (int8_t) r[(size_t) k * in + i] * (double) __half2float(h) * v[i];
        }
    for (int j = 0; j < out; ++j) {
        float d;
        std::memcpy(&d, r + lf::xrec_b_scales(R, in, out) + 4 * (size_t) j, 4);
        double a = 0;
        for (int k = 0; k < R; ++k) a += (double) (int8_t) r[lf::xrec_b(R, in) + (size_t) j * R + k] * z[k];
        o[j] = (double) s * (double) d * a;
    }
    return o;
}

// q8_1 of a row, as ggml's quantize_row_q8_1: d = amax / 127, q = round(x / d), s = d * sum(q); 36-byte blocks {half d, half s, int8 qs[32]}
static std::vector<uint8_t> q8_1_row(const std::vector<float>& x, std::vector<double>& deq) {
    std::vector<uint8_t> out((size_t) x.size() / 32 * 36);
    deq.assign(x.size(), 0.0);
    for (size_t b = 0; b < x.size() / 32; ++b) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[b * 32 + i]));
        const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        const __half dh = __float2half(d);
        int sum = 0;
        uint8_t* blk = out.data() + b * 36;
        for (int i = 0; i < 32; ++i) {
            const int q = (int) std::lround(x[b * 32 + i] * id);
            blk[4 + i] = (uint8_t) (int8_t) q;
            sum += q;
            deq[b * 32 + i] = (double) q * (double) __half2float(dh);
        }
        const __half sh = __float2half(d * (float) sum);
        std::memcpy(blk, &dh, 2);
        std::memcpy(blk + 2, &sh, 2);
    }
    return out;
}

template <class T> static T* dup(const std::vector<T>& v) {
    T* d = nullptr;
    cudaMalloc(&d, std::max<size_t>(v.size() * sizeof(T), 4));
    cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

static double rel_err(const std::vector<double>& ref, const float* got, size_t n, size_t ref_off = 0, size_t got_off = 0) {
    double mx = 0, er = 0;
    for (size_t i = 0; i < n; ++i) mx = std::max(mx, std::fabs(ref[ref_off + i]));
    for (size_t i = 0; i < n; ++i) er = std::max(er, std::fabs(ref[ref_off + i] - (double) got[got_off + i]));
    return er / std::max(mx, 1e-30);
}

// the device functions on n entries (slices at `addr`): gu then dy, FP64 reference, CPU twins
struct Entry { const uint8_t* slice; };
// slices: host-readable slice bytes (the reference, the CPU twins and the mapped-host run); dev_slices (optional): device addresses of the same
// slices (VRAM slots) for the "VRAM" run, else a device copy is made
static void entry_cases(const char* name, const std::vector<const uint8_t*>& slices, float s_gu, float s_dn, bool compare_modes,
                        const std::vector<const uint8_t*>* dev_slices = nullptr) {
    const int n = (int) slices.size();
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint8_t> xq((size_t) n * (H / 32) * 36);
    std::vector<std::vector<double>> xdeq(n);
    std::vector<float> x((size_t) n * H), h((size_t) n * I), gate0((size_t) n * I), up0((size_t) n * I);
    for (auto& v : x) v = nd(rng);
    for (auto& v : h) v = nd(rng);
    for (auto& v : gate0) v = nd(rng);
    for (auto& v : up0) v = nd(rng);
    for (int e = 0; e < n; ++e) {
        const std::vector<float> row(x.begin() + (size_t) e * H, x.begin() + (size_t) (e + 1) * H);
        const std::vector<uint8_t> q = q8_1_row(row, xdeq[e]);
        std::memcpy(xq.data() + (size_t) e * (H / 32) * 36, q.data(), q.size());
    }
    // the slices in mapped host memory (as the pool keeps them) and in device memory (a VRAM slot)
    const size_t sb = xl_slice_bytes(R, H, I);
    uint8_t* host = nullptr;
    cudaHostAlloc((void**) &host, sb * n, cudaHostAllocPortable | cudaHostAllocMapped);
    uint8_t* dev = nullptr;
    cudaMalloc(&dev, sb * n);
    std::vector<uint64_t> a_host(n), a_dev(n);
    for (int e = 0; e < n; ++e) {
        std::memcpy(host + sb * e, slices[e], sb);
        cudaMemcpy(dev + sb * e, slices[e], sb, cudaMemcpyHostToDevice);
        a_host[e] = (uint64_t) (uintptr_t) (host + sb * e);
        a_dev[e] = (uint64_t) (uintptr_t) (dev_slices ? (*dev_slices)[e] : dev + sb * e);
    }
    uint64_t* d_ah = dup(a_host);
    uint64_t* d_ad = dup(a_dev);
    void* dxq = dup(xq);
    float* dh = dup(h);
    float *dg, *du, *dz, *dy;
    cudaMalloc(&dg, gate0.size() * 4); cudaMalloc(&du, up0.size() * 4); cudaMalloc(&dz, (size_t) n * R * 4); cudaMalloc(&dy, (size_t) n * H * 4);
    auto run_gu = [&](const uint64_t* a, int threads, std::vector<float>& g, std::vector<float>& u) {
        cudaMemcpy(dg, gate0.data(), gate0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(du, up0.data(), up0.size() * 4, cudaMemcpyHostToDevice);
        xl_test_gu(a, dxq, dg, du, s_gu, H, I, R, dz, n, threads, nullptr);
        g.resize(gate0.size()); u.resize(up0.size());
        cudaMemcpy(g.data(), dg, g.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(u.data(), du, u.size() * 4, cudaMemcpyDeviceToHost);
    };
    auto run_dy = [&](const uint64_t* a, int threads, std::vector<float>& d) {
        cudaMemset(dy, 0, (size_t) n * H * 4);
        xl_test_dy(a, dh, dy, s_dn, H, I, R, dz, n, threads, nullptr);
        d.resize((size_t) n * H);
        cudaMemcpy(d.data(), dy, d.size() * 4, cudaMemcpyDeviceToHost);
    };
    std::vector<float> g, u, d, g2, u2, d2;
    run_gu(d_ad, 256, g, u);
    run_dy(d_ad, 256, d);
    const bool launched = cudaGetLastError() == cudaSuccess;
    check(launched, std::string(name) + ": device functions launch");
    double w_gu = 0, w_dy = 0, c_gu = 0, c_dy = 0;
    for (int e = 0; e < n; ++e) {
        const uint8_t* gu = slices[e];
        const uint8_t* dn = slices[e] + xl_gu_bytes(R, H, I);
        const std::vector<double> rg = ref_delta(gu, H, 2 * I, s_gu, xdeq[e]);
        std::vector<double> rgate(I), rup(I);
        for (int o = 0; o < I; ++o) { rgate[o] = (double) gate0[(size_t) e * I + o] + rg[o]; rup[o] = (double) up0[(size_t) e * I + o] + rg[I + o]; }
        // errors relative to the delta's max |value|: the delta is rg, the result is gate0 + rg
        double mx = 0, ex = 0;
        for (double v : rg) mx = std::max(mx, std::fabs(v));
        for (int o = 0; o < I; ++o) {
            ex = std::max(ex, std::fabs(rgate[o] - (double) g[(size_t) e * I + o]));
            ex = std::max(ex, std::fabs(rup[o] - (double) u[(size_t) e * I + o]));
        }
        w_gu = std::max(w_gu, ex / std::max(mx, 1e-30));
        std::vector<double> hd(h.begin() + (size_t) e * I, h.begin() + (size_t) (e + 1) * I);
        const std::vector<double> rd = ref_delta(dn, I, H, s_dn, hd);
        w_dy = std::max(w_dy, rel_err(rd, d.data(), H, 0, (size_t) e * H));
        // CPU twins on the f32 rows
        std::vector<float> cg(gate0.begin() + (size_t) e * I, gate0.begin() + (size_t) (e + 1) * I), cu(up0.begin() + (size_t) e * I, up0.begin() + (size_t) (e + 1) * I), cd(H);
        xl_gu_entry_cpu(gu, &x[(size_t) e * H], cg.data(), cu.data(), s_gu, H, I, R);
        xl_dy_entry_cpu(slices[e], &h[(size_t) e * I], cd.data(), s_dn, H, I, R);
        std::vector<double> xd(x.begin() + (size_t) e * H, x.begin() + (size_t) (e + 1) * H);
        const std::vector<double> rgf = ref_delta(gu, H, 2 * I, s_gu, xd);
        double mx2 = 0, ex2 = 0;
        for (double v : rgf) mx2 = std::max(mx2, std::fabs(v));
        for (int o = 0; o < I; ++o) {
            ex2 = std::max(ex2, std::fabs((double) gate0[(size_t) e * I + o] + rgf[o] - (double) cg[o]));
            ex2 = std::max(ex2, std::fabs((double) up0[(size_t) e * I + o] + rgf[I + o] - (double) cu[o]));
        }
        c_gu = std::max(c_gu, ex2 / std::max(mx2, 1e-30));
        c_dy = std::max(c_dy, rel_err(rd, cd.data(), H));
    }
    char buf[200];
    std::snprintf(buf, sizeof buf, "%s: xl_gu_entry max rel error %.2e (limit 2e-5), xl_dy_entry %.2e", name, w_gu, w_dy);
    check(w_gu <= 2e-5 && w_dy <= 2e-5, buf);
    std::snprintf(buf, sizeof buf, "%s: CPU twins (f32 rows) max rel error %.2e / %.2e (limit 2e-5)", name, c_gu, c_dy);
    check(c_gu <= 2e-5 && c_dy <= 2e-5, buf);
    if (compare_modes) {
        run_gu(d_ah, 256, g2, u2);
        run_dy(d_ah, 256, d2);
        check(std::memcmp(g.data(), g2.data(), g.size() * 4) == 0 && std::memcmp(u.data(), u2.data(), u.size() * 4) == 0 &&
                  std::memcmp(d.data(), d2.data(), d.size() * 4) == 0,
              std::string(name) + ": a VRAM slot and the mapped host slice give the same bits");
        bool same = true;
        for (int threads : {64, 128}) {
            run_gu(d_ad, threads, g2, u2);
            run_dy(d_ad, threads, d2);
            same = same && std::memcmp(g.data(), g2.data(), g.size() * 4) == 0 && std::memcmp(u.data(), u2.data(), u.size() * 4) == 0 &&
                   std::memcmp(d.data(), d2.data(), d.size() * 4) == 0;
        }
        check(same, std::string(name) + ": blocks of 64 and 128 threads give the 256-thread bits");
    }
    cudaFree(dev); cudaFreeHost(host); cudaFree(d_ah); cudaFree(d_ad); cudaFree(dxq); cudaFree(dh); cudaFree(dg); cudaFree(du); cudaFree(dz); cudaFree(dy);
}

static void bench(const std::vector<const uint8_t*>& slices, float s_gu, float s_dn) {
    const int n = 640;
    const size_t sb = xl_slice_bytes(R, H, I);
    uint8_t* host = nullptr;
    cudaHostAlloc((void**) &host, sb * slices.size(), cudaHostAllocPortable | cudaHostAllocMapped);
    uint8_t* dev = nullptr;
    cudaMalloc(&dev, sb * slices.size());
    for (size_t e = 0; e < slices.size(); ++e) { std::memcpy(host + sb * e, slices[e], sb); cudaMemcpy(dev + sb * e, slices[e], sb, cudaMemcpyHostToDevice); }
    std::uniform_int_distribution<size_t> pick(0, slices.size() - 1);
    std::vector<float> x((size_t) n * H, 0.5f), h((size_t) n * I, 0.25f);
    std::vector<uint8_t> xq((size_t) n * (H / 32) * 36, 0);
    std::vector<double> dq;
    for (int e = 0; e < n; ++e) { const std::vector<uint8_t> q = q8_1_row(std::vector<float>(x.begin() + (size_t) e * H, x.begin() + (size_t) (e + 1) * H), dq); std::memcpy(xq.data() + (size_t) e * (H / 32) * 36, q.data(), q.size()); }
    void* dxq = dup(xq);
    float* dh = dup(h);
    float *dg, *du, *dz, *dy;
    cudaMalloc(&dg, (size_t) n * I * 4); cudaMalloc(&du, (size_t) n * I * 4); cudaMalloc(&dz, (size_t) n * R * 4); cudaMalloc(&dy, (size_t) n * H * 4);
    cudaMemset(dg, 0, (size_t) n * I * 4); cudaMemset(du, 0, (size_t) n * I * 4);
    for (int mode = 0; mode < 2; ++mode) {
        std::vector<uint64_t> a(n);
        for (int e = 0; e < n; ++e) { const size_t k = pick(rng); a[e] = (uint64_t) (uintptr_t) ((mode == 0 ? dev : host) + sb * k); }
        uint64_t* da = dup(a);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int st = 0; st < 2; ++st) {
            auto run = [&] { if (st == 0) xl_test_gu(da, dxq, dg, du, s_gu, H, I, R, dz, n, 256, nullptr); else xl_test_dy(da, dh, dy, s_dn, H, I, R, dz, n, 256, nullptr); };
            run();
            cudaDeviceSynchronize();
            cudaEventRecord(e0);
            for (int r = 0; r < 20; ++r) run();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("bench   %d entries, slices in %s: xl_%s %8.1f us per launch\n", n, mode == 0 ? "VRAM  " : "host  ", st == 0 ? "gu" : "dy", 1000.0 * ms / 20);
        }
        cudaFree(da);
    }
}

int main(int argc, char** argv) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    const bool pool = argc > 1 && std::strcmp(argv[1], "--pool") == 0;
    const bool do_bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    int dev = 0;
    cudaGetDevice(&dev);
    std::string err;
    // layer 0: bits 0 and 3, gate_up + down; layer 1: bit 0 gate_up only (its down record is zero: no delta), bit 3 down only
    std::vector<LoraModuleHost> all;
    std::map<std::tuple<int, int, int>, std::vector<uint8_t>> rec;   // (kind, layer, bit) -> the module's E records, for the layout check
    auto add = [&](LoraModuleHost m) {
        rec[{m.kind, m.layer, m.bit}] = m.x;
        all.push_back(std::move(m));
    };
    add(make_module(lf::kExpGateUp, 0, 0, H, 2 * I, 2.0f));
    add(make_module(lf::kExpDown, 0, 0, I, H, 0.5f));
    add(make_module(lf::kExpGateUp, 0, 3, H, 2 * I, 1.0f));
    add(make_module(lf::kExpDown, 0, 3, I, H, 1.5f));
    add(make_module(lf::kExpGateUp, 1, 0, H, 2 * I, 2.0f));
    add(make_module(lf::kExpDown, 1, 3, I, H, 1.5f));
    LoraModuleHost o;   // a non-expert module beside them
    o.kind = 4; o.layer = 1; o.bit = 0; o.rank = 16; o.in = 4096; o.out = 2048; o.scale = 1.0f;
    o.a.assign((size_t) 16 * 4096, 0x3C00); o.b.assign((size_t) 2048 * 16, 0x3C00);
    all.push_back(std::move(o));
    if (pool) lora_pool_enable(256, 48);
    if (!lora_layer_set(all, err)) { std::printf("FAIL setup: %s\n", err.c_str()); return 1; }
    if (pool) { lora_pool_boot(0); lora_pool_seal(); }
    if (!lora_layer_replicate(0, 64, err)) { std::printf("FAIL replicate: %s\n", err.c_str()); return 1; }
    check(lora_module_on(lf::kExpGateUp, 0) && lora_kv_mask() != 0, "the expert modules are in the layouts (a kv-affecting mask)");
    lora_xl_set_cache_mib(1);   // 9 slots of 104,960 B: small enough to fill
    XlTables t;
    check(lora_xl_args(dev, t) && t.n_tab == 2 && t.mask[0] == 1u && t.mask[1] == 8u && t.rank == R && t.H == H && t.I == I && t.n_expert == E && t.xhit != nullptr,
          "lora_xl_args: two tables (bits 0 and 3), geometry, hit counters");
    check(t.s_gu[0] == 2.0f && t.s_dn[0] == 0.5f && t.s_gu[1] == 1.0f && t.s_dn[1] == 1.5f, "lora_xl_args: the scales");
    // the slices as laid in the store: gu record then dn record per (layer, expert); a missing record is zero
    const size_t sb = xl_slice_bytes(R, H, I), gub = xl_gu_bytes(R, H, I);
    bool laid = true;
    std::vector<const uint8_t*> slices;
    for (int ti = 0; ti < 2; ++ti) {
        const int bit = ti == 0 ? 0 : 3;
        for (int layer = 0; layer < 2; ++layer)
            for (int e : {0, 7, 255}) {
                const uint64_t a = t.xtab_host[ti][(size_t) layer * E + e];
                const uint8_t* s = (const uint8_t*) (uintptr_t) a;
                const auto gu = rec.find({lf::kExpGateUp, layer, bit}), dn = rec.find({lf::kExpDown, layer, bit});
                laid = laid && a != 0;
                if (a == 0) continue;
                const uint8_t zero = 0;
                for (size_t i = 0; i < sb; i += 997) {   // (a sample of bytes)
                    const uint8_t want = i < gub ? (gu != rec.end() ? gu->second[lf::xrecord_bytes(R, H, 2 * I) * e + i] : zero)
                                                 : (dn != rec.end() ? dn->second[lf::xrecord_bytes(R, I, H) * e + (i - gub)] : zero);
                    laid = laid && s[i] == want;
                }
                if (layer == 0) slices.push_back(s);
            }
    }
    check(laid, "the pinned store holds each (layer, expert) slice: gu record, then dn record; a missing record is zero");
    check(t.xtab_host[0][2 * E + 1] == 0 && t.xtab_host[0][63 * E] == 0, "a layer the adapter has no module on has no slice (address 0)");
    if (do_bench) { bench(slices, 2.0f, 0.5f); return failures == 0 ? 0 : 1; }
    // device functions on layer-0 slices of both adapters (6 slices) and on random slices of a third kind
    entry_cases("store slices", slices, 2.0f, 0.5f, true);
    {   // enough entries to fill blocks of every size and more slices than a block of threads
        std::vector<const uint8_t*> many;
        for (int e = 0; e < 64; ++e) many.push_back((const uint8_t*) (uintptr_t) t.xtab_host[0][(size_t) (e * 3) % E]);
        entry_cases("64 entries of adapter 0, layer 0", many, 2.0f, 0.5f, true);
    }
    if (pool) {
        auto mapped = [&](int bit) {
            uint64_t m = 0;
            for (const auto& d : lora_pool_devices(bit)) m += d.mapped;
            return m;
        };
        const auto devs = lora_pool_devices(0);
        check(devs.size() == 1 && devs[0].dev == dev && devs[0].bytes >= 9 * sb && mapped(0) == 0, "pool: the cache slots are part of the adapter's load bytes, nothing mapped yet");
        std::string e2;
        check(lora_pool_map(0, dev, e2) && mapped(0) >= 9 * sb, "pool: load bit 0 (the slot pool is backed): " + e2);
        // hits: slices (layer 0, e 5/6/7: 9 / 8 / 7 hits), (layer 1, e 9: 2) -> promoted
        auto hit = [&](int bit, int layer, int e, uint32_t n) { t.xhit[(size_t) bit * t.n_layers * E + (size_t) layer * E + e] += n; };
        hit(0, 0, 5, 9); hit(0, 0, 6, 8); hit(0, 0, 7, 7); hit(0, 1, 9, 2);
        check(lora_xl_prepare() == 4, "pool: 4 slices to promote");
        int moved = 0;
        check(lora_xl_apply(e2, &moved) && moved == 4, "pool: applied: " + e2);
        std::vector<uint64_t> tab(t.n_layers * E);
        cudaMemcpy(tab.data(), t.xtab[0], tab.size() * 8, cudaMemcpyDeviceToHost);
        bool promoted = true;
        for (auto [layer, e] : std::vector<std::pair<int, int>>{{0, 5}, {0, 6}, {0, 7}, {1, 9}}) {
            const uint64_t a = tab[(size_t) layer * E + e];
            const bool slot = a != t.xtab_host[0][(size_t) layer * E + e] && a != 0;
            std::vector<uint8_t> back(sb);
            promoted = promoted && slot && cudaMemcpy(back.data(), (const void*) (uintptr_t) a, sb, cudaMemcpyDeviceToHost) == cudaSuccess &&
                       std::memcmp(back.data(), (const void*) (uintptr_t) t.xtab_host[0][(size_t) layer * E + e], sb) == 0;
        }
        check(promoted && tab[(size_t) 0 * E + 4] == t.xtab_host[0][4], "pool: promoted entries point at a slot holding the slice; the others stay on the host");
        // the slices through the slot give the host's bits (the device functions on a slot's address)
        std::vector<const uint8_t*> via_slot, host_of;
        for (auto [layer, e] : std::vector<std::pair<int, int>>{{0, 5}, {0, 6}, {0, 7}}) {
            via_slot.push_back((const uint8_t*) (uintptr_t) tab[(size_t) layer * E + e]);                  // VRAM slot (device address)
            host_of.push_back((const uint8_t*) (uintptr_t) t.xtab_host[0][(size_t) layer * E + e]);       // the same slice on the host
        }
        entry_cases("slices read through the table's slot addresses", host_of, 2.0f, 0.5f, true, &via_slot);
        // eviction: fill the 9 slots, then a hotter slice evicts one idle
        for (int e = 10; e < 15; ++e) hit(0, 0, e, 3);
        lora_xl_prepare();
        lora_xl_apply(e2, &moved);
        hit(0, 0, 20, 50);
        hit(0, 0, 5, 1);
        check(lora_xl_prepare() == 1 && lora_xl_apply(e2, &moved) && moved == 1, "pool: a hot slice is promoted into the full cache");
        cudaMemcpy(tab.data(), t.xtab[0], tab.size() * 8, cudaMemcpyDeviceToHost);
        int on_slot = 0;
        for (int l = 0; l < 2; ++l)
            for (int e = 0; e < E; ++e) on_slot += tab[(size_t) l * E + e] != t.xtab_host[0][(size_t) l * E + e] && t.xtab_host[0][(size_t) l * E + e] != 0;
        check(on_slot == 9 && tab[20] != t.xtab_host[0][20] && tab[5] != t.xtab_host[0][5], "pool: 9 slots in use, the new slice in, the one hit last span (5) stays");
        const std::string st = lora_xl_status();
        check(st.find("\"slots\":9") != std::string::npos && st.find("\"promotions\":") != std::string::npos, "pool: status " + st);
        check(lora_pool_unmap(0, dev, e2) && mapped(0) == 0, "pool: unload bit 0");
        cudaMemcpy(tab.data(), t.xtab[0], tab.size() * 8, cudaMemcpyDeviceToHost);
        bool host_again = true;
        for (size_t i = 0; i < tab.size(); ++i) host_again = host_again && tab[i] == t.xtab_host[0][i];
        check(host_again, "pool: unloaded: every table entry is back on the host address");
        // the heat outlives the unload: the reload preloads the hottest slice (20) without any hit
        check(lora_pool_map(0, dev, e2) && mapped(0) >= 9 * sb && lora_xl_prepare() >= 1 && lora_xl_apply(e2, &moved) && moved >= 1, "pool: reload: preload by the kept heat: " + e2);
        cudaMemcpy(tab.data(), t.xtab[0], tab.size() * 8, cudaMemcpyDeviceToHost);
        check(tab[20] != t.xtab_host[0][20], "pool: reload: the hottest slice (20) is on a slot again");
        lora_pool_unmap(0, dev, e2);
        // the arena: the slots are granules of the card's arena (the engine's --lora-arena-mib); the plain pool above was a cudaMalloc
        e2.clear();
        // (bit 0 also has a dense module above: its table is one granule, so a load takes `bytes` = dense + slots)
        const uint64_t xl = lora_pool_devices(0)[0].xl, xlb = lora_pool_devices(0)[0].bytes;
        check(xl >= 9 * sb && xl % 2097152 == 0 && xlb >= xl, "arena: the slot bytes are whole granules");
        check(lora_arena_carve(dev, 40 * 2097152, e2) >= 40 * 2097152, "arena: carved: " + e2);
        const uint64_t free0 = lora_arena_state(dev).free;
        check(lora_pool_map(0, dev, e2) && mapped(0) >= xlb && lora_arena_state(dev).free == free0 - xlb,
              "arena: load takes the dense table's and the slots' granules: " + e2 + " free " + std::to_string(lora_arena_state(dev).free) + " of " + std::to_string(free0) + ", want " + std::to_string(xlb));
        hit(0, 0, 40, 9); hit(0, 0, 41, 8);
        check(lora_xl_prepare() >= 2 && lora_xl_apply(e2, &moved) && moved >= 2, "arena: promote into the arena-backed slots: " + e2);
        cudaMemcpy(tab.data(), t.xtab[0], tab.size() * 8, cudaMemcpyDeviceToHost);
        bool same = true;
        for (int e : {40, 41}) {
            std::vector<uint8_t> back(sb);
            const uint64_t a2 = tab[(size_t) e];
            same = same && a2 != t.xtab_host[0][e] && cudaMemcpy(back.data(), (const void*) (uintptr_t) a2, sb, cudaMemcpyDeviceToHost) == cudaSuccess &&
                   std::memcmp(back.data(), (const void*) (uintptr_t) t.xtab_host[0][e], sb) == 0;
        }
        check(same, "arena: the arena-backed slots hold the promoted slices");
        check(lora_pool_unmap(0, dev, e2) && mapped(0) == 0 && lora_arena_state(dev).free == free0, "arena: unload gives the granules back: " + e2);
        const bool again = lora_pool_map(0, dev, e2) && lora_arena_state(dev).free == free0 - xlb;
        check(lora_pool_unmap(0, dev, e2) && again, "arena: reload and unload again: " + e2);   // (unloads in any case: the next phase starts unloaded)
        // the pool is elastic: 40 MiB cache = 6 chunks of 8 MiB (399 slots in 474), 16 MiB (2 chunks) minimum at the load, grows from free granules (the arena is 80 MiB), shrinks back (slots keep their addresses)
        lora_xl_set_cache_mib(40);
        const uint64_t xmin = lora_pool_devices(0)[0].xl;
        check(xmin == (16u << 20), "elastic: the load bytes hold the minimum pool (16 MiB)");
        const uint64_t f1 = lora_arena_state(dev).free, xminb = lora_pool_devices(0)[0].bytes;   // (dense table + minimum pool)
        check(lora_pool_map(0, dev, e2) && lora_arena_state(dev).free == f1 - xminb && lora_xl_pool_bytes(dev) == xmin,
              "elastic: the load takes the dense table and only the minimum pool: " + e2 + " free " + std::to_string(lora_arena_state(dev).free) + " of " + std::to_string(f1) + ", want " + std::to_string(xminb));
        check(((lora_xl_growable() >> dev) & 1u) != 0 && lora_xl_shrinkable(dev) == 0, "elastic: growable, nothing to give back yet");
        const uint64_t added = lora_xl_grow(dev, 0, e2);
        check(added > 0 && lora_xl_pool_bytes(dev) == xmin + added && lora_arena_state(dev).free == f1 - xminb - added && ((lora_xl_growable() >> dev) & 1u) == 0, "elastic: grown to the cache size from free granules: " + e2);
        for (int e = 0; e < 300; ++e) hit(0, 0, e, (uint32_t) (1000 - e));
        check(lora_xl_prepare() >= 300 && lora_xl_apply(e2, &moved) && moved >= 300, "elastic: 300+ slices promoted into the grown pool (hottest in the first slots): " + e2);
        cudaMemcpy(tab.data(), t.xtab[0], tab.size() * 8, cudaMemcpyDeviceToHost);
        bool far_ok = true;
        for (int e : {0, 158, 159, 299}) {
            std::vector<uint8_t> back(sb);
            const uint64_t a2 = tab[(size_t) e];
            far_ok = far_ok && a2 != t.xtab_host[0][e] && cudaMemcpy(back.data(), (const void*) (uintptr_t) a2, sb, cudaMemcpyDeviceToHost) == cudaSuccess &&
                     std::memcmp(back.data(), (const void*) (uintptr_t) t.xtab_host[0][e], sb) == 0;
        }
        check(far_ok, "elastic: slices beyond the minimum range hold their slice");
        check(lora_xl_shrinkable(dev) == added, "elastic: the grown part is shrinkable");
        check(lora_xl_shrink(dev, added, e2) == added && lora_xl_pool_bytes(dev) == xmin && lora_arena_state(dev).free == f1 - xminb, "elastic: shrunk back to the minimum, granules returned: " + e2);
        cudaMemcpy(tab.data(), t.xtab[0], tab.size() * 8, cudaMemcpyDeviceToHost);
        const int kept = (int) (2 * ((8u << 20) / sb));   // slots left: the two chunks of the minimum pool (79 slots each)
        check(tab[(size_t) (kept - 1)] != t.xtab_host[0][kept - 1] && tab[(size_t) kept] == t.xtab_host[0][kept] && tab[250] == t.xtab_host[0][250] && tab[0] != t.xtab_host[0][0],
              "elastic: the coldest slices (last slots) went back to their host address, the hottest stay");
        check(lora_pool_unmap(0, dev, e2) && lora_arena_state(dev).free == f1, "elastic: unload returns the minimum: " + e2);
    }
    std::printf("%s\n", failures == 0 ? "all passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}

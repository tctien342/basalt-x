// tests/models/qwen4exp/kernels/xlora_parity.cpp - the routed-expert LoRA kernels (kernels/xlora.hpp) and the pool image that carries their
// tables (lora.cu kinds 14 / 15, lora_xtable) against an FP64 host reference of the same dequantised Q8 records (GPU).
//
// Per case: random Q8 records (E 256, rank 16, H 2048, I 512 as the filmmaker adapter), random FFN rows x and h', ids with pads (-1) and
// repeats, rows with / without adapter bits (and a bit with no table), 2 tables on a layer, a table with a gate/up module only, a per-row
// mask window (decode / verify) and a uniform mask chunk (prefill).  Checks: flag exactly the entries with an id and a hit table;
// dgu of a flagged entry within 2e-5 of its max |value|; dgu of an unflagged entry, and the out rows with no flagged entry, bit-identical;
// out of the others within 2e-5 of the row's max |delta|; a second launch bit-identical (scheduling-independent).
//   xlora_parity              synthetic adapters, tables uploaded once (no pool)
//   xlora_parity --pool       the same through the pool (`--lora-lazy`): tables stable across unload / reload, bytes counted in the image
//   xlora_parity --file F L   also the first expert layers of an engine file F (version 2) written by serve/engine/lora_experts.py
//   xlora_parity --bench      time xlora_gu / xlora_down: a 4-row decode window and a prefill chunk of 4096 rows
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/kernels/xlora.hpp"
#include "basalt/models/qwen4exp/lora_file.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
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

// E random records of a (rank, in, out) module: int8 in [-127, 127], A scales f16 ~ 0.0005..0.02, B scales f32 ~ 1e-4..4e-3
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

// ---- the FP64 reference: s * (Bq Bd) ((Aq Ad) v) of one expert's record
static void ref_delta(const LoraModuleHost& m, int e, const float* v, std::vector<double>& out) {
    const size_t rb = lf::xrecord_bytes(m.rank, m.in, m.out);
    const uint8_t* r = m.x.data() + rb * e;
    std::vector<double> z(m.rank, 0.0);
    for (int k = 0; k < m.rank; ++k)
        for (int i = 0; i < m.in; ++i) {
            __half h;
            std::memcpy(&h, r + lf::xrec_a_scales(m.rank, m.in) + 2 * ((size_t) k * (m.in / 32) + i / 32), 2);
            z[k] += (double) (int8_t) r[(size_t) k * m.in + i] * (double) __half2float(h) * (double) v[i];
        }
    out.assign(m.out, 0.0);
    for (int o = 0; o < m.out; ++o) {
        float d;
        std::memcpy(&d, r + lf::xrec_b_scales(m.rank, m.in, m.out) + 4 * (size_t) o, 4);
        double s = 0;
        for (int k = 0; k < m.rank; ++k) s += (double) (int8_t) r[lf::xrec_b(m.rank, m.in) + (size_t) o * m.rank + k] * z[k];
        out[o] = (double) m.scale * (double) d * s;
    }
}

struct Host {   // the modules by (kind, layer, bit)
    std::map<std::tuple<int, int, int>, LoraModuleHost> mod;
    const LoraModuleHost* get(int kind, int layer, int bit) const {
        const auto it = mod.find({kind, layer, bit});
        return it == mod.end() ? nullptr : &it->second;
    }
};

template <class T> static T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    cudaMalloc(&d, std::max<size_t>(v.size() * sizeof(T), 4));
    cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

// one case: n_tok rows of K entries on `layer`; masks != null: per-row masks, else the uniform mask.
static void run_case(const Host& host, int layer, const char* name, int n_tok, int K, const std::vector<uint32_t>* masks, uint32_t uniform) {
    XloraTable tab[kXloraMaxTables];
    int rank = 0, ne = 0;
    const int n_tab = lora_xtable(layer, tab, kXloraMaxTables, &rank, &ne);
    if (n_tab < 1 || rank != R || ne != E) { check(false, std::string(name) + ": lora_xtable gave " + std::to_string(n_tab) + " tables"); return; }
    const int n = n_tok * K;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> idd(0, E - 1), pad(0, 9);
    std::vector<float> x((size_t) n_tok * H), hx((size_t) n * I), w(n), out0((size_t) n_tok * H), dgu0((size_t) n * 2 * I, 12345.678f);
    for (auto& v : x) v = nd(rng);
    for (auto& v : hx) v = nd(rng);
    for (auto& v : w) v = 0.05f + 0.1f * std::fabs(nd(rng));
    for (auto& v : out0) v = nd(rng);
    std::vector<int32_t> ids(n);
    for (int i = 0; i < n; ++i) ids[i] = pad(rng) == 0 ? -1 : idd(rng);
    for (int t = 0; t < n_tok && K > 2; ++t) ids[t * K + 2] = ids[t * K + 1];   // a repeated expert in a row
    std::vector<uint8_t> flag0(n, 7);
    auto mask_of = [&](int t) { return masks ? (*masks)[t] : uniform; };

    XloraArgs a{};
    for (int i = 0; i < n_tab; ++i) a.tab[i] = tab[i];
    a.n_tab = n_tab; a.rank = R; a.H = H; a.I = I; a.n_expert = E; a.n_tok = n_tok; a.K = K;
    a.ids = upload(ids); a.w = upload(w); a.x = upload(x); a.hx = upload(hx);
    uint32_t* dmask = masks ? upload(*masks) : nullptr;
    uint32_t* dun = upload(std::vector<uint32_t>{uniform});
    a.row_mask = dmask;
    a.uniform = masks ? nullptr : dun;
    a.dgu = upload(dgu0); a.flag = upload(flag0); a.out = upload(out0);
    cudaStream_t st = nullptr;
    xlora_gu(a, st);
    xlora_down(a, st);
    std::vector<float> dgu(dgu0.size()), out(out0.size());
    std::vector<uint8_t> flag(n);
    const bool ok_cp = cudaMemcpy(dgu.data(), a.dgu, dgu.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                       cudaMemcpy(out.data(), a.out, out.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess &&
                       cudaMemcpy(flag.data(), a.flag, n, cudaMemcpyDeviceToHost) == cudaSuccess;
    check(ok_cp, std::string(name) + ": launches complete");
    // a second launch from the same inputs: bit-identical
    cudaMemcpy(a.dgu, dgu0.data(), dgu0.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(a.flag, flag0.data(), n, cudaMemcpyHostToDevice);
    cudaMemcpy(a.out, out0.data(), out0.size() * 4, cudaMemcpyHostToDevice);
    xlora_gu(a, st);
    xlora_down(a, st);
    std::vector<float> dgu2(dgu.size()), out2(out.size());
    cudaMemcpy(dgu2.data(), a.dgu, dgu2.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(out2.data(), a.out, out2.size() * 4, cudaMemcpyDeviceToHost);

    int bad_flag = 0, bad_untouched = 0, flagged = 0;
    double worst_gu = 0, worst_dn = 0;
    std::vector<double> d, acc;
    for (int t = 0; t < n_tok; ++t) {
        std::vector<double> row_delta(H, 0.0);
        bool row_flagged = false;
        for (int j = 0; j < K; ++j) {
            const int ent = t * K + j, id = ids[ent];
            bool hit = false;
            for (int i = 0; i < n_tab; ++i) hit = hit || (mask_of(t) & tab[i].mask);
            const bool want = id >= 0 && hit;
            if (flag[ent] != (want ? 1 : 0)) ++bad_flag;
            if (!want) {
                if (std::memcmp(&dgu[(size_t) ent * 2 * I], &dgu0[(size_t) ent * 2 * I], 2 * I * 4) != 0) ++bad_untouched;
                continue;
            }
            ++flagged;
            row_flagged = true;
            std::vector<double> ref_gu(2 * I, 0.0);
            std::vector<double> ref_dn(H, 0.0);
            for (int i = 0; i < n_tab; ++i) {
                if (!(mask_of(t) & tab[i].mask)) continue;
                const int bit = __builtin_ctz(tab[i].mask);
                if (const LoraModuleHost* g = host.get(lf::kExpGateUp, layer, bit)) {
                    ref_delta(*g, id, &x[(size_t) t * H], d);
                    for (int o = 0; o < 2 * I; ++o) ref_gu[o] += d[o];
                }
                if (const LoraModuleHost* dn = host.get(lf::kExpDown, layer, bit)) {
                    ref_delta(*dn, id, &hx[(size_t) ent * I], d);
                    for (int o = 0; o < H; ++o) ref_dn[o] += d[o];
                }
            }
            double mx = 0, er = 0;
            for (double v : ref_gu) mx = std::max(mx, std::fabs(v));
            for (int o = 0; o < 2 * I; ++o) er = std::max(er, std::fabs(ref_gu[o] - (double) dgu[(size_t) ent * 2 * I + o]));
            worst_gu = std::max(worst_gu, er / std::max(mx, 1e-30));
            for (int o = 0; o < H; ++o) row_delta[o] += (double) w[ent] * ref_dn[o];
        }
        if (!row_flagged) {
            if (std::memcmp(&out[(size_t) t * H], &out0[(size_t) t * H], H * 4) != 0) ++bad_untouched;
            continue;
        }
        double mx = 0, er = 0;
        for (double v : row_delta) mx = std::max(mx, std::fabs(v));
        for (int o = 0; o < H; ++o) er = std::max(er, std::fabs((double) out0[(size_t) t * H + o] + row_delta[o] - (double) out[(size_t) t * H + o]));
        worst_dn = std::max(worst_dn, er / std::max(mx, 1e-30));
    }
    const std::string nm = std::string(name) + ": ";
    char buf[160];
    std::snprintf(buf, sizeof buf, "%s%d of %d entries flagged, flags exact (%d wrong)", nm.c_str(), flagged, n, bad_flag);
    check(bad_flag == 0, buf);
    std::snprintf(buf, sizeof buf, "%sdgu max rel error %.2e (limit 2e-5)", nm.c_str(), worst_gu);
    check(worst_gu <= 2e-5, buf);
    std::snprintf(buf, sizeof buf, "%sout max rel error %.2e (limit 2e-5)", nm.c_str(), worst_dn);
    check(worst_dn <= 2e-5, buf);
    check(bad_untouched == 0, nm + "unflagged entries / rows without a flagged entry untouched, bit for bit");
    check(flagged == 0 || std::memcmp(dgu.data(), dgu2.data(), dgu.size() * 4) == 0, nm + "a second launch gives the same dgu bits");
    check(flagged == 0 || std::memcmp(out.data(), out2.data(), out.size() * 4) == 0, nm + "a second launch gives the same out bits");
    for (const void* p : {(const void*) a.ids, (const void*) a.w, (const void*) a.x, (const void*) a.hx, (const void*) dmask, (const void*) dun,
                          (const void*) a.dgu, (const void*) a.flag, (const void*) a.out})
        cudaFree(const_cast<void*>(p));
}

// the cases of a layer; `bits`: the bits that have a table there
static void layer_cases(const Host& host, int layer, const std::vector<int>& bits, bool big) {
    std::vector<uint32_t> pool = {0u, 1u << 9};   // (no adapter; a bit with no table)
    for (int b : bits) pool.push_back(1u << b);
    for (int b : bits)
        for (int c : bits)
            if (b < c) pool.push_back((1u << b) | (1u << c));
    if (!bits.empty()) pool.push_back((1u << bits[0]) | (1u << 9));
    std::uniform_int_distribution<size_t> pick(0, pool.size() - 1);
    const std::string l = "layer " + std::to_string(layer) + " ";
    {
        std::vector<uint32_t> m(8);
        for (auto& v : m) v = pool[pick(rng)];
        m[0] = 0; m[1] = 1u << bits[0];
        if (bits.size() > 1) m[2] = (1u << bits[0]) | (1u << bits[1]);
        run_case(host, layer, (l + "verify window, 8 rows, per-row masks").c_str(), 8, 10, &m, 0);
    }
    {
        std::vector<uint32_t> m(1, 1u << bits[0]);
        run_case(host, layer, (l + "decode, 1 row").c_str(), 1, 10, &m, 0);
    }
    run_case(host, layer, (l + "prefill chunk, uniform mask").c_str(), big ? 512 : 96, 10, nullptr, 1u << bits[0]);
    run_case(host, layer, (l + "uniform mask without a table").c_str(), 16, 10, nullptr, 1u << 9);
    run_case(host, layer, (l + "K 16, odd row count").c_str(), 5, 16, nullptr, (1u << bits[0]) | (bits.size() > 1 ? 1u << bits[1] : 0u));
}

static void bench(const Host& host, int layer, uint32_t bit) {
    XloraTable tab[kXloraMaxTables];
    int rank = 0, ne = 0;
    const int n_tab = lora_xtable(layer, tab, kXloraMaxTables, &rank, &ne);
    for (int T : {1, 4, 64, 4096}) {
        const int K = 10, n = T * K;
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::uniform_int_distribution<int> idd(0, E - 1);
        std::vector<float> x((size_t) T * H), hx((size_t) n * I), w(n, 0.1f);
        for (auto& v : x) v = nd(rng);
        for (auto& v : hx) v = nd(rng);
        std::vector<int32_t> ids(n);
        for (auto& v : ids) v = idd(rng);
        XloraArgs a{};
        for (int i = 0; i < n_tab; ++i) a.tab[i] = tab[i];
        a.n_tab = n_tab; a.rank = R; a.H = H; a.I = I; a.n_expert = E; a.n_tok = T; a.K = K;
        a.ids = upload(ids); a.w = upload(w); a.x = upload(x); a.hx = upload(hx);
        a.uniform = upload(std::vector<uint32_t>{1u << bit});
        cudaMalloc(&a.dgu, (size_t) n * 2 * I * 4);
        cudaMalloc(&a.flag, n);
        cudaMalloc(&a.out, (size_t) T * H * 4);
        cudaMemset(a.out, 0, (size_t) T * H * 4);
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        for (int stage = 0; stage < 2; ++stage) {
            auto run = [&] { if (stage == 0) xlora_gu(a, nullptr); else xlora_down(a, nullptr); };
            run();
            cudaDeviceSynchronize();
            const int reps = T >= 1024 ? 5 : 100;
            cudaEventRecord(e0);
            for (int r = 0; r < reps; ++r) run();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("bench   T %4d K %d  xlora_%s  %9.1f us/layer\n", T, K, stage == 0 ? "gu  " : "down", 1000.0 * ms / reps);
        }
        for (const void* p : {(const void*) a.ids, (const void*) a.w, (const void*) a.x, (const void*) a.hx, (const void*) a.uniform, (const void*) a.dgu,
                              (const void*) a.flag, (const void*) a.out})
            cudaFree(const_cast<void*>(p));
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
    const char* file = argc > 3 && std::strcmp(argv[1], "--file") == 0 ? argv[2] : nullptr;
    std::string err;
    Host host;
    std::vector<LoraModuleHost> all;
    auto add = [&](LoraModuleHost m) {
        host.mod[{m.kind, m.layer, m.bit}] = m;
        all.push_back(std::move(m));
    };
    std::vector<int> layers_real;
    if (file != nullptr) {
        std::ifstream in(file, std::ios::binary);
        std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        lf::Adapter ad;
        const std::string why = lf::parse("file", bytes, H, -1, 40, ad, E, I);
        check(in.is_open() && why.empty(), "the engine file parses: " + why);
        if (!why.empty()) return 1;
        const int want = std::atoi(argv[3]);
        for (lf::Module& m : ad.modules) {
            if (!lf::kind_is_expert(m.kind) || m.layer >= want) continue;   // the first `want` layers
            LoraModuleHost h;
            h.kind = (int) m.kind; h.layer = m.layer; h.bit = 0; h.rank = (int) m.rank; h.in = (int) m.in; h.out = (int) m.out; h.scale = m.scale;
            h.n_expert = m.n_expert; h.x = std::move(m.x);
            if (std::find(layers_real.begin(), layers_real.end(), m.layer) == layers_real.end()) layers_real.push_back(m.layer);
            add(std::move(h));
        }
    } else {
        // layer 0: bits 0 and 3, gate_up + down; layer 1: bit 0 (both) and bit 5 (gate_up only); a non-expert module beside them (layer 1 o_proj, bit 0)
        add(make_module(lf::kExpGateUp, 0, 0, H, 2 * I, 2.0f));
        add(make_module(lf::kExpDown, 0, 0, I, H, 2.0f));
        add(make_module(lf::kExpGateUp, 0, 3, H, 2 * I, 0.5f));
        add(make_module(lf::kExpDown, 0, 3, I, H, 0.5f));
        add(make_module(lf::kExpGateUp, 1, 0, H, 2 * I, 1.0f));
        add(make_module(lf::kExpDown, 1, 0, I, H, 1.0f));
        add(make_module(lf::kExpGateUp, 1, 5, H, 2 * I, 1.5f));
        LoraModuleHost o;
        o.kind = 4; o.layer = 1; o.bit = 0; o.rank = 16; o.in = 4096; o.out = 2048; o.scale = 1.0f;
        o.a.assign((size_t) 16 * 4096, 0x3C00); o.b.assign((size_t) 2048 * 16, 0x3C00);
        all.push_back(std::move(o));
    }
    if (pool) lora_pool_enable(256, 48);
    if (!lora_layer_set(all, err)) { std::printf("FAIL setup: %s\n", err.c_str()); return 1; }
    if (pool) { lora_pool_boot(0); lora_pool_seal(); }
    int dev = 0;
    cudaGetDevice(&dev);
    if (!lora_layer_replicate(0, 64, err)) { std::printf("FAIL replicate: %s\n", err.c_str()); return 1; }
    check(lora_module_on(lf::kExpGateUp, file ? layers_real[0] : 0) && lora_kv_mask() != 0, "the expert modules are in the layouts (a kv-affecting mask)");
    auto mapped = [&](int bit) {
        uint64_t m = 0;
        for (const auto& d : lora_pool_devices(bit)) m += d.mapped;
        return m;
    };
    if (pool) {
        uint64_t expert_bytes = 0;
        for (const auto& kv : host.mod)
            if (std::get<2>(kv.first) == 0 && lf::kind_is_expert((uint32_t) std::get<0>(kv.first))) expert_bytes += kv.second.x.size();
        const auto devs = lora_pool_devices(0);
        check(!devs.empty() && devs[0].bytes >= expert_bytes && mapped(0) == 0, "pool: bit 0's image counts the expert records (>= " + std::to_string(expert_bytes >> 20) + " MiB), nothing mapped yet");
        for (int bit : {0, 3, 5})
            if (!lora_pool_devices(bit).empty()) { std::string e2; check(lora_pool_map(bit, dev, e2), "pool: load bit " + std::to_string(bit) + " " + e2); }
        check(mapped(0) >= expert_bytes, "pool: bit 0 backed");
    }
    if (do_bench) { bench(host, 0, 0); return failures == 0 ? 0 : 1; }
    if (file != nullptr) {
        for (int l : layers_real) layer_cases(host, l, {0}, true);
    } else {
        XloraTable t0[kXloraMaxTables], t1[kXloraMaxTables];
        const int n0 = lora_xtable(0, t0, kXloraMaxTables), n1 = lora_xtable(1, t1, kXloraMaxTables);
        check(n0 == 2 && n1 == 2 && t0[0].mask == 1u && t0[1].mask == (1u << 3) && t1[0].mask == 1u && t1[1].mask == (1u << 5), "lora_xtable: the tables of layers 0 and 1 by bit");
        check(t0[0].gu != nullptr && t0[0].dn != nullptr && t0[0].s_gu == 2.0f && t0[1].s_dn == 0.5f && t1[1].gu != nullptr && t1[1].dn == nullptr && t1[1].s_gu == 1.5f,
              "lora_xtable: pointers and scales (bit 5 has gate_up only)");
        XloraTable tx[1];
        bool threw = false;
        try { lora_xtable(0, tx, 1); } catch (const std::exception&) { threw = true; }
        check(threw, "lora_xtable: more tables than the caller takes throws");
        check(lora_xtable(7, tx, 1) == 0, "lora_xtable: a layer without expert modules gives none");
        layer_cases(host, 0, {0, 3}, true);
        layer_cases(host, 1, {0, 5}, false);
        if (pool) {   // unload, reload: the same pointers and the same bits
            const uint8_t* before = t0[0].gu;
            std::string e2;
            check(lora_pool_unmap(0, dev, e2) && mapped(0) == 0, "pool: unload bit 0");
            XloraTable u[kXloraMaxTables];
            check(lora_xtable(0, u, kXloraMaxTables) == 2 && u[0].gu == before, "pool: the table pointers do not move while unloaded");
            check(lora_pool_map(0, dev, e2) && mapped(0) > 0, "pool: reload bit 0");
            XloraTable v[kXloraMaxTables];
            check(lora_xtable(0, v, kXloraMaxTables) == 2 && v[0].gu == before && v[0].dn == t0[0].dn, "pool: the table pointers are the same after the reload");
            layer_cases(host, 0, {0, 3}, false);
            check(lora_pool_unmap(0, dev, e2) && lora_pool_unmap(3, dev, e2) && lora_pool_unmap(5, dev, e2) && mapped(0) == 0 && mapped(3) == 0, "pool: unload all");
        }
    }
    std::printf("%s\n", failures == 0 ? "all passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}

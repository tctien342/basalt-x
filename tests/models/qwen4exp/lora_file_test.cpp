// tests/models/qwen4exp/lora_file_test.cpp - the engine's LoRA file (lora_file.hpp): what it loads, what it lists without
// loading, and what it refuses (host only).
#include "basalt/models/qwen4exp/lora_file.hpp"
#include "basalt/model/lora_weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace basalt::models::qwen4exp;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

struct File {
    std::vector<char> b;
    template <class T> File& put(T v) {
        const char* p = reinterpret_cast<const char*>(&v);
        b.insert(b.end(), p, p + sizeof v);
        return *this;
    }
    File& header(uint32_t count, uint32_t version = 1) {
        b.insert(b.end(), "BSLTLORA", "BSLTLORA" + 8);
        return put(version).put(count);
    }
    File& module(uint32_t kind, int32_t layer, uint32_t rank, uint32_t in, uint32_t out, float scale, uint16_t fill = 0x3F80) {
        put(kind).put(layer).put(rank).put(in).put(out).put(scale);
        for (size_t i = 0; i < (size_t) rank * in + (size_t) out * rank; ++i) put(fill);
        return *this;
    }
};

// an expert module: n_expert records of the format, A / B drawn from a fixed pattern; `ref` gets the dequantised A and B of each expert
struct XRef { std::vector<float> a, b; };   // A [rank][in], B [out][rank] (scale of B's row folded in)
static uint16_t f16_bits(float v) {   // (round to nearest; the test's values stay in the normal range)
    uint32_t u;
    std::memcpy(&u, &v, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int e = (int) ((u >> 23) & 0xFF) - 127 + 15;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t) sign;
    if (e >= 31) return (uint16_t) (sign | 0x7C00u);
    uint32_t h = (uint32_t) e << 10 | m >> 13;
    if ((m & 0x1FFFu) > 0x1000u || ((m & 0x1FFFu) == 0x1000u && (h & 1u))) ++h;
    return (uint16_t) (sign | h);
}
static float f16_val(uint16_t h) {
    const int e = (h >> 10) & 31;
    const float m = (float) (h & 1023);
    const float v = e == 0 ? m * std::ldexp(1.0f, -24) : std::ldexp(1.0f + m / 1024.0f, e - 15);
    return (h & 0x8000u) ? -v : v;
}
static void expert_module(File& f, uint32_t kind, int32_t layer, uint32_t rank, uint32_t in, uint32_t out, float scale, uint32_t n_expert,
                          std::vector<XRef>* ref = nullptr, bool bad_a_scale = false, bool bad_b_scale = false) {
    f.put(kind).put(layer).put(rank).put(in).put(out).put(scale).put(n_expert);
    for (uint32_t e = 0; e < n_expert; ++e) {
        XRef r;
        std::vector<uint8_t> rec(lora::xrecord_bytes(rank, in, out), 0);
        auto val = [&](uint32_t i, uint32_t j, uint32_t salt) { return std::sin(0.37f * (float) (i * 31 + j * 7 + salt + e * 5)); };
        r.a.resize((size_t) rank * in);
        for (uint32_t i = 0; i < rank; ++i)
            for (uint32_t b = 0; b < in / 32; ++b) {
                float mx = 0;
                for (uint32_t k = 0; k < 32; ++k) mx = std::max(mx, std::fabs(val(i, b * 32 + k, 1)));
                const uint16_t dh = f16_bits(mx / 127.0f);
                const float d = f16_val(dh);
                std::memcpy(&rec[lora::xrec_a_scales(rank, in) + 2 * ((size_t) i * (in / 32) + b)], &dh, 2);
                for (uint32_t k = 0; k < 32; ++k) {
                    const int q = d > 0 ? (int) std::max(-127.0f, std::min(127.0f, std::nearbyint(val(i, b * 32 + k, 1) / d))) : 0;
                    rec[(size_t) i * in + b * 32 + k] = (uint8_t) (int8_t) q;
                    r.a[(size_t) i * in + b * 32 + k] = (float) q * d;
                }
            }
        r.b.resize((size_t) out * rank);
        for (uint32_t o = 0; o < out; ++o) {
            float mx = 0;
            for (uint32_t k = 0; k < rank; ++k) mx = std::max(mx, std::fabs(val(o, k, 2)));
            const float d = mx / 127.0f;
            std::memcpy(&rec[lora::xrec_b_scales(rank, in, out) + 4 * (size_t) o], &d, 4);
            for (uint32_t k = 0; k < rank; ++k) {
                const int q = d > 0 ? (int) std::max(-127.0f, std::min(127.0f, std::nearbyint(val(o, k, 2) / d))) : 0;
                rec[lora::xrec_b(rank, in) + (size_t) o * rank + k] = (uint8_t) (int8_t) q;
                r.b[(size_t) o * rank + k] = (float) q * d;
            }
        }
        if (bad_a_scale && e == n_expert - 1) { const uint16_t inf = 0x7C00; std::memcpy(&rec[lora::xrec_a_scales(rank, in)], &inf, 2); }
        if (bad_b_scale && e == n_expert - 1) { const float nan = std::nanf(""); std::memcpy(&rec[lora::xrec_b_scales(rank, in, out)], &nan, 4); }
        f.b.insert(f.b.end(), rec.begin(), rec.end());
        if (ref) ref->push_back(std::move(r));
    }
}

int main() {
    const int64_t N = 8, V = 12, L = 4;
    lora::Adapter a;
    {
        File f;
        f.header(1).module(lora::kHead, -1, 2, N, V, 0.5f);
        check(lora::parse("m", f.b, N, V, L, a).empty(), "a head module loads");
        check(a.runnable() && !a.kv_affecting(), "a head-only adapter runs and leaves the K/V alone");
        check(a.modules.size() == 1 && a.modules[0].a.size() == 2 * N && a.modules[0].b.size() == V * 2 &&
                  a.modules[0].scale == 0.5f && a.modules[0].a[0] == 0x3F80,
              "its A, B and scale as written");
        check(lora::parse("m", f.b, N, -1, L, a).empty(), "the head width may be left to the head's card");
    }
    {
        File f;
        f.header(2).module(lora::kHead, -1, 2, N, V, 1.0f).module(lora::kQ, 3, 2, N, 16, 1.0f);
        check(lora::parse("x", f.b, N, V, L, a).empty(), "a layer module is read");
        check(a.runnable() && a.kv_affecting(), "a layer module runs and changes the K/V");
        check(a.modules[1].a.size() == 2 * N && a.modules[1].b.size() == 16 * 2, "a layer module keeps its weights");
    }
    auto refused = [&](File f, const char* what) {
        const std::string why = lora::parse("bad", f.b, N, V, L, a);
        check(!why.empty(), what);
        if (!why.empty()) std::printf("      (%s)\n", why.c_str());
    };
    { File f; f.b = {'N', 'O', 'P', 'E'}; refused(f, "refused: not the magic"); }
    {
        File f;
        f.header(1, 4).module(lora::kHead, -1, 2, N, V, 1.0f);
        check(lora::parse("x", f.b, N, V, L, a) == "unsupported LoRA file version 4 (this build reads 1 to 3)", "refused: an unknown version, by number");
    }
    { File f; f.header(0); refused(f, "refused: no modules"); }
    { File f; f.header(1).module(99, 0, 2, N, V, 1.0f); refused(f, "refused: an unknown kind"); }
    { File f; f.header(1).module(lora::kHead, -1, 0, N, V, 1.0f); refused(f, "refused: rank 0"); }
    { File f; f.header(1).module(lora::kHead, -1, 257, N, V, 1.0f); refused(f, "refused: rank above 256"); }
    { File f; f.header(1).module(lora::kHead, -1, 2, N + 1, V, 1.0f); refused(f, "refused: a head of another width"); }
    { File f; f.header(1).module(lora::kHead, 3, 2, N, V, 1.0f); refused(f, "refused: a head with a layer"); }
    { File f; f.header(1).module(lora::kQ, (int32_t) L, 2, N, 16, 1.0f); refused(f, "refused: a layer past the model"); }
    { File f; f.header(1).module(lora::kHead, -1, 2, N, V, std::nanf("")); refused(f, "refused: a NaN scale"); }
    { File f; f.header(1).module(lora::kHead, -1, 2, N, V, 1.0f, 0x7FC0); refused(f, "refused: a NaN weight"); }
    {   // in_proj_a / in_proj_b are runnable modules since cd2d8901c (the delta enters the GDN gate kernels)
        File f;
        f.header(2).module(lora::kGdnA, 0, 2, N, 32, 1.0f).module(lora::kGdnB, 0, 2, N, 32, 1.0f);
        check(lora::parse("ab", f.b, N, V, L, a).empty() && a.runnable(), "in_proj_a / in_proj_b modules load and run");
    }
    { File f; f.header(1).module(lora::kHead, -1, 2, N, V, 1.0f, 0x7F80); refused(f, "refused: an infinite weight"); }
    {
        File f;
        f.header(2).module(lora::kHead, -1, 2, N, V, 1.0f).module(lora::kHead, -1, 2, N, V, 1.0f);
        refused(f, "refused: a module twice");
    }
    {
        File f;
        f.header(1).module(lora::kHead, -1, 2, N, V, 1.0f);
        f.b.pop_back();
        refused(f, "refused: truncated weights");
    }
    {
        File f;
        f.header(1).module(lora::kHead, -1, 2, N, V, 1.0f).put((uint8_t) 0);
        refused(f, "refused: trailing bytes");
    }
    {
        File f;
        f.header(2).module(lora::kHead, -1, 2, N, V, 1.0f);
        refused(f, "refused: fewer modules than the count");
    }
    // ---- version 2: the routed experts' modules (kinds 14 / 15)
    {
        const int64_t H = 64, I = 32, E = 3;   // (hidden, expert width, experts of the test model)
        check(lora::xrecord_bytes(16, 2048, 1024) == 55296 && lora::xrecord_bytes(16, 512, 2048) == 49664,
              "the record of a Qwen4 expert: 55,296 B gate_up, 49,664 B down");
        File f;
        std::vector<XRef> gu, dn;
        f.header(3, 2).module(lora::kQ, 1, 2, H, 16, 1.0f);
        expert_module(f, lora::kExpGateUp, 2, 16, H, 2 * I, 2.0f, E, &gu);
        expert_module(f, lora::kExpDown, 2, 16, I, H, 0.5f, E, &dn);
        check(lora::parse("x", f.b, H, V, L, a, E, I).empty(), "a version 2 file with both expert kinds loads");
        check(a.runnable() && a.kv_affecting() && a.modules.size() == 3, "it runs and changes the K/V");
        const lora::Module& g = a.modules[1];
        check(g.kind == lora::kExpGateUp && g.layer == 2 && g.n_expert == E && g.rank == 16 && g.in == H && g.out == 2 * I && g.scale == 2.0f &&
                  g.x.size() == E * lora::xrecord_bytes(16, H, 2 * I) && g.a.empty() && g.b.empty(),
              "the gate_up module keeps its geometry, scale and raw records");
        check(std::string(lora::kind_name(lora::kExpGateUp)) == "experts.gate_up_proj" &&
                  std::string(lora::kind_name(lora::kExpDown)) == "experts.down_proj",
              "the kind names");
        // the records dequantise as the format says: A_q * d_f16 per 32 inputs, B_q * d_f32 per row
        double worst = 0;
        for (const lora::Module* m : {&a.modules[1], &a.modules[2]}) {
            const std::vector<XRef>& ref = m->kind == lora::kExpGateUp ? gu : dn;
            const size_t rb = lora::xrecord_bytes(m->rank, m->in, m->out);
            for (uint32_t e = 0; e < m->n_expert; ++e) {
                const uint8_t* r = m->x.data() + rb * e;
                for (size_t i = 0; i < m->rank; ++i)
                    for (size_t k = 0; k < m->in; ++k) {
                        uint16_t dh;
                        std::memcpy(&dh, r + lora::xrec_a_scales(m->rank, m->in) + 2 * (i * (m->in / 32) + k / 32), 2);
                        const float v = (float) (int8_t) r[i * m->in + k] * f16_val(dh);
                        worst = std::max(worst, (double) std::fabs(v - ref[e].a[i * m->in + k]));
                    }
                for (size_t o = 0; o < m->out; ++o) {
                    float d;
                    std::memcpy(&d, r + lora::xrec_b_scales(m->rank, m->in, m->out) + 4 * o, 4);
                    for (size_t k = 0; k < m->rank; ++k)
                        worst = std::max(worst, (double) std::fabs((float) (int8_t) r[lora::xrec_b(m->rank, m->in) + o * m->rank + k] * d - ref[e].b[o * m->rank + k]));
                }
            }
        }
        check(worst == 0.0, "records dequantise to the writer's A and B (offsets of the format)");
        check(lora::parse("x", f.b, H, V, L, a).find("no routed experts") != std::string::npos, "refused without the model's expert geometry");
    }
    {
        const int64_t H = 64, I = 32, E = 3;
        auto xrefused = [&](File f, const char* what, int64_t e, int64_t ff) {
            const std::string why = lora::parse("bad", f.b, H, V, L, a, e, ff);
            check(!why.empty(), what);
            if (!why.empty()) std::printf("      (%s)\n", why.c_str());
        };
        { File f; f.header(1, 1); expert_module(f, lora::kExpGateUp, 0, 16, H, 2 * I, 1.0f, E); xrefused(f, "refused: expert kind in a version 1 file", E, I); }
        { File f; f.header(1, 2); expert_module(f, lora::kExpGateUp, 0, 16, H, 2 * I, 1.0f, E + 1); xrefused(f, "refused: another expert count", E, I); }
        { File f; f.header(1, 2); expert_module(f, lora::kExpGateUp, 0, 16, H + 32, 2 * I, 1.0f, E); xrefused(f, "refused: gate_up of another width", E, I); }
        { File f; f.header(1, 2); expert_module(f, lora::kExpDown, 0, 16, I, H + 4, 1.0f, E); xrefused(f, "refused: down of another width", E, I); }
        { File f; f.header(1, 2); expert_module(f, lora::kExpGateUp, 0, 8, H, 2 * I, 1.0f, E); xrefused(f, "refused: rank not a multiple of 16", E, I); }
        { File f; f.header(1, 2); expert_module(f, lora::kExpGateUp, 0, 16, H, 2 * I, 1.0f, E, nullptr, true); xrefused(f, "refused: an infinite A scale", E, I); }
        { File f; f.header(1, 2); expert_module(f, lora::kExpGateUp, 0, 16, H, 2 * I, 1.0f, E, nullptr, false, true); xrefused(f, "refused: a NaN B scale", E, I); }
        { File f; f.header(1, 2); expert_module(f, lora::kExpGateUp, 0, 16, H, 2 * I, std::nanf(""), E); xrefused(f, "refused: a NaN scale", E, I); }
        { File f; f.header(1, 2); expert_module(f, lora::kExpGateUp, (int32_t) L, 16, H, 2 * I, 1.0f, E); xrefused(f, "refused: an expert layer past the model", E, I); }
        { File f; f.header(1, 2); expert_module(f, lora::kExpGateUp, 0, 16, H, 2 * I, 1.0f, E); f.b.pop_back(); xrefused(f, "refused: truncated records", E, I); }
        { File f; f.header(1, 2); expert_module(f, lora::kExpGateUp, 0, 16, H, 2 * I, 1.0f, E); f.put((uint8_t) 0); xrefused(f, "refused: trailing bytes after the records", E, I); }
        { File f; f.header(2, 2); expert_module(f, lora::kExpGateUp, 0, 16, H, 2 * I, 1.0f, E); expert_module(f, lora::kExpGateUp, 0, 16, H, 2 * I, 1.0f, E); xrefused(f, "refused: an expert module twice", E, I); }
        { File f; f.header(2, 2); expert_module(f, lora::kExpGateUp, 0, 16, H, 2 * I, 1.0f, E); expert_module(f, lora::kExpDown, 0, 32, I, H, 1.0f, E); xrefused(f, "refused: gate_up and down of a layer in two ranks", E, I); }
        { File f; f.header(1, 2); expert_module(f, lora::kExpGateUp, 0, 16, H, 2 * I, 1.0f, E); xrefused(f, "refused: no model experts (dense)", 0, 0); }
    }
    // ---- version 3: 8-bit modules (and the experts' as in version 2)
    {
        const int64_t H = 64, I = 32, E = 3;
        const uint32_t R = 3, O = 5;
        check(lora::q8_b(R, H) == 208 && lora::q8_b_scales(R, H, O) == 224 && lora::q8_bytes(R, H, O) == 256,
              "a rank-3 module's 8-bit layout: A and its scales, B, B's scales, each padded to 16 bytes");
        auto q8_module = [&](File& f, uint32_t kind, int32_t layer, uint32_t rank, uint32_t in, uint32_t out, size_t nan_a = 0, bool nan_b = false) {
            f.put(kind).put(layer).put(rank).put(in).put(out).put(1.0f);
            std::vector<uint8_t> t(lora::q8_bytes(rank, in, out), 1);
            const uint16_t d = nan_a ? 0x7C00 : 0x3C00;   // (an infinite A scale, else 1.0)
            const float bd = nan_b ? std::nanf("") : 0.5f;
            for (size_t i = 0; i < (size_t) rank * (in / 32); ++i) std::memcpy(&t[lora::xrec_a_scales(rank, in) + 2 * i], &d, 2);
            for (size_t o = 0; o < out; ++o) std::memcpy(&t[lora::q8_b_scales(rank, in, out) + 4 * o], &bd, 4);
            f.b.insert(f.b.end(), t.begin(), t.end());
        };
        File f;
        f.header(3, 3);
        q8_module(f, lora::kHead, -1, R, H, O);
        q8_module(f, lora::kQ, 1, 16, H, 16);
        expert_module(f, lora::kExpGateUp, 2, 16, H, 2 * I, 1.0f, E);
        check(lora::parse("x", f.b, H, O, L, a, E, I).empty() && a.runnable(), "a version 3 file with 8-bit and expert modules loads");
        check(a.modules.size() == 3 && a.modules[0].x.size() == lora::q8_bytes(R, H, O) && a.modules[0].a.empty() && a.modules[0].b.empty() &&
                  a.modules[1].x.size() == lora::q8_bytes(16, H, 16) && a.modules[2].x.size() == E * lora::xrecord_bytes(16, H, 2 * I),
              "its modules keep their tables as written");
        auto q8refused = [&](File g, const char* what, const char* why_has) {
            const std::string why = lora::parse("bad", g.b, H, O, L, a, E, I);
            check(why.find(why_has) != std::string::npos, what);
            if (!why.empty()) std::printf("      (%s)\n", why.c_str());
        };
        { File g; g.header(1, 3); q8_module(g, lora::kQ, 1, R, H, 16, 1); q8refused(g, "refused: an infinite A scale (8-bit)", "non-finite A scale"); }
        { File g; g.header(1, 3); q8_module(g, lora::kQ, 1, R, H, 16, 0, true); q8refused(g, "refused: a NaN B scale (8-bit)", "non-finite B scale"); }
        { File g; g.header(1, 3); q8_module(g, lora::kQ, 1, R, H + 8, 16); q8refused(g, "refused: a width the blocks do not divide", "multiple of 32"); }
        { File g; g.header(1, 3); q8_module(g, lora::kQ, 1, R, H, 16); g.b.pop_back(); q8refused(g, "refused: truncated 8-bit weights", "truncated"); }
        { File g; g.header(1, 3); q8_module(g, lora::kQ, 1, R, H, 16); g.put((uint8_t) 0); q8refused(g, "refused: trailing bytes (8-bit)", "trailing"); }
    }
    {
        using basalt::model::LoraWeights;
        using basalt::model::lora_weights_parse;
        using basalt::model::lora_weight_tag;
        std::string err;
        LoraWeights w;
        check(lora_weights_parse("", w, err) && w[0] == 1.0f && w[31] == 1.0f, "lweights: empty = every weight 1.0");
        check(lora_weights_parse("0:1.5,3:0.0", w, err) && w[0] == 1.5f && w[3] == 0.0f && w[2] == 1.0f, "lweights: bit:weight items parse, absent bits 1.0");
        check(lora_weights_parse("7:4", w, err) && w[7] == 4.0f, "lweights: the upper bound 4 is accepted");
        check(!lora_weights_parse("0:4.1", w, err) && !err.empty(), "lweights: over 4 is refused");
        check(!lora_weights_parse("0:-0.1", w, err), "lweights: negative is refused");
        check(!lora_weights_parse("0:nan", w, err), "lweights: nan is refused");
        check(!lora_weights_parse("0:inf", w, err), "lweights: inf is refused");
        check(!lora_weights_parse("32:1", w, err), "lweights: bit 32 is refused");
        check(!lora_weights_parse("1:1.2,1:1.3", w, err), "lweights: a bit twice is refused");
        check(!lora_weights_parse("1", w, err) && !lora_weights_parse("1:1:2", w, err) && !lora_weights_parse("x:1", w, err) &&
                  !lora_weights_parse("1:1,", w, err), "lweights: malformed items are refused");
        LoraWeights one;
        check(lora_weight_tag(3u, one) == 0, "lweight tag: all 1.0 is the default identity 0");
        LoraWeights a = one, b = one;
        a.w[0] = 1.5f; b.w[0] = 0.7f;
        check(lora_weight_tag(1u, a) != 0 && lora_weight_tag(1u, a) != lora_weight_tag(1u, b), "lweight tag: different weights differ");
        check(lora_weight_tag(2u, a) == 0, "lweight tag: a weight outside the mask does not change the identity");
        LoraWeights z = one; z.w[1] = 0.0f;
        check(lora_weight_tag(2u, z) == lora_weight_tag(2u, z) && lora_weight_tag(2u, z) != 0, "lweight tag: weight 0 has its own identity");
        check(lora_weight_tag(1u, a) == lora_weight_tag(1u, a), "lweight tag: stable");
    }
    std::printf("%s\n", failures == 0 ? "all passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}

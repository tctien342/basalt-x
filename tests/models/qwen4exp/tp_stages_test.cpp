// tests/models/qwen4exp/tp_stages_test.cpp - the TP half geometry and stage plan: Qwen4-35B-A3B's halves, the refusals, the 12:28
// plan over 40 layers, and that every cut tensor of tp_slice.hpp has the shape the loader's own layer check requires of the half
// geometry (layout.cpp's check_all needs a WeightTable, so its geometry rules are written out here). Host only, no CUDA.
#include "basalt/models/qwen4exp/shape.hpp"
#include "models/qwen4exp/load/tp_slice.hpp"
#include "models/qwen4exp/load/tp_stages.hpp"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::qwen4exp;
using core::ModelGeometry;

static int failures = 0;
static void say(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// what the loader fills for Qwen4-35B-A3B (meta.hpp, meta_test.cpp)
static ModelGeometry a3b() {
    ModelGeometry g;
    g.n_embd = 2048;
    g.n_layers = 40;
    g.ssm_state_size = 128;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 8192;
    g.ssm_value_dim = 4096;
    g.n_head = 16;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.hc_lr = 256;
    g.n_expert = 256;
    g.n_ff = 512;
    g.n_expert_used = 8;
    g.ple_dim = 128;
    return g;
}

static bool same_but_halved(const ModelGeometry& g, const ModelGeometry& h) {
    return h.n_embd == g.n_embd && h.n_layers == g.n_layers && h.qsa_interval == g.qsa_interval && h.ssm_state_size == g.ssm_state_size &&
           h.ssm_d_conv == g.ssm_d_conv && h.head_dim == g.head_dim && h.idx_q_heads == g.idx_q_heads && h.idx_key_dim == g.idx_key_dim &&
           h.idx_top_k == g.idx_top_k && h.idx_block == g.idx_block && h.n_rot == g.n_rot && h.hc == g.hc && h.hc_lr == g.hc_lr &&
           h.native_dense == g.native_dense && h.hc_bf16 == g.hc_bf16 && h.n_expert == g.n_expert && h.n_expert_used == g.n_expert_used &&
           h.norm_topk == g.norm_topk && h.gdn_gate_silu == g.gdn_gate_silu && h.ple_layer == g.ple_layer && h.ple_dim == g.ple_dim &&
           h.ple_eos == g.ple_eos;
}

static void geometry_tests() {
    const ModelGeometry g = a3b();
    ModelGeometry h;
    std::string err;
    say(tp_half_geometry(g, h, err), "A3b splits into halves");
    say(h.ssm_k_heads == 8 && h.ssm_v_heads == 16 && h.ssm_conv_channels == 4096 && h.ssm_value_dim == 2048, "GDN: 8 k heads, 16 v heads, 4096 conv channels, 2048 value");
    say(h.n_head == 8 && h.n_head_kv == 1 && h.n_head / h.n_head_kv == g.n_head / g.n_head_kv, "attention: 8 query heads, 1 KV head, the same group size");
    say(h.n_ff == 256 && h.ffn_width() == 256, "routed and shared expert width 256");
    say(same_but_halved(g, h), "every other field (hidden, hc, router, indexer, head and state sizes, layers, flags) is unchanged");
    say(h.ssm_conv_channels == (2 * h.ssm_k_heads + h.ssm_v_heads) * h.ssm_state_size && h.ssm_value_dim == h.ssm_v_heads * h.ssm_state_size &&
            h.ssm_v_heads % h.ssm_k_heads == 0 && h.n_head % h.n_head_kv == 0,
        "the half keeps the loader's geometry rules (channels, value dim, head ratios)");

    // each refusal leaves `half` untouched and names the field
    struct Bad {
        const char* what;
        void (*edit)(ModelGeometry&);
        const char* names;
    };
    const Bad bad[] = {
        {"odd k heads", [](ModelGeometry& x) { x.ssm_k_heads = 15; x.ssm_v_heads = 30; x.ssm_conv_channels = 60 * 128; x.ssm_value_dim = 30 * 128; }, "ssm_k_heads"},
        {"one KV head", [](ModelGeometry& x) { x.n_head_kv = 1; }, "n_head_kv"},
        {"odd KV head count", [](ModelGeometry& x) { x.n_head = 14; x.n_head_kv = 7; }, "n_head_kv"},
        {"odd ff", [](ModelGeometry& x) { x.n_ff = 511; }, "n_ff"},
        {"v heads not a multiple of k heads", [](ModelGeometry& x) { x.ssm_v_heads = 24; x.ssm_conv_channels = (32 + 24) * 128; x.ssm_value_dim = 24 * 128; }, "ssm_v_heads"},
        {"query heads not a multiple of KV heads", [](ModelGeometry& x) { x.n_head = 17; }, "n_head"},
        {"conv channels disagree with the heads", [](ModelGeometry& x) { x.ssm_conv_channels = 8190; }, "ssm_conv_channels"},
        {"value dim disagrees with the heads", [](ModelGeometry& x) { x.ssm_value_dim = 4094; }, "ssm_value_dim"},
        {"zero k heads", [](ModelGeometry& x) { x.ssm_k_heads = 0; }, "ssm_k_heads"},
    };
    for (const Bad& b : bad) {
        ModelGeometry x = a3b();
        b.edit(x);
        ModelGeometry untouched = a3b();
        untouched.n_head = 99;
        ModelGeometry out = untouched;
        std::string e;
        const bool ok = tp_half_geometry(x, out, e);
        say(!ok && !e.empty() && e.find(b.names) != std::string::npos && out.n_head == 99, std::string("refused: ") + b.what + (e.empty() ? "" : "  (" + e + ")"));
    }
    // an odd group size is no obstacle: the KV heads split, each card keeps whole groups
    ModelGeometry x = a3b();
    x.n_head = 6;
    ModelGeometry o;
    say(tp_half_geometry(x, o, err) && o.n_head == 3 && o.n_head_kv == 1, "a group of 3 query heads per KV head splits (3 : 1)");
}

static void plan_tests() {
    std::string err;
    const std::vector<TpStage> p = tp_stage_plan(12, 28, 40, 0, 1, err);
    say(p.size() == 4 && err.empty(), "plan 12:28 over 40 layers has 4 stages");
    if (p.size() == 4) {
        auto is = [&](size_t i, int64_t lb, int64_t le, int dev, int half) { return p[i].lb == lb && p[i].le == le && p[i].dev == dev && p[i].half == half; };
        say(is(0, 0, 12, 0, -1), "A: [0,12) card 0, whole");
        say(is(1, 12, 28, 0, 0), "T0: [12,28) card 0, half 0");
        say(is(2, 12, 28, 1, 1), "T1: [12,28) card 1, half 1");
        say(is(3, 28, 40, 1, -1), "B: [28,40) card 1, whole");
    }
    // layer -> stage; the core's half selects T0 / T1, outside it half is ignored
    bool of = true;
    for (int64_t l = 0; l < 40; ++l) {
        const bool core = l >= 12 && l < 28;
        if (core) {
            of = of && tp_stage_of(p, l, 0) == 1 && tp_stage_of(p, l, 1) == 2 && tp_stage_of(p, l, -1) == -1 && tp_stage_of(p, l, 2) == -1;
        } else {
            const int want = l < 12 ? 0 : 3;
            of = of && tp_stage_of(p, l, 0) == want && tp_stage_of(p, l, 1) == want && tp_stage_of(p, l, -1) == want;
        }
    }
    say(of, "tp_stage_of: A, B whole (half ignored); core layer -> T0 / T1 by half, other halves -> -1");
    say(tp_stage_of(p, -1, 0) == -1 && tp_stage_of(p, 40, 0) == -1 && tp_stage_of({}, 3, 0) == -1, "tp_stage_of: out of range / empty plan -> -1");
    const std::vector<TpStage> q = tp_stage_plan(1, 39, 40, 1, 0, err);
    say(q.size() == 4 && q[0].dev == 1 && q[1].dev == 1 && q[2].dev == 0 && q[3].dev == 0 && q[0].le == 1 && q[3].lb == 39, "widest core 1:39, cards swapped: A and T0 on the first card given");

    struct Case {
        int64_t lb, le, n;
        int d0, d1;
        const char* what;
    };
    const Case refuse[] = {{0, 28, 40, 0, 1, "core starts at layer 0 (A would be empty)"}, {12, 40, 40, 0, 1, "core reaches the last layer (B would be empty)"},
                           {28, 12, 40, 0, 1, "lb > le"}, {12, 12, 40, 0, 1, "lb == le"}, {-3, 12, 40, 0, 1, "negative lb"},
                           {12, 28, 40, 0, 0, "one card twice"}, {12, 28, 40, -1, 1, "negative card"}, {12, 28, 20, 0, 1, "core beyond the model"}};
    for (const Case& c : refuse) {
        std::string e;
        const std::vector<TpStage> r = tp_stage_plan(c.lb, c.le, c.n, c.d0, c.d1, e);
        say(r.empty() && !e.empty(), std::string("refused: ") + c.what + (e.empty() ? "" : "  (" + e + ")"));
    }
}

// The shapes check_one (decode/layout.cpp) requires of each cut tensor, for the half geometry, against the shape tp_half gives.
static void shape_tests() {
    const ModelGeometry g = a3b();
    ModelGeometry h;
    std::string err;
    if (!tp_half_geometry(g, h, err)) return say(false, "shape cross-check needs the half geometry");
    struct Want {
        const char* suffix;
        int64_t ne0, ne1;
    };
    const std::vector<Want> want = {
        {"attn_qkv.weight", h.n_embd, h.ssm_conv_channels},   {"attn_gate.weight", h.n_embd, h.ssm_value_dim},
        {"ssm_out.weight", h.ssm_value_dim, h.n_embd},        {"ssm_conv1d.weight", h.ssm_d_conv, h.ssm_conv_channels},
        {"ssm_alpha.weight", h.n_embd, h.ssm_v_heads},        {"ssm_beta.weight", h.n_embd, h.ssm_v_heads},
        {"attn_q.weight", h.n_embd, 2 * h.n_head * h.head_dim}, {"attn_k.weight", h.n_embd, h.n_head_kv * h.head_dim},
        {"attn_v.weight", h.n_embd, h.n_head_kv * h.head_dim}, {"attn_output.weight", h.n_head * h.head_dim, h.n_embd},
        {"ffn_gate_shexp.weight", h.n_embd, h.n_ff},          {"ffn_up_shexp.weight", h.n_embd, h.n_ff},
        {"ffn_down_shexp.weight", h.n_ff, h.n_embd},          {"ssm_a", h.ssm_v_heads, 0},
        {"ssm_dt.bias", h.ssm_v_heads, 0},
    };
    const TpGeom tg = tp_geom(basalt::models::qwen4exp::kA3b, (int) g.n_head_kv, (int) g.n_expert);
    int matched = 0;
    bool shapes = true;
    for (int layer : {12, 15}) {
        for (const TpTensor& t : tp_layer_tensors(tg, layer)) {
            if (t.cls() == TpClass::Replicated) continue;
            const std::string suffix = t.name.substr(t.name.find('.', 4) + 1);   // after "blk.NN."
            for (const Want& w : want) {
                if (suffix != w.suffix) continue;
                for (int card = 0; card < 2; ++card) {
                    const TpHalf half = tp_half(tg, t, card);
                    const bool ok = half.ok && half.t.ne0 == w.ne0 && half.t.ne1 == w.ne1;
                    if (!ok) std::printf("       %s card %d: half %lld x %lld, half geometry wants %lld x %lld\n", t.name.c_str(), card, (long long) half.t.ne0,
                                         (long long) half.t.ne1, (long long) w.ne0, (long long) w.ne1);
                    shapes = shapes && ok;
                    ++matched;
                }
            }
        }
    }
    say(matched == 2 * (11 + 7) && shapes, "every cut tensor of layers 12 (GDN) and 15 (QSA) has the shape the half geometry requires (" + std::to_string(matched) + " halves checked)");
}

int main() {
    geometry_tests();
    plan_tests();
    shape_tests();
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}

// src/models/qwen4exp/load/tp_slice.cpp - see tp_slice.hpp.
#include "tp_slice.hpp"

#include <cstring>

namespace basalt::models::qwen4exp {

using basalt::core::GdnHeadSlice;
using basalt::core::GdnRun;

TpGeom tp_geom(const Shape& sh, int n_head_kv, int n_expert) {
    TpGeom g;
    g.embd = sh.embd;
    g.hc_lr = sh.lr;
    g.idx_dim = sh.idx_dim;
    g.ff = sh.ff;
    g.n_expert = n_expert;
    g.h_k = 16;   // the Shape's conv() and value() fix these too
    g.h_v = sh.gdn_v;
    g.s = 128;
    g.d_conv = 4;
    g.n_head = sh.heads;
    g.n_head_kv = n_head_kv;
    g.head_dim = 256;
    return g;
}

size_t TpTensor::code_bytes() const {
    switch (store) {
        case TpStore::I8Row:
        case TpStore::Fp8Row: return 1;
        case TpStore::Bf16: return 2;
        case TpStore::F32: return 4;
    }
    return 0;
}

size_t TpTensor::scale_bytes() const {
    switch (store) {
        case TpStore::I8Row: return 4;   // fp32
        case TpStore::Fp8Row: return 2;  // bf16
        default: return 0;
    }
}

std::vector<TpTensor> tp_layer_tensors(const TpGeom& g, int layer) {
    std::vector<TpTensor> v;
    const std::string p = "blk." + std::to_string(layer) + ".";
    auto add = [&](const char* name, TpStore store, int64_t ne0, int64_t ne1, TpSplit split) {
        TpTensor t;
        t.name = p + name;
        t.store = store;
        t.ne0 = ne0;
        t.ne1 = ne1;
        t.split = split;
        v.push_back(std::move(t));
    };
    const int64_t E = g.embd, W = g.hc_width();
    // the hyper-connection of the mixer and of the FFN: replicated (the fp8 down / up are the pack's only copy of them)
    for (const char* which : {"attn", "ffn"}) {
        const std::string h = std::string("hc_") + which;
        add((h + "_norm.weight").c_str(), TpStore::F32, W, 0, TpSplit::None);
        add((h + "_down.weight").c_str(), TpStore::Fp8Row, W, g.hc_lr, TpSplit::None);
        add((h + "_up.weight").c_str(), TpStore::Fp8Row, g.hc_lr, W, TpSplit::None);
        add((h + "_inject.weight").c_str(), TpStore::Bf16, W, 4, TpSplit::None);
    }
    if (!tp_is_qsa(layer)) {
        const int64_t C = (int64_t) (2 * g.h_k + g.h_v) * g.s, Z = (int64_t) g.h_v * g.s;
        add("attn_qkv.weight", TpStore::I8Row, E, C, TpSplit::GdnQkv);
        add("attn_gate.weight", TpStore::I8Row, E, Z, TpSplit::GdnVheadS);
        add("ssm_conv1d.weight", TpStore::F32, g.d_conv, C, TpSplit::GdnQkv);
        add("ssm_alpha.weight", TpStore::Bf16, E, g.h_v, TpSplit::GdnVhead1);
        add("ssm_beta.weight", TpStore::Bf16, E, g.h_v, TpSplit::GdnVhead1);
        add("ssm_dt.bias", TpStore::F32, g.h_v, 0, TpSplit::GdnVhead1);
        add("ssm_a", TpStore::F32, g.h_v, 0, TpSplit::GdnVhead1);
        add("ssm_norm.weight", TpStore::F32, g.s, 0, TpSplit::None);
        add("ssm_out.weight", TpStore::I8Row, Z, E, TpSplit::GdnOut);
    } else {
        const int64_t hd = g.head_dim, Q = (int64_t) g.n_head * 2 * hd, KV = (int64_t) g.n_head_kv * hd, IQ = 4 * (int64_t) g.idx_dim;
        add("attn_q.weight", TpStore::I8Row, E, Q, TpSplit::AttnQ);
        add("attn_k.weight", TpStore::I8Row, E, KV, TpSplit::AttnKv);
        add("attn_v.weight", TpStore::I8Row, E, KV, TpSplit::AttnKv);
        add("attn_output.weight", TpStore::I8Row, (int64_t) g.n_head * hd, E, TpSplit::AttnOut);
        add("attn_q_norm.weight", TpStore::F32, hd, 0, TpSplit::None);
        add("attn_k_norm.weight", TpStore::F32, hd, 0, TpSplit::None);
        // the indexer, replicated: each card keeps its own indexer cache, so it scores all four heads itself
        add("indexer.q_proj.weight", TpStore::Bf16, E, IQ, TpSplit::None);
        add("indexer.q_proj.weight", TpStore::I8Row, E, IQ, TpSplit::None);
        add("indexer.k_proj.weight", TpStore::Bf16, E, g.idx_dim, TpSplit::None);
        add("indexer.k_proj.weight", TpStore::I8Row, E, g.idx_dim, TpSplit::None);
        add("indexer.q_norm.weight", TpStore::F32, g.idx_dim, 0, TpSplit::None);
        add("indexer.k_norm.weight", TpStore::F32, g.idx_dim, 0, TpSplit::None);
    }
    add("ffn_gate_inp.weight", TpStore::Bf16, E, g.n_expert, TpSplit::None);
    add("ffn_gate_inp_shexp.weight", TpStore::Bf16, E, 1, TpSplit::None);
    add("ffn_gate_shexp.weight", TpStore::I8Row, E, g.ff, TpSplit::FfRows);
    add("ffn_up_shexp.weight", TpStore::I8Row, E, g.ff, TpSplit::FfRows);
    add("ffn_down_shexp.weight", TpStore::I8Row, g.ff, E, TpSplit::FfCols);
    return v;
}

TpHalf tp_half(const TpGeom& g, const TpTensor& whole, int card) {
    TpHalf h;
    h.t = whole;
    auto fail = [&](const char* why) {
        h.why = whole.name + ": " + why;
        return h;
    };
    if (card < 0 || card >= kTpCards) return fail("no such card");
    if (!g.even()) return fail("the widths do not split in two");
    if (whole.cls() == TpClass::Replicated) {
        h.ok = true;
        return h;
    }
    const GdnHeadSlice gs{g.h_k, g.h_v, g.s, card * (g.h_k / 2), g.h_k / 2};
    const int64_t hd = g.head_dim, per_kv = (int64_t) (g.n_head / g.n_head_kv) * 2 * hd;   // a KV head's {q, gate} rows
    const int64_t nk2 = g.n_head_kv / 2;
    std::vector<GdnRun> runs;
    int64_t extent = 0;   // what the cut's axis must span
    switch (whole.split) {
        case TpSplit::GdnQkv: runs = basalt::core::gdn_qkv_runs(gs), extent = (int64_t) (2 * g.h_k + g.h_v) * g.s; break;
        case TpSplit::GdnVheadS: runs = basalt::core::gdn_vhead_runs(gs, g.s), extent = (int64_t) g.h_v * g.s; break;
        case TpSplit::GdnVhead1: runs = basalt::core::gdn_vhead_runs(gs, 1), extent = g.h_v; break;
        case TpSplit::GdnOut: runs = basalt::core::gdn_vhead_runs(gs, g.s), extent = (int64_t) g.h_v * g.s; break;
        case TpSplit::AttnQ: runs = {{card * nk2 * per_kv, nk2 * per_kv}}, extent = (int64_t) g.n_head_kv * per_kv; break;
        case TpSplit::AttnKv: runs = {{card * nk2 * hd, nk2 * hd}}, extent = (int64_t) g.n_head_kv * hd; break;
        case TpSplit::AttnOut: runs = {{card * (g.n_head / 2) * hd, (g.n_head / 2) * hd}}, extent = (int64_t) g.n_head * hd; break;
        case TpSplit::FfRows:
        case TpSplit::FfCols: runs = {{(int64_t) card * (g.ff / 2), g.ff / 2}}, extent = g.ff; break;
        case TpSplit::None: break;
    }
    const bool cols = whole.cls() == TpClass::SlicedCols;
    if ((cols ? whole.ne0 : whole.rows()) != extent) return fail("the tensor's cut axis is not the layer's width");
    const int64_t n = basalt::core::gdn_runs_len(runs);
    if (cols || whole.ne1 == 0) h.t.ne0 = n;   // columns, or the elements of a vector
    else h.t.ne1 = n;
    h.runs = std::move(runs);
    h.ok = true;
    return h;
}

void tp_apply(const TpTensor& whole, const TpHalf& half, const void* codes, const void* scales, void* codes_out, void* scales_out) {
    const size_t cb = whole.code_bytes(), sb = whole.scale_bytes();
    const int64_t rows = whole.rows(), rl = whole.row_len();
    if (whole.cls() == TpClass::Replicated) {
        std::memcpy(codes_out, codes, (size_t) (rows * rl) * cb);
        if (sb != 0) std::memcpy(scales_out, scales, (size_t) rows * sb);
    } else if (whole.cls() == TpClass::SlicedRows) {
        basalt::core::gdn_gather_rows(codes, (size_t) rl * cb, half.runs, codes_out);
        if (sb != 0) basalt::core::gdn_gather_rows(scales, sb, half.runs, scales_out);
    } else {   // every row keeps its scale: the partial sums use the whole row's
        basalt::core::gdn_gather_cols(codes, rows, rl, 1, cb, half.runs, codes_out);
        if (sb != 0) std::memcpy(scales_out, scales, (size_t) rows * sb);
    }
}

}  // namespace basalt::models::qwen4exp

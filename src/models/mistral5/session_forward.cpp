// src/models/mistral5/session_forward.cpp - a Mistral 5 session's forward: a call's staging, the window's graph, the
// blocks' launches and the draw.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/phase.hpp"
#include "models/mistral5/prompt.hpp"

#include <cmath>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

// A call's tokens and positions (pos0..) to the card.
void Session::stage(Work& w, const int32_t* tokens, int rows, int64_t pos0) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens ? tokens[i] : 0;
        io[w.R + i] = (int32_t) (pos0 + i);
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

// A batch window's rows' tokens and positions (each row its own) to the card.
void Session::stage_rows(Work& w, const int32_t* tokens, const int32_t* positions, int rows) {
    const int slot = (int) (stage_n_++ % kStage);
    core::window_sync::host_sync(stage_ev_[slot]);
    int32_t* io = io_h_ + (size_t) slot * 2 * kRows;
    for (int i = 0; i < rows; ++i) {
        io[i] = tokens[i];
        io[w.R + i] = positions[i];
    }
    cudaMemcpyAsync(w.io, io, (size_t) 2 * w.R * 4, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[slot], stream_);
}

bool Session::check(std::string& err) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("CUDA: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

// A window of `rows` rows at pos0 (rows <= kRows): its graph by shape, launched once its staging is out. `embeds`
// (device rows) stand in for the tokens' embeddings, launched direct.
bool Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head, const float* embeds, std::string& err) {
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err)) return false;
    {
        M5_PHASE_HOST(dw_stage);
        stage(w_, tokens, rows, pos0);
    }
    const int64_t keys = keys_of(pos0 + rows - 1);
    lookups_ += (int64_t) rows * g_.n_used * g_.n_moe;
    bool ok = true;
    try {
        if (embeds) {
            replicate_streams(embeds, rows, g_.n_embd, w_.streams, stream_);
            body(w_, rows, head, keys, true);
        } else {
            const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
            M5_GRAPH_TAG(phase::tag_of((uint64_t) (uintptr_t) this, key));
            auto it = graphs_.find(key);
            if (it != graphs_.end()) {
                M5_PHASE_HOST(dw_graph_launch);
                ok = it->second.launch(stream_, err);
            } else if (direct_.insert(key).second) {   // a shape's first window runs direct
                {
                    M5_PHASE(dw_embed, stream_);
                    embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                }
                body(w_, rows, head, keys, true);
            } else {
                M5_PHASE_HOST(dw_graph_capture);
                core::CapturedGraph gr;
                ok = gr.begin(stream_, err);
                if (ok) {
                    {
                        M5_PHASE(dw_embed, stream_);
                        embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
                    }
                    body(w_, rows, head, keys, true);
                    ok = gr.end(stream_, err) && gr.launch(stream_, err);
                }
                if (ok) graphs_.emplace(key, std::move(gr));
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    ex->issue_copies();
    ex->end_window(rows, stream_);
    win_pos_ = pos0;
    win_rows_ = rows;
    win_tok_.assign(tokens ? tokens : nullptr, tokens ? tokens + rows : nullptr);
    if (!tokens) win_tok_.assign((size_t) rows, g_.img_token);
    return ok && check(err) && !ex->failed(err);
}

void Session::mx8(Work& w, const Mx8& m, const float* x, int rows, float* y, bool quantize) {
    if (rows > kRows) {   // a prompt chunk: the tensor cores
        prompt_->mx8(m, x, rows, y, stream_);
        return;
    }
    if (quantize) bk::native_quantize_q8_1(x, w.xq, (int) m.K, rows, stream_);
    bk::native_mxfp8_mmvq(m.w, w.xq, y, (int) m.K, (int) m.rows, rows, stream_);
}

void Session::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y) {
    if (rows > kRows) {
        prompt_->bf16(w, n_out, K, x, rows, y, ld_y, stream_);
        return;
    }
    bk::bf16_gemv_fp32_mmvf_multi(x, K, w, y, ld_y, K, n_out, rows, stream_);
}

// The DeltaProduct of the rows' mixer inputs (w.xa) into w.upd. A window leaves the kept state as it is and records its
// rows; a prompt slice's rows are kept as they go.
void Session::gdp(Work& w, const BlockWeights& b, int rows, bool window, const BatchSeg* segs, int nsegs) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    mx8(w, b.gdp.in, w.xa, rows, w.proj);
    if (window) {
        if (segs)
            for (int i = 0; i < nsegs; ++i) segs[i].s->gdp_record(w, b, segs[i].row0, segs[i].rows, stream_);
        else
            gdp_record(w, b, 0, rows, stream_);
    } else {
        float* ab = w.ab;
        bf16(b.gdp.ab.w, abw, E, w.xa, rows, ab, abw);
        float* st = gs_ + (size_t) b.state * sf;
        float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
        gdp_conv(w.proj, P, b.gdp.conv, cst, rows, s, w.conv, stream_);
        // a read's mark in these rows (mark_row_): the history and the state there kept beside (snap_*), the scan split at it
        const int mr = mark_row_;
        float* ss = mr > 0 ? snap_gs_ + (size_t) b.state * sf : nullptr;
        if (mr > 0) {
            float* sc = snap_conv_ + (size_t) b.state * (s.conv - 1) * cc;
            cudaMemcpyAsync(sc, cst, (size_t) (s.conv - 1) * cc * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
            gdp_conv_commit(w.proj, P, 0, sc, 1, mr, s, stream_);
        }
        gdp_conv_commit(w.proj, P, 0, cst, 1, rows, s, stream_);
        gdp_prep(w.conv, ab, abw, b.gdp.a_log, b.gdp.dt_bias, rows, s, stream_);
        if (mr > 0 && mr < rows) {
            gdp_scan(w.conv, ab, abw, st, ss, mr, s, w.go, stream_);
            gdp_scan(w.conv + (size_t) mr * cc, ab + (size_t) mr * abw, abw, ss, st, rows - mr, s, w.go + (size_t) mr * s.out_cols(),
                     stream_);
        } else {
            gdp_scan(w.conv, ab, abw, st, st, rows, s, w.go, stream_);
            if (mr == rows) cudaMemcpyAsync(ss, st, sf * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
        }
    }
    gdp_gate_norm(w.go, w.proj + cc, P, b.gdp.norm, g_.rms_eps, rows, s, w.gn, stream_);
    mx8(w, b.gdp.out, w.gn, rows, w.upd);
}

// A window's rows of a DeltaProduct layer (the layer's input projected into w.proj, the rows [row0, row0 + rows) this
// session's): its decay inputs, convolution inputs and scan inputs into its records, the scan from the kept state with the
// window's end state beside it, the outputs into w.go. A window does not write the kept state (settle does, by the rows kept).
void Session::gdp_record(Work& w, const BlockWeights& b, int row0, int rows, cudaStream_t st) {
    const GdpShape& s = g_.gdp;
    const int E = g_.n_embd;
    const int64_t cc = s.conv_cols(), abw = (int64_t) s.heads * (1 + s.n), P = b.gdp.in.rows;
    const size_t sf = (size_t) s.heads * kGdpV * kGdpK;
    float* ab = rec_ab_ + (size_t) b.state * kRows * abw;
    bk::bf16_gemv_fp32_mmvf_multi(w.xa + (size_t) row0 * E, E, b.gdp.ab.w, ab, abw, E, abw, rows, st);
    const float* kept = gs_ + (size_t) b.state * sf;
    const float* cst = gconv_ + (size_t) b.state * (s.conv - 1) * cc;
    float* in = rec_in_ + (size_t) b.state * kRows * cc;
    float* conv = rec_conv_ + (size_t) b.state * kRows * cc;
    cudaMemcpy2DAsync(in, (size_t) cc * 4, w.proj + (size_t) row0 * P, (size_t) P * 4, (size_t) cc * 4, (size_t) rows,
                      cudaMemcpyDeviceToDevice, st);
    gdp_conv(in, cc, b.gdp.conv, cst, rows, s, conv, st);
    gdp_prep(conv, ab, abw, b.gdp.a_log, b.gdp.dt_bias, rows, s, st);   // the records keep the prepared rows
    gdp_scan(conv, ab, abw, kept, gs_win_ + (size_t) b.state * sf, rows, s, w.go + (size_t) row0 * s.out_cols(), st);
}

// The products of the rows' attention inputs `x`: qkv into w.proj, the indexer's key inputs into w.kw and (unless
// `keys_only`) its query's into w.iq. Row-invariant, so a batch window runs them once over all its rows.
void Session::sdsa_project(Work& w, const SdsaWeights& s, const float* x, int rows, bool keys_only) {
    const int E = g_.n_embd;
    const int64_t kwr = s.idx_kw.rows;
    mx8(w, s.qkv, x, rows, w.proj);
    bf16(s.idx_kw.w, kwr, E, x, rows, w.kw, kwr);
    if (!keys_only) {
        bk::layernorm_rows(x, s.q_norm, s.q_norm_b, rows, E, g_.idx_eps, w.xln, stream_);
        mx8(w, s.idx_q, w.xln, rows, w.iq);
    }
}

// The rows [row0, row0 + rows) of the products above (positions pos[row0 ..)): their keys and values into the cache `c`, the
// indexer's keys into it and (unless `keys_only`) the indexer's query codes and head weights into w.qf and w.qw.
// With `keys_only` nothing else of the attention runs: the MTP block's cache rows.
// `sel_off`: the rows of w.sel (and of the tier's index list) before this segment's: a batch window's segments keep their selections
// apart so one select over all of them can follow. `defer` (a host KV tier, a window's rows within one select): the segment stops after
// its top_k, leaves the select's arguments in *defer (its scratch the `defer_i`-th) and returns true: the caller runs kvt_select_batch over the
// deferred segments, then sdsa_seg_attend of each.
bool Session::sdsa_seg(Work& w, const SdsaWeights& s, const SdsaCache& c, int tier_layer, int row0, int rows, const int32_t* pos,
                       int64_t keys, bool keys_only, cudaStream_t st, int sel_off, KvtSelSeg* defer, int defer_i) {
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows, kwr = s.idx_kw.rows;
    const int H = g_.idx_heads;
    const int32_t* p = pos + row0;
    const float* proj = w.proj + (size_t) row0 * ld;
    // The host KV tier (kvtier.hpp): the layer's K/V rows live in the pinned pool and in a per-slot hit cache; its indexer keys are the
    // slot's own on the card (`c.idx`). The rows are stored into the tier's staging (kv_store at positions 0..rows-1), written through to
    // the pool and the hit cache by kvt_commit; after top_k, kvt_select maps the selected positions to hit-cache rows (a miss is fetched
    // from the pool) and the attend reads the hit cache through that list.
    KvTier* const T = tier_layer >= 0 ? m_.kv_tier() : nullptr;
    const bool chunk = rows > kRows;   // (phase ids: a prompt chunk's or a window's)
    if (T) {
        M5_PHASE_ID(chunk ? phase::Id::pf_kv_write : phase::Id::none, st);
        const SdsaCache stage{T->staging(), nullptr, KvFmt::Fp8};
        kv_store(proj + qd, proj + qd + g_.head_dim, ld, T->iota(), rows, stage, st);
        kvt_commit(T->staging(), p, rows, tier_layer, T->shape(), T->pool_view(id_), T->cache(id_, tier_layer), T->stats_dev(), st);
    } else {
        M5_PHASE_ID(chunk ? phase::Id::pf_kv_write : phase::Id::none, st);
        kv_store(proj + qd, proj + qd + g_.head_dim, ld, p, rows, c, st);
    }
    const float head_scale = 1.0f / (std::sqrt((float) g_.idx_dim) * std::sqrt((float) g_.idx_heads));
    idx_prepare(w.iq + (size_t) row0 * H * g_.idx_dim, w.kw + (size_t) row0 * kwr, kwr, s.k_norm, s.k_norm_b, g_.idx_eps, p, rows,
                keys_only ? 0 : H, head_scale, c, w.qf + (size_t) row0 * H * g_.idx_dim, w.qw + (size_t) row0 * H, st);
    if (keys_only) return false;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(keys, 1)));
    // contexts inside the sinks and the ring: a hit-cache row IS its position, the attend reads the top_k list as it stands
    const bool select = T && keys > T->shape().sinks + T->shape().ring;
    int32_t* const sel0 = w.sel + (size_t) sel_off * g_.top_k;
    if (select && defer && rows <= T->config().select_rows && sel_off + rows <= T->config().window_rows && rows <= pass) {
        // a decode window's segment: its top_k now, the tier's select with the other segments' (one launch), its attend after
        M5_PHASE(dw_sdsa_idx, st);
        idx_scores(w.qf + (size_t) row0 * H * g_.idx_dim, w.qw + (size_t) row0 * H, p, rows, H, g_.top_k, c, keys, w.scores, keys, st);
        idx_topk(w.scores, keys, p, rows, g_.top_k, keys, sel0, st);
        defer->pos = p, defer->sel = sel0, defer->rows = rows, defer->pool = T->pool_view(id_), defer->cache = T->cache(id_, tier_layer);
        defer->out_idx = T->index_list() + (size_t) sel_off * g_.top_k, defer->scratch = T->scratch(defer_i);
        return true;
    }
    for (int r0 = 0; r0 < rows; r0 += pass) {   // the scores' scratch holds a pass
        const int n = std::min(pass, rows - r0);
        const int g0 = row0 + r0;
        int32_t* const sel = pass_sel(w.sel, w.pass, g_.top_k, sel_off, rows, pass);   // every pass reuses the segment's rows of w.sel
        {
            M5_PHASE_ID(chunk ? phase::Id::none : phase::Id::dw_sdsa_idx, st);
            idx_scores(w.qf + (size_t) g0 * H * g_.idx_dim, w.qw + (size_t) g0 * H, pos + g0, n, H, g_.top_k, c, keys, w.scores, keys, st);
            idx_topk(w.scores, keys, pos + g0, n, g_.top_k, keys, sel, st);
        }
        if (!select) {
            M5_PHASE_ID(chunk ? phase::Id::none : phase::Id::dw_sdsa_attend, st);
            sdsa_attend(w.proj + (size_t) g0 * ld, ld, pos + g0, sel, n, g_.n_head, g_.top_k, scale, c, keys, w.attn_scr,
                        w.att + (size_t) g0 * qd, st);
            continue;
        }
        if (n > T->config().window_rows) {   // a prompt chunk: the union of the pass's selections, gathered once
            tier_attend_union(w, s, tier_layer, g0, n, pos, sel, keys, st);
            continue;
        }
        // a few rows (a solo window): groups of select_rows rows, each classified and gathered, then attended
        const SdsaCache hit{T->cache_rows(id_, tier_layer), T->idx_keys(id_, tier_layer), KvFmt::Fp8};
        for (int r1 = 0; r1 < n; r1 += T->config().select_rows) {
            const int m = std::min(T->config().select_rows, n - r1);
            {
                M5_PHASE(dw_kvt_select, st);
                kvt_select(pos + g0 + r1, sel + (size_t) r1 * g_.top_k, m, tier_layer, T->shape(), T->pool_view(id_), T->cache(id_, tier_layer),
                           T->index_list(), T->scratch(), T->stats_dev(), st);
            }
            M5_PHASE(dw_sdsa_attend, st);
            sdsa_attend(w.proj + (size_t) (g0 + r1) * ld, ld, pos + g0 + r1, T->index_list(), m, g_.n_head, g_.top_k, scale, hit, keys,
                        w.attn_scr, w.att + (size_t) (g0 + r1) * qd, st);
        }
    }
    return false;
}

// The attend of a segment sdsa_seg deferred: its rows read the hit cache through the index list the batched select wrote.
void Session::sdsa_seg_attend(Work& w, const SdsaWeights& s, int tier_layer, int row0, int rows, const int32_t* pos, int64_t keys,
                              const KvtSelSeg& d, cudaStream_t st) {
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    KvTier* const T = m_.kv_tier();
    const SdsaCache hit{T->cache_rows(id_, tier_layer), T->idx_keys(id_, tier_layer), KvFmt::Fp8};
    M5_PHASE(dw_sdsa_attend, st);
    sdsa_attend(w.proj + (size_t) row0 * ld, ld, pos + row0, d.out_idx, rows, g_.n_head, g_.top_k, 1.0f / std::sqrt((float) g_.head_dim), hit,
                keys, w.attn_scr, w.att + (size_t) row0 * qd, st);
}

// A prompt chunk's pass (`n` rows from g0, their top_k in `sel`): the rows' selections are far more than a hit cache's calls can serve
// (a call takes 8 rows), so the union of the selected positions is gathered from the pool ONCE into the tier's union buffer, `sel`
// is rewritten to the union's rows and the attend reads the union. A union past the buffer (a long context, many distinct positions)
// is split by rows until it fits; a few rows go through the hit cache.
void Session::tier_attend_union(Work& w, const SdsaWeights& s, int tier_layer, int g0, int n, const int32_t* pos, int32_t* sel, int64_t keys,
                                cudaStream_t st) {
    KvTier* const T = m_.kv_tier();
    const int64_t qd = (int64_t) g_.n_head * g_.head_dim, ld = s.qkv.rows;
    const float scale = 1.0f / std::sqrt((float) g_.head_dim);
    const UnionBuf& u = T->union_buf();
    kvt_union(pos + g0, sel, n, tier_layer, T->shape(), T->pool_view(id_), u, keys, st);
    bool fits = keys <= u.capacity;   // distinct positions below keys: the buffer cannot overflow
    if (!fits) {   // (the only place a read-back is needed; the chunk path is not captured)
        int32_t over = 1;
        cudaMemcpyAsync(&over, u.meta + 1, 4, cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        fits = over == 0;
    }
    if (fits) {
        const SdsaCache un{u.rows, T->idx_keys(id_, tier_layer), KvFmt::Fp8};
        sdsa_attend(w.proj + (size_t) g0 * ld, ld, pos + g0, sel, n, g_.n_head, g_.top_k, scale, un, keys, w.attn_scr,
                    w.att + (size_t) g0 * qd, st);
        return;
    }
    if (n > 2 * T->config().window_rows) {   // the halves' unions are smaller; `sel` is as it was
        const int h = n / 2;
        tier_attend_union(w, s, tier_layer, g0, h, pos, sel, keys, st);
        tier_attend_union(w, s, tier_layer, g0 + h, n - h, pos, sel + (size_t) h * g_.top_k, keys, st);
        return;
    }
    const SdsaCache hit{T->cache_rows(id_, tier_layer), T->idx_keys(id_, tier_layer), KvFmt::Fp8};
    for (int r1 = 0; r1 < n; r1 += T->config().select_rows) {
        const int m = std::min(T->config().select_rows, n - r1);
        kvt_select(pos + g0 + r1, sel + (size_t) r1 * g_.top_k, m, tier_layer, T->shape(), T->pool_view(id_), T->cache(id_, tier_layer),
                   T->index_list(), T->scratch(), T->stats_dev(), st);
        sdsa_attend(w.proj + (size_t) (g0 + r1) * ld, ld, pos + g0 + r1, T->index_list(), m, g_.n_head, g_.top_k, scale, hit, keys, w.attn_scr,
                    w.att + (size_t) (g0 + r1) * qd, st);
    }
}

// A batch window's layer of attention: every segment's rows into and out of its own session's cache (the products are once over
// all rows). With the host KV tier the segments' selects are ONE launch (a block each, side by side), not one per segment and call.
void Session::sdsa_batch(Work& w, const BlockWeights& b, const BatchSeg* segs, int nsegs, const int32_t* pos) {
    KvTier* const T = m_.kv_tier();
    // the segments' top_k land on their own rows of w.sel only when each fits its pass; else they run one after the other as before
    bool apart = T != nullptr;
    for (int i = 0; i < nsegs && apart; ++i) {
        const int pass = (int) std::max<int64_t>(1, std::min<int64_t>(w.pass, w.score_cap / std::max<int64_t>(segs[i].keys, 1)));
        apart = segs[i].row0 + segs[i].rows <= pass;
    }
    KvtSelSeg d[kMaxSelSegs];
    int who[kMaxSelSegs], nd = 0, layer = -1;
    for (int i = 0; i < nsegs; ++i) {
        Session& s = *segs[i].s;
        const int tl = s.tier_layer(b.state);
        const bool def = apart && nd < kMaxSelSegs;
        if (s.sdsa_seg(w, b.sdsa, s.caches_[(size_t) b.state], tl, segs[i].row0, segs[i].rows, pos, segs[i].keys, false, stream_,
                       apart ? segs[i].row0 : 0, def ? &d[nd] : nullptr, nd)) {
            who[nd++] = i;
            layer = tl;
        }
    }
    if (nd == 0) return;
    {
        M5_PHASE(dw_kvt_select, stream_);
        kvt_select_batch(d, nd, layer, T->shape(), T->stats_dev(), stream_);
    }
    for (int k = 0; k < nd; ++k) {
        Session& s = *segs[who[k]].s;
        s.sdsa_seg_attend(w, b.sdsa, layer, segs[who[k]].row0, segs[who[k]].rows, pos, segs[who[k]].keys, d[k], stream_);
    }
}

// The keys, values and indexer keys of the rows' attention inputs `x` into the cache; the indexer's query codes and head
// weights into w.qf and w.qw unless `keys_only`.
void Session::sdsa_keys(Work& w, const SdsaWeights& s, const SdsaCache& c, const float* x, int rows, const int32_t* pos,
                        bool keys_only) {
    sdsa_project(w, s, x, rows, keys_only);
    sdsa_seg(w, s, c, -1, 0, rows, pos, 0, keys_only, stream_, 0, nullptr, 0);   // (`keys` only bounds the attend a keys_only call does not run)
}

// The sparse attention of the rows' inputs `x` (positions `pos`, keys below `keys`) into `out`.
void Session::sdsa(Work& w, const SdsaWeights& s, const SdsaCache& c, int tier_layer, const float* x, int rows, const int32_t* pos,
                   int64_t keys, float* out) {
    {
        M5_PHASE_ID(rows > kRows ? phase::Id::none : phase::Id::dw_sdsa_idx, stream_);
        sdsa_project(w, s, x, rows, false);
    }
    sdsa_seg(w, s, c, tier_layer, 0, rows, pos, keys, false, stream_, 0, nullptr, 0);
    mx8(w, s.out, w.att, rows, out);
}

// The routed experts of the rows' inputs `x` (normed) into `out`: the router, the latent projection, the experts on the
// card from the tier's table (and those off it through the doorbell, `ring`), their weighted sum's norm and the projection
// back. moe_start up to the experts' launch (the CPU's begin at once), moe_finish from their merge: the block reads its
// experts' input before its mixer, so the mixer and the shared expert run while the CPU works.
void Session::moe(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring, float* out) {
    moe_start(w, mw, x, rows, ring);
    moe_finish(w, mw, rows, ring, out);
}

void Session::moe_start(Work& w, const MoeWeights& mw, const float* x, int rows, bool ring) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    bk::RouterArgs ra;
    ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
    {
        M5_PHASE_ID(rows > kRows ? phase::Id::pf_router : phase::Id::dw_router, stream_);
        bk::router_bf16(x, mw.router.w, mw.bias, rows, ra, w.rlog, w.ids, w.rw, stream_);
        bf16(mw.lat_down.w, LT, E, x, rows, w.lat, LT);
    }
    if (rows > kRows) {   // a prompt chunk: every expert on the card or staged
        M5_PHASE(pf_expert_gemm, stream_);
        prompt_->experts(mw.layer, w.lat, w.ids, rows, w.ex_rows, stream_);
    } else {
        M5_PHASE(dw_experts_gpu0, stream_);
        decode_experts(w, mw, rows, ring);
    }
}

void Session::moe_finish(Work& w, const MoeWeights& mw, int rows, bool ring, float* out) {
    const int E = g_.n_embd, LT = g_.n_latent, k = g_.n_used;
    if (rows <= kRows && ring && m_.experts()->off_card()) {
        M5_PHASE(dw_experts_cpu, stream_);
        m_.experts()->merge(mw.layer, rows, w.ids, w.ex_rows, stream_);
    }
    latent_combine(w.ex_rows, w.rw, rows, k, LT, mw.lat_norm, g_.rms_eps, w.latn, stream_);
    bf16(mw.lat_up.w, E, LT, w.latn, rows, out, E);
}

// A window's experts: the card's from the tier's table, those off it rung through the doorbell (merged by moe_finish).
void Session::decode_experts(Work& w, const MoeWeights& mw, int rows, bool ring) {
    const int LT = g_.n_latent, k = g_.n_used;
    bk::native_quantize_q8_1(w.lat, w.exq, LT, rows, stream_);
    TierExperts& ex = *m_.experts();
    const bool off = ex.off_card() && ring;
    if (off) ex.ring(mw.layer, rows, w.lat, w.ids, stream_);
    bk::moe_plan(w.ids, rows, k, g_.n_expert, ex.tab(mw.layer), w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, stream_);
    bk::NativeExpertLayout L = bk::native_expert_layout(39, 39, LT, g_.n_ff_exp);
    bk::native_expert_gateless(L, g_.clamp);
    const int pairs = rows * k;
    bk::native_expert_grouped(L, w.ex_ptr, w.ex_start, w.ex_ng, w.ex_dst, w.ex_tok, std::min(pairs, g_.n_expert), pairs, w.exq,
                              w.ex_scr, w.ex_rows, stream_);
}

void Session::shared_expert(Work& w, const MoeWeights& mw, const float* x, int rows, float* out) {
    mx8(w, mw.sh_up, x, rows, w.ffh);
    relu2(w.ffh, w.ffh, (int64_t) rows * mw.sh_up.rows, g_.clamp, stream_);
    mx8(w, mw.sh_down, w.ffh, rows, out);
}

// The blocks and the head over `rows` rows (tokens and positions staged, the streams embedded): every row's final normed
// state into w.hn (and the session's tap with `window`), the head over the last `head` rows into the logits.
void Session::body(Work& w, int rows, int head, int64_t keys, bool window, const BatchSeg* segs, int nsegs) {
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    const int32_t* pos = w.io + w.R;
    const bool chunk = rows > kRows;   // (phase ids: a prompt chunk's or a window's)
    int block = 0;
    for (const BlockWeights& b : m_.blocks()) {
        if (block++ == cut_blocks_) break;   // EMB: the hidden state after the first cut_blocks_ blocks, read out like the last
        if (b.b.kind == Kind::Mlp) {
            M5_PHASE_ID(chunk ? phase::Id::pf_dense : phase::Id::dw_dense, stream_);
            read_norm(w.streams, b.ffn.read, b.ffn_norm, eps, rows, E, w.xf, stream_);
            mx8(w, b.up, w.xf, rows, w.ffh);
            relu2(w.ffh, w.ffh, (int64_t) rows * b.up.rows, g_.clamp, stream_);
            mx8(w, b.down, w.ffh, rows, w.upd);
            write_streams(w.streams, w.upd, b.ffn.write, b.ffn.retain, g_.max_forget, rows, E, stream_);
            continue;
        }
        if (b.moe.layer >= 0) {
            // the routed experts' input and the mixer's are two reads of the same streams: one launch for both
            read_norm2(w.streams, b.moe.read, b.moe.norm, w.xr, b.attn.read, b.attn_norm, w.xa, eps, rows, E, stream_);
            moe_start(w, b.moe, w.xr, rows, true);
        } else {
            read_norm(w.streams, b.attn.read, b.attn_norm, eps, rows, E, w.xa, stream_);
        }
        if (b.b.kind == Kind::Gdp) {
            M5_PHASE_ID(chunk ? phase::Id::pf_gdp : phase::Id::dw_gdp, stream_);
            gdp(w, b, rows, window, segs, nsegs);
        } else if (segs) {   // each segment's rows into and out of its own session's cache; the products once over all rows
            {
                M5_PHASE(dw_sdsa_idx, stream_);
                sdsa_project(w, b.sdsa, w.xa, rows, false);
            }
            sdsa_batch(w, b, segs, nsegs, pos);
            mx8(w, b.sdsa.out, w.att, rows, w.upd);
        } else {
            M5_PHASE_ID(chunk ? phase::Id::pf_sdsa : phase::Id::none, stream_);
            sdsa(w, b.sdsa, caches_[(size_t) b.state], tier_layer(b.state), w.xa, rows, pos, keys, w.upd);
        }
        write_streams(w.streams, w.upd, b.attn.write, b.attn.retain, g_.max_forget, rows, E, stream_);
        if (b.moe.layer < 0) continue;
        read_norm(w.streams, b.ffn.read, b.ffn_norm, eps, rows, E, w.xf, stream_);
        {
            M5_PHASE_ID(chunk ? phase::Id::pf_shared : phase::Id::dw_shared, stream_);
            shared_expert(w, b.moe, w.xf, rows, w.upd);
        }
        moe_finish(w, b.moe, rows, true, w.routed);
        write_streams(w.streams, w.upd, b.ffn.write, b.ffn.retain, g_.max_forget, rows, E, stream_, w.routed);
    }
    read_norm(w.streams, m_.readout(), m_.output_norm(), eps, rows, E, w.hn, stream_);
    if (segs) {   // every segment's rows to its own tap; the head over the rows from the first that wants it, into the model's
        for (int i = 0; i < nsegs; ++i)
            cudaMemcpyAsync(segs[i].s->tap_, w.hn + (size_t) segs[i].row0 * E, (size_t) segs[i].rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
        M5_PHASE(dw_head, stream_);
        if (head > 0) mx8(w, m_.head(), w.hn + (size_t) (rows - head) * E, head, m_.batch_logits() + (size_t) (rows - head) * g_.n_vocab);
        return;
    }
    if (window) cudaMemcpyAsync(tap_, w.hn, (size_t) rows * E * 4, cudaMemcpyDeviceToDevice, stream_);
    M5_PHASE_ID(head > 0 ? phase::Id::dw_head : phase::Id::none, stream_);
    if (head > 0) mx8(w, m_.head(), w.hn + (size_t) (rows - head) * E, head, logits_);
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err, cudaStream_t st) {
    if (!st) st = stream_;
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) kRows * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) alloc(n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice,
                        st);
    }
    sampling_ = sp;
    // MISTRAL5_DRAWN: the drafts this window verifies were drawn by this session's chain: each row keeps its draft by the proposal
    // (min(1, p/q), else a draw from max(p - q, 0)), the row's token still of p exactly (sampler.hpp); sampling_ stays without them
    bk::SamplerParams use = sp;
    if (ds_.drawn && r.drawn_drafts && t0 == 0 && rows > 1 && r.tokens && r.pos == ds_.drawn_pos && r.tokens[0] == ds_.drawn_anchor &&
        sp.draw_drafts && !sp.greedy && sp.temperature > 0.0f) {
        int n = 0;
        const int lim = std::min(rows - 1, ds_.drawn_n);
        while (n < lim && r.tokens[1 + n] == ds_.drawn_ids[n]) ++n;
        if (n > 0) use.drafts = ds_.io + kMaxDrafts + 1, use.q_ids = ds_.q_ids, use.q_p = ds_.q_p, use.q_n = kMtpQ, use.n_drawn = n;
    }
    ds_.drawn = false;
    M5_PHASE(dw_sample, st);
    bk::sample_tokens(logits_, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, use, pick_, st);
    if (cudaMemcpyAsync(pick_h_, pick_, (size_t) rows * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

}  // namespace basalt::models::mistral5

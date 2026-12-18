// src/models/mistral5/session_batch.cpp - a Mistral 5 session's hooks for the shared batch driver (model/batch_driver.hpp): the
// windows of several slots as one window of up to kRows rows.
//
// The leader (the first session of the batch) runs the layers on the model's window scratch and its own stream: every launch whose
// result a row alone decides runs once over all the rows (the products, the norms, the router and the experts through ONE doorbell
// window, the streams), and the launches that read or write one session's state run a segment each with that session's pointers
// (Session::gdp_record, Session::sdsa_seg). The head runs once over the rows from the first segment that wants it into the
// model's batch logits; batch_take copies each segment's head rows into its session's logits. A row's bits do not depend on the
// other rows of its call (session_internal.hpp), so every slot's window is bitwise the one it would run alone: --diag-batch-check.
#include "models/mistral5/session_internal.hpp"

#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/phase.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {

// What decode_window does before its window, for this session's request: its prompt path ended, its positions backed, the last
// window's kept rows settled. Every session's runs on its own stream before the driver waits on any, so a settle (which runs the
// MTP block's history on the model's window scratch) is synced here: the sessions' take it one at a time.
bool Session::batch_reserve(const model::DecodeRequest& r, std::string& err) {
    if (stale_ && r.pos > 0) {
        err = "a failed read left the conversation's state unknown: start it over";
        return false;
    }
    if (r.pos + r.n_tokens > m_.context()) {
        err = "the window runs past the context";
        return false;
    }
    if (r.row_tokens && r.n_tokens > logit_rows_) {   // (a slot's logits hold its window's rows)
        err = "a window of " + std::to_string(r.n_tokens) + " rows takes every row's logits (at most " + std::to_string(logit_rows_) + ")";
        return false;
    }
    if (!prompt_end(err)) return false;
    if (!ensure_positions(r.pos + r.n_tokens, err)) return false;
    M5_PHASE(dw_settle, stream_);   // (before the window opens: counted in the window that ends next)
    if (!settle(r.pos, err)) {
        stale_ = true;
        return false;
    }
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        stale_ = true;
        err = "the settle of the last window failed";
        return false;
    }
    return true;
}

bool Session::batch_stage(const model::BatchView& v, model::GraphLru<core::CapturedGraph>::Key& key, std::string& err) {
    for (const int32_t t : v.w.tokens)
        if (t < 0 || t >= g_.n_vocab) {
            err = "token " + std::to_string(t) + " is out of the vocabulary";
            return false;
        }
    const std::vector<SegPlan> plan = plan_segs(v.w, v.head, m_.context());
    M5_WINDOW_BEGIN(dw, stream_, id_, v.w.rows > 0 ? (int64_t) v.w.positions[0] : 0);
    uint64_t tag = phase::tag_of((uint64_t) (uintptr_t) this);   // the composition's graph (its segments' sessions, rows, heads, keys)
    bsegs_.clear();
    for (int i = 0; i < v.n; ++i) {
        BatchSeg sg;
        sg.s = static_cast<Session*>(v.ss[i]);
        sg.row0 = plan[(size_t) i].row0, sg.rows = plan[(size_t) i].rows, sg.head = plan[(size_t) i].head, sg.keys = plan[(size_t) i].keys;
        bsegs_.push_back(sg);
        sg.s->stale_ = true;   // until the window is in (batch_end)
        key.push_back((uint64_t) sg.keys);
        tag = phase::tag_of(tag, (uint64_t) (uintptr_t) sg.s, ((uint64_t) sg.row0 << 40) | ((uint64_t) sg.rows << 20) | (uint64_t) sg.head,
                            (uint64_t) sg.keys);
    }
    M5_GRAPH_TAG(tag);
    key.push_back((uint64_t) head_rows(plan, v.w.rows));
    TierExperts* ex = m_.experts();
    if (!ex->begin_window(stream_, err)) return false;
    M5_PHASE_HOST(dw_stage);
    M5_COUNT(dw_rows, v.w.rows);
    stage_rows(w_, v.w.tokens.data(), v.w.positions.data(), v.w.rows);
    lookups_ += (int64_t) v.w.rows * g_.n_used * g_.n_moe;
    m_.tier_note(v.w.rows);
    return true;
}

// The layers and the head over the batch's rows, launches only (the driver captures them into a graph per composition; the
// begin and end of the expert window are outside it, in batch_stage and batch_take).
bool Session::batch_forward(const model::BatchView& v, std::string& err) {
    const int rows = v.w.rows;
    const int head = head_rows(plan_segs(v.w, v.head, m_.context()), rows);
    try {
        {
            M5_PHASE(dw_embed, stream_);
            embed_streams(m_.embedding(), w_.io, rows, g_.n_embd, w_.streams, stream_);
        }
        body(w_, rows, head, 0, true, bsegs_.data(), (int) bsegs_.size());
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

// Session i's bookkeeping as decode_window leaves it, and its head rows from the model's batch logits into its own.
void Session::batch_take(const model::BatchView& v, int i) {
    const model::DecodeRequest& r = v.reqs[i];
    const model::BatchWindow::Seg& sg = v.w.segs[(size_t) i];
    if (i == 0) {   // once per window, queued behind the layers: the promotions' copies and the choices' log
        TierExperts* ex = m_.experts();
        ex->issue_copies();
        ex->end_window(v.w.rows, v.stream);
    }
    win_pos_ = r.pos;
    win_rows_ = r.n_tokens;
    win_tok_.assign(r.tokens, r.tokens + r.n_tokens);
    hist_.insert(hist_.end(), r.tokens, r.tokens + r.n_tokens);
    const int h = v.head[i];
    head_rows_ = h;
    if (h == 0) return;
    const size_t V = (size_t) g_.n_vocab;
    const float* src = m_.batch_logits() + (size_t) (sg.row0 + sg.rows - h) * V;
    cudaMemcpyAsync(logits_, src, (size_t) h * V * 4, cudaMemcpyDeviceToDevice, v.stream);
    if (r.logits) cudaMemcpyAsync(r.logits, logits_ + (size_t) (h - 1) * V, V * 4, cudaMemcpyDeviceToHost, v.stream);
}

const int32_t* Session::batch_draw(const model::BatchView& v, int i, std::string& err) {
    return draw(v.reqs[i], 0, v.head[i], err, v.stream);
}

// After the batch's sync (or an earlier exit: `synced` empty): the sessions' windows are in, or stay marked as not.
bool Session::batch_end(std::optional<cudaError_t> synced) {
    const bool ok = synced.has_value() && *synced == cudaSuccess;
    std::string err;
    bool failed = false;
    if (ok && m_.experts()->failed(err)) {
        basalt::log::error("basalt mistral5", "the batch window: %s", err.c_str());
        failed = true;
    }
    if (ok && !failed)
        for (const BatchSeg& sg : bsegs_) sg.s->stale_ = false;
    if (ok && !failed) {
        int rows = 0;
        for (const BatchSeg& sg : bsegs_) rows += sg.rows;
        if (phase::on()) {   // (synced) the KV tier's counters and the experts' copies per card, then the window's line
            if (KvTier* T = m_.kv_tier()) phase::tier_counters(T->stats_dev(), kTierRowBytes);
            for (const CardExperts& c : experts_by_card())
                phase::gauge(c.device == 0 ? phase::Id::ex_copies_card0 : phase::Id::ex_copies_card1, c.slots);
            phase::window_end(stream_, rows, (int) bsegs_.size());
        }
}
    bsegs_.clear();
    return ok && !failed;
}

}  // namespace basalt::models::mistral5

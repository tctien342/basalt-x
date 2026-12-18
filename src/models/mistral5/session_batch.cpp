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

#include "basalt/kernels/row_norm.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/phase.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <cstdlib>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {
int env_int(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::atoi(v) : 0;
}
// MISTRAL5_SETTLE_BATCH=1: decode_kept settles the group's windows at once (settle_batch); default off.
bool settle_batch_on() {
    static const bool on = env_int("MISTRAL5_SETTLE_BATCH") > 0;
    return on;
}
// MISTRAL5_MEASURED=1: measured_rounds (the engine's DraftCost planner); default off.
bool measured_on() {
    static const bool on = env_int("MISTRAL5_MEASURED") > 0;
    return on;
}
// Either batched path (MISTRAL5_DRAFT_BATCH too) leaves work on another session's stream: a window first waits for it (quiesce).
bool batched_paths() {
    static const bool on = settle_batch_on() || env_int("MISTRAL5_DRAFT_BATCH") > 0;
    return on;
}
}  // namespace

// What decode_window does before its window, for this session's request: its prompt path ended, its positions backed, the last
// window's kept rows settled. Every session's runs on its own stream before the driver waits on any, so a settle (which runs the
// MTP block's history on the model's window scratch) is synced here: the sessions' take it one at a time.
bool Session::measured_rounds() const { return measured_on(); }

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
    if (batched_paths()) quiesce();   // (decode_kept's settle or a batched drafter chain on another session's stream)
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

// settle() of several sessions as one pass on this session's stream: no sync between them, the MTP block's history of every
// session's kept rows in one embed/projection pass (a row's bits do not depend on the rows beside it), each segment's keys into
// its own session's MTP cache. The other sessions' streams are idle (their windows were synced); quiesce() orders what follows.
bool Session::settle_batch(Session* const* ss, const int64_t* pos, int n, bool* ok, std::string& err) {
    const GdpShape& gs = g_.gdp;
    const int64_t cc = gs.conv_cols(), abw = (int64_t) gs.heads * (1 + gs.n);
    const size_t sf = (size_t) gs.heads * kGdpV * kGdpK;
    const int E = g_.n_embd;
    struct Hist {
        Session* s;
        int64_t from, to;
    };
    if (n > kMaxSlots) {
        err = "too many sessions to settle at once";
        return false;
    }
    Hist hs[kMaxSlots];
    int nh = 0;
    int keep[kMaxSlots];
    for (int i = 0; i < n; ++i) {
        Session& s = *ss[i];
        const int64_t p = pos[i];
        keep[i] = 0;
        if (p == 0 || s.win_rows_ == 0) {   // nothing to move on (a new conversation, or settled): settle() as it is
            ok[i] = s.settle(p, err);
            continue;
        }
        const int64_t k = p - s.win_pos_;
        if (k < 1 || k > s.win_rows_) {
            err = "position " + std::to_string((long long) p) + " is not reachable from the last window";
            ok[i] = false;
            continue;
        }
        ok[i] = true;
        keep[i] = (int) k;
        if (k == s.win_rows_) {
            cudaMemcpyAsync(s.gs_, s.gs_win_, s.gs_floats_ * 4, cudaMemcpyDeviceToDevice, stream_);
        } else {
            for (const BlockWeights& b : m_.blocks())
                if (b.b.kind == Kind::Gdp)
                    gdp_scan(s.rec_conv_ + (size_t) b.state * kRows * cc, s.rec_ab_ + (size_t) b.state * kRows * abw, abw,
                             s.gs_ + (size_t) b.state * sf, s.gs_ + (size_t) b.state * sf, (int) k, gs, nullptr, stream_);
        }
        gdp_conv_commit(s.rec_in_, cc, (int64_t) kRows * cc, s.gconv_, g_.gdp_layers(), (int) k, gs, stream_);
        if (m_.mtp()) {
            const int64_t from = std::max(s.mtp_next_, s.win_pos_ - 1), to = s.win_pos_ + k - 1;
            if (from < to) hs[nh++] = {&s, from, to};
        }
    }
    // the MTP block's history: passes of up to w_.R rows, a session's rows never split (at most its window's)
    if (m_.mtp() && nh > 0) {
        const MtpWeights& mt = *m_.mtp();
        Work& w = w_;
        int32_t tok[kRows], ps[kRows];
        for (int h0 = 0; h0 < nh;) {
            int rows = 0, h1 = h0;
            while (h1 < nh) {
                const int c = (int) (hs[h1].to - hs[h1].from);
                if (rows + c > std::min(w.R, kRows)) break;
                rows += c;
                ++h1;
            }
            if (h1 == h0) {
                err = "a window's kept rows do not fit the MTP history's pass";
                return false;
            }
            int r = 0;
            for (int j = h0; j < h1; ++j) {
                Session& s = *hs[j].s;
                const int64_t from = hs[j].from, to = hs[j].to;
                for (int64_t q = from; q < to; ++q) {
                    tok[r + (int) (q - from)] = s.win_tok_[(size_t) (q + 1 - s.win_pos_)];
                    ps[r + (int) (q - from)] = (int32_t) q;
                }
                // the rows' states: the row before the window is h_last_, the others the window's tap
                int t = 0;
                if (from == s.win_pos_ - 1) {
                    cudaMemcpyAsync(w.hn + (size_t) r * E, s.h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                    t = 1;
                }
                if (to - from > t)
                    cudaMemcpyAsync(w.hn + (size_t) (r + t) * E, s.tap_ + (size_t) (from + t - s.win_pos_) * E,
                                    (size_t) (to - from - t) * E * 4, cudaMemcpyDeviceToDevice, stream_);
                r += (int) (to - from);
            }
            stage_rows(w, tok, ps, rows);
            embed_rows(m_.embedding(), w.io, rows, E, w.xr, stream_);
            mtp_concat(w.xr, w.hn, mt.enorm, mt.hnorm, g_.rms_eps, rows, E, w.ffh, stream_);
            mx8(w, mt.eh, w.ffh, rows, w.xf);
            bk::rms_norm_rows(w.xf, mt.attn_norm, rows, E, g_.rms_eps, w.xa, stream_);
            sdsa_project(w, mt.sdsa, w.xa, rows, true);
            r = 0;
            for (int j = h0; j < h1; ++j) {
                Session& s = *hs[j].s;
                const int c = (int) (hs[j].to - hs[j].from);
                s.sdsa_seg(w, mt.sdsa, s.mtp_cache_, -1, r, c, w.io + w.R, 0, true, stream_, 0, nullptr, 0);
                r += c;
            }
            h0 = h1;
        }
    }
    for (int i = 0; i < n; ++i) {
        if (keep[i] == 0) continue;
        Session& s = *ss[i];
        if (m_.mtp()) {
            cudaMemcpyAsync(s.h_last_, s.tap_ + (size_t) (keep[i] - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
            s.mtp_next_ = s.win_pos_ + keep[i] - 1;
        }
        s.win_pos_ = pos[i];
        s.win_rows_ = 0;
    }
    return check(err);
}

// MISTRAL5_SETTLE_BATCH=1: the group's windows settled here, at once, on this session's stream (the next window's settle finds
// nothing to do); the work is quiesced by the next window, read or drafter of another session.
model::Result Session::decode_kept(model::ModelSession* const* sessions, const int* kept, int n) {
    if (!settle_batch_on() || n < 1 || n > kMaxSlots) return {};
    Session* ss[kMaxSlots];
    int64_t pos[kMaxSlots];
    bool ok[kMaxSlots];
    int m = 0;
    for (int i = 0; i < n; ++i) {
        Session* s = static_cast<Session*>(sessions[i]);
        if (s->stale_ || s->win_rows_ == 0 || kept[i] < 1) continue;   // (the next window's settle reports what is wrong)
        ss[m] = s, pos[m] = s->win_pos_ + kept[i];
        ++m;
    }
    if (m == 0) return {};
    quiesce();
    std::string err;
    M5_PHASE(dw_settle, stream_);   // (after the window: counted in the window that ends next)
    if (!settle_batch(ss, pos, m, ok, err)) {
        for (int i = 0; i < m; ++i) ss[i]->stale_ = true;
        return {model::Status::Error, "mistral5: settling the windows: " + err};
    }
    m_.set_drafting(this);   // (settle's writes run on this stream: quiesce() of another session waits for them)
    return {};
}

}  // namespace basalt::models::mistral5

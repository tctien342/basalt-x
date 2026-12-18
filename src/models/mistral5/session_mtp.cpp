// src/models/mistral5/session_mtp.cpp - the MTP block: its caches over the conversation's rows (each position's entry
// reads the next token's embedding and the model's final state there) and its chain of drafts after an anchor.
#include "models/mistral5/session_internal.hpp"

#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "basalt/kernels/sampler.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/phase.hpp"
#include "models/mistral5/prompt.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

namespace {
int env_int(const char* name) {
    const char* v = std::getenv(name);
    return v ? std::atoi(v) : 0;
}
// MISTRAL5_DRAFT_BATCH: 0 (default) the chains in turn, 1 the peers' chains as one, 2 as one and each checked bitwise against its own.
int draft_batch_mode() {
    static const int m = env_int("MISTRAL5_DRAFT_BATCH");
    return m;
}
// Either batched path leaves work for another session's stream: the drafter's begin and end wait for it (quiesce).
bool batched_paths() {
    static const bool on = draft_batch_mode() > 0 || env_int("MISTRAL5_SETTLE_BATCH") > 0;
    return on;
}
// MISTRAL5_DRAWN=1: drawn drafts (speculative sampling) for sampled requests that allow them; MISTRAL5_DRAW_TEMP scales the request's
// temperature for the draw (default 1).
bool drawn_on() {
    static const bool on = env_int("MISTRAL5_DRAWN") > 0;
    return on;
}
float draw_scale() {
    static const float f = [] {
        const char* v = std::getenv("MISTRAL5_DRAW_TEMP");
        const float x = v ? (float) std::atof(v) : 1.0f;
        return x > 0.0f ? x : 1.0f;
    }();
    return f;
}
constexpr int kTokOff = kMaxDrafts * kMaxSlots;   // draft_batch's io: positions [kMaxDrafts][nb], tokens from here [kMaxDrafts + 1][nb]
}  // namespace

// The MTP caches of positions pos0 .. pos0 + rows: row i reads the embedding of next[i] and the final state h[i].
bool Session::mtp_history(Work& w, int64_t pos0, int rows, const int32_t* next, const float* h, std::string& err) {
    const MtpWeights& mt = *m_.mtp();
    const int E = g_.n_embd;
    const bool chunk = &w != &w_;
    for (int r0 = 0; r0 < rows; r0 += w.R) {
        const int n = std::min(w.R, rows - r0);
        if (chunk) prompt_->stage(next + r0, n, pos0 + r0, stream_);
        else stage(w, next + r0, n, pos0 + r0);
        embed_rows(m_.embedding(), w.io, n, E, w.xr, stream_);
        mtp_concat(w.xr, h + (size_t) r0 * E, mt.enorm, mt.hnorm, g_.rms_eps, n, E, w.ffh, stream_);
        mx8(w, mt.eh, w.ffh, n, w.xf);
        bk::rms_norm_rows(w.xf, mt.attn_norm, n, E, g_.rms_eps, w.xa, stream_);
        sdsa_keys(w, mt.sdsa, mtp_cache_, w.xa, n, w.io + w.R, true);
    }
    return check(err);
}

// `n` drafts in a chain (launches only): step j at position io[j] embeds token io[kMaxDrafts + j] beside the state (the
// model's at the anchor's row before for the first step, the block's own after), runs the block and draws its pick
// greedily with its log probability.
void Session::draft_chain(int n) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = ds_.w;
    const int E = g_.n_embd;
    const float eps = g_.rms_eps;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = ds_.io + j;
        const int32_t* tok = ds_.io + kMaxDrafts + j;
        embed_rows(m_.embedding(), tok, 1, E, w.xa, stream_);
        mtp_concat(w.xa, j == 0 ? ds_.hin : w.hn, mt.enorm, mt.hnorm, eps, 1, E, ds_.cat, stream_);
        mx8(w, mt.eh, ds_.cat, 1, ds_.x);
        bk::rms_norm_rows(ds_.x, mt.moe.norm, 1, E, eps, w.xr, stream_);
        bk::rms_norm_rows(ds_.x, mt.attn_norm, 1, E, eps, w.xa, stream_);
        sdsa(w, mt.sdsa, mtp_cache_, -1, w.xa, 1, pos, m_.context(), w.upd);
        add(ds_.x, w.upd, ds_.res, E, stream_);
        bk::rms_norm_rows(ds_.res, mt.ffn_norm, 1, E, eps, w.xf, stream_);
        shared_expert(w, mt.moe, w.xf, 1, w.upd);
        moe(w, mt.moe, w.xr, 1, true, w.routed);
        add(w.routed, w.upd, w.upd, E, stream_);
        add(w.upd, ds_.res, w.upd, E, stream_);
        bk::rms_norm_rows(w.upd, mt.norm, 1, E, eps, w.hn, stream_);
        mx8(w, m_.head(), w.hn, 1, ds_.logits);
        if (ds_.drawing)
            mtp_draw(ds_.logits, 1, g_.n_vocab, ds_.dp, pos, ds_.io + kMaxDrafts + 1 + j, ds_.q_ids + (size_t) j * kMtpQ,
                     ds_.q_p + (size_t) j * kMtpQ, stream_);
        else
            bk::sample_tokens(ds_.logits, 1, g_.n_vocab, nullptr, 0, greedy, ds_.io + kMaxDrafts + 1 + j, stream_);
        bk::row_logprobs(ds_.logits, 1, g_.n_vocab, ds_.io + kMaxDrafts + 1 + j, 0, ds_.lp + (size_t) j * bk::kLogprobStride,
                         ds_.lp_scr, stream_);
    }
}

model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    ds_.pending = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (batched_paths()) quiesce();   // (a batched settle or chain still on another session's stream)
    n = std::min({n, m_.drafts(), kMaxDrafts});
    if (n < 1 || pos < 1 || pos + n > m_.context()) return {};
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (!ensure_positions(pos + n, err)) return {};   // no drafts past the backed positions; the next window grows them
    if (stale_ || !settle(pos, err)) return {};   // the next window reports what is wrong
    if (mtp_next_ != pos - 1) return {};          // no state for the row before the anchor
    for (int j = 0; j < kMaxDrafts; ++j) ds_.io_h[j] = (int32_t) (pos - 1 + j);
    ds_.io_h[kMaxDrafts] = anchor;
    cudaMemcpyAsync(ds_.io, ds_.io_h, (size_t) (kMaxDrafts + 1) * 4, cudaMemcpyHostToDevice, stream_);
    ds_.drawn = false;
    ds_.drawing = draws_drafts();
    if (ds_.drawing) {
        *ds_.dp_h = MtpDraw{sampling_.temperature * draw_scale(), sampling_.min_p, sampling_.seed};
        cudaMemcpyAsync(ds_.dp, ds_.dp_h, sizeof(MtpDraw), cudaMemcpyHostToDevice, stream_);
        ds_.drawn_pos = pos, ds_.drawn_anchor = anchor;
    }
    const int gkey = n + (ds_.drawing ? 16 : 0);   // the drawing chain's graphs apart
    cudaMemcpyAsync(ds_.hin, h_last_, (size_t) g_.n_embd * 4, cudaMemcpyDeviceToDevice, stream_);
    if (!m_.experts()->begin_window(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    M5_GRAPH_TAG(phase::tag_of((uint64_t) (uintptr_t) this, 0x4d5450, (uint64_t) n));   // (spans counted in the window that ends next)
    M5_PHASE(dw_mtp_draft, stream_);
    try {
        auto it = ds_.graphs.find(gkey);
        if (it != ds_.graphs.end()) {
            if (!it->second.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
        } else if (ds_.direct.insert(gkey).second) {
            draft_chain(n);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            draft_chain(n);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            ds_.graphs.emplace(gkey, std::move(gr));
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("mistral5: the drafter: ") + e.what()};
    }
    cudaMemcpyAsync(ds_.io_h + kMaxDrafts + 1, ds_.io + kMaxDrafts + 1, (size_t) n * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(ds_.lp_h, ds_.lp, (size_t) n * bk::kLogprobStride * 4, cudaMemcpyDeviceToHost, stream_);
    ds_.pending = n;
    m_.set_drafting(this);
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!m_.mtp()) return {model::Status::NotImplemented, "mistral5: drafting is off (--spec below 2)"};
    if (ds_.pending == 0) return {};
    if (batched_paths()) quiesce();   // a batched chain ran on its leader's stream
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
    if (m_.drafting() == this) m_.set_drafting(nullptr);
    std::string err;
    if (m_.experts()->failed(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    n = std::min(ds_.pending, max_n);
    for (int i = 0; i < n; ++i) {
        ids[i] = ds_.io_h[kMaxDrafts + 1 + i];
        conf[i] = std::exp(ds_.lp_h[(size_t) i * bk::kLogprobStride]);
    }
    if (ds_.drawing) {   // the next window may keep them by their proposal (draw())
        ds_.drawn = true;
        ds_.drawn_n = ds_.pending;
        for (int i = 0; i < ds_.pending; ++i) ds_.drawn_ids[i] = ds_.io_h[kMaxDrafts + 1 + i];
        ds_.drawing = false;
    }
    ds_.pending = 0;
    return {};
}

// The chains of ss[0..nb) as ONE chain of `n` steps, row i session i's (launches only, this session's stream): every product, the
// router, the experts (one doorbell visit a step for all rows) and the head run once over the rows; each row's attention reads and
// writes its own session's MTP cache. Row i of step j reads position io[j * nb + i] and token io[kTokOff + j * nb + i] and draws
// io[kTokOff + (j + 1) * nb + i] greedily with its log probability. Step 0's state rows are in w_.hn (each session's h_last_).
// Scratch: the model's window work (between windows), x and res in its streams, the logits in the model's batch logits.
void Session::draft_chain_batch(Session* const* ss, int nb, int n) {
    const MtpWeights& mt = *m_.mtp();
    Work& w = w_;
    const int E = g_.n_embd;
    const int64_t NE = (int64_t) nb * E;
    const float eps = g_.rms_eps;
    float* const x = w.streams;
    float* const res = w.streams + NE;
    float* const logits = m_.batch_logits();
    bool drawing = false;   // any row draws: every row through mtp_draw (a greedy row's draw is its best logit)
    for (int i = 0; i < nb; ++i) drawing = drawing || ss[i]->ds_.drawing;
    bk::SamplerParams greedy;
    greedy.greedy = true;
    greedy.temperature = 0.f;
    for (int j = 0; j < n; ++j) {
        const int32_t* pos = ds_.bio + (size_t) j * nb;
        const int32_t* tok = ds_.bio + kTokOff + (size_t) j * nb;
        int32_t* pick = ds_.bio + kTokOff + (size_t) (j + 1) * nb;
        embed_rows(m_.embedding(), tok, nb, E, w.xa, stream_);
        mtp_concat(w.xa, w.hn, mt.enorm, mt.hnorm, eps, nb, E, w.ffh, stream_);
        mx8(w, mt.eh, w.ffh, nb, x);
        bk::rms_norm_rows(x, mt.moe.norm, nb, E, eps, w.xr, stream_);
        bk::rms_norm_rows(x, mt.attn_norm, nb, E, eps, w.xa, stream_);
        sdsa_project(w, mt.sdsa, w.xa, nb, false);
        for (int i = 0; i < nb; ++i)
            ss[i]->sdsa_seg(w, mt.sdsa, ss[i]->mtp_cache_, -1, i, 1, pos, m_.context(), false, stream_, i, nullptr, 0);
        mx8(w, mt.sdsa.out, w.att, nb, w.upd);
        add(x, w.upd, res, NE, stream_);
        bk::rms_norm_rows(res, mt.ffn_norm, nb, E, eps, w.xf, stream_);
        shared_expert(w, mt.moe, w.xf, nb, w.upd);
        moe(w, mt.moe, w.xr, nb, true, w.routed);
        add(w.routed, w.upd, w.upd, NE, stream_);
        add(w.upd, res, w.upd, NE, stream_);
        bk::rms_norm_rows(w.upd, mt.norm, nb, E, eps, w.hn, stream_);
        mx8(w, m_.head(), w.hn, nb, logits);
        if (drawing)
            mtp_draw(logits, nb, g_.n_vocab, ds_.bdp, pos, pick, ds_.bq_ids + (size_t) j * nb * kMtpQ, ds_.bq_p + (size_t) j * nb * kMtpQ,
                     stream_);
        else
            bk::sample_tokens(logits, nb, g_.n_vocab, nullptr, 0, greedy, pick, stream_);
        bk::row_logprobs(logits, nb, g_.n_vocab, pick, 0, ds_.blp + (size_t) j * nb * bk::kLogprobStride, ds_.blp_scr, stream_);
    }
}

// MISTRAL5_DRAFT_BATCH: the peers' chains as one (draft_chain_batch) on this session's stream; each peer's draft_end reads its own
// drafts (its quiesce waits for this stream). A peer draft_begin would turn down (no MTP state, positions not backed, stale) makes no
// drafts, as there. The chain runs the most steps a peer asks; a peer takes its own count.
model::Result Session::draft_batch(model::ModelSession* const* peers, const int32_t* anchors, const int64_t* pos, const int* n, int count) {
    const int mode = draft_batch_mode();
    if (mode == 0 || count < 2 || count > kMaxSlots || !m_.mtp() || !m_.batch_logits())
        return model::ModelSession::draft_batch(peers, anchors, pos, n, count);
    quiesce();
    std::string err;
    Session* cand[kMaxSlots];
    int64_t cpos[kMaxSlots];
    int nc = 0;
    for (int i = 0; i < count; ++i) {
        Session* s = static_cast<Session*>(peers[i]);
        s->ds_.pending = 0;
        const int k = std::min({n[i], m_.drafts(), kMaxDrafts});
        if (k < 1 || pos[i] < 1 || pos[i] + k > m_.context()) continue;
        if (!s->prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
        if (!s->ensure_positions(pos[i] + k, err) || s->stale_) continue;
        cand[nc] = s, cpos[nc] = pos[i];
        ++nc;
    }
    if (nc == 0) return {};
    bool ok[kMaxSlots];
    {
        M5_PHASE(dw_settle, stream_);
        if (!settle_batch(cand, cpos, nc, ok, err)) return {model::Status::Error, "mistral5: settling the windows: " + err};
    }
    Session* ss[kMaxSlots];
    int ks[kMaxSlots], idx[kMaxSlots];
    int nb = 0, steps = 0;
    for (int c = 0; c < nc; ++c) {
        if (!ok[c] || cand[c]->mtp_next_ != cpos[c] - 1) continue;   // (the next window reports a wrong position)
        int i = 0;
        while (peers[i] != cand[c]) ++i;
        ss[nb] = cand[c], idx[nb] = i, ks[nb] = std::min({n[i], m_.drafts(), kMaxDrafts});
        steps = std::max(steps, ks[nb]);
        ++nb;
    }
    if (nb == 0) return {};
    // the rows' positions and anchors; each row's state before its anchor (h_last_) into the window work's hn
    if (!ds_.bio) {
        bool a = true;
        ds_.bio = (int32_t*) alloc((size_t) (kTokOff + (kMaxDrafts + 1) * kMaxSlots) * 4, a);
        ds_.blp = (float*) alloc((size_t) kMaxDrafts * kMaxSlots * bk::kLogprobStride * 4, a);
        ds_.blp_scr = (float*) alloc(bk::row_logprobs_scratch_floats(kMaxSlots, g_.n_vocab) * 4, a);
        void* h = nullptr;
        if (!a || cudaHostAlloc(&h, (size_t) (kTokOff + (kMaxDrafts + 1) * kMaxSlots) * 4, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            ds_.bio = nullptr;
            return model::ModelSession::draft_batch(peers, anchors, pos, n, count);
        }
        pinned_.push_back(h);
        ds_.bio_h = (int32_t*) h;
    }
    const int E = g_.n_embd;
    for (int i = 0; i < nb; ++i) {
        for (int j = 0; j < steps; ++j) ds_.bio_h[j * nb + i] = (int32_t) (pos[idx[i]] - 1 + j);
        ds_.bio_h[kTokOff + i] = anchors[idx[i]];
        cudaMemcpyAsync(w_.hn + (size_t) i * E, ss[i]->h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
    }
    cudaMemcpyAsync(ds_.bio, ds_.bio_h, (size_t) (kTokOff + nb) * 4, cudaMemcpyHostToDevice, stream_);
    bool drawing = false;
    for (int i = 0; i < nb; ++i) {
        Session& s = *ss[i];
        s.ds_.drawn = false;
        s.ds_.drawing = s.draws_drafts();
        drawing = drawing || s.ds_.drawing;
    }
    if (drawing && !ds_.bdp) {
        bool a = true;
        ds_.bdp = (MtpDraw*) alloc(sizeof(MtpDraw) * kMaxSlots, a);
        ds_.bq_ids = (int32_t*) alloc((size_t) kMaxDrafts * kMaxSlots * kMtpQ * 4, a);
        ds_.bq_p = (float*) alloc((size_t) kMaxDrafts * kMaxSlots * kMtpQ * 4, a);
        void* h = nullptr;
        if (!a || cudaHostAlloc(&h, sizeof(MtpDraw) * kMaxSlots, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            ds_.bdp = nullptr;
            for (int i = 0; i < nb; ++i) ss[i]->ds_.drawing = false;
            drawing = false;
        } else {
            pinned_.push_back(h);
            ds_.bdp_h = (MtpDraw*) h;
        }
    }
    if (drawing) {
        for (int i = 0; i < nb; ++i) {
            Session& s = *ss[i];
            ds_.bdp_h[i] = s.ds_.drawing ? MtpDraw{s.sampling_.temperature * draw_scale(), s.sampling_.min_p, s.sampling_.seed} : MtpDraw{};
            if (s.ds_.drawing) s.ds_.drawn_pos = pos[idx[i]], s.ds_.drawn_anchor = anchors[idx[i]];
        }
        cudaMemcpyAsync(ds_.bdp, ds_.bdp_h, sizeof(MtpDraw) * nb, cudaMemcpyHostToDevice, stream_);
    }
    if (!m_.experts()->begin_window(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    uint64_t key = (uint64_t) steps | (uint64_t) nb << 4 | (uint64_t) drawing << 48;
    for (int i = 0; i < nb; ++i) key |= (uint64_t) (ss[i]->id_ & 0xff) << (8 + 8 * i);
    M5_GRAPH_TAG(phase::tag_of((uint64_t) (uintptr_t) this, 0x4d5442, key));   // (spans counted in the window that ends next)
    M5_PHASE(dw_mtp_draft, stream_);
    try {
        auto it = ds_.bgraphs.find(key);
        if (it != ds_.bgraphs.end()) {
            if (!it->second.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
        } else if (ds_.bdirect.insert(key).second) {
            draft_chain_batch(ss, nb, steps);
        } else {
            core::CapturedGraph gr;
            if (!gr.begin(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            draft_chain_batch(ss, nb, steps);
            if (!gr.end(stream_, err) || !gr.launch(stream_, err)) return {model::Status::Error, "mistral5: the drafter: " + err};
            ds_.bgraphs.emplace(key, std::move(gr));
        }
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("mistral5: the drafter: ") + e.what()};
    }
    // each row's drafts and log probabilities to its own session's pinned io, where its draft_end reads them
    for (int i = 0; i < nb; ++i) {
        Session& s = *ss[i];
        cudaMemcpy2DAsync(s.ds_.io_h + kMaxDrafts + 1, 4, ds_.bio + kTokOff + nb + i, (size_t) nb * 4, 4, (size_t) ks[i],
                          cudaMemcpyDeviceToHost, stream_);
        cudaMemcpy2DAsync(s.ds_.lp_h, (size_t) bk::kLogprobStride * 4, ds_.blp + (size_t) i * bk::kLogprobStride,
                          (size_t) nb * bk::kLogprobStride * 4, (size_t) bk::kLogprobStride * 4, (size_t) ks[i], cudaMemcpyDeviceToHost,
                          stream_);
        if (s.ds_.drawing) {   // its drafts and their proposals where its own chain leaves them (draw() reads them there)
            cudaMemcpy2DAsync(s.ds_.io + kMaxDrafts + 1, 4, ds_.bio + kTokOff + nb + i, (size_t) nb * 4, 4, (size_t) ks[i],
                              cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpy2DAsync(s.ds_.q_ids, (size_t) kMtpQ * 4, ds_.bq_ids + (size_t) i * kMtpQ, (size_t) nb * kMtpQ * 4, (size_t) kMtpQ * 4,
                              (size_t) ks[i], cudaMemcpyDeviceToDevice, stream_);
            cudaMemcpy2DAsync(s.ds_.q_p, (size_t) kMtpQ * 4, ds_.bq_p + (size_t) i * kMtpQ, (size_t) nb * kMtpQ * 4, (size_t) kMtpQ * 4,
                              (size_t) ks[i], cudaMemcpyDeviceToDevice, stream_);
        }
        s.ds_.pending = ks[i];
    }
    if (!check(err)) return {model::Status::Error, "mistral5: the drafter: " + err};
    m_.set_drafting(this);
    if (mode < 2) return {};
    // the check: each peer's own chain after the batched one, its drafts and log probabilities bitwise the same (the own chain's stay)
    static std::atomic<long> checked{0}, differ{0};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the drafter failed"};
    m_.set_drafting(nullptr);
    for (int i = 0; i < nb; ++i) {
        Session& s = *ss[i];
        int32_t ids[kMaxDrafts];
        float lp[kMaxDrafts * bk::kLogprobStride];
        const int k = ks[i];
        std::memcpy(ids, s.ds_.io_h + kMaxDrafts + 1, (size_t) k * 4);
        std::memcpy(lp, s.ds_.lp_h, (size_t) k * bk::kLogprobStride * 4);
        if (model::Result r = s.draft_begin(anchors[idx[i]], pos[idx[i]], k); !r.ok()) return r;
        if (s.ds_.pending != k || cudaStreamSynchronize(s.stream_) != cudaSuccess) {
            basalt::log::warn("basalt mistral5", "draft_batch check: slot %d made %d of %d drafts alone", s.id_, s.ds_.pending, k);
            continue;
        }
        if (m_.drafting() == &s) m_.set_drafting(nullptr);
        bool same = std::memcmp(ids, s.ds_.io_h + kMaxDrafts + 1, (size_t) k * 4) == 0;
        for (int j = 0; j < k && same; ++j) same = std::memcmp(lp + (size_t) j * bk::kLogprobStride, s.ds_.lp_h + (size_t) j * bk::kLogprobStride, 4) == 0;
        const long c = ++checked;
        if (!same) {
            const long d = ++differ;
            if (d <= 20)
                basalt::log::warn("basalt mistral5", "draft_batch check DIFFERS: slot %d pos %lld batched %d,%d,%d alone %d,%d,%d (%d drafts)", s.id_,
                                  (long long) pos[idx[i]], ids[0], k > 1 ? ids[1] : -1, k > 2 ? ids[2] : -1, s.ds_.io_h[kMaxDrafts + 1],
                                  k > 1 ? s.ds_.io_h[kMaxDrafts + 2] : -1, k > 2 ? s.ds_.io_h[kMaxDrafts + 3] : -1, k);
        }
        if (c % 256 == 0) basalt::log::info("basalt mistral5", "draft_batch check: %ld chains, %ld differ", c, differ.load());
    }
    return {};
}

bool Session::draws_drafts() {
    if (!drawn_on() || !sampling_.draw_drafts || sampling_.greedy || !(sampling_.temperature > 0.0f)) return false;
    if (ds_.dp) return true;
    bool a = true;
    ds_.dp = (MtpDraw*) alloc(sizeof(MtpDraw), a);
    ds_.q_ids = (int32_t*) alloc((size_t) kMaxDrafts * kMtpQ * 4, a);
    ds_.q_p = (float*) alloc((size_t) kMaxDrafts * kMtpQ * 4, a);
    void* h = nullptr;
    if (!a || cudaHostAlloc(&h, sizeof(MtpDraw), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        ds_.dp = nullptr;
        return false;
    }
    pinned_.push_back(h);
    ds_.dp_h = (MtpDraw*) h;
    return true;
}

}  // namespace basalt::models::mistral5

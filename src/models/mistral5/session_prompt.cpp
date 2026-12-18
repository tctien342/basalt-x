// src/models/mistral5/session_prompt.cpp - a Mistral 5 session's prompt: its chunks, a picture's encoding and its rows.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/phase.hpp"
#include "models/mistral5/prompt.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5 {

// Up to `rows` rows at pos0 through the prompt path (tokens, or picture rows `embeds` on the host), as many as its
// buffers hold, `rows` set to those: the DeltaProduct states kept as they go, the MTP block's caches of the rows whose
// next token is known, the conversation at pos0 + rows.
bool Session::chunk(const int32_t* tokens, const float* embeds, int& rows, int64_t pos0, std::string& err) {
    {
        M5_PHASE_HOST(pf_begin);
        if (!prompt_->begin(stream_, rows, err)) return false;
    }
    rows = std::min(rows, prompt_->chunk_rows());
    // a read's mark in these rows: gdp() keeps the state there beside the live one (snap_*), the MTP's row before it below
    const int mark_row = mark_ > pos0 && mark_ <= pos0 + rows ? (int) (mark_ - pos0) : 0;
    if (mark_row > 0 && !snap_alloc(err)) return false;
    Work& w = prompt_->work();
    const int E = g_.n_embd;
    prompt_->stage(tokens, rows, pos0, stream_);
    prompt_->start(stream_);
    try {
        if (embeds) {
            cudaMemcpyAsync(w.hn, embeds, (size_t) rows * E * 4, cudaMemcpyHostToDevice, stream_);
            replicate_streams(w.hn, rows, E, w.streams, stream_);
        } else {
            embed_streams(m_.embedding(), w.io, rows, E, w.streams, stream_);
        }
        mark_row_ = mark_row;
        body(w, rows, 0, keys_of(pos0 + rows - 1), false);
        mark_row_ = 0;
        if (mark_row > 0) {   // a two-part read would have h_last_ at the mark's row before it, the MTP's next one
            const bool mtp = m_.mtp() && !no_mtp_;
            cudaMemcpyAsync(snap_h_, mtp ? w.hn + (size_t) (mark_row - 1) * E : h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice,
                            stream_);
            snap_mtp_next_ = mtp ? pos0 + mark_row - 1 : mtp_next_;
            snap_pos_ = mark_;
        }
        if (m_.mtp() && !no_mtp_) {
            M5_PHASE(pf_mtp, stream_);
            std::vector<int32_t> next((size_t) rows);
            for (int i = 0; i < rows; ++i) next[(size_t) i] = tokens ? tokens[i] : g_.img_token;
            if (pos0 > 0 && mtp_next_ == pos0 - 1) {   // the row before: its state is h_last_
                cudaMemcpyAsync(ds_.w.hn, h_last_, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
                if (!mtp_history(w_, pos0 - 1, 1, next.data(), ds_.w.hn, err)) return false;
            }
            if (rows > 1 && !mtp_history(w, pos0, rows - 1, next.data() + 1, w.hn, err)) return false;
            cudaMemcpyAsync(h_last_, w.hn + (size_t) (rows - 1) * E, (size_t) E * 4, cudaMemcpyDeviceToDevice, stream_);
            mtp_next_ = pos0 + rows - 1;
        }
    } catch (const std::exception& e) {
        mark_row_ = 0;
        err = e.what();
        return false;
    }
    win_pos_ = pos0 + rows;
    win_rows_ = 0;
    return check(err);
}

// The prompt path's room back to the tier, before windows decode.
bool Session::prompt_end(std::string& err) {
    quiesce();
    const bool was = prompt_->began();
    bool ok;
    {
        M5_PHASE_ID(was ? phase::Id::pf_end_reclaim : phase::Id::none, nullptr);
        ok = prompt_->end(stream_, err);
    }
    static const bool hash = [] {   // MISTRAL5_STATE_HASH=1: which experts sit on the card after the read (a prompt's lend and take-back moves them)
        const char* v = std::getenv("MISTRAL5_STATE_HASH");
        return v && v[0] == '1';
    }();
    if (hash && was && ok && m_.tier()) {
        uint64_t h = 1469598103934665603ull;
        long long n = 0;
        for (int l = 0; l < g_.n_moe; ++l)
            for (int e = 0; e < g_.n_expert; ++e) {
                const bool on = m_.tier()->locate(l, e).dev != nullptr;
                n += on;
                h = (h ^ (uint64_t) on) * 1099511628211ull;
            }
        basalt::log::info("basalt mistral5", "state hash: prompt path ended, %lld experts on the card, placement %016llx", n, (unsigned long long) h);
    }
    return ok;
}

// The rows from which a read runs as a chunk rather than windows: a chunk copies in every expert the card lacks (47.9 GB
// over the card's x8 link: 7.8 s whatever the rows, measured with 813 to 2,714 rows), a window read costs 5.4 ms a row
// (813 rows in 4.4 s, 1,205 in 6.7 s): the two cross at about 1,450 rows, so with experts off the card from kCopiedFrom.
// With the cards' split (MISTRAL5_PEER_PROMPT=1) a chunk costs ~2.3 s (pf2 window: 1,425 rows in 2.28 s, 1,911 in 2.33 s,
// the path's opening included): the paths cross at ~420 rows, so from kSplitFrom.
// MISTRAL5_CHUNK_FROM=N (read once, N >= 1) replaces both: a measurement knob for where the two paths cross.
int Session::chunk_from() const {
    static const int kSet = [] {
        const char* v = std::getenv("MISTRAL5_CHUNK_FROM");
        const long n = v ? std::strtol(v, nullptr, 10) : 0;
        return n >= 1 && n <= 1 << 20 ? (int) n : 0;
    }();
    constexpr int kCopiedFrom = 1400, kSplitFrom = 512;
    if (!m_.experts()->off_card()) return 2 * kRows;
    return kSet ? kSet : prompt_->peer() ? kSplitFrom : kCopiedFrom;
}

// MISTRAL5_READ_MARK=1 (read once, default off): a read goes on past a checkpoint in one pass, the state there kept beside
// (PrefillRequest::mark): a cold prompt cut at its system prefix's checkpoint then stages the experts off the card once.
bool Session::prefill_marks() const {
    static const bool on = [] {
        const char* v = std::getenv("MISTRAL5_READ_MARK");
        return v && v[0] == '1' && v[1] == 0;
    }();
    return on;
}

// MISTRAL5_PROMPT_WARM=1 (read once, default off): slot 0 reads 2,048 placeholder tokens through the prompt path at load and
// starts over (settle at 0), so the one-time cost of the path's first read (pf4, the phase recorder: ~7 s in the first chunk's
// first DeltaProduct layer, the first cold agent prompt 9.0 s for 666 rows against 2.2 s for the next 918) is paid before
// the first request.
model::Result Session::prepare() {
    static const bool on = [] {
        const char* v = std::getenv("MISTRAL5_PROMPT_WARM");
        return v && v[0] == '1' && v[1] == 0;
    }();
    if (!on || id_ != 0) return {};
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<int32_t> toks(2048, 1);
    model::PrefillRequest r;
    r.tokens = toks.data();
    r.n_tokens = (int) toks.size();
    r.pos = 0;
    r.total_tokens = r.n_tokens;
    if (model::Result res = prefill_chunk(r); !res.ok()) return res;
    std::string err;
    if (!prompt_end(err) || !settle(0, err)) return {model::Status::Error, "mistral5: the prompt path's warm-up: " + err};
    hist_.clear();
    win_pos_ = 0;   // a new conversation, as before the warm-up
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt path's warm-up failed"};
    basalt::log::info("basalt mistral5", "prompt path warmed: %d placeholder tokens read in %.1f s", r.n_tokens,
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return {};
}

// A prompt piece: chunks of up to PromptPath::kMaxChunk rows (the path's buffers sized to the piece, or narrower when
// the card is short), a short tail in windows of kRows rows (each window's rows kept before the next one).
model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    std::string err;
    quiesce();
    stale_ = true;   // until the rows are in (an error or an exception leaves it set)
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    // a mark inside this read (PrefillRequest::mark): its state kept for running_state(mark) after the read; a chunk keeps
    // it inside (gdp splits its scan), windows stop there
    struct Unmark {
        int64_t& m;
        ~Unmark() { m = -1; }
    } unmark{mark_};
    mark_ = r.mark > r.pos && r.mark < r.pos + r.n_tokens ? r.mark : -1;
    snap_pos_ = -1;
    if (elastic_) {   // the whole prompt's positions backed before its chunks borrow from the tier
        const int64_t need = std::min<int64_t>(m_.context(), r.pos + std::max(r.total_tokens, r.n_tokens));
        if (!prompt_->began() && r.pos == 0) trim_positions(need);
        if (need > backed_ && prompt_->began() && !prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
        if (!ensure_positions(need, err)) return {model::Status::Refused, "mistral5: " + err};
    }
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    int done = 0;
    // MISTRAL5_DIAG_KV_FILL=T: a run of T from the conversation's start (or going on with a synthetic one) is not read: its positions
    // get synthetic rows (diag_fill), the rest of the piece is read after them
    if (const int T = diag_fill_token(); T >= 0 && (r.pos == 0 || synth_)) {
        int n = 0;
        while (n < r.n_tokens && r.tokens[n] == T) ++n;
        if (n > 0) {
            if (!prompt_end(err) || !diag_fill(r.pos, n, err)) return {model::Status::Error, "mistral5: " + err};
            hist_.insert(hist_.end(), r.tokens, r.tokens + n);
            done = n;
            if (r.progress) r.progress(n);
        }
    }
    for (int t0 = done; t0 < r.n_tokens;) {
        if (r.stop && r.stop()) break;
        const int64_t at = r.pos + t0;
        const int left = r.n_tokens - t0;
        // With the cards' split the whole read decides, not this part of it: the server cuts a prompt at its checkpoints
        // (a cold 1,585-token agent prompt came as 666 + 919 tokens, both under the threshold, and read in windows in 11.9 s).
        const int rest = prompt_->peer() ? std::max(left, r.total_tokens - t0) : left;
        int n = rest > chunk_from() ? std::min(PromptPath::kMaxChunk, left) : std::min(kRows, left);
        if (mark_ > at && mark_ < at + n && n <= kRows) n = (int) (mark_ - at);
        M5_WINDOW_BEGIN(pf, stream_, id_, at);
        if (t0 > 0 && !settle(at, err)) return {model::Status::Error, "mistral5: " + err};
        if (at == mark_ && snap_pos_ != mark_ && !snap_live(err)) return {model::Status::Error, "mistral5: " + err};
        if (n > kRows && rest > left) {   // buffers for the parts after this one: no reopening between them
            M5_PHASE_HOST(pf_begin);
            if (!prompt_->begin(stream_, std::min(PromptPath::kMaxChunk, rest), err)) return {model::Status::Error, "mistral5: " + err};
        }
        const bool ok = n > kRows ? chunk(r.tokens + t0, nullptr, n, at, err) : forward(r.tokens + t0, n, at, 0, nullptr, err);
        if (!ok) return {model::Status::Error, "mistral5: " + err};
        M5_COUNT(pf_chunk, n);
        if (phase::on()) {   // (waits for the chunk: the next one's host work no longer overlaps it)
            if (KvTier* T = m_.kv_tier()) phase::tier_counters(T->stats_dev(), kTierRowBytes);
            phase::window_end(stream_, n, 1);
        }
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        t0 += n;
        done = t0;
        if (r.progress && (n > kRows || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the prompt failed"};
    if (done == r.n_tokens) stale_ = false;
    return {};
}

// ---- [vision] a picture's block of rows (vision.hpp): its [IMG] rows the encoder's, its breaks and end the tokens' own.
model::Result Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                                    model::ImageGrid& grid) {
    ImageEncoder& enc = m_.encoder();
    if (!enc.staged()) return {model::Status::NotImplemented, "mistral5: started without --vision"};
    if (std::string e; !prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    const int E = g_.n_embd;
    std::vector<float> brk((size_t) E), end((size_t) E);
    std::vector<uint16_t> raw((size_t) E);
    for (int t = 0; t < 2; ++t) {
        const int64_t id = t == 0 ? g_.img_break : g_.img_end;
        if (const uint16_t* h = m_.embedding_host()) {
            std::copy(h + (size_t) id * E, h + (size_t) (id + 1) * E, raw.begin());
        } else if (core::device_copy(raw.data(), m_.embedding() + (size_t) id * E, (size_t) E * 2, cudaMemcpyDeviceToHost) !=
                   cudaSuccess) {
            return {model::Status::Error, "mistral5: reading the image tokens' embeddings failed"};
        }
        float* o = t == 0 ? brk.data() : end.data();
        for (int i = 0; i < E; ++i) {
            const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
            std::memcpy(o + i, &u, 4);
        }
    }
    std::string err;
    // the encoder's buffers borrow part of the tier's copies while the picture is read (none is held for it at start)
    core::ExpertTier* tier = m_.tier();
    bool lent = false;
    {
        const uint64_t room = enc.region_bytes() + (64ull << 20);
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        if (tier && free_b < tier->free_floor() + room) {
            if (cudaStreamSynchronize(stream_) != cudaSuccess || !m_.experts()->prompt_begin(stream_, err) ||
                cudaStreamSynchronize(stream_) != cudaSuccess)
                return {model::Status::Error,
                        "mistral5: " + (err.empty() ? std::string("the session stream failed") : err)};
            tier->settle();
            if (tier->partial_lend() && tier->lend(room)) {
                lent = true;
            } else {
                tier->lend_all();
                lent = true;
            }
            tier->settle();
            if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess)
                return {model::Status::Error, "mistral5: " + err};
        }
    }
    const bool encoded = enc.encode(data, bytes, brk.data(), end.data(), rows, n_rows, err);
    if (lent) {
        std::string e2;
        if (!tier->reclaim(e2, true)) return {model::Status::Error, "mistral5: " + e2};
        tier->grow();
        if (!m_.experts()->prompt_begin(stream_, e2) || cudaStreamSynchronize(stream_) != cudaSuccess)
            return {model::Status::Error, "mistral5: " + e2};
    }
    if (!encoded) return {model::Status::Error, "mistral5: " + err};
    grid = {};
    return {};
}

// The picture's rows read as a prompt's tokens are: chunks, a short block in windows.
model::Result Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid) {
    if (stale_ && pos > 0) return stale();
    if (n_rows < 1) return {model::Status::Error, "mistral5: a picture of no rows"};
    if (pos + n_rows > m_.context()) return {model::Status::Refused, "mistral5: the prompt runs past the context"};
    std::string err;
    quiesce();
    stale_ = true;
    if (!settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    if (elastic_ && pos + n_rows > backed_) {
        if (prompt_->began() && !prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
        if (!ensure_positions(pos + n_rows, err)) return {model::Status::Refused, "mistral5: " + err};
    }
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    const int E = g_.n_embd;
    for (int t0 = 0; t0 < n_rows;) {
        const int left = n_rows - t0;
        int n = left > chunk_from() ? std::min(PromptPath::kMaxChunk, left) : std::min(kRows, left);
        if (t0 > 0 && !settle(pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        bool ok;
        if (n > kRows) {
            ok = chunk(nullptr, rows + (size_t) t0 * E, n, pos + t0, err);
        } else {
            ok = cudaMemcpyAsync(w_.hn, rows + (size_t) t0 * E, (size_t) n * E * 4, cudaMemcpyHostToDevice, stream_) == cudaSuccess &&
                 forward(nullptr, n, pos + t0, 0, w_.hn, err);
        }
        if (!ok) return {model::Status::Error, "mistral5: " + (err.empty() ? std::string("the picture's rows failed") : err)};
        hist_.insert(hist_.end(), (size_t) n, g_.img_token);
        t0 += n;
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the picture failed"};
    stale_ = false;
    return {};
}

}  // namespace basalt::models::mistral5

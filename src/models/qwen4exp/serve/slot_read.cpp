// src/models/qwen4exp/serve/slot_read.cpp - prompt reads a slot's session asks of the engine (batched and short-window
// reads, pause and loan release).
#include "prompt_read.hpp"
#include "session.hpp"
#include "slot_read.hpp"

#include <algorithm>
#include <vector>

namespace basalt::models::qwen4exp::serve {

int Engine::mtp_store_for_slot(int b) const {
    return prompt_store(batch_spec, b, mtp.main_store());
}

// Slot b holds cells for `positions` on every stage before a prompt read writes them.
bool Engine::read_back(int b, int64_t positions, std::string& e) {
    kv_short = false;
    if (!slot_kv_usable_all(b, e)) return false;
    if (kv_floor <= 0) return true;
    bool lent = false;
    for (const PfPart& p : pf_parts) lent = lent || !p.lent.empty();
    return read_backed(positions, lent,
        [&](int64_t want) {
            for (size_t k = 0; k <= stages.size(); ++k) {
                const basalt::core::SessionState& u = stage_state(k, b);
                if (basalt::core::session_kv_cells(u) < cells_needed(u, want)) return false;
            }
            return true;
        },
        [&] {
            kv_short = false;
            return read_release({}, false, e);
        },
        [&](int64_t want) {
            const basalt::model::Result r = slot_kv_back(b, want);
            if (!r.ok()) {
                kv_short = r.status == basalt::model::Status::Refused;
                e = r.message;
            }
            return r.ok();
        });
}

// Positions [r.pos, r.pos + r.n_tokens) of the slot's prompt.  `r.tokens - r.pos` is the prompt from its first token (the
// engine reads parts of one vector).  0: read; else an error in `e` (or a stop the caller found).
int64_t Engine::slot_read(int b, const basalt::model::PrefillRequest& r, std::string& e, Session* self) {
    loop_short = false;   // (this read's looped allocations: a refusal ends only the request, not the engine)
    loop_short_why.clear();
    if (!slot_wake(b, e)) return 1;
    solo_leave(e);
    // tensor mode: both ranks' open commits land before the read binds the slot on either card
    if (tp.active && (!pipe_land(e) || !commit_settle(e) || !ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)))) return 1;
    // claim the slot before anything the read can touch: the serving round reclaims the kept regions only while no read
    // is open, and a failure on the way down rolls the claim back (the Guard leaves it to read_finish on success)
    const bool claimed = reading_claims.claim(b);
    ReadingClaims::Guard claim_guard{reading_claims, b, claimed};
    if (!finish_loan_return(true, e)) return 1;   // the new read may reuse the same slots
    if (const auto pr = privatize_slot(b, r.pos); !pr.ok()) {
        e = pr.message;
        return pr.status == basalt::model::Status::Refused ? 2 : 1;
    }
    if (!read_back(b, read_positions(r.pos, r.n_tokens, r.total_tokens), e)) return kv_short ? 2 : 1;
    if (const cudaError_t pending = cudaGetLastError(); pending != cudaSuccess)
        basalt::log::warn("basalt serve", "a CUDA error was pending before slot %d's read: %s", b, cudaGetErrorString(pending));
    if (!shared_write(b, r.pos, r.pos + r.n_tokens, e)) return 1;
    basalt::core::SessionState& slot = slot_state(b);
    basalt::core::SessionState& view = rview(b);
    (void) cudaGetLastError();   // a non-sticky error an earlier call left (the encoder's) is its own, not this read's
    const int32_t* ids32 = r.tokens - r.pos;
    const int64_t last = r.pos + r.total_tokens;   // the prompt's last token: its first window feeds it
    apply_pending(true);
    if (!xq_drain()) { e = "an adaptive refill failed"; return 1; }
    // The residency invariant, log-only and one host pass per chunk (a split read re-enters slot_read per chunk):
    // every entry is home (a slot below its card's live count) or kNotResident, each side's rows checked against
    // its own card's live count (host_res is one table; a side holds rows [lb, le) x n_expert).  Below
    // apply_pending/xq_drain: pending adaptive swaps publish into host_res, and the check must see what they
    // write.  One summary line, not one per entry.
    size_t bad = 0, first_bad = 0;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        const int64_t live = sd.cache->slots();
        for (size_t i = (size_t) (sd.lb * g.n_expert), hi = std::min<size_t>((size_t) (sd.le * g.n_expert), host_res.size()); i < hi; ++i)
            if (host_res[i] != basalt::core::kNotResident && host_res[i] >= live) {
                if (bad == 0) first_bad = i;
                ++bad;
            }
    }
    if (bad > 0)
        basalt::log::warn("basalt serve", "residency: %zu entries at or past their side's live count, first is entry %zu (%d)",
                          bad, first_bad, (int) host_res[first_bad]);
    res_audit("pre-read");
    const bool has_mixed_images = r.images != nullptr && r.n_images > 0;
    if (has_mixed_images && mrope_host.empty()) {
        e = "qwen4exp: started without --vision";
        return 1;
    }
    std::vector<VisImg> prev_imgs;
    bool prev_rows = false;
    bool restore_vis = false;
    if (!mrope_host.empty()) {   // a read from an earlier position drops the pictures at or past it
        std::vector<VisImg> imgs = vis_slot[(size_t) b].imgs;
        const size_t had = imgs.size();
        imgs.erase(std::remove_if(imgs.begin(), imgs.end(), [&](const VisImg& im) {
            return im.start >= r.pos && !(embedding_read_ && im.start == r.pos);
        }), imgs.end());
        if (has_mixed_images) {
            prev_imgs = imgs;
            prev_rows = vis_slot[(size_t) b].range != 0;
            if ((int64_t) imgs.size() + r.n_images > kVisMaxImages) {
                e = "the conversation holds " + std::to_string(kVisMaxImages) + " pictures already";
                return 2;
            }
            for (int k = 0; k < r.n_images; ++k) {
                const basalt::model::PrefillImageSpan& spn = r.images[k];
                if (spn.n_rows <= 0) continue;
                if (spn.pos < r.pos || spn.pos + spn.n_rows > r.pos + r.n_tokens || spn.pos + spn.n_rows > o.max_context) {
                    e = "qwen4exp: the picture passes the context";
                    return 1;
                }
                imgs.push_back({(int32_t) spn.pos, spn.n_rows, spn.grid.nx, spn.grid.ny});
            }
            if (!vis_set(b, std::move(imgs), true, e)) return 2;
            restore_vis = true;
        } else if (imgs.size() != had && !vis_set(b, std::move(imgs), vis_slot[(size_t) b].range != 0, e)) {
            return 2;
        }
    }
    bool committed = false;
    struct VisRollback {
        Engine& eng;
        int slot;
        bool& active;
        bool& done;
        std::vector<VisImg>& imgs;
        bool rows;
        std::string& err;
        ~VisRollback() {
            if (active && !done) {
                std::string restore_error;
                if (!eng.vis_set(slot, std::move(imgs), rows, restore_error))
                    err += "; restoring image state failed: " + restore_error;
            }
        }
    } vis_rollback{*this, b, restore_vis, committed, prev_imgs, prev_rows, e};
    if (has_mixed_images) {
        const int64_t need_rows = r.pos + r.n_tokens;
        if ((int64_t) row_ptr.size() < need_rows) row_ptr.resize((size_t) need_rows, nullptr);
        for (int k = 0; k < r.n_images; ++k) {
            const basalt::model::PrefillImageSpan& spn = r.images[k];
            for (int j = 0; j < spn.n_rows; ++j)
                row_ptr[(size_t) (spn.pos + j)] = spn.rows + (size_t) j * (size_t) g.n_embd;
        }
        sp.embd_rows = row_ptr.data();
    }
    struct MixedRowsGuard {
        Engine& eng;
        const basalt::model::PrefillRequest& req;
        bool active;
        ~MixedRowsGuard() {
            if (!active) return;
            for (int k = 0; k < req.n_images; ++k) {
                const basalt::model::PrefillImageSpan& spn = req.images[k];
                for (int j = 0; j < spn.n_rows; ++j)
                    eng.row_ptr[(size_t) (spn.pos + j)] = nullptr;
            }
            eng.sp.embd_rows = nullptr;
        }
    } mixed_rows_guard{*this, r, has_mixed_images};
    const bool own_table = vis_rope_offset(b) != 0;
    if (mtp_on) mtp.set_rope_offset(mtp.main_store(), vis_rope_offset(b));   // prompt-path rows use the main store. vis_set sets the slot store's offset
    if (mtp_on) mtp.set_rope_profile(mtp.main_store(), stage_state(0, b).rope_prof);
    make_view(view, b);
    sp.set_adapter(adapter_of(b));
    for (auto& st : stages) st->sp.set_adapter(adapter_of(b));
    for (auto& st : pstages) st->sp.set_adapter(adapter_of(b));
    sp.set_session(view);   // (it waits for the last read's warm-up of the PLE rows: the tokens below may go)
    sp.set_ucen(slot.ucen);
    sp.set_lora(slot.lora, slot.lora_w.w.data());
    sp.set_decision_moe(r.whole, r.cards);   // a decision's read: MoE bits that do not follow the run's size (cleared with the stage bindings below)
    const bool undrafted = r.whole && !dm_on;   // ... and none of its rows for the block drafter, whose ring then ends before them (Dflash2Held); DMTP's has no such mark
    sp.set_undrafted(undrafted);
    if (tp.active) {
        make_tp_view(tp_rviews[(size_t) b], b);
        tp.sp.set_session(tp_rviews[(size_t) b]);
    }
    // A layer split's later stages read into the slot's own state on their cards too, not their solo session. The
    // binding ends with this part (on every exit, cancellation included): the stages' Prefill holds its solo session
    // between parts, as the verifier resumes the slot.
    struct RestoreStageSessions {
        decltype(stages)& chain;
        Engine& rt;
        size_t bound = 0;
        ~RestoreStageSessions() {
            rt.sp.set_decision_moe(false);
            rt.sp.set_undrafted(false);
            while (bound > 0) {
                auto& st = *chain[--bound];
                st.sp.set_decision_moe(false);
                st.sp.set_undrafted(false);
                st.sp.set_session(st.ss);
                st.sp.set_ucen(st.ss.ucen);
                st.sp.set_lora(st.ss.lora, st.ss.lora_w.w.data());
            }
        }
    } restore{stages, *this};
    for (size_t k = 0; k < stages.size() && !bslot_ss.empty(); ++k) {
        make_view(sviews[k][(size_t) b], b, k + 1);
        ++restore.bound;
        stages[k]->sp.set_session(sviews[k][(size_t) b]);
        stages[k]->sp.set_ucen(sviews[k][(size_t) b].ucen);
        stages[k]->sp.set_lora(sviews[k][(size_t) b].lora, sviews[k][(size_t) b].lora_w.w.data());
        stages[k]->sp.set_decision_moe(r.whole, r.cards);
        stages[k]->sp.set_undrafted(undrafted);
    }
    // further sequences in this pass (a decision batch): one token array, and the prompt paths' tables; cleared on every exit
    std::vector<int64_t> multi_tok;
    struct ClearSegments {
        Engine* e;
        ~ClearSegments() {
            if (e == nullptr) return;
            e->sp.set_segments({}, {});
            for (auto& st : e->stages) st->sp.set_segments({}, {});
        }
    } clear_segments{r.extra.empty() ? nullptr : this};
    if (!r.extra.empty() && !multi_read_setup(b, r, multi_tok, e)) return 1;
    struct ClearTaps {
        Engine* e;
        ~ClearTaps() {
            if (e == nullptr) return;
            e->sp.set_state_taps({});
            for (auto& st : e->pstages) st->sp.set_state_taps({});
        }
    } clear_taps{r.taps.empty() ? nullptr : this};
    if (!r.taps.empty() && !set_read_taps(b, r, e)) return 1;
    read_ids_.resize((size_t) last + 1);
    for (size_t i = 0; i < read_ids_.size(); ++i) read_ids_[i] = ids32[i];
    const int64_t* ids = read_ids_.data();
    if (mtp_on) {
        mtp.set_ple_session(&view);
        if (batch_spec && !mtp.use_store(b, e)) return 1;
        const bool mtp_first = claimed;   // the slot's first admission is this read's part
        if (mtp_first) {   // the request's first part: the drafter's row subset learns the prompt
            mtp.set_prompt_len(last + 1);
            mtp.begin_request(ids, last + 1);
        }
    }
    if (df_on && claimed && !r.whole) dflash2.note_prompt(ids32, last + 1);   // its words the draft list lacks
    if (dm_on && claimed) dmtp.note_prompt(ids32, last + 1);
    if (!df_rings(b, e)) return 1;
    df_read_sess = b;
    if (df_on) dflash2.rewind_to(b, r.pos);
    sp.should_stop = [&] { return r.stop && r.stop(); };
    sp.set_ple_warm(ids, r.pos, r.pos + r.n_tokens, last);
    struct Others {
        std::atomic<bool>& f;
        ~Others() { f = false; }
    } others{read_others_};
    read_others_ = r.others;
    // a short part (the new message of a chat that continues from a checkpoint, the assistant header) goes through the verify
    // windows, S tokens at a time: the batched path has a high fixed cost per run however few tokens it has, and lends slots it must
    // refill after. A part with picture rows needs the batched path, and so does one read while other slots decode in batch windows.
    const bool window = r.extra.empty() && r.taps.empty() && self != nullptr && !r.whole && !has_mixed_images && r.n_tokens <= o.short_read &&
                        read_windows_ok(r.pos, r.pos + r.n_tokens);
    if (!mrope_host.empty() && vis_slot[(size_t) b].range != 0 &&
        !vis_ensure(b, r.pos + r.n_tokens, window, e)) {
        sp.should_stop = nullptr;
        return 1;
    }
    bool refused = false;   // a window was refused before it ran: the slot holds what it held
    const auto read_window = [&] {
        // The last batched part is done: hand its loan back before these forced verifier windows. The
        // CPU-backed path can use the cache a batch at a time as the returned slots become resident.
        // The prompt's routes stay with the read for its usage seed, so this return goes in profile order.
        PromptRead back(*this, nullptr, nullptr, 0, b);
        if (!back.finish({}, e)) return false;
        self->count_prompt_windows(true, r.n_tokens);
        const basalt::model::Result res = read_windows(*self, ids, r.pos, r.pos + r.n_tokens, r);
        self->count_prompt_windows(false, res.ok() ? r.n_tokens : 0);
        refused = res.status == basalt::model::Status::Refused;
        if (!res.ok()) e = res.message;
        return res.ok();
    };
    const auto read_prompt = [&] {
        const CopiesRead copies(*this, r.copies && !r.whole, b);
        PromptRead rd(*this, &view, ids, last, b, slot_looped(b) ? b : -1);
        loan_part_complete_ = false;
        if (!multi_tok.empty()) {   // several sequences: one run, each slot's history is its own after it
            int64_t end = r.pos + r.n_tokens;
            for (const basalt::model::PrefillSegment& x : r.extra) end = std::max(end, x.pos + x.n_tokens);
            const auto draft_rows = [&](const float* rows, int64_t, int64_t, std::string& ce) {   // each chat's, into its own store
                int64_t row0 = 0;
                const auto write = [&](int s, const int32_t* tokens, int64_t n, int64_t pos, int64_t s_last) {
                    const float* const at = rows + (size_t) row0 * (size_t) (g.hc * g.n_embd);
                    row0 += n;
                    return s_last < 0 || prompt_draft_kv_write(sp, mtp, mtp_store_for_slot(s), mtp.prompt_first_needed(s_last + 1), at, tokens + 1, n, pos, ce,
                                                              vis_sel_off_, [&](int32_t off) { vis_table_shift(off); });
                };
                if (!write(b, r.tokens, r.n_tokens, r.pos, last)) return false;
                for (const basalt::model::PrefillSegment& x : r.extra)
                    if (!write(x.slot, x.tokens, x.n_tokens, x.pos, x.last)) return false;
                return true;
            };
            decltype(sp.on_chunk) on_rows;
            if (mtp_on && stages.empty()) on_rows = draft_rows;
            const bool many = rd.read_many(multi_tok.data(), (int64_t) multi_tok.size(), r.pos, end, e, on_rows);
            loan_part_complete_ = many;
            if (many && r.progress) r.progress(r.n_tokens);
            slot.ple_prev[0] = view.ple_prev[0];
            slot.ple_prev[1] = view.ple_prev[1];
            slot.ple_token = view.ple_token;
            for (const basalt::model::PrefillSegment& x : r.extra) {
                basalt::core::SessionState& xs = slot_state(x.slot);
                const basalt::core::SessionState& xv = rviews[(size_t) x.slot];
                xs.ple_prev[0] = xv.ple_prev[0];
                xs.ple_prev[1] = xv.ple_prev[1];
                xs.ple_token = xv.ple_token;
            }
            return many;
        }
        const bool ok = rd.read(r.pos, r.pos + r.n_tokens, [&](int64_t done) { if (r.progress) r.progress((int) (done - r.pos)); }, e);
        loan_part_complete_ = ok;
        for (const basalt::model::PrefillTap& t : r.taps) running_head(b, t.pos, ids32 + t.pos - 2, t.out);
        // the read advanced the PLE hash's token window on the view: it is the slot's
        slot.ple_prev[0] = view.ple_prev[0];
        slot.ple_prev[1] = view.ple_prev[1];
        slot.ple_token = view.ple_token;
        if (tp.active) {
            basalt::core::SessionState& tp_slot = tp_slot_state(b);
            const basalt::core::SessionState& tp_view = tp_rviews[(size_t) b];
            tp_slot.ple_prev[0] = tp_view.ple_prev[0];
            tp_slot.ple_prev[1] = tp_view.ple_prev[1];
            tp_slot.ple_token = tp_view.ple_token;
        }
        return ok;
    };
    const bool ok = slot_read_with_mrope(window, own_table, [&](bool select) {
        if (select) vis_select(b); else vis_unselect();
    }, read_window, read_prompt);
    sp.should_stop = nullptr;
    committed = ok;
    claim_guard.set_keep(ok);   // a completed read's claim stays for read_finish; a failed read rolls it back
    if (ok) return 0;
    if (loop_short) {   // the loop's device memory was refused: the request ends with the reason, the engine serves on
        if (e.empty()) e = loop_short_why;
        return 2;
    }
    return slot_read_answer(ok, refused);
}

// the rows a read of this prompt gathers, fetched now: a decision prompt arrives while the engine runs another request, and its
// own first chunk would otherwise wait for the SSD reads right after layer 0.  Tokens 0 and 1 hash with the session's start
// context and are left to the read.
void Engine::warm_prompt(const int32_t* ids, int64_t n) {
    if (!ss.ple.ready() || ss.ple.table == nullptr || n <= 2) return;
    constexpr int64_t kSlice = 2048;   // tokens per request, as the later parts' warm-up does
    const int64_t cap = (int64_t) (ss.ple.table->cache_rows() / (2 * basalt::kernels::PLE_N_HEADS));
    const int64_t to = std::min(n, 2 + cap);
    std::vector<uint32_t> rows;
    std::string err;
    for (int64_t a = 2; a < to; a += kSlice) {
        const int64_t b = std::min(a + kSlice, to);
        rows.resize((size_t) (b - a) * basalt::kernels::PLE_N_HEADS);
        for (int64_t i = a; i < b; ++i) {
            const int32_t prev[2] = {ids[i - 2], ids[i - 1]};
            basalt::kernels::ngram_rows(ids + i, prev, 1, ss.ple.consts, rows.data() + (size_t) (i - a) * basalt::kernels::PLE_N_HEADS);
        }
        if (!ss.ple.table->warm_rows(rows.data(), (size_t) (b - a), err)) return;   // only a warm-up: the read fetches what is missing
    }
}

// the rows of the request and of `r.extra`, one sequence after the other, each read into its own slot: every sequence's session on
// every stage, the layout of the rows and their tokens, handed to the prompt paths.  What the caller has made ready for each
// extra slot as for the first: its state at `pos` (zeroed here at 0; its KV cells' host pages are made writable here), a
// free slot of the same profile.  Not for pictures, not on an engine without slot sessions.
bool Engine::multi_read_setup(int b, const basalt::model::PrefillRequest& r, std::vector<int64_t>& tok, std::string& e) {
    if (bslot_ss.empty()) { e = "several sequences in one read: the engine has no slot sessions"; return false; }
    std::string why;
    if (!sp.segments_ok(why)) { e = "several sequences in one read: " + why; return false; }
    for (auto& st : stages)
        if (!st->sp.segments_ok(why)) { e = "several sequences in one read (a later stage): " + why; return false; }
    std::vector<basalt::model::RowSegment> rows;
    std::vector<int> slots{b};
    const auto add = [&](int slot, const int32_t* t, int n, int64_t pos) {
        basalt::model::RowSegment g;
        g.row0 = (int64_t) tok.size();
        g.n = n;
        g.pos = pos;
        g.prev[0] = slot_state(slot).ple_prev[0];
        g.prev[1] = slot_state(slot).ple_prev[1];
        rows.push_back(g);
        for (int i = 0; i < n; ++i) tok.push_back((int64_t) t[i]);
    };
    add(b, r.tokens, r.n_tokens, r.pos);
    for (const basalt::model::PrefillSegment& x : r.extra) {
        if (x.slot < 0 || (size_t) x.slot >= rviews.size() || x.tokens == nullptr || x.n_tokens <= 0 || x.pos < 0 ||
            std::find(slots.begin(), slots.end(), x.slot) != slots.end()) {
            e = "several sequences in one read: a segment names a slot twice, no slot, or no tokens";
            return false;
        }
        if (vis_rope_offset(x.slot) != 0 || slot_looped(x.slot)) { e = "several sequences in one read: a slot with pictures or a loop seat"; return false; }
        if (!slot_wake(x.slot, e)) return false;   // (a lent slot backs again before it is read into)
        // (a new sequence's state, else its own K/V pages, as Session::prefill_chunk and slot_read do for the first)
        if (const basalt::model::Result pr = x.pos == 0 ? zero_slot(x.slot, x.n_tokens) : privatize_slot(x.slot, x.pos); !pr.ok()) { e = pr.message; return false; }
        if (const basalt::model::Result br = ensure_slot_backed(x.slot, x.pos + x.n_tokens); !br.ok()) { e = br.message; return false; }
        if (!shared_write(x.slot, x.pos, x.pos + x.n_tokens, e)) return false;
        make_view(rviews[(size_t) x.slot], x.slot);
        slots.push_back(x.slot);
        add(x.slot, x.tokens, x.n_tokens, x.pos);
    }
    std::vector<basalt::core::SessionState*> own;
    for (const int s : slots) own.push_back(&rviews[(size_t) s]);
    sp.set_segments(rows, own);
    for (size_t k = 0; k < stages.size(); ++k) {
        std::vector<basalt::core::SessionState*> on_stage;
        for (const int s : slots) {
            if (s != b) make_view(sviews[k][(size_t) s], s, k + 1);
            on_stage.push_back(&sviews[k][(size_t) s]);
        }
        stages[k]->sp.set_segments(rows, on_stage);
    }
    for (const int s : slots) shared_counts_ |= uint64_t{1} << s;
    return true;
}

bool Engine::read_windows_ok(int64_t a, int64_t b) const {
    if (sp.embd_rows != nullptr)
        for (int64_t i = a; i < b; ++i)
            if (sp.embd_rows[i] != nullptr) return false;
    return true;
}

// tokens [a, b) of the slot through its session's windows (solo when it runs alone, else one-segment batch windows: no loan
// of the cache and no stall of a window's worth of other slots): every token is committed and the picks are discarded, then the
// draft layer takes the windows' residuals
basalt::model::Result Engine::read_windows(Session& self, const int64_t* ids, int64_t a, int64_t b, const basalt::model::PrefillRequest& r) {
    using basalt::model::Status;
    std::string e;
    // without a drafter S is 1, so a read alone would take one token a window: it takes the solo windows' full width, whose
    // graphs warm_graphs captured. A row's bits do not depend on its window's width.
    int W = mtp_on || df_on || read_others_ ? S : std::max(S, ver.solo_max_t());
    if (W > basalt::kernels::kSegMaxT && !solo())
        W = solo_enter(self.slot(), a) ? ver.solo_max_t(rview(self.slot())) : basalt::kernels::kSegMaxT;
    std::vector<int32_t> win((size_t) W), nxt((size_t) W);
    for (int64_t q = a; q < b;) {
        if (r.stop && r.stop()) return {Status::Error, "cancelled"};
        const int T = (int) std::min<int64_t>(W, b - q);
        for (int t = 0; t < T; ++t) {
            win[(size_t) t] = (int32_t) ids[q + t];
            nxt[(size_t) t] = (int32_t) ids[q + t + 1];
        }
        int32_t pick = 0;
        basalt::model::DecodeRequest d;
        d.tokens = win.data();
        d.n_tokens = T;
        d.pos = q;
        d.next_token = &pick;
        drive.d.prompt = true;   // the pool's tuning counts decode windows only
        const basalt::model::Result res = prompt_window<basalt::model::ModelSession>(self, d, r.copies);
        drive.d.prompt = false;
        if (!res.ok()) return res;
        if (!commit_settle(e)) return {Status::Error, e};
        if (mtp_on) {
            // The slot owns its draft K/V even when its short read runs alone. Only a batch window switches the PLE session.
            const bool own = !self.solo_now();
            if (own) mtp.set_ple_session(bslot_ss[0][(size_t) self.slot()].get());
            const bool ok = mtp.prefill_store(mtp_store_for_slot(self.slot()), ver.final_R_all(), nxt.data(), T, q, e,
                                              batch_spec ? 0 : mtp.first_needed());
            if (own) mtp.set_ple_session(&rview(self.slot()));
            if (!ok) return {Status::Error, e};
        }
        q += T;
        if (r.progress) r.progress((int) (q - a));
    }
    if (!ver.wait_commit(e)) return {Status::Error, e};
    return {};
}

bool Engine::read_finish(int b, std::vector<uint32_t>& hist, int64_t& hist_tokens, std::string& e) {
    reading_claims.finish(b);
    sp.set_ple_warm(nullptr, 0, 0, 0);
    if (!drive.d.usage.empty() && stages.empty() && !sp.route_hist_take(hist, hist_tokens)) hist.clear();
    return read_release(hist, true, e);
}

// Between two chunks of a read with other slots' windows between them: the chunk's loan goes back and the prompt path lets go
// of the slot's view, as at the read's end, but the read stays open: the next chunk's slot_read takes the view again, the
// drafters keep the prompt they learned at its first part, and the read keeps its buffers of its own for that chunk.
bool Engine::read_pause(std::string& e) {
    sp.set_ple_warm(nullptr, 0, 0, 0);
    return read_release({}, false, e);
}

bool Engine::read_release(const std::vector<uint32_t>& hist, bool release_own, std::string& e) {
    PromptRead rd(*this, nullptr, nullptr, 0, -1);
    const bool ok = rd.finish(hist, e, release_own);
    // A failed serving read already ends the engine through the error path; this check is the loan-return path's
    // own: a failed loan return with a device error still latched after every card's sync ends the engine too
    // (the first chunk's checkpoint exits the same way, run.cpp) - the context is poisoned and the server
    // restarts it on the next request.  A clean sync leaves the ordinary failure to its caller.
    // cudaDeviceSynchronize covers the current device only: each stage card is synchronised under its own
    // device, and CUDA0 - a -1 part's card, not a stage - is made current and synchronised too (the thread may
    // sit on a stage's device, kv_drain's note), so no card a read's parts can run on is missed.
    if (!ok) {
        cudaError_t dev = cudaDeviceSynchronize();
        const basalt::core::OnDevice on_home(home_dev());
        if (dev == cudaSuccess) dev = cudaDeviceSynchronize();
        for (auto& st : stages) {
            if (dev != cudaSuccess) break;
            const basalt::core::OnDevice on(st->dev);
            dev = cudaDeviceSynchronize();
        }
        if (dev != cudaSuccess) {
            basalt::log::error("basalt serve", "the loan return failed (%s) and the sync surfaces a device error: %s",
                               e.c_str(), cudaGetErrorString(dev));
            basalt::core::end_engine(1);
        }
    }
    sp.set_session(ss);
    if (tp.active) tp.sp.set_session(tp.ss);
    for (auto& st : stages) st->sp.set_session(st->ss);
    if (mtp_on) mtp.set_ple_session(&ss);
    return ok;
}

}  // namespace basalt::models::qwen4exp::serve

// src/models/qwen4exp/serve/qfn_restore.cpp - what restoring a conversation does to Flash-Next's sessions.
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_request.hpp"

namespace basalt::models::qwen4exp::serve {

bool QfnRequest::slot_prefix_compatible(int slot, int64_t tokens) const {
    // An active slot only publishes ordinary checkpoints below its live
    // boundary. The opt-in path may also ask for that exact live extent.
    if (tokens > 0 && runtime_.mtp_on && basalt::core::exp_flag("active_peer_text_prefix") != 0) {
        const auto& donor = runtime_.bs[(size_t) slot];
        if (donor.active && (int64_t) donor.ids.size() == tokens &&
            (!runtime_.batch_spec || !runtime_.mtp.active_prefix_store_ready(slot, runtime_.mtp.main_store(), tokens)))
            return false;
    }
    if (!runtime_.shared_pages) return true;
    const auto& sequence = *runtime_.shared_sequences[(size_t) slot];
    if (sequence.adapter != request_adapter() || sequence.rope_context != basalt::kernels::rope_context())
        return false;
    if (tokens <= 0) return true;
    const int64_t page = basalt::kernels::qsa_real_shapes().page_size;
    return basalt::core::SharedKvTable::covers_prefix(sequence.lease, sequence.stages,
                                                     static_cast<uint32_t>((tokens + page - 1) / page));
}

bool QfnRequest::cvec_wanted() const { return basalt::kernels::cvec().loaded() ? req_cvec != 0 : true; }
void QfnRequest::set_cvec() { if (basalt::kernels::cvec().loaded()) basalt::kernels::cvec_set_enabled(want_cvec); }
void QfnRequest::select_view() { rview = &(runtime_.rviews[(size_t) std::max(slot_b, 0)]); }
bool QfnRequest::slot_draft_in(int slot) {
    if (runtime_.batch_spec && !runtime_.mtp.copy_store(slot, runtime_.mtp.main_store(), (int64_t) runtime_.live.size(), runtime_.err)) {
        runtime_.err.clear();
        return false;
    }
    return true;
}
void QfnRequest::drop_stale_reuse() { runtime_.conversations->drop_reuse_unless(runtime_.rsp); }
bool QfnRequest::release_room() { return runtime_.kv_release(*runtime_.rsp, n + runtime_.kKvGrowCells, runtime_.err); }
bool QfnRequest::checkpoint_mount(const ConvCheckpoint& c) {
    if (!checkpoint_restore(c, *runtime_.rsp, runtime_.g) || c.stage_parts.size() != runtime_.stages.size()) return false;
    for (size_t i = 0; i < runtime_.stages.size(); ++i) {
        const basalt::core::OnDevice on(runtime_.stages[i]->dev);
        if (!checkpoint_restore(c.stage_parts[i], runtime_.stages[i]->ss, runtime_.g)) return false;
    }
    return true;
}

bool QfnRequest::restore_begin() {
    // the last request's final commit may still be running on the verifier's stream (set_commit_async):
    // everything below reads, restores or zeroes the session from other streams and the host (the end of the
    // last request waited already; this covers a request that ended on an error path)
    if ((runtime_.thinking_ver && !runtime_.thinking_ver->wait_commit(runtime_.err)) ||
        !runtime_.ver.wait_commit(runtime_.err)) {
        return false;
    }
    const double min_gain = basalt::core::exp_flag("active_peer_seal_min_gain");
    if (min_gain > 0.0 && basalt::core::exp_flag("active_peer_text_prefix") != 0 &&
        runtime_.admit_slot > 0 && runtime_.batch_spec && runtime_.shared_pages &&
        !runtime_.pipelined() && runtime_.req_imgs.empty() && runtime_.mrope_identity &&
        (size_t) runtime_.admit_slot < runtime_.bs.size() &&
        !runtime_.bs[(size_t) runtime_.admit_slot].cached &&
        runtime_.bs[(size_t) runtime_.admit_slot].ids.empty() &&
        std::count_if(runtime_.bs.begin(), runtime_.bs.end(),
                      [](const auto& slot) { return slot.active; }) == 1 &&
        !basalt::program::serve::scripted_batch_seen.load(std::memory_order_relaxed)) {
        const auto input_pending = [&] {
            std::lock_guard lock(runtime_.in_mu);
            return runtime_.in_eof || !runtime_.in_lines.empty() || runtime_.stop_req.load();
        };
        const auto eligible = [&](int slot) {
            const auto& donor = runtime_.bs[(size_t) slot];
            const int64_t p = donor.p;
            return donor.active && !donor.stop && !donor.partial && donor.short_prompt.empty() &&
                   donor.imgs.empty() && runtime_.shared_sequences[(size_t) slot] &&
                   runtime_.shared_sequences[(size_t) slot]->image_rope.empty() &&
                   p >= 32768 && p < n && n - p <= 4096 &&
                   (int64_t) donor.ids.size() == p && donor.cvec == want_cvec &&
                   ids32[(size_t) p] == donor.x && slot_prefix_compatible(slot) &&
                   starts_with(donor.ids, donor.imgs) &&
                   (runtime_.kv_floor <= 0 ||
                    basalt::core::session_kv_cells(*runtime_.bslot_ss[0][(size_t) slot]) >=
                        p + 2 * basalt::kernels::kVerifyMaxT + 64);
        };
        for (int b = 1; b < (int) runtime_.bs.size() && !input_pending(); ++b) {
            if (b == runtime_.admit_slot || !eligible(b)) continue;
            const auto& donor = runtime_.bs[(size_t) b];
            int64_t checkpoint = 0;
            for (const auto& c : donor.checks)
                if (starts_with(c.ids, c.imgs)) checkpoint = std::max(checkpoint, (int64_t) c.ids.size());
            const int64_t gap = runtime_.mtp.active_prefix_seal_gap(b, donor.p);
            if (gap <= 0 || gap > 16 || (double) (donor.p - checkpoint) < min_gain) continue;
            const int64_t original = donor.p;
            for (int window = 0; window < 8 && !input_pending() && eligible(b); ++window) {
                const int64_t held = runtime_.bs[(size_t) b].p;
                if (runtime_.mtp.active_prefix_store_ready(b, runtime_.mtp.main_store(), held)) break;
                if (!runtime_.batch_step(false, b)) return false;
                if (runtime_.bs[(size_t) b].p <= held) break;
            }
            if (basalt::core::exp_flag("cache_tier_trace") != 0)
                basalt::log::info("basalt cache", "active seal slot=%d old=%lld new=%lld original_gap=%lld",
                                  b, (long long) original, (long long) runtime_.bs[(size_t) b].p, (long long) gap);
            break;
        }
    }
    if (!runtime_.drive.d.usage.empty()) runtime_.sp.route_hist_reset();   // counts this request's prompt rows for the usage seed
    return true;
}

void QfnRequest::slot_draft_out() {
        // this request drafts on the main sequence: the solo conversation's draft K/V waits in slot 0's store (the
        // solo session's) until the request ends, unless that store holds slot 0's own cached conversation
        if (runtime_.batch_spec && !runtime_.solo_draft_in0 && runtime_.live_ok && !runtime_.live.empty() &&
            !runtime_.bs[0].cached) {
            if (runtime_.mtp.copy_store(runtime_.mtp.main_store(), 0, (int64_t) runtime_.live.size(), runtime_.err))
                runtime_.solo_draft_in0 = true;
            runtime_.err.clear();
        }
}

Flow QfnRequest::slot_bind() {
        runtime_.make_view((*rview), slot_b);
        runtime_.rsp = &(*rview);
        if (solo_req && !runtime_.ver.bind_session(&(*rview), runtime_.err)) {
            std::printf("ERR %s\n", runtime_.err.c_str());
            return Flow::error;
        }
        runtime_.sp.set_session((*rview));
        if (runtime_.mtp_on) runtime_.mtp.set_ple_session(&(*rview));
    return Flow::proceed;
}

void QfnRequest::validate_incoming() {
    if (incoming && runtime_.shared_pages && runtime_.stages.empty() && !in_live &&
        in_tokens > 0 && in_tokens < (int64_t) incoming->live.ids.size()) {
        const auto& target = *runtime_.rsp;
        const int64_t page_size = basalt::kernels::qsa_real_shapes().page_size;
        const size_t required = (incoming->live.ids.size() + page_size - 1) / page_size;
        const size_t prefix = (in_tokens + page_size - 1) / page_size;
        bool short_mapping = false, prefix_covered = true;
        for (int64_t i = 0; i < target.qsa_alloc; ++i) {
            const auto& state = target.qsa_states[target.qsa_ord0 + i];
            if (!state.host.fp16_host_pages) continue;
            short_mapping |= state.host_page_count < required;
            prefix_covered &= state.host_page_ids && state.host_page_count >= prefix;
        }
        // Keep the admitted request lease. Only the checkpoint prefix is
        // needed, even if a longer parked branch supplied its running state.
        if (short_mapping && prefix_covered) {
            if (!basalt::core::conversation_snapshot_trim_to_checkpoint(
                    *incoming, target, runtime_.g, runtime_.mtp_kv, in_tokens, runtime_.err)) {
                basalt::log::warn("basalt serve", "conversation cache: cannot trim snapshot to shared prefix (%s)",
                                  runtime_.err.c_str());
                incoming.reset();
                runtime_.err.clear();
            } else {
                basalt::log::info("basalt serve", "conversation cache: trimmed parked snapshot to %lld shared KV tokens",
                                  (long long) in_tokens);
            }
        }
    }
    // Reject the entire image before parking/overwriting the outgoing
    // state. Invalid entries can safely fall back to its existing prefix.
    if (incoming && incoming->stage_images.size() != runtime_.stages.size()) {
        basalt::log::info("basalt serve", "conversation cache: discard snapshot (stage count)");
        incoming.reset();
    }
    if (incoming) for (size_t i = 0; i < runtime_.stages.size(); ++i) {
        const basalt::core::OnDevice on(runtime_.stages[i]->dev);
        if (!basalt::core::conversation_snapshot_validate(incoming->stage_images[i], runtime_.stages[i]->ss, runtime_.g,
                nullptr, runtime_.err)) {
            basalt::log::warn("basalt serve", "conversation cache: discard invalid stage snapshot (%s)",
                         runtime_.err.c_str());
            incoming.reset();
            runtime_.err.clear();
            break;
        }
    }
    if (incoming && !basalt::core::conversation_snapshot_validate(*incoming, *runtime_.rsp, runtime_.g,
            runtime_.mtp_kv, runtime_.err)) {
        basalt::log::warn("basalt serve", "conversation cache: discard invalid snapshot (%s)", runtime_.err.c_str());
        incoming.reset();
        runtime_.err.clear();
    }
}

bool QfnRequest::prepare_restore_writes(int64_t first_write, int peer, int64_t peer_tokens) {
    // Image requests and separately staged/held peers keep the existing restore
    // path. An already-aliased destination still has to detach before a write.
    if (peer >= 0 && (!runtime_.req_imgs.empty() || !runtime_.mrope_identity || runtime_.slot_held.b == peer ||
                      !slot_prefix_compatible(peer, peer_tokens)))
        peer = -1;
    return runtime_.prepare_shared_writes(in_slot ? slot_b : 0, first_write, peer, peer_tokens);
}

Flow QfnRequest::make_room() {
    // the elastic KV: every cell this request writes is backed before anything (a restore, a slot's copy, the
    // read) writes it
    // (a restore writes the snapshot's whole live K/V, which can be longer than this prompt)
    kv_need = std::max<int64_t>(n, incoming ? (int64_t) incoming->live.ids.size() : 0);
    runtime_.park_keep = slot_source;   // the conversation this request continues stays where it is
    keep_routed.emplace(runtime_.kv_keep_routed);
    runtime_.kv_keep_routed = runtime_.batch_on();
    runtime_.peer_due.clear();
    runtime_.peer_due_off = runtime_.peer_due_lent_n = 0;
    defer_peer.emplace(runtime_.peer_defer);
    runtime_.peer_defer = !in_slot;
    kv_ok = runtime_.kv_fit(*runtime_.rsp, kv_need + runtime_.kKvGrowCells, runtime_.err, true, kv_need + runtime_.kKvWindowCells);
    if (!kv_ok && runtime_.kv_short) {   // the other sessions' spare cells first
        int64_t given = 0;
        std::string ge;
        if (!runtime_.kv_give_back(in_slot ? (int64_t) solo_book.live.size() : (int64_t) runtime_.live.size(), runtime_.rsp,
                          in_slot ? slot_b : -1, nullptr, given, ge)) {
            runtime_.err = ge;
            runtime_.kv_short = false;
        } else if (given > 0) {
            runtime_.err.clear();
            kv_ok = runtime_.kv_fit(*runtime_.rsp, kv_need + runtime_.kKvGrowCells, runtime_.err, true, kv_need + runtime_.kKvWindowCells);
        }
    }
    // the idle slot this request continues: its conversation waits in RAM and its cells come here, so the two
    // copies never hold VRAM at once
    if (!kv_ok && runtime_.kv_short && slot_source >= 0 && !runtime_.bs[(size_t) slot_source].active &&
        (runtime_.bslot_ss[0][(size_t) slot_source].get() != &runtime_.ss || in_slot) &&
        runtime_.bslot_ss[0][(size_t) slot_source]->gdn_state != runtime_.rsp->gdn_state) {
        basalt::core::SessionState& from = *runtime_.bslot_ss[0][(size_t) slot_source];
        const int64_t had = basalt::core::session_kv_cells(from);
        std::string he;
        if (runtime_.hold_slot(slot_source, slot_ck, he) && runtime_.kv_release(from, 0, he)) {
            runtime_.bs[(size_t) slot_source].cached = false;   // its cells are this request's now
            solo_moved = &from == &runtime_.ss;
            if (solo_moved) runtime_.solo_out = nullptr;
            basalt::log::info("basalt batch", "slot %d's conversation waits in RAM while its %lld KV cells back "
                              "this request", slot_source, (long long) (had - basalt::core::session_kv_cells(from)));
            runtime_.err.clear();
            kv_ok = runtime_.kv_fit(*runtime_.rsp, kv_need + runtime_.kKvGrowCells, runtime_.err, true, kv_need + runtime_.kKvWindowCells);
        } else {
            runtime_.slot_held = SlotHeld{};
            runtime_.err = he;
            runtime_.kv_short = false;
        }
    }
    if (!kv_ok && runtime_.kv_short) {
        // declined: the engine stays up, the solo session and its bookkeeping as they were
        runtime_.slot_held = SlotHeld{};
        basalt::log::warn("basalt serve", "prompt of %lld tokens refused: %s", (long long) n, runtime_.err.c_str());
        std::printf("ERR %s\n", runtime_.err.c_str());
        std::fflush(stdout);
        if (in_slot) {
            if (solo_req && !runtime_.ver.bind_session(&runtime_.ss, runtime_.err)) {
                std::printf("ERR %s\n", runtime_.err.c_str());
                return Flow::error;
            }
            runtime_.rsp = &runtime_.ss;
            runtime_.sp.set_session(runtime_.ss);
            if (runtime_.mtp_on) runtime_.mtp.set_ple_session(&runtime_.ss);
            runtime_.solo_out = nullptr;
            runtime_.live = std::move(solo_book.live);
            runtime_.live_imgs = std::move(solo_book.live_imgs);
            runtime_.live_ok = solo_book.live_ok;
            runtime_.cvec_cached = solo_book.cvec;
            runtime_.checks = std::move(solo_book.checks);
            if (solo_moved) {
                runtime_.live.clear();
                runtime_.live_imgs.clear();
                runtime_.live_ok = false;
                runtime_.checks.clear();
            }
            runtime_.solo_draft_back(!solo_moved);
        }
        runtime_.admit_slot = -1;
        return Flow::next;
    }
    if (!kv_ok) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    return Flow::proceed;
}

Flow QfnRequest::restore_image() {
        // the draft layer's K/V goes to the main sequence, which then holds it as written
        if (runtime_.mtp_on && !runtime_.mtp.use_main(runtime_.err)) {
            std::printf("ERR %s\n", runtime_.err.c_str());
            return Flow::error;
        }
        if (runtime_.mtp_kv && !runtime_.mtp.before_draft_write(0, (int64_t) incoming->live.ids.size(), runtime_.err)) {
            std::printf("ERR %s\n", runtime_.err.c_str());
            return Flow::error;
        }
        // a snapshot that cannot be restored is dropped and the prompt read from the start
        bool restored = basalt::core::conversation_snapshot_restore(*incoming, *runtime_.rsp,
                runtime_.g, runtime_.mtp_kv, runtime_.err) == basalt::core::ConversationRestore::restored;
        if (restored && runtime_.mtp_on) runtime_.mtp.wrote(0, (int64_t) incoming->live.ids.size());
        int failed_stage = -1;
        for (size_t i = 0; restored && i < runtime_.stages.size(); ++i) {   // the later stages' parts
            const basalt::core::OnDevice on(runtime_.stages[i]->dev);
            if (basalt::core::conversation_snapshot_restore(incoming->stage_images[i], runtime_.stages[i]->ss, runtime_.g,
                    nullptr, runtime_.err) !=
                basalt::core::ConversationRestore::restored) {
                restored = false;
                failed_stage = runtime_.stages[i]->dev;
                break;
            }
            if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("ERR stage sync\n"); return Flow::error; }
        }
        if (!restored) {
            basalt::log::warn("basalt serve", "conversation cache: restoring a parked conversation failed%s "
                         "(%s); reading the prompt from the start",
                         failed_stage >= 0 ? (" on CUDA" + std::to_string(failed_stage)).c_str() : "",
                         runtime_.err.c_str());
            (void) cudaGetLastError();
            if (cudaDeviceSynchronize() != cudaSuccess) { std::printf("ERR restore sync\n"); return Flow::error; }
            runtime_.err.clear();
            incoming.reset();
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
        }
    return Flow::proceed;
}

void QfnRequest::adopt_checkpoints() {
        if (runtime_.stages.empty()) {
            runtime_.checks = std::move(incoming->checkpoints);
        } else {   // give each checkpoint back its stage parts (moved, not copied); none if they do not line up
            basalt::core::ConversationCheckpointSplit cs;
            cs.stage0 = std::move(incoming->checkpoints);
            for (auto& si : incoming->stage_images) cs.parts.push_back(std::move(si.checkpoints));
            if (!basalt::core::conversation_checkpoints_merge(std::move(cs), runtime_.checks)) runtime_.checks.clear();
        }
}

void QfnRequest::retain_image() {
        if (!runtime_.ram_prefix_retention_fits(incoming->bytes())) {
            runtime_.conversations->drop_reuse_unless(nullptr);
            return;
        }
        std::vector<std::vector<basalt::core::ConversationKv>> stage_kv;   // every stage's, for its next park
        for (auto& si : incoming->stage_images) stage_kv.push_back(std::move(si.kv));
        runtime_.conversations->retain(std::move(incoming->kv), int64_t(runtime_.live.size()), std::move(stage_kv), runtime_.rsp);
}

bool QfnRequest::session_reset() {
        basalt::core::session_zero(*runtime_.rsp, runtime_.g, nullptr, runtime_.main_cs);
        cudaStreamSynchronize(runtime_.main_stream);
        for (auto& st : runtime_.stages) {
            const basalt::core::OnDevice on(st->dev);
            basalt::core::session_zero(st->ss, runtime_.g, nullptr, (void*) st->stream);
            cudaStreamSynchronize(st->stream);
        }
    return true;
}

void QfnRequest::draft_begin() {
    // KV streaming: the drafter's ring may hold cells past `resume` from a longer turn; the main layers'
    // host copies and slots are always current (every writer writes both), so they need nothing
    if (runtime_.mtp_on) {
        if (resume > 0) runtime_.mtp.kv_restore(resume);
        runtime_.mtp.set_prompt_len(n);
        runtime_.mtp.begin_request(ids.data(), (int64_t) ids.size());
    }
}

void QfnRequest::prompt_parts_reset() {
    runtime_.pp_next_check = resume + runtime_.o.prompt_cache_every;
    {
        std::lock_guard<std::mutex> lk(runtime_.part_mu);
        runtime_.part_at.clear();
        std::fill(runtime_.part_next.begin(), runtime_.part_next.end(), runtime_.pp_next_check);
    }
}

}  // namespace basalt::models::qwen4exp::serve

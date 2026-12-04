// src/program/serve/request_restore.cpp - request restore operations.
#include "request.hpp"
#include "basalt/program/conv_cache.hpp"

namespace basalt::program::serve {

// ---- where this request starts reading: the live session, or a checkpoint, whose tokens and pictures are
// exactly the start of this prompt - at most n - 1 of them, the last token is always the first window
bool Request::starts_with(const std::vector<int32_t>& pre, const std::vector<ImgKey>& pre_imgs) {
    const int64_t L = (int64_t) pre.size();
    if (L < 1 || L > n - 1) return false;
    if (!basalt::core::conversation_ids_equal(pre.data(), pre.size(), ids32.data())) return false;
    return runtime_.imgs_below(runtime_.req_imgs, L) == pre_imgs;
}

Flow Request::restore() {
    runtime_.cur = ids;
    // The conversation cache's keys are int32: one narrow view per request, so a parked entry or a checkpoint
    // is matched by one bulk compare over the slice instead of a per-token scan.
    ids32 = std::vector<int32_t>(ids.begin(), ids.end());
    r0 = Clock::now();
    want_cvec = cvec_wanted();
    if (!restore_begin()) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    // A request for a slot other than 0 reads its prompt in that slot: the request path works on a view of the
    // solo session that carries the slot's state, with the slot's own conversation bookkeeping swapped in
    // for the request (the solo one is put back after it)
    slot_b = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot;
    in_slot = runtime_.slot0_solo() && slot_b > 0;
    solo_req = in_slot && runtime_.solo_slot > 0;   // decoded here, solo-style, on the slot's own state
    select_view();

    solo_moved = false;   // the solo session gave its cells to this request (hold_slot): it holds nothing after
    own_partial = false;
    own_partial_from0 = false;   // the slot holds a read that gave way (BYIELD)
    own_partial_chunk = 0;
    if (in_slot) {
        slot_draft_out();
        solo_book = {std::move(runtime_.live), std::move(runtime_.live_imgs), runtime_.live_ok, runtime_.cvec_cached, std::move(runtime_.checks)};
        runtime_.solo_out = &solo_book;   // idle while this request works in its slot
        BSlot& sb = runtime_.bs[(size_t) slot_b];
        runtime_.live.clear();
        runtime_.live_imgs.clear();
        runtime_.checks.clear();
        runtime_.live_ok = false;
        runtime_.cvec_cached = sb.cvec;
        if (sb.cached && slot_prefix_compatible(slot_b)) {
            runtime_.live = sb.ids;
            runtime_.live_imgs = sb.imgs;
            runtime_.live_ok = runtime_.o.prompt_cache > 0;
            runtime_.checks = std::move(sb.checks);
            if (!slot_draft_in(slot_b)) runtime_.live_ok = false;
            own_partial = sb.partial;
            own_partial_from0 = sb.partial_from0;
            own_partial_chunk = sb.partial_chunk;
        }
        sb.cached = false;
        sb.partial = false;
        sb.checks.clear();
        if (const Flow flow = slot_bind(); flow != Flow::proceed) return flow;
    }
    if (!in_slot) runtime_.solo_draft_back(true);   // when a request in another slot ended before it gave them back
    runtime_.solo_busy = !in_slot;
    // slot 0 is the solo session: what an idle slot 0 holds is the live conversation, in place
    if (runtime_.slot0_solo() && !in_slot && !runtime_.bs.empty() && runtime_.bs[0].cached && !runtime_.bs[0].active &&
        slot_prefix_compatible(0)) {
        BSlot& s0 = runtime_.bs[0];
        runtime_.live = std::move(s0.ids);
        runtime_.live_imgs = std::move(s0.imgs);
        runtime_.live_ok = runtime_.o.prompt_cache > 0;
        runtime_.cvec_cached = s0.cvec;
        for (ConvCheckpoint& c : s0.checks) runtime_.checks.push_back(std::move(c));
        s0.checks.clear();
        s0.cached = false;
        if (!slot_draft_in(0)) runtime_.live_ok = false;   // the draft K/V with it
    }
    resume = 0;
    from_live = false;
    if (runtime_.o.prompt_cache > 0 && want_cvec == runtime_.cvec_cached) {
        if (runtime_.live_ok && starts_with(runtime_.live, runtime_.live_imgs)) { resume = (int64_t) runtime_.live.size(); from_live = true; }
        for (const ConvCheckpoint& c : runtime_.checks)
            if ((int64_t) c.ids.size() > resume && starts_with(c.ids, c.imgs)) {
                resume = (int64_t) c.ids.size();
                from_live = false;
            }
    }
    // --batch: an idle slot that holds the start of this prompt (the conversation it served last) is a
    // source too - its sessions are copied back below, so only the new part is read
    slot_source = -1;
    slot_tokens = 0;
    resumed_from0 = false;   // a prompt read parked in a slot (BYIELD) that had started at token 0
    resumed_chunk = 0;    // its chunk, if it was read beside decoding slots: its first part's plan
    slot_ck = nullptr;   // the slot's checkpoint the prompt continues from (else its end)
    bool peer_from_solo_book = false;
    Clock::time_point active_peer_started{};
    bool active_peer_selected = false;
    // Direct materialization is synchronous and runs on the single scheduler,
    // after the donor's prior accepted window. Never borrow a pipelined tail.
    const bool active_peer_enabled = basalt::core::exp_flag("active_peer_text_prefix") != 0 &&
                                     !runtime_.pipelined() &&
                                     !scripted_batch_seen.load(std::memory_order_relaxed);
    const auto committed_text_tail = [&](const BSlot& peer, int64_t tokens) {
        // Draft KV for the last consumed cell includes the next token x.
        return tokens >= 0 && tokens < n && peer.active && !peer.stop && !peer.partial &&
               peer.short_prompt.empty() && peer.imgs.empty() && peer.p == tokens &&
               (int64_t) peer.ids.size() == tokens && ids32[(size_t) tokens] == peer.x;
    };
    // the slot this request reads into: its own conversation is `live` already
    own_slot = in_slot ? slot_b : runtime_.slot0_solo() ? 0 : -1;
    // A decoding slot's checkpoints are sources too: the K/V before a checkpoint never changes, so requests that
    // share a start (a system prompt) read it once, whichever slot holds it.
    if (runtime_.o.prompt_cache > 0 && runtime_.slots_share_cells())
        for (int b = 0; b < (int) runtime_.bs.size(); ++b) {
            const BSlot& sl = runtime_.bs[(size_t) b];
            if (b == own_slot || (!sl.active && !sl.cached) || sl.cvec != want_cvec ||
                !slot_prefix_compatible(b)) continue;
            const auto held = static_cast<int64_t>(sl.ids.size());
            // A batch placement can miss its warm slot. Limit full peer copies to idle nonzero
            // slots with a long tail that covers almost the entire request.
            const bool near_complete_peer = b > 0 && runtime_.req_imgs.empty() && held >= 32768 && n - held <= 4096;
            const bool active_tail = active_peer_enabled && near_complete_peer && committed_text_tail(sl, held);
            const bool idle_tail = (!in_slot || near_complete_peer) && !sl.active;
            if (active_peer_enabled && near_complete_peer && sl.active && !active_tail &&
                basalt::core::exp_flag("cache_tier_trace") != 0 && starts_with(sl.ids, sl.imgs))
                basalt::log::info("basalt cache", "active target denied slot=%d retained=%lld "
                                  "committed=%lld deferred=%zu stopped=%d",
                                  b, (long long) held, (long long) sl.p, sl.short_prompt.size(), (int) sl.stop);
            if ((idle_tail || active_tail) &&
                held > std::max(resume, slot_tokens) && slot_prefix_compatible(b, held) &&
                starts_with(sl.ids, sl.imgs)) {
                slot_source = b;
                slot_tokens = held;
                slot_ck = nullptr;
                active_peer_selected = active_tail;
                active_peer_started = sl.t0;
            }
            for (const ConvCheckpoint& c : sl.checks)
                if ((int64_t) c.ids.size() > std::max(resume, slot_tokens) &&
                    slot_prefix_compatible(b, (int64_t) c.ids.size()) && starts_with(c.ids, c.imgs)) {
                    slot_source = b;
                    slot_tokens = (int64_t) c.ids.size();
                    slot_ck = &c;
                    active_peer_selected = false;
                }
        }
    // a request in another slot: the solo session's chain is slot 0's conversation, a source like the rest
    if (runtime_.o.prompt_cache > 0 && runtime_.slots_share_cells() && in_slot && runtime_.slot0_solo() &&
        solo_book.cvec == want_cvec && slot_prefix_compatible(0))
        for (const ConvCheckpoint& c : solo_book.checks)
            if ((int64_t) c.ids.size() > std::max(resume, slot_tokens) &&
                slot_prefix_compatible(0, (int64_t) c.ids.size()) && starts_with(c.ids, c.imgs)) {
                slot_source = 0;
                slot_tokens = (int64_t) c.ids.size();
                slot_ck = &c;
                peer_from_solo_book = true;
                active_peer_selected = false;
            }
    parked = runtime_.conversations->best(ids32, runtime_.req_imgs, want_cvec);

    in_tokens = parked.tokens;   // where the incoming image continues: the RAM tier's match or the disk's
    in_live = parked.live;
    const bool tier_trace = basalt::core::exp_flag("cache_tier_trace") != 0;
    const int64_t own_eligible = resume;
    const size_t traced_held = runtime_.live.size();
    const int traced_live_ok = runtime_.live_ok;
    const int traced_projection = want_cvec == runtime_.cvec_cached;
    int64_t traced_common = -1, traced_media_change = -1, traced_compatible = -1;
    size_t traced_checkpoint = 0;
    const size_t traced_media_held = runtime_.live_imgs.size();
    if (req_cache_trace != 0) {
        if (traced_held != 0) {
            const auto& held = runtime_.live;
            traced_common = std::mismatch(held.begin(), held.end(), ids32.begin(), ids32.end()).first - held.begin();
            traced_media_change = conv_cache::first_media_change(
                runtime_.live_imgs, runtime_.req_imgs, std::min<int64_t>(n, traced_held));
            traced_compatible = traced_media_change < 0 ? traced_common : std::min(traced_common, traced_media_change);
        }
        for (const auto& c : runtime_.checks) traced_checkpoint = std::max(traced_checkpoint, c.ids.size());
    }
    const int64_t peer_eligible = slot_tokens;
    const char* reuse_source = from_live ? "own_live" : "own_checkpoint";
    const char* fallback_reason = "none";
    const char* image_source = "parked";
    // the disk tier, when it holds a longer start than every other source: read back cut at its match, after the
    // RAM guard's wait below (the read takes RAM)
    auto* read_store = &runtime_.disk_store();
    on_disk = read_store->enabled() ? read_store->best(ids32.data(), ids32.size(), runtime_.req_imgs, want_cvec)
                                   : basalt::core::ConversationStore::Match{};
    const int64_t disk_eligible = on_disk.tokens;
    int64_t recovery_eligible = 0;
    if (auto* recovery = runtime_.ram_checkpoint_store()) {
        const auto saved = recovery->best(ids32.data(), ids32.size(), runtime_.req_imgs, want_cvec);
        recovery_eligible = saved.tokens;
        if (saved.tokens > 0 && saved.tokens >= on_disk.tokens) {
            on_disk = saved;
            read_store = recovery;
        }
    }
    from_disk = on_disk.tokens > std::max({resume, slot_tokens, parked.tokens});
    if (!from_disk && parked.tokens > std::max(resume, slot_tokens)) incoming.emplace(runtime_.conversations->take(parked.index));
    // RAM below the guard's floor (another program's peak): shed (after the conversation this request
    // continues is taken out of the cache), then let it come back before the request starts; a STOP ends the
    // wait, and the request then ends as cancelled.  A request that only continues the live conversation by a
    // few tokens (the server's wrap-up after a thinking budget) is part of a reply already streaming: no wait.
    if (!runtime_.batch_on() && basalt::platform::ram_guard_level() != basalt::platform::RamLevel::Ok) {
        runtime_.shed_if_low();
        if (!basalt::platform::ram_continues_live(from_live && !incoming && !from_disk && slot_source < 0,
                                                   n - resume)) {
            uint64_t avail = 0, floor = 0;
            (void) basalt::platform::ram_guard_level(&avail, &floor);
            basalt::log::info("basalt serve", "RAM low (%llu MiB free < %llu MiB guard): the request waits up "
                              "to %llu s", (unsigned long long) (avail >> 20), (unsigned long long) (floor >> 20),
                              (unsigned long long) (basalt::platform::kRamAdmitWaitMs / 1000));
            basalt::core::progress_at("RAM wait");
            const auto w0 = Clock::now();
            auto waited = [&] {
                return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - w0).count();
            };
            while (!runtime_.stop_req.load() && !runtime_.stdin_lost.load() &&
                   basalt::platform::ram_admit_waits(basalt::platform::ram_guard_level(), waited())) {
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                basalt::core::progress_beat();
            }
            // a STOP during the wait ends the request here, before anything moves for it: the conversation it
            // would continue goes back to the cache, the live one stays as it is (a batch slot's request ends
            // in its prompt read, which hands the slot back)
            if ((runtime_.stop_req.load() || runtime_.stdin_lost.load()) && !in_slot && runtime_.admit_slot < 0) {
                if (incoming && incoming->from_slot) runtime_.conversations->put_slot(std::move(*incoming), runtime_.bs.size());
                else if (incoming) (void) runtime_.conversations->put(std::move(*incoming));
                basalt::log::info("basalt serve", "RAM wait: the request was stopped after %.1f s",
                                  waited() / 1000.0);
                basalt::log::info("basalt serve", "prompt %lld tokens = 0 reused + 0 of %lld read in 0 ms "
                                  "(0.0 tok/s), 0 generated in 0 ms (0.0 tok/s), drafts accepted 0 of 0, %zu "
                                  "checkpoints (cancelled)", (long long) n, (long long) n, runtime_.checks.size());
                std::printf("DONE 0 %lld 0.0 0.0 cancel 0 0 0 0 0 0 0 0.0 0 0\n", (long long) n);
                std::fflush(stdout);
                return Flow::next;
            }
            const basalt::platform::RamLevel level = basalt::platform::ram_guard_level(&avail, &floor);
            if (level == basalt::platform::RamLevel::Ok)
                basalt::log::info("basalt serve", "RAM back after %.1f s (%llu MiB free): the request starts",
                                  waited() / 1000.0, (unsigned long long) (avail >> 20));
            else if (!runtime_.stop_req.load() && !runtime_.stdin_lost.load())
                basalt::log::warn("basalt serve", "RAM still low after %.1f s (%llu MiB free < %llu MiB guard): "
                                  "the request starts", waited() / 1000.0, (unsigned long long) (avail >> 20),
                                  (unsigned long long) (floor >> 20));
            basalt::core::progress_at("request");
        }
    }
    if (from_disk) {
        const uint64_t need = read_store->load_bytes(on_disk);
        const char* source = read_store == &runtime_.disk_store() ? "disk" : "RAM recovery";
        const uint64_t floor = std::max<uint64_t>((uint64_t) runtime_.o.conversation_cache_min_free_mib << 20, runtime_.disk_floor);
        const auto t0 = Clock::now();
        basalt::core::SavedConversation image;
        std::string de;
        if (!runtime_.capture_admit(need, floor)) {
            fallback_reason = "read_ram_admission";
            basalt::log::info("basalt serve", "conversation cache: %lld tokens on disk not read (physical RAM "
                              "admission; need %llu MiB)", (long long) on_disk.tokens,
                              (unsigned long long) (need >> 20));
        } else if (!read_store->load(on_disk, image, de)) {
            fallback_reason = "store_load";
            basalt::log::warn("basalt serve", "conversation cache: reading from %s failed (%s); the file is "
                              "dropped", source, de.c_str());
        } else {
            const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            basalt::log::info("basalt serve", "conversation cache: read %lld tokens from %s in %.1f ms "
                              "(%.2f GB of state)", (long long) on_disk.tokens, source, ms, (double) image.bytes() / 1e9);
            incoming.emplace(std::move(image));
            image_source = read_store == &runtime_.disk_store() ? "nvme" : "ram_recovery";
            in_tokens = on_disk.tokens;
            in_live = true;
        }
        if (!incoming) {   // not read: the RAM tier's match, when the shed left one
            const auto again = runtime_.conversations->best(ids32, runtime_.req_imgs, want_cvec);
            if (again.tokens > std::max(resume, slot_tokens)) {
                incoming.emplace(runtime_.conversations->take(again.index));
                in_tokens = again.tokens;
                in_live = again.live;
            }
        }
    }
    if (incoming) slot_source = -1;
    // a read that gave way in this slot, the same request again: on with it as if it had not stopped
    if (own_partial && from_live && !incoming && slot_source < 0) {
        resumed_from0 = own_partial_from0;
        resumed_chunk = own_partial_chunk;
    }
    // Reject the entire image before parking/overwriting the outgoing
    // state. Invalid entries can safely fall back to its existing prefix.
    const bool had_incoming = incoming.has_value();
    validate_incoming();
    if (had_incoming && !incoming) fallback_reason = "image_validation";
    // Preserve the outgoing branch before any checkpoint rewind, reset,
    // or incoming restore overwrites the positional state it requires.
    if (const Flow flow = make_room(); flow != Flow::proceed) return flow;
    if ((!from_live || incoming || slot_source >= 0) &&
        !runtime_.park_current(incoming ? incoming->bytes() : 0, incoming || slot_source >= 0 ? 0 : resume)) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    if (slot_source >= 0 && active_peer_selected) {
        const BSlot& donor = runtime_.bs[(size_t) slot_source];
        // Revalidate after make_room and parking, immediately before taking
        // state. No decode window or admission runs during copy_from_slot.
        if (donor.t0 != active_peer_started || donor.cvec != want_cvec ||
            !committed_text_tail(donor, slot_tokens) || !slot_prefix_compatible(slot_source, slot_tokens) ||
            !starts_with(donor.ids, donor.imgs)) {
            fallback_reason = "active_peer_changed";
            slot_source = -1;
        }
    }
    if (!prepare_restore_writes(incoming || slot_source >= 0 ? 0 : resume, slot_source, slot_tokens)) {
        std::printf("ERR shared KV restore: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    if (slot_source >= 0) {
        const auto t0 = Clock::now();
        if (!runtime_.copy_from_slot(slot_source, slot_ck, runtime_.err)) {
            // A failed synchronous active copy may have left the shared MTP
            // working buffer only partly switched. Stop before any slot reuses it.
            if (active_peer_selected) {
                std::printf("ERR active peer prefix copy: %s\n", runtime_.err.c_str());
                std::fflush(stdout);
                return Flow::error;
            }
            fallback_reason = "peer_copy";
            // the main session may be half written: read this prompt from the start
            basalt::log::warn("basalt batch", "restoring slot %d failed (%s); reading the prompt",
                         slot_source, runtime_.err.c_str());
            runtime_.err.clear();
            // A peer restore can fail after its pages are attached. Cold
            // replay must obtain private backing before it can overwrite them.
            if (!prepare_restore_writes(0, -1, 0)) {
                std::printf("ERR shared KV peer fallback: %s\n", runtime_.err.c_str());
                return Flow::error;
            }
            runtime_.slot_held = SlotHeld{};
            runtime_.live.clear();
            runtime_.live_imgs.clear();
            runtime_.checks.clear();
            resume = 0;
            from_live = false;
        } else {
            runtime_.checks.clear();   // the main session's checkpoints were of the conversation it held before
            runtime_.conversations->limit_reuse(0);   // its cells now hold the slot's conversation, not the retained buffers'
            // a read that gave way, the same request again (into its own slot): on with it - its segments and
            // checkpoints as if it had not stopped
            if (slot_ck == nullptr && runtime_.bs[(size_t) slot_source].partial && runtime_.admit_slot == slot_source) {
                resumed_from0 = runtime_.bs[(size_t) slot_source].partial_from0;
                resumed_chunk = runtime_.bs[(size_t) slot_source].partial_chunk;
                runtime_.bs[(size_t) slot_source].partial = false;
            }
            if (slot_ck != nullptr) {
                runtime_.live = slot_ck->ids;
            } else {
                runtime_.live = runtime_.bs[(size_t) slot_source].ids;
            }
            runtime_.live_imgs = slot_ck != nullptr ? slot_ck->imgs : runtime_.bs[(size_t) slot_source].imgs;
            // The copy owns the prefix through slot_tokens. Older checkpoints on that
            // branch can serve later forks even if the donor is released.
            auto& donor_checks = peer_from_solo_book ? solo_book.checks : runtime_.bs[(size_t) slot_source].checks;
            for (ConvCheckpoint& c : donor_checks) {
                if ((int64_t) c.ids.size() > slot_tokens || !starts_with(c.ids, c.imgs)) continue;
                runtime_.checks.push_back(c.shared_copy());
                if (&c == slot_ck) runtime_.checks.back().used = ++runtime_.check_clock;
            }
            resume = slot_tokens;
            reuse_source = active_peer_selected ? "active_peer_tail" : slot_ck ? "peer_checkpoint" : "peer_live";
            from_live = true;
            basalt::log::info("basalt batch", "slot %d gave back %lld tokens of this conversation (%s) in "
                         "%.1f ms", slot_source, (long long) slot_tokens,
                         slot_ck != nullptr ? "its turn checkpoint" : "all it holds",
                         std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
    }
    runtime_.park_keep = -1;
    restore_t0 = Clock::now();
    if (incoming) {
        if (const Flow flow = restore_image(); flow != Flow::proceed) return flow;
        if (!incoming) fallback_reason = "image_restore";
    }
    if (incoming) {
        reuse_source = image_source;
        runtime_.live = std::move(incoming->live.ids);
        runtime_.live_imgs = std::move(incoming->live.imgs);
        adopt_checkpoints();
        runtime_.cvec_cached = incoming->cvec;
        resume = in_tokens;
        from_live = in_live;
        retain_image();
        incoming.reset();   // its running state and checkpoints are in the session now
        const double restore_ms = std::chrono::duration<double, std::milli>(Clock::now() - restore_t0).count();
        basalt::log::info("basalt serve", "conversation cache: restored %lld tokens (%s) in %.1f ms; parked=%zu bytes=%zu",
                     (long long) resume, from_live ? "live" : "checkpoint", restore_ms,
                     runtime_.conversations->size(), runtime_.conversations->bytes());
        runtime_.report_conversations((long long) resume, restore_ms);
    }
    runtime_.ckd_finish();
    if (want_cvec != runtime_.cvec_cached) {
        runtime_.live_ok = false;
        runtime_.checks.clear();
        runtime_.cvec_cached = want_cvec;
    }
    set_cvec();
    // this request rewrites every cell from `resume` on, so a checkpoint past it (or not on this prompt's
    // path) no longer has its cells; the ones kept are prefixes of both the old tokens and the new
    runtime_.checks.erase(std::remove_if(runtime_.checks.begin(), runtime_.checks.end(), [&](const ConvCheckpoint& c) {
                     return (int64_t) c.ids.size() > resume || !starts_with(c.ids, c.imgs);
                 }), runtime_.checks.end());
    runtime_.live_ok = false;   // until this request has finished, the session is in between
    if (resume == 0) {
        if (!session_reset()) return Flow::error;
        runtime_.checks.clear();
    } else if (!from_live) {
        ConvCheckpoint* c = nullptr;
        for (ConvCheckpoint& k : runtime_.checks) if ((int64_t) k.ids.size() == resume) c = &k;
        if (c != nullptr) c->used = ++runtime_.check_clock;   // mounting through it is the use LRU counts
        if (c == nullptr || !checkpoint_mount(*c)) {
            std::printf("ERR restoring a conversation checkpoint failed\n");
            return Flow::error;
        }
    }
    draft_begin();
    read_from = resume;
    drop_stale_reuse();   // another session may have overwritten the cells since
    runtime_.conversations->limit_reuse(read_from);
    runtime_.pp_total = n;
    runtime_.pp_from = read_from;
    runtime_.pp_reached = read_from;
    runtime_.pp_t0 = r0;
    prompt_parts_reset();
    // the cells past this request's room hold nothing it reads (the outgoing conversation is parked by now):
    // a longer one before it gives them back to the expert cache
    if (!release_room()) {
        std::printf("ERR %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    if (tier_trace)
        basalt::log::info("basalt cache", "restore slot=%d prompt=%lld own=%lld peer=%lld parked=%lld "
                          "recovery=%lld nvme=%lld source=%s reuse=%lld fallback=%s elapsed_ms=%.1f",
                          slot_b, (long long) n, (long long) own_eligible, (long long) peer_eligible,
                          (long long) parked.tokens, (long long) recovery_eligible, (long long) disk_eligible,
                          read_from > 0 ? reuse_source : "cold", (long long) read_from, fallback_reason,
                          std::chrono::duration<double, std::milli>(Clock::now() - r0).count());
    if (req_cache_trace != 0)
        basalt::log::info("basalt cache", "cache-trace-native id=%llu slot=%d prompt=%lld held=%zu common=%lld "
                          "compatible=%lld media_change=%lld media_held=%zu media_prompt=%zu "
                          "checkpoint=%zu live_ok=%d projection_match=%d own=%lld peer=%lld parked=%lld "
                          "recovery=%lld nvme=%lld reuse=%lld source=%s fallback=%s",
                          req_cache_trace, slot_b, (long long) n, traced_held, (long long) traced_common,
                          (long long) traced_compatible, (long long) traced_media_change,
                          traced_media_held, runtime_.req_imgs.size(), traced_checkpoint, traced_live_ok, traced_projection, (long long) own_eligible,
                          (long long) peer_eligible, (long long) parked.tokens, (long long) recovery_eligible,
                          (long long) disk_eligible, (long long) read_from, read_from > 0 ? reuse_source : "cold", fallback_reason);
    std::printf("RESUME %lld\n", (long long) resume);   // before reading: this many prompt tokens are reused
    basalt::core::progress_at("reading the prompt, from token", read_from);
    std::fflush(stdout);

    return Flow::proceed;
}

}  // namespace basalt::program::serve

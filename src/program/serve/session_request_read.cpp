// src/program/serve/session_request_read.cpp - a session server request's prompt: its room at admission, its images, and
// the read of its windows.
#include "session_runtime.hpp"
#include "basalt/model/beside.hpp"

#include <limits>

namespace basalt::program::serve {

// A request's prompt and first window backed from the KV pool before anything moves for it. A batch admission the pool
// cannot back, or one while running slots wait for room, answers BWAIT: the server keeps the request queued until a slot
// ends.
Flow SessionRequest::admit_room() {
    const int b = runtime_.solo_slot >= 0 ? runtime_.solo_slot : runtime_.admit_slot >= 0 ? runtime_.admit_slot : 0;
    const int cap = ppl != nullptr ? max_verify_window() : max_window();
    const int64_t want = std::min<int64_t>(n + cap, runtime_.o.max_context);
    const bool batch = runtime_.admit_slot >= 0;
    basalt::model::Result r;
    mark_first_phase(FirstTokenTiming::Other);
    if (batch && rt_.pool_waiting() > 0) r = {basalt::model::Status::Refused, "running slots wait for room"};
    else if (batch && runtime_.admit_backfill) r = rt_.slot_session(b).kv_back(want);
    else r = rt_.pool_back(b, want, b != 0);
    if (batch && !runtime_.admit_backfill && r.status == basalt::model::Status::Refused && rt_.pool_waiting() == 0)
        r = rt_.preempt_for(b, want, r);
    mark_first_phase(FirstTokenTiming::Kv);
    if (r.ok()) {
        runtime_.admit_backed = want;
        return Flow::proceed;
    }
    if (r.status != basalt::model::Status::Refused) {
        std::printf("ERR %s\n", r.message.c_str());
        return Flow::error;
    }
    // nothing runs that could give room back and the idle conversations are out: the pool can never hold this prompt
    if (batch && rt_.slots_taken()) {
        basalt::log::info("basalt serve", "KV pool: a request of %lld tokens waits for slot %d (%s)", (long long) n, b, r.message.c_str());
        std::printf("BWAIT %d\n", b);
        runtime_.admit_slot = -1;
    } else {
        // the request's own size against this start's memory: a coded ERR, which the server answers as a prompt over
        // the context (a 400), with the pool's reason
        basalt::protocol::emit_text(basalt::protocol::context_kv_room_line((long long) n, r.message));
    }
    return Flow::next;
}

// Each run of pad tokens takes the next picture's rows from the request's embeddings file.
Flow SessionRequest::prepare_image() {
    if (const Flow flow = begin_quality_gate(runtime_.o.ppl_base, runtime_.o.ppl_out, max_verify_window()); flow != Flow::proceed) return flow;
    if (!geni) return Flow::proceed;
    std::string bad;
    if (n <= 0) bad = "empty prompt";
    std::FILE* ef = bad.empty() ? basalt::platform::open_file_utf8(emb_path, "rb") : nullptr;
    if (bad.empty() && ef == nullptr) bad = "cannot open " + emb_path;
    bool manifest = false;
    if (ef != nullptr) {
        char magic[5] = {};
        manifest = std::fread(magic, 1, 5, ef) == 5 && std::memcmp(magic, "SVM1\n", 5) == 0;
        if (!manifest) std::rewind(ef);
    }
    const int64_t vpad = runtime_.o.video_pad_id;
    const int64_t expected_embd = rt_.desc().n_embd;
    const auto is_pad = [&](int64_t id) { return id == runtime_.o.image_pad_id || (vpad >= 0 && id == vpad); };
    for (int64_t i = 0; bad.empty() && i < n;) {
        if (!is_pad(ids[(size_t) i])) { ++i; continue; }
        Block b;
        int32_t hdr[5] = {};
        if (manifest) {
            std::string handle;
            for (int c; (c = std::fgetc(ef)) != EOF && c != '\n';) {
                if (handle.size() >= 256) { bad = "bad media manifest"; break; }
                handle.push_back((char) c);
            }
            if (!bad.empty()) break;
            if (!rt_.media_cache.get(handle, b)) { bad = "media cache miss"; break; }
            hdr[1] = b.n_rows;
        } else {
            if (std::fread(hdr, sizeof(int32_t), 5, ef) != 5 || hdr[0] != kEmbeddingsMagic || hdr[1] < 1 || hdr[4] < 1 ||
                (expected_embd > 0 && (int64_t) hdr[4] != expected_embd)) { bad = "bad embeddings file"; break; }
        }
        int64_t run = 0;
        while (i + run < n && run < hdr[1] && ids[(size_t) (i + run)] == ids[(size_t) i]) ++run;
        if (hdr[1] != run || (i + run < n && ids[(size_t) (i + run)] == ids[(size_t) i])) { bad = "the prompt and its images do not match"; break; }
        b.at = i;
        if (!manifest) {
            if ((uint64_t) hdr[1] > (std::numeric_limits<size_t>::max)() / sizeof(float) / (uint64_t) hdr[4]) {
                bad = "bad embeddings file"; break;
            }
            b.n_rows = hdr[1];
            if (hdr[2] > 0 && hdr[3] > 0 && (int64_t) hdr[2] * hdr[3] == hdr[1]) b.grid = {hdr[2], hdr[3]};
            auto rows = std::make_shared<std::vector<float>>((size_t) hdr[1] * (size_t) hdr[4]);
            if (std::fread(rows->data(), sizeof(float), rows->size(), ef) != rows->size()) { bad = "short embeddings file"; break; }
            const int64_t grid[3] = {hdr[1], hdr[2], hdr[3]};
            b.hash = fnv1a(grid, sizeof grid);
            b.hash = fnv1a(rows->data(), rows->size() * sizeof(float), b.hash);
            b.rows = std::move(rows);
        }
        runtime_.req_imgs.push_back({i, b.hash});
        blocks_.push_back(std::move(b));
        i += run;
    }
    if (bad.empty() && manifest && std::fgetc(ef) != EOF) bad = "extra media manifest records";
    if (ef != nullptr) std::fclose(ef);
    if (bad.empty() && is_pad(ids[(size_t) (n - 1)])) bad = "the prompt must end with text";
    if (!bad.empty()) {
        std::printf("ERR %s\n", bad.c_str());
        std::fflush(stdout);
        return Flow::next;
    }
    return Flow::proceed;
}

// A checkpoint with a batched read's text after it (more than the windows read) is saved as its rows pass, when the model can: a
// part of its own would cost another loan and another pass over the experts.  Text only; not a decision's read, nor the
// client's mark.
bool SessionRequest::stop_inside(int64_t to) {
    if (runtime_.o.prompt_cache <= 0 || !part_checkpoint(to) || to == mark_at || to < 2 || n - 1 - to <= kWindowReadMax || ppl != nullptr || req_wread == 0 || to == ask_at ||
        !rt_.session().prefill_taps() ||
        std::any_of(blocks_.begin(), blocks_.end(), [&](const Block& b) { return b.at + b.n_rows > at; }))
        return false;
    const auto source = to == root_at ? ConvCheckpoint::kRoot : ConvCheckpoint::kTurnEnd;
    if (runtime_.touch_check(to, source)) return true;
    const size_t bytes = rt_.running_bytes_at(to);
    if (bytes == 0) return false;
    ConvCheckpoint c;
    c.source = source;
    c.ids.assign(ids32.begin(), ids32.begin() + to);
    c.imgs = runtime_.imgs_below(runtime_.req_imgs, to);
    c.state_a.resize(bytes);
    inside_.push_back(std::move(c));
    return true;
}

void SessionRequest::keep_inside(int64_t reached) {
    size_t k = 0;
    for (; k < inside_.size() && (int64_t) inside_[k].ids.size() <= reached; ++k) {
        const int64_t to = (int64_t) inside_[k].ids.size();
        runtime_.keep_check(std::move(inside_[k]));
        if (to == turn_at && to != root_at && turn_anchor) mark_turn_anchor(runtime_.checks, to);
    }
    inside_.erase(inside_.begin(), inside_.begin() + (std::ptrdiff_t) k);
}

constexpr int64_t kRiderRows = 2200;   // the most rows of one of several prompts read together (measured up to 2,117; two of 3,000 waited longer)

// A request that waits for company keeps its slot like a read that gave way (yield_admission), its start restored and none of
// its rows read.  Its rows up to one token before its first checkpoint are for the next read; that checkpoint, the reply's header and
// the first token are its own admission's, which comes later and changes nothing if no read took them.
bool SessionRequest::ride() {
    const int b = runtime_.admit_slot;
    int64_t to = n - 1;
    for (const int64_t s : {root_at, media_prefix_at, media_at, tail_at[0], tail_at[1], mark_at, turn_at})
        if (s > at) to = std::min(to, s - 1);
    if (!admission_can_yield(b, runtime_.bs.size(), ppl != nullptr, runtime_.o.prompt_cache) || !runtime_.req_imgs.empty() || req_wread == 0 || req_expkeep.keep > 0 ||
        rt_.batch_running() || n - 1 - to > kWindowReadMax || to - at <= kWindowReadMax || to - at > std::min(rt_.session().prefill_joint_rows(), kRiderRows))
        return false;
    park_admission();
    runtime_.bs[(size_t) b].ride_to = to;
    basalt::log::info("basalt serve", "slot %d waits for company: %lld tokens from %lld", b, (long long) (to - at), (long long) at);
    return true;
}

// A read too long for company while others wait for it gives way once, before its first row: they are read together, then it is.
bool SessionRequest::riders_first() {
    if (rt_.session().prefill_joint_rows() <= 0 || resumed_partial || req_wread == 0 || n - 1 - at <= kRiderRows || !runtime_.req_imgs.empty() ||
        !admission_can_yield(runtime_.admit_slot, runtime_.bs.size(), ppl != nullptr, runtime_.o.prompt_cache) ||
        std::none_of(runtime_.bs.begin(), runtime_.bs.end(), [](const BSlot& sl) { return sl.partial && !sl.active && sl.ride_to > (int64_t) sl.ids.size(); }))
        return false;
    const int b = runtime_.admit_slot;
    park_admission();
    yielded_to_riders = true;
    basalt::log::info("basalt serve", "slot %d lets the prompts that wait for company go first: %lld tokens from %lld", b, (long long) (n - 1 - at), (long long) at);
    return true;
}

void SessionRequest::take_riders(basalt::model::PrefillRequest& pr) {
    if (pr.n_tokens > kRiderRows) return;
    int64_t room = rt_.session().prefill_joint_rows() - pr.n_tokens;
    for (size_t b = 0; b < rt_.bs.size(); ++b) {
        const BSlot& sl = rt_.bs[b];
        const int64_t from = (int64_t) sl.ids.size(), rows = sl.ride_to - from;
        if ((int) b == rt_.active_slot() || !sl.partial || sl.active || rows <= 0 || rows > room || sl.cvec != runtime_.cvec_cached ||
            sl.wtag != runtime_.wtag_cached || runtime_.slot_session((int) b).prefill_joint_rows() <= 0)
            continue;
        if (!runtime_.slot_session((int) b).kv_back(sl.ride_to).ok()) continue;   // (its waiting slot gave back the cells past its start; no room: it reads alone)
        pr.extra.push_back({(int) b, sl.partial_prompt.data() + from, (int) rows, from, (int64_t) sl.partial_prompt.size() - 1});
        room -= rows;
    }
}

void SessionRequest::riders_read(const basalt::model::PrefillRequest& pr) {
    for (const basalt::model::PrefillSegment& x : pr.extra) {
        BSlot& sl = rt_.bs[(size_t) x.slot];
        sl.ids.assign(sl.partial_prompt.begin(), sl.partial_prompt.begin() + sl.ride_to);
        sl.ride_to = 0;
        if (x.slot == 0 && runtime_.slot0_solo()) {   // (slot 0's conversation is the solo session's, set aside while a request works in another slot)
            auto& book = in_slot ? solo_book.live : runtime_.live;
            book = sl.ids;
        }
        basalt::log::info("basalt serve", "slot %d's %d tokens were read along with slot %d's %d", x.slot, x.n_tokens, rt_.active_slot(), pr.n_tokens);
    }
}

// Positions at..to: text through the model's prompt path, or a short part before the last token as decode windows,
// pictures as rows, then the checkpoint of a turn or root part.
Flow SessionRequest::read_to(int64_t to) {
    if (at == read_from) rt_.prefault_during_prefill(n, rt_.active_slot());
    // A shorter admitted request can still owe its first windows. Give it a bounded turn before a parked read resumes,
    // or before a fresh multi-chunk between-rounds read would hold newly admitted slots behind chunk 1.
    const bool first_turn_resumed = at == read_from && resumed_partial && rt_.session().prefill_yieldable();
    const bool first_turn_fresh =
        at == read_from && !resumed_partial &&
        prompt_first_windows_before_read(rt_.batch_running(), n - 1 - at, rt_.session().prefill_window_rows(),
                                         rt_.session().prefill_between_min_rows(), rt_.session().prefill_beside_rows());
    if (first_turn_resumed || first_turn_fresh) {
        mark_first_phase(FirstTokenTiming::Other);
        if (!prompt_first_windows(rt_.bs, [&] { return runtime_.halted(); },
                                  [&] { return first_turn_fresh ? rt_.read_window_ready() : rt_.prompt_window_ready(); },
                                  [&] { return rt_.next_batch_window(); })) return Flow::error;
        if (!rt_.drain_split_pipeline()) return Flow::error;
        mark_first_phase(FirstTokenTiming::Slots);
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    }
    if (at == read_from)
        for (next_block_ = 0; next_block_ < blocks_.size() && blocks_[next_block_].at < at;) ++next_block_;
    const int fw = rt_.session().prompt_fold_window();
    // (wread=0: not at all: the prompt path reads the whole prompt, only its last token is the first window's)
    if (fw > 1 && to > at && n - 1 - at <= kWindowReadMax && next_block_ >= blocks_.size() && ppl == nullptr &&
        req_wread != 0 && req_expkeep.keep == 0) {   // (a reply's experts are chosen from every row before it)
        // The slot reads the remaining text in batch windows, stopping at its turn checkpoint before the reply header.
        const bool batch = batch_first || (runtime_.slot0_solo() && runtime_.admit_slot == 0);
        if (batch && (to == n - 1 || fold_turn_prefix(at, to, turn_at, rt_.session().prompt_fold_turn_limit(),
                                                      runtime_.bs.size(), runtime_.admit_hold || rt_.batch_running()))) {
            batch_first = true;
            defer_read = at;
            fold_p0 = at;
            at = n - 1;
            return Flow::proceed;
        }
        if (to == n - 1)
            if (const Flow flow = read_windows(to, fw); flow != Flow::proceed) return flow;
    }
    // A fresh picture may have used the first turn to encode. Its short prompt can ask again after that.
    int yield_slot = runtime_.solo_slot;
    if (yield_slot < 0 && geni && resumed_partial) yield_slot = runtime_.admit_slot;
    const bool can_yield = yield_slot >= 0 && runtime_.o.prompt_cache > 0 && ppl == nullptr &&
                           !rt_.bs[(size_t) yield_slot].active && rt_.session().prefill_yieldable();
    const auto yield_requested = [&] {
        std::lock_guard<std::mutex> lock(runtime_.in_mu);
        return prompt_yield_queue(runtime_.in_lines, yield_slot);
    };
    const auto park_prompt = [&](int64_t chunk_rows) {
        rt_.ckd_finish();   // a turn checkpoint's state may still be on its way to the host; the copy below reads it
        BSlot& sl = rt_.bs[(size_t) yield_slot];
        sl.ids.assign(ids32.begin(), ids32.begin() + at);
        sl.keep = req_keep != 0;
        sl.cached = true;
        sl.partial = true;
        sl.partial_from0 = read_from == 0 || resumed_from0;
        sl.partial_chunk = chunk_rows;
        sl.partial_prompt = ids32;
        sl.partial_imgs = runtime_.req_imgs;
        sl.cvec = runtime_.cvec_cached;
        sl.wtag = runtime_.wtag_cached;
        sl.imgs = runtime_.imgs_below(runtime_.req_imgs, at);
        sl.checks = runtime_.checks;
        runtime_.live = sl.ids;
        runtime_.live_imgs = sl.imgs;
        runtime_.live_ok = true;
        runtime_.pp_reached = at;
        yielded_at = at;
        yielded_slot = yield_slot;
        cancelled = true;
        basalt::log::info("basalt batch", "the prompt read gives way at %lld of %lld tokens; slot %d holds it",
                          (long long) at, (long long) n, yielded_slot);
        return Flow::quit;
    };
    // a short read the running slots stand still for (prefill_alone_max): first they get a real turn since the last such read,
    // so a queue of them does not stop the replies for all of it
    constexpr double kAloneTurnMs = 1000;
    const bool alone = at < to && rt_.batch_running() && n - 1 - read_from <= rt_.session().prefill_alone_max();
    if (alone && at == read_from) {
        const auto until = Clock::now() + std::chrono::duration<double, std::milli>(1.5 * kAloneTurnMs);   // (rounds that run no window end too)
        while (rt_.gap_work_ms - rt_.alone_work_ms < kAloneTurnMs && Clock::now() < until && rt_.batch_can_run() && rt_.read_window_ready())
            if (!rt_.next_batch_window()) return Flow::error;
        if (!rt_.drain_split_pipeline()) return Flow::error;
        if (runtime_.halted()) { cancelled = true; return Flow::quit; }
        basalt::log::info("basalt serve", "slot %d reads alone: %lld tokens from %lld", rt_.active_slot(), (long long) (n - 1 - at), (long long) at);
    }
    // the read's buffers in memory of its own: idle conversations leave VRAM for them first
    mark_first_phase(FirstTokenTiming::Other);
    if (at < to && !rt_.pool_yield_read(rt_.active_slot(), n - at)) return Flow::error;
    mark_first_phase(FirstTokenTiming::Park);
    bool after_image = false;
    const bool mixed_capable = rt_.session().prefill_mixed_images();
    const int64_t mixed_target = rt_.session().prefill_mixed_chunk_rows() > 0
                                     ? (int64_t) rt_.session().prefill_mixed_chunk_rows()
                                     : 16384;
    const bool cap_span = can_yield || blocks_.size() > 64;
    const bool one_part = to - at < rt_.session().prefill_between_min_rows();
    while (at < to) {
        runtime_.answer_queued_console_lines();   // (a read holds the serving thread: SET and EXPERTS are answered between its chunks)
        const bool has_block_in_span = next_block_ < blocks_.size() && blocks_[next_block_].at < to &&
                                       blocks_[next_block_].at + blocks_[next_block_].n_rows <= to;
        const bool coalesce_mixed = mixed_capable && has_block_in_span &&
                                    (!cap_span || blocks_[next_block_].at - at < mixed_target);
        bool image = !coalesce_mixed && next_block_ < blocks_.size() && blocks_[next_block_].at == at;
        after_image = image;
        basalt::model::Result r;
        if (coalesce_mixed) {
            std::vector<basalt::model::PrefillImageSpan> spans;
            int64_t last_img_end = at;
            while (next_block_ < blocks_.size()) {
                const Block& b = blocks_[next_block_];
                if (b.at >= to || b.at + b.n_rows > to) break;
                const int64_t b_end = b.at + b.n_rows;
                if (cap_span && !spans.empty() && b_end - at > mixed_target) break;
                spans.push_back({b.at, b.rows ? b.rows->data() : nullptr, b.n_rows, b.grid});
                last_img_end = b_end;
                ++next_block_;
            }
            int64_t end = to;
            if (cap_span) {
                if (next_block_ < blocks_.size() && blocks_[next_block_].at < to) {
                    const int64_t next_at = blocks_[next_block_].at;
                    end = next_at - at <= mixed_target + 256
                              ? next_at
                              : std::min(next_at, std::max(last_img_end, at + mixed_target));
                } else {
                    end = std::min(to, std::max(last_img_end, at + mixed_target));
                }
            }
            image = true;
            after_image = true;
            basalt::model::PrefillRequest pr;
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - end;
            pr.more = end < n - 1;
            pr.images = spans.data();
            pr.n_images = (int) spans.size();
            pr.others = rt_.batch_running();
            pr.copies = prompt_copies();
            const int64_t base = at;
            pr.progress = [this, base](int k) {
                runtime_.pp_reached = std::max(runtime_.pp_reached, base + k);
                progress_line("PP", base + k);
                basalt::core::progress_beat();
            };
            pr.live = [this, base](int k) {
                basalt::core::progress_beat();
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
                if (ms - live_ms_ < 500.0 && ms >= live_ms_) return;
                live_ms_ = ms;
                progress_line("PL", base + k);
            };
            pr.stop = [this] { return runtime_.halted(); };
            {
                const basalt::core::trace::Scope cs(basalt::core::trace::Site::prefill_chunk);
                mark_first_phase(FirstTokenTiming::Other);
                r = rt_.session().prefill_chunk(pr);
                mark_first_phase(FirstTokenTiming::Read);
            }
            if (!runtime_.halted()) at = end;
        } else if (image) {
            const Block& b = blocks_[next_block_++];
            mark_first_phase(FirstTokenTiming::Other);
            r = rt_.session().prefill_embeddings(b.rows->data(), b.n_rows, at, b.grid);
            mark_first_phase(FirstTokenTiming::Read);
            at += b.n_rows;
        } else {
            const int64_t text_end = next_block_ < blocks_.size() ? std::min(to, blocks_[next_block_].at) : to;
            // a batch admission of a model that reads beside the windows reads one chunk of the canonical grid at a time (it
            // ends at the next multiple of the chunk), also with no slot decoding: a shorter request that arrives meanwhile
            // may still have it give way (BYIELD)
            const int cur = rt_.active_slot();
            const bool slot_idle = cur >= 0 && (size_t) cur < rt_.bs.size() && !rt_.bs[(size_t) cur].active;
            const bool gridded = admission_gridded(rt_.batch_on(), runtime_.admit_slot, rt_.bs.size(), slot_idle,
                                                    runtime_.o.prompt_cache);
            const bool batch_running = rt_.batch_running();
            const int alone_rows = gridded && !batch_running ? rt_.session().prefill_alone_rows() : 0;
            const PromptGridSlice gs = plan_prompt_grid(
                at, text_end, gridded, batch_running, rt_.session().prefill_window_rows(), alone_rows,
                alone ? std::numeric_limits<int>::max() : rt_.session().prefill_beside_rows(), one_part,
                rt_.session().prefill_alone_min_rows());
            const int grid = gs.grid;
            const int64_t end = gs.end;
            basalt::model::PrefillRequest pr;
            pr.tokens = ids32.data() + at;
            pr.n_tokens = (int) (end - at);
            pr.pos = at;
            pr.total_tokens = (int) (n - 1 - at);
            pr.rows_after = to - end;
            pr.more = end < n - 1;
            if (gs.next_n > 0) {
                pr.next_tokens = ids32.data() + end;
                pr.next_n = gs.next_n;
            }
            const int64_t base = at;
            pr.progress = [this, base](int k) {
                runtime_.pp_reached = std::max(runtime_.pp_reached, base + k);
                progress_line("PP", base + k);
                basalt::core::progress_beat();
            };
            pr.live = [this, base](int k) {
                basalt::core::progress_beat();
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
                if (ms - live_ms_ < 500.0 && ms >= live_ms_) return;
                live_ms_ = ms;
                progress_line("PL", base + k);
            };
            pr.stop = [this] { return runtime_.halted(); };
            basalt::model::PrefillYield give_way;
            pr.chunk_rows = (int) resumed_chunk;
            if (can_yield) {
                give_way.requested = [&](int read, int chunk_rows) {
                    return end - base - read > std::max<int64_t>(chunk_rows, kWindowReadMax) && yield_requested();
                };
                pr.yield = &give_way;
            }
            const auto start = end < text_end ? Clock::now() : Clock::time_point{};
            // beside running slots the chunk reads while their windows go on (read_beside); alone, or a chunk shorter than
            // the model reads beside, it reads at once and the windows run after it
            const bool beside = gs.beside;
            pr.between = gs.between;
            pr.others = rt_.batch_running();
            pr.whole = req_wread == 0;
            pr.copies = !pr.whole && prompt_copies();
            pr.cards = pr.whole && !req_lpids.empty() && quality.mode == 2;
            for (ConvCheckpoint& c : inside_)
                if ((int64_t) c.ids.size() <= end) pr.taps.push_back({(int64_t) c.ids.size(), c.state_a.data()});
            bool failed = false;
            if (grid == 0 && pr.taps.empty() && pr.yield == nullptr && !pr.whole && !pr.others && req_expkeep.keep == 0 && next_block_ >= blocks_.size()) take_riders(pr);   // (read together, they share their counts)
            bool together = false;
            if (!pr.extra.empty()) pr.progress = [&together, report = pr.progress](int k) { together = true; report(k); };
            {
                const basalt::core::trace::Scope cs(basalt::core::trace::Site::prefill_chunk);
                mark_first_phase(FirstTokenTiming::Other);
                r = beside ? read_beside(pr, failed) : rt_.session().prefill_chunk(pr);
                mark_first_phase(FirstTokenTiming::Read);
            }
            if (failed) return Flow::error;
            if (together) riders_read(pr);
            if (r.ok()) keep_inside(runtime_.halted() ? runtime_.pp_reached : give_way.tokens > 0 ? base + give_way.tokens : end);
            if (r.ok() && give_way.tokens > 0 && !runtime_.halted()) {
                at = base + give_way.tokens;
                return park_prompt(give_way.chunk_rows);
            }
            if (beside && r.ok()) progress_line("PP", end);
            if (!runtime_.halted()) {
                at = end;
                resumed_chunk = 0;
                // a shorter request waits (BYIELD): the read gives way at this chunk's end, its part kept in its slot
                // A lone grid can be withdrawn after its part (for example, if a room check succeeded but the
                // prompt had to borrow expert slots). In that case finish the read without giving way.
                if (r.ok() && grid > 0 && at < text_end &&
                    (batch_running || rt_.session().prefill_alone_rows() > 0) && yield_admission()) return Flow::quit;
                if (r.ok() && at < text_end && !beside) {
                    mark_first_phase(FirstTokenTiming::Other);
                    static const bool slice_log = basalt::core::exp_flag("slice_log", 0) != 0;   // q4n-overlap
                    const auto w0 = Clock::now();
                    int wins = 0;
                    // (slots that all wait for the loan ask once: more rounds would only spin)
                    if (!prompt_decode_windows(start, [&, first = true]() mutable { return (std::exchange(first, false) || rt_.batch_can_run()) && rt_.read_window_ready(); },
                                               [&] { ++wins; return rt_.next_batch_window(); },
                                               rt_.session().prefill_decode_share_pct())) return Flow::error;
                    const auto w1 = Clock::now();
                    if (!rt_.drain_split_pipeline()) return Flow::error;
                    mark_first_phase(FirstTokenTiming::Slots);
                    if (slice_log)
                        basalt::log::info("basalt slice", "windows at %lld: chunk %.1f ms, %d windows %.1f ms, drain %.1f ms",
                                          (long long) at, std::chrono::duration<double, std::milli>(w0 - start).count(), wins,
                                          std::chrono::duration<double, std::milli>(w1 - w0).count(),
                                          std::chrono::duration<double, std::milli>(Clock::now() - w1).count());
                    if (runtime_.halted()) { cancelled = true; return Flow::quit; }
                    continue;   // the synchronized chunk already reported its progress
                }
            }
        }
        if (!r.ok()) return read_failed(r);
        if (runtime_.halted()) {
            // STOP, EOF and critical RAM are otherwise silent: say which one ended the read
            basalt::log::info("basalt serve", "a prompt read was halted: stop %d, stdin lost %d, ram %d",
                              (int) runtime_.stop_req.load(), (int) runtime_.stdin_lost.load(), (int) runtime_.ram_stopped());
            cancelled = true;
            return Flow::quit;
        }
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        // The full projected block has landed. Keep the image and its state together.
        if (image && at < to && can_yield && n - 1 - at > kWindowReadMax && yield_requested()) return park_prompt(0);
    }
    mark_first_phase(FirstTokenTiming::Other);
    if (alone) rt_.alone_work_ms = rt_.gap_work_ms;
    if (part_checkpoint(to) &&
        !rt_.checkpoint_at(to, to == root_at ? ConvCheckpoint::kRoot : ConvCheckpoint::kTurnEnd, ids)) {
        std::printf("ERR saving a conversation checkpoint failed: %s\n", runtime_.err.c_str());
        return Flow::error;
    }
    // a decision's mark (the end of its shared system prompt): the model may keep the state as a root the slotless decision pass
    // resumes from; the slot holds exactly that state now
    if (to == mark_at && !req_lpids.empty() && req_wread == 0 && req_turn == 0 && req_keep == 0 && ppl == nullptr)
        rt_.session().capture_root(ids32.data(), to, quality.mode == 2);
    if (part_checkpoint(to) && to == turn_at && to != root_at && turn_anchor) mark_turn_anchor(runtime_.checks, to);
    mark_first_phase(FirstTokenTiming::Checkpoint);
    if (after_image && can_yield && n - 1 - at > kWindowReadMax && !runtime_.halted() && yield_requested()) return park_prompt(0);
    return Flow::proceed;
}

// One chunk of a batch admission's prompt read beside the running slots: the chunk runs on a worker thread (its kernels on
// the model's prompt stream, at the lowest priority) while this thread runs the slots' windows (at the greatest), so the
// slots go on decoding and the chunk takes what the card has left. The chunk and the windows share no scratch and no
// session, so every row's bits are those of the same work run alone. `failed`: a window failed (its ERR is out).
basalt::model::Result SessionRequest::read_beside(basalt::model::PrefillRequest& pr, bool& failed) {
    // slots that wait for the loan ask before the chunk starts: inside it the loan cannot come back
    if (rt_.pool_waiting() > 0 && !rt_.batch_can_run() && rt_.read_window_ready() && !rt_.next_batch_window()) {
        failed = true;
        return {};
    }
    basalt::model::ModelSession& ses = rt_.session();
    basalt::model::PrefillRequest req = pr;
    std::atomic<int64_t> reached{-1};
    const int64_t base = pr.pos;
    req.progress = [&reached, base](int k) { reached.store(base + k); };
    req.live = nullptr;
    req.stop = nullptr;
    req.beside = true;
    std::atomic<bool> done{false};
    basalt::model::Result res;
    basalt::model::beside_alone().store(false, std::memory_order_release);
    basalt::model::beside_reading().store(true, std::memory_order_release);
    struct Reading {
        ~Reading() {
            basalt::model::beside_free().store(false, std::memory_order_release);
            basalt::model::beside_reading().store(false, std::memory_order_release);
        }
    } reading;
    std::thread worker([&] {   // (a session makes its own card current for a prompt read, on any thread)
        basalt::model::beside_worker() = true;
        res = ses.prefill_chunk(req);
        basalt::model::beside_worker() = false;
        done.store(true, std::memory_order_release);
    });
    basalt::model::batch_capture_held().store(true);
    struct Release {
        ~Release() { basalt::model::batch_capture_held().store(false); }
    } release;
    // each step: the running slots' round first, then the chunk takes the step's budget (model::step_tokens)
    auto& credit = basalt::model::beside_credit();
    credit.store(basalt::model::step_tokens(rt_.last_round_rows));
    basalt::model::beside_waiting().store(false);
    while (!done.load(std::memory_order_acquire)) {
        if (basalt::model::beside_free().load(std::memory_order_acquire)) {   // unpaced (model/beside.hpp): a window whenever one is ready
            if (!failed && rt_.batch_can_run() && rt_.read_window_ready() && !basalt::model::beside_want().load(std::memory_order_acquire)) {
                const std::lock_guard<std::mutex> lk(basalt::model::beside_mutex());
                if (!rt_.next_batch_window()) failed = true;
                basalt::model::beside_turns().fetch_add(1, std::memory_order_acq_rel);
                basalt::core::progress_beat();
            } else {
                if (!rt_.batch_running()) basalt::model::beside_alone().store(true, std::memory_order_release);
                if (failed || !rt_.read_window_ready()) basalt::model::beside_turns().fetch_add(1, std::memory_order_acq_rel);
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            continue;
        }
        if (!failed && rt_.batch_can_run() && rt_.read_window_ready()) {
            // the next round once the chunk has spent most of this step's share (or waits for credit): its last slices
            // overlap the round
            if (!basalt::model::beside_waiting().load(std::memory_order_acquire) &&
                credit.load(std::memory_order_acquire) > basalt::model::step_tokens(rt_.last_round_rows) / 4) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            if (!rt_.next_batch_window()) failed = true;
            credit.fetch_add(basalt::model::step_tokens(rt_.last_round_rows));
            basalt::core::progress_beat();
        } else {
            credit.store(INT64_MAX / 2);   // nothing decodes: the chunk runs on unpaced
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    worker.join();
    credit.store(0);
    if (const int64_t k = reached.load(); k >= 0) runtime_.pp_reached = std::max(runtime_.pp_reached, k);
    return res;
}

// A batch admission's read gives way to a shorter waiting request when the server asks (BYIELD <slot>): the slot keeps the
// prompt read so far (cells and running state at `at`, a chunk boundary of the canonical grid), marked partial, and the
// same request goes on from there when it is admitted again (request_restore.cpp), reading the same chunks it would have.
bool SessionRequest::yield_admission() {
    const int b = runtime_.admit_slot;
    if (!admission_can_yield(b, runtime_.bs.size(), ppl != nullptr, runtime_.o.prompt_cache)) return false;
    {
        std::lock_guard<std::mutex> lk(runtime_.in_mu);
        const std::string want = "BYIELD " + std::to_string(b);
        auto it = std::find(runtime_.in_lines.begin(), runtime_.in_lines.end(), want);
        if (it == runtime_.in_lines.end()) return false;
        runtime_.in_lines.erase(it);
    }
    park_admission();
    basalt::log::info("basalt serve", "slot %d's read gives way at %lld of %lld tokens", b, (long long) at, (long long) n);
    return true;
}

void SessionRequest::park_admission() {
    const int b = runtime_.admit_slot;
    runtime_.ckd_finish();
    BSlot& sb = runtime_.bs[(size_t) b];
    auto sfx = std::move(sb.sfx);
    sb = BSlot{};
    sb.sfx = std::move(sfx);
    sb.ids.assign(ids32.begin(), ids32.begin() + at);
    sb.keep = req_keep != 0;
    sb.imgs = runtime_.imgs_below(runtime_.req_imgs, at);
    sb.cvec = runtime_.cvec_cached;
    sb.wtag = runtime_.wtag_cached;
    sb.cached = true;
    sb.partial = true;
    sb.partial_from0 = read_from == 0 || resumed_from0;
    sb.partial_prompt = ids32;
    sb.partial_imgs = runtime_.req_imgs;
    sb.checks = runtime_.checks;
    sb.idle_busy = runtime_.busy_now();
    sb.idle_wall = Clock::now();
    if (b == 0 && runtime_.slot0_solo()) {
        runtime_.live = sb.ids;
        runtime_.live_imgs = sb.imgs;
        runtime_.live_ok = true;
    }
    runtime_.pp_reached = std::max(runtime_.pp_reached, at);
    yielded_at = at;
    yielded_slot = b;
    cancelled = true;
    rt_.session().end_prompt();
}

Flow SessionRequest::complete_begin() {
    if (!basalt::core::diagnostics().decode_timing || windows == 0) return Flow::proceed;
    using Host = basalt::core::DecodeHostTiming;
    const double w = (double) windows;
    const double emit = host_timing_.ms[Host::kEmit];
    const double draft = std::max(0.0, timing_commit_draft_emit_ - timing_commit_ - emit);
    basalt::log::info("basalt decode timing",
                      "%lld windows, avg T %.2f, %.2f tokens/window, %.2f ms/window: verify %.2f, commit/emit %.2f, draft %.2f",
                      (long long) windows, timing_rows_ / w, produced_n / w, decode_ms / w,
                      timing_verify_ / w, (timing_commit_ + emit) / w, draft / w);
    const auto adapt = rt_.session().decode_adapt_stats();
    std::string phases;
    for (int i = 0; i < Host::kHostPhases; ++i) {
        char b[80];
        std::snprintf(b, sizeof b, "%s%s %.3f", i == 0 ? "" : ", ", Host::names[i], host_timing_.ms[i] / w);
        phases += b;
    }
    basalt::log::info("basalt decode host", "ms/window: %s; adapt thread %.3f; swaps copied %.1f MiB in, %.1f MiB out",
                      phases.c_str(), (double) (adapt.worker_ns - adapt0_.worker_ns) / (w * 1e6),
                      (double) (adapt.in_bytes - adapt0_.in_bytes) / 1048576.0,
                      (double) (adapt.out_bytes - adapt0_.out_bytes) / 1048576.0);
    return Flow::proceed;
}

// A prompt read that did not go through. No room for it: this request ends (or waits), the engine serves on.
Flow SessionRequest::read_failed(const basalt::model::Result& r) {
    if (r.status != basalt::model::Status::Refused) {
        basalt::log::error("basalt serve", "%s", r.message.c_str());
        std::printf("ERR %s\n", r.message.c_str());
        return Flow::error;
    }
    rt_.session().end_prompt();
    // beside running slots the room comes back when one ends: the admission waits for it (BWAIT, as admit_room's).
    // A looped request's refused device memory does not come back when a slot ends: it ends here (ERR, 503)
    if (!rt_.session().loop_refused() && runtime_.admit_slot >= 0 && rt_.slots_taken()) {
        basalt::log::info("basalt serve", "a request of %lld tokens waits for room at %lld (%s)", (long long) n,
                          (long long) at, r.message.c_str());
        std::printf("BWAIT %d\n", runtime_.admit_slot);
        runtime_.admit_slot = -1;
        return Flow::next;
    }
    basalt::log::warn("basalt serve", "%s", r.message.c_str());
    std::printf("ERR %s\n", r.message.c_str());
    return Flow::next;
}

// Positions at..to as decode windows of up to `fw` rows, every row a prompt token: the rows a batch slot reads for the
// same prompt (BSlot::pend), so the cells are the same either way.
Flow SessionRequest::read_windows(int64_t to, int fw) {
    // Return any open prompt-path cache loan before running verifier windows (mirrors slot_read's read_window path),
    // so folded prompt tail tokens run with the full resident expert cache instead of spilling to the doorbell graph.
    mark_first_phase(FirstTokenTiming::Other);
    if (const Flow flow = prompt_end(); flow != Flow::proceed) return flow;
    mark_first_phase(FirstTokenTiming::PromptEnd);
    const basalt::model::Result r = read_prompt_rows<basalt::model::DecodeRequest>(rt_.session(), ids32.data(), at, to, fw, [&] {
        mark_first_phase(FirstTokenTiming::Windows);
        if (first_token_timing) ++first_token_timing->windows;
        runtime_.pp_reached = std::max(runtime_.pp_reached, at);
        progress_line("PP", at);
        return !runtime_.halted();
    }, prompt_copies());
    if (!r.ok()) return read_failed(r);
    if (runtime_.halted()) { cancelled = true; return Flow::quit; }
    return Flow::proceed;
}

}  // namespace basalt::program::serve

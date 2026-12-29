// src/program/serve/commands.cpp - scheduling and protocol command dispatch.
#include "err_line.hpp"
#include "park_due.hpp"
#include "settings.hpp"
#include "state.hpp"
#include "sleep_order.hpp"
#include "tier_loan_line.hpp"
#include "trace_reply.hpp"
#include "../cli/tokens.hpp"

#include <utility>

namespace basalt::program::serve {

namespace {
// the busy clock runs while a request or a batch window does
struct BusyClock {
    double& total;
    bool& on;
    Clock::time_point t0;
    BusyClock(double& total_, bool& on_, Clock::time_point& from) : total(total_), on(on_), t0(Clock::now()) {
        from = t0;
        on = true;
    }
    ~BusyClock() {
        total += std::chrono::duration<double>(Clock::now() - t0).count();
        on = false;
    }
};

// arms the stall watchdog over a request, batch window, or heavy idle GPU/disk command
struct BusyScope {
    bool prev;
    explicit BusyScope(const char* where = "request") : prev(basalt::core::progress().busy.load()) {
        basalt::core::progress_beat();
        basalt::core::progress_at(where);
        basalt::core::progress().busy.store(true);
    }
    ~BusyScope() {
        basalt::core::progress().busy.store(prev);
        if (!prev) basalt::core::progress_at("idle");
    }
};

// if a rejected SGEN/BGEN line carried a GENT `@<seq>` token handle, drop it so gent_ids never leaks
void drop_gent_ref(Runtime& rt, const char* tail) {
    if (tail == nullptr) return;
    const char* at = std::strrchr(tail, '@');
    if (at == nullptr) return;
    char* end = nullptr;
    const unsigned long long seq = std::strtoull(at + 1, &end, 10);
    if (end == at + 1) return;
    std::lock_guard<std::mutex> lk(rt.gent_mu);
    rt.gent_ids.erase((uint64_t) seq);
}

}  // namespace

bool Runtime::is_request_line(const std::string& line) {
    return line.rfind("GEN ", 0) == 0 || line.rfind("GENI ", 0) == 0 ||
           line.rfind("SGEN ", 0) == 0 || line.rfind("SGENI ", 0) == 0 ||
           line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0;
}

uint64_t fnv1a(const void* data, size_t n, uint64_t h) {
    const uint8_t* p = (const uint8_t*) data;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

std::vector<ImgKey> Runtime::imgs_below(const std::vector<ImgKey>& all, int64_t L) {
    std::vector<ImgKey> v;
    for (const ImgKey& k : all) if (k.start < L) v.push_back(k);
    return v;
}

bool Runtime::batch_on() { for (const BSlot& b : bs) if (b.active && !b.held) return true; return false; }
bool Runtime::slots_taken() { for (const BSlot& b : bs) if (b.active) return true; return false; }

// BHOLD / BGO: nothing is copied. The slot's cells, running state, sampler, grammar and drafts stay as its last window
// left them, as for a slot that waits a round for room.
void Runtime::hold_slot(int b, bool on) {
    if (b < 0 || b >= (int) bs.size()) return;
    BSlot& sl = bs[(size_t) b];
    if (!sl.active || sl.held == on) return;   // it ended meanwhile
    sl.held = on;
    sl.gap_armed = false;   // the pause is not a decode gap
    if (on) sl.held_at = Clock::now();
    else sl.t0 += Clock::now() - sl.held_at;   // nor time the request took
    if (!batch_on()) slot_session(0).between_requests();
}

void Runtime::gaps_flush() {
    trace_reply(false);   // a TRACE whose dump ended between the windows is answered here
    for (const std::string& l : gaps.take_lines()) basalt::log::raw_text(l);
    const Clock::time_point now = Clock::now();
    if (stats.on && gaps.xgap_due(now)) {
        std::fputs(gaps.xgap_line(now, gap_start, decode_busy_s, decode_tokens).c_str(), stdout);
        std::fflush(stdout);
    }
}

void Runtime::trace_reply(bool wait) {
    auto& rec = basalt::core::trace::Recorder::get();
    using basalt::core::trace::DumpState;
    if (const uint64_t g = trace_gap_ticket_.load()) {   // a finished gap dump is said in the log, never as a TRACE
        std::string gpath, gerr;
        const DumpState gs = rec.take_result(g, gpath, gerr);
        if (gs != DumpState::pending) {   // a result dropped from the recorder's kept ones cannot come either
            trace_gap_ticket_.store(0);
            if (gs == DumpState::done) {
                if (gerr.empty()) basalt::log::warn("basalt trace", "dump %s", gpath.c_str());
                else basalt::log::warn("basalt trace", "dump failed: %s", gerr.c_str());
            } else basalt::log::warn("basalt trace", "dump failed: the result is gone");
        }
    }
    const int st = trace_state_.load();
    std::string path, e;
    bool have = false, timed_out = false, gone = false;
    if (st == 1) {
        const uint64_t t = trace_ticket_.load();
        DumpState ds = rec.take_result(t, path, e);
        if (wait) {   // the command waits for its dump: 20 ms polls, 10 s at most
            for (int i = 0; ds == DumpState::pending && i < 500; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                ds = rec.take_result(t, path, e);
            }
        }
        have = ds == DumpState::done;
        gone = ds == DumpState::gone;
        timed_out = wait && ds == DumpState::pending;
    }
    const std::string out = trace_reply_line(st, have, path, e, timed_out, gone);
    if (out.empty()) return;   // nothing outstanding, or the dump is still being written: a later call answers
    // the ticket first, then the state, both before the print: the reader only asks while the state reads 0, and
    // it writes its ticket before state 1 - so once the state here is 0, a new TRACE's ticket and state are
    // written after it and no store on this path can clear them or drop the new request's answer
    trace_ticket_.store(0);   // this TRACE is over; a timed-out dump's late result ages out in the recorder's 8
    trace_state_.store(0);
    std::printf("%s\n", out.c_str());
    std::fflush(stdout);
}

void Runtime::trace_on_gap(const WindowRecord& rec) {
    const double bar = basalt::core::diagnostics().trace_gap_ms;
    if (rec.excluded || !(bar > 0) || !(rec.gap_ms >= bar)) return;   // cold windows (expert loads) never dump
    auto& r = basalt::core::trace::Recorder::get();
    if (!r.running() || trace_state_.load() != 0 || trace_gap_ticket_.load() != 0) return;
    // the once-a-minute limit: the loser of this race skips
    const int64_t now_ms = (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
                               Clock::now().time_since_epoch()).count();
    int64_t last = trace_gap_ms_at_.load();
    if (last != INT64_MIN && now_ms - last < 60000) return;
    if (!trace_gap_ms_at_.compare_exchange_strong(last, now_ms)) return;
    if (const uint64_t t = r.request_dump("gap")) trace_gap_ticket_.store(t);   // trace_reply says it in the log
}

bool Runtime::copies_tick(std::string& out) {
    basalt::model::ModelSession::ExpertCopies c;
    if (!expert_copies(c)) return false;
    std::string line = ConsoleStats::copies_line({c.held, c.room, c.target, c.experts, c.bytes, c.linked, c.loading, c.loaded, c.missed, c.allowed, c.used, c.read_missed, c.read_used});
    if (line != copies_sent_) out += line, copies_sent_ = std::move(line);
    return c.moving;
}

void Runtime::stats_tick(bool force) {
    gaps_flush();   // after every solo window and every batch round, never inside one
    if (!stats.due(Clock::now(), force)) return;
    std::string out = stats.slot_lines();
    const auto kv = physical_kv_pool();
    if (kv.total) out += "INFO kv_pool_free_cells=" + std::to_string(kv.free) +
                         " kv_pool_total_cells=" + std::to_string(kv.total) + "\n";
    int64_t total = 0;
    std::vector<uint8_t> homes;
    std::vector<uint32_t> routed;
    if (expert_map(total, homes, routed)) out += ConsoleStats::map_line("experts", total, homes, routed);
    else if (weight_map(total, homes, routed)) out += ConsoleStats::map_line("weights", total, homes, routed);
    if (basalt::model::ModelSession::TableRows t; table_rows(t)) {
        std::string line = ConsoleStats::table_line(t.held, t.capacity, t.row_bytes, t.asked, t.ssd);
        if (line != table_sent_) out += line, table_sent_ = std::move(line);
    }
    copies_tick(out);
    std::string cards;
    for (const CardFacts& c : card_facts()) {
        char bus[32] = {}, gbps[32] = "-";
        if (cudaDeviceGetPCIBusId(bus, sizeof bus, c.device) != cudaSuccess) continue;
        if (c.h2d_gbps > 0) std::snprintf(gbps, sizeof gbps, "%.1f", c.h2d_gbps);
        cards += (cards.empty() ? "" : ";") + std::string(bus) + "/" + std::to_string(c.expert_slots) + "/" + gbps + "/" +
                 std::to_string(c.expert_bytes >> 20) + "/" + (c.kv_bytes >= 0 ? std::to_string(c.kv_bytes >> 20) : "-") + "/" +
                 std::to_string(c.model_bytes >> 20) + "/" + std::to_string(c.draft_bytes >> 20) + "/" + std::to_string(c.lora_bytes >> 20);
    }
    if (!cards.empty() && cards != cards_sent_) {
        cards_sent_ = cards;
        out += "INFO cards=" + cards + "\n";
    }
    if (out.empty()) return;
    std::fputs(out.c_str(), stdout);
    std::fflush(stdout);
}

bool Runtime::pin_ended_slots() {
    for (size_t b = 0; b < bs.size(); ++b) {
        if (bs[b].pin == 0 || bs[b].active) continue;
        if (!drain_split_pipeline()) return false;
        pin_to_disk(std::exchange(bs[b].pin, 0), (int) b);
    }
    return true;
}

/// The wait between two steps of ModelSession::idle_step.
static constexpr int kIdleStepMs = 20;

Flow Runtime::dispatch() {
    struct EndRequest {
        Runtime& rt;
        ~EndRequest() {
            if (!rt.request_active) return;   // only the command thread changes it
            std::lock_guard<std::mutex> lk(rt.in_mu);
            rt.request_active = false;
            rt.stop_req.store(rt.stdin_lost.load());
        }
    } end_request{*this};
    drain_partial_releases();
    if (!pin_ended_slots()) return Flow::error;
    if (batch_on()) {
        // another admission is on its way: its lines come before the next round (bounded, should the request go away)
        int hold_r = 0;
        if (admit_hold) hold_r = next_line_within(line, kAdmitHoldMs);
        if (hold_r < 0) {
            if (!drain_split_pipeline()) return Flow::error;
            basalt::log::info("basalt serve", "input pipe closed");
            return Flow::quit;
        }
        bool held = hold_r == 1;
        if (held && line == "DNOW") {   // not the awaited admission either: the gate opens (below) and the hold ends
            decision_gate.next_at = 0;
            held = false;
        }
        if (held && line == "TRACE") {   // a TRACE is not the awaited admission: it is answered here (no wait,
            trace_reply(false);          // the slots decode; gaps_flush answers the dump once it ends) and the
            held = false;                // hold ends as if no line had come
        }
        admit_hold = admit_hold && held;
        if (!held && !try_next_line_gated(line)) {
            if (stdin_lost.load()) {
                if (!drain_split_pipeline()) return Flow::error;
                basalt::log::info("basalt serve", "input pipe closed");
                return Flow::quit;
            }
            const BusyScope busy_scope("batch window");
            const BusyClock busy(busy_s, busy_on, busy_from);
            const size_t active = (size_t) std::count_if(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; });
            if (bs.size() == 1) {
                const auto& sl = bs.front();
                if (!sl.swapped && sl.pend.empty() && !sl.stop) prefault_during_decode(sl.p);
                else finish_park_prefault(true);
            }
            lora_tick();   // (the pool's idle unload and retires, a clock read when nothing is due)
            if (!next_batch_window()) return Flow::error;
            if (park_pool_active()) shed_if_low();
            // a slot that ended its request has its last figures out with its BDONE
            stats_tick(active != (size_t) std::count_if(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; }));
            if (!batch_on()) {
                stats_peer_slots();
                slot_session(0).between_requests();
            }
            return Flow::next;
        }
        if (!drain_split_pipeline()) return Flow::error;
        if (!batch_on() && line != "QUIT" && !is_request_line(line)) slot_session(0).between_requests();
    } else {
        if (trace_state_.load() != 0) trace_reply(true);   // a TRACE taken while slots decoded, its dump not
                                                           // finished then: idle now, so wait for it here
        round_end_ = {};   // idle: the gap from here to a later first round is not command work
        // asleep, the GPU is not the engine's to call (sleep_order.hpp): the idle work below, all of which reads it,
        // waits for the WAKE
        if (!asleep) kv_ceiling_note();   // between requests too: the free VRAM also moves without the KV
        // idle: once no line has come for a second (a client's next turn usually comes sooner), the idle conversations
        // whose time is up leave VRAM, one at a time while no line waits. Nothing that stays in a slot or in RAM is
        // written to the disk tier here: it takes a conversation that leaves RAM or that RAM refuses, and what a SLEEP
        // and the exit hand it
        bool got = try_next_line(line), parking = true;
        int park_wait_ms = 0;   // >0: the wait is open only until a conversation ripens for parking, and for that long
        if (!got && !asleep) slot_session(0).between_requests();   // (also after a window no request ran, the start's)
        if (!got && !asleep) drop_unused_conversations();
        if (!got && !asleep && expire_idle_conversations()) stats_tick(true);   // after the read: a turn already waiting keeps its KV
        if (!got && !asleep) lora_tick();
        if (!got && !asleep) prefault_during_idle();
        // what the model still has to finish, before anything below lends a slot or grows the cache; a line ends it
        while (!asleep && !got && slot_session(0).idle_step()) {
            const int r = next_idle_line(kIdleStepMs);
            if (r < 0) { basalt::log::info("basalt serve", "input pipe closed"); return Flow::quit; }
            got = r == 1 || try_next_line(line);
        }
        std::string pe;
        while (!asleep && !got && (parking || park_wait_ms > 0)) {
            const int r = next_idle_line(park_wait_ms > 0 ? park_wait_ms : 1000);
            if (r < 0) { basalt::log::info("basalt serve", "input pipe closed"); return Flow::quit; }
            got = r == 1;
            if (got || (got = try_next_line(line))) break;
            if (parking || park_wait_ms > 0) {
                park_wait_ms = 0;
                finish_park_prefault(true);
                const BusyScope busy_scope("park idle");
                const bool lend = lend_idle_slots(true);   // (a slot lent, or one waiting for its 20 s)
                parking = park_idle_engine(pe) || lend;
                stats_tick(true);   // a slot lent or parked here moved the cards' experts and K/V, and no request comes to say so
            }
            if (!pe.empty()) { emit_err("%s", pe.c_str()); return Flow::error; }
            prefault_during_idle();
            lora_tick();
            slot_session(0).kv_room_take();   // (what the tick's loop gave back is the expert cache's again)
            // Nothing parked, but a conversation idle for less than the park's grace becomes parkable on its own:
            // the wait stays open until it ripens, sized to exactly that, instead of the engine blocking on the pipe
            // here - where a conversation that went quiet at the end of a turn, with no further command to wake the
            // check, kept its KV until something else arrived.  A candidate that is ripe and still not taken (both
            // tiers refused it) gives no reason to stay awake: due is 0, and the wait ends.
            // A lazy loop still loaded does: the tick puts it away when its time is up.
            if (!parking) {
                if ((park_wait_ms = park_wait_ms_for(next_park_due())) == 0) {
                    if (!slot_session(0).loop_loaded()) break;
                    park_wait_ms = 1000;
                }
            }
        }
        // with --conversation-idle-seconds the wait wakes now and then, so an abandoned conversation expires on a quiet engine
        while (!asleep && !got && o.conversation_idle_seconds > 0) {
            const int r = next_idle_line(kExpireCheckMs);
            if (r < 0) { basalt::log::info("basalt serve", "input pipe closed"); return Flow::quit; }
            if ((got = r == 1 || try_next_line(line))) break;
            const BusyScope busy_scope("expire idle");
            if (expire_idle_conversations()) stats_tick(true);
        }
        if (!got && next_idle_line(-1) < 0) { basalt::log::info("basalt serve", "input pipe closed"); return Flow::quit; }
    }
    finish_park_prefault(true);
    // the slots: BSTOP <slot> ends that slot at its next batch window; BGEN <slot> <max_new> ... reads the
    // request's prompt and first token as a GEN 1, then continues it in that slot
    if (line.rfind("BSTOP ", 0) == 0) {
        const int b = std::atoi(line.c_str() + 6);
        if (b >= 0 && b < (int) bs.size()) {
            bs[(size_t) b].stop = true;
            if (bs[(size_t) b].active && bs[(size_t) b].held) {   // no round comes to end it
                end_slot(b, "cancel");
                std::fflush(stdout);
            }
        }
        return Flow::next;
    }
    if (line.rfind("BHOLD ", 0) == 0 || line.rfind("BGO ", 0) == 0) {   // a request of the server's own gives way to the owner's
        hold_slot(std::atoi(line.c_str() + line.find(' ')), line[1] == 'H');
        return Flow::next;
    }
    if (line.rfind("BYIELD", 0) == 0) return Flow::next;   // for a prompt read that has ended meanwhile
    if (line == "DNOW") {   // no reply: with the decision gate shut the next take runs the held decisions (try_next_line_gated took it
        decision_gate.next_at = 0;   // already when slots decode); idle or without a gate it changes nothing
        return Flow::next;
    }
    if (line.rfind("ENC ", 0) == 0 || line.rfind("ENCM ", 0) == 0 || line.rfind("ENCV ", 0) == 0) {   // the in-engine encoder, between requests and windows
        enc_command(line);
        return Flow::next;
    }
    if (line.rfind("VRAM", 0) == 0) {   // between requests, not a request
        std::string verr;
        if (slots_taken()) verr = "VRAM: not while batch slots are decoding";
        else {
            const BusyScope busy_scope("vram");
            shed_park_pool("command");
            vram_command(line, verr, false);
        }
        if (!verr.empty()) std::printf("ERR %s\n", verr.c_str());
        std::fflush(stdout);
        stats_tick(true);   // the cards' expert slots moved
        return Flow::next;
    }
    if (line == "CACHE CLEAR") {   // between requests and windows: nothing in flight holds a parked conversation
        clear_conversation_cache();
        return Flow::next;
    }
    if (is_cache_line(line)) {
        cache_command(line);
        return Flow::next;
    }
    if (line == "EXPERTS") {   // the Engine page's expert matrix
        experts_command();
        return Flow::next;
    }
    if (is_profile_line(line)) {
        profile_command(line);
        return Flow::next;
    }
    if (is_peer_line(line)) {   // the second card's expert tier, lent to a training job and taken back
        peer_command(line, slots_taken());
        if (line != "PEER") stats_tick(true);   // the cards' expert slots moved
        return Flow::next;
    }
    if (is_set_line(line)) {   // a setting read or changed while the engine runs (between requests and windows)
        set_command(line);
        if (line != "SET") stats_tick(true);   // (the experts' copies may change size)
        return Flow::next;
    }
    if (line == "TRACE") {   // a flight-recorder dump on request, at any time (the reader thread set the state)
        // only an idle engine waits here: a wait while slots decode would make every active slot's gap as long
        // as the dump write, and its rounds run on this thread; gaps_flush after a later window answers instead.
        // No-op when a gaps_flush answered it already.
        trace_reply(!batch_on());
        return Flow::next;
    }
    // SLEEP / WAKE, between requests: the expert cache gives its VRAM back down to its smallest size (every
    // expert keeps a RAM copy and the slot it held is remembered), so the process can be suspended with little
    // VRAM left to save; WAKE maps the cache again and puts each expert back in its slot.  Reply: a VRAM line,
    // the last thing a SLEEP does (sleep_order.hpp).
    // SLEEP DEEP, for a job that needs the RAM too: the conversations in RAM go to the disk tier, and what the engine can
    // fill again by itself (the experts' RAM copy above all) goes back to the OS until the WAKE.
    if (line == "SLEEP" || line == "SLEEP DEEP" || line == "WAKE") {
        struct Steps {
            Runtime& rt;
            bool decoding() { return rt.slots_taken(); }
            // each conversation once: its capture reads the GPU, and its file is whole before the GPU state leaves.
            // Each is alone in the writer's queue (an earlier write is waited for), so none is lost to the ones ahead of it
            void write_conversations() {
                const BusyScope busy_scope("spill to disk");
                rt.ckd_finish();
                rt.disk.flush();
                for (size_t i = 0; rt.disk.enabled() && i <= rt.bs.size() && rt.spill_to_disk(false, 1) > 0; ++i)
                    rt.disk.flush();
            }
            void empty_conversation_cache() {
                const BusyScope busy_scope("spill to disk");
                rt.conversations_to_disk();
            }
            void release_host() {
                const BusyScope busy_scope("sleep");
                rt.release_host();
            }
            void restore_host(std::string& err) {
                const BusyScope busy_scope("wake");
                rt.restore_host(err);
            }
            void model(bool down, std::string& err, std::string& reply) {
                const BusyScope busy_scope(down ? "sleep" : "wake");
                if (down) rt.shed_park_pool("command_down");
                rt.sleep_command(down, err, reply);
            }
            // asleep, the driver holds the engine's GPU state in RAM until the wake: the RAM guard judges no reading
            // then (no shed, no admission wait from it), and judges a fresh one at the wake
            void pause_ram_guard(bool paused) { basalt::platform::ram_guard_pause(paused); }
            void send_facts() {
                rt.stats_tick(true);
                rt.kv_ceiling_note();
            }
            void answer(const std::string& text) {
                std::fputs(text.c_str(), stdout);
                std::fflush(stdout);
            }
        } steps{*this};
        // a WAKE that could not fill the RAM again leaves the engine as it was: no idle work, no request, until it is ended
        set_asleep(sleep_or_wake(steps, line != "WAKE", line == "SLEEP DEEP") || host_released);
        return Flow::next;
    }
    if (line == "STATS") {   // the server's console: XSLOT, XMAP, XTABLE and XCOPIES lines from now on (console_stats.hpp)
        stats.on = true;
        stats_tick(true);
        if (!batch_on()) stats_peer_slots();
        return Flow::next;
    }
    if (line == "LORA" || line.rfind("LORA ", 0) == 0) {   // the adapter pool: status, load, unload, add, retire (between requests and windows)
        const BusyScope busy_scope("lora");
        lora_command(line);
        return Flow::next;
    }
    if (line == "PLEPACK" || line.rfind("PLEPACK ", 0) == 0) {   // the knowledge packs: status, add, set, drop (between requests and windows)
        const BusyScope busy_scope("packs");
        ple_pack_command(line);
        return Flow::next;
    }
    if (line == "EXPSET" || line.rfind("EXPSET ", 0) == 0) {   // the expert sets: status, add, drop (between requests and windows)
        const BusyScope busy_scope("experts");
        expert_set_command(line);
        return Flow::next;
    }
    if (line.rfind("LEFT ", 0) == 0) {
        left_command(line);
        return Flow::next;
    }
    if (line.rfind("PMATCH ", 0) == 0 || line.rfind("PFREE ", 0) == 0) {   // a prompt held by handle, between requests and windows
        prompt_command(line);
        return Flow::next;
    }
    if (host_released) {   // the experts' RAM copy may be empty, the KV pool is: only a WAKE fills them
        std::printf("ERR a request before the WAKE of a deep SLEEP\n");
        std::fflush(stdout);
        return Flow::error;
    }
    if (line.rfind("EMB ", 0) == 0) {   // prefill-only embeddings on the pockets: one short pass, between requests and windows
        const BusyScope busy_scope("embed");
        embed_command(line);
        return Flow::next;
    }
    if (line.rfind("ERR_GENT ", 0) == 0) {
        std::printf("ERR %s\n", line.c_str() + 9);
        std::fflush(stdout);
        return Flow::next;
    }
    basalt::platform::ram_guard_pause(false);   // a request without a WAKE first: the guard judges again,
    set_asleep(false);                          // and the idle work runs again
    park_prefault_idle_ = false;
    admit_slot = -1;
    solo_slot = -1;
    if (line.rfind("SGEN ", 0) == 0 || line.rfind("SGENI ", 0) == 0) {   // SGEN <slot> <max_new> ...: a GEN in that slot
        const bool simg = line.rfind("SGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (simg ? 6 : 5), &e1, 10);
        if (!slot0_solo() || bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || e1 == line.c_str() + (simg ? 6 : 5)) {
            drop_gent_ref(*this, e1);
            std::printf("ERR SGEN: no such free slot or slot 0 is not the solo session\n");
            std::fflush(stdout);
            return Flow::next;
        }
        solo_slot = (int) b;
        line = std::string(simg ? "GENI" : "GEN") + e1;
    }
    admit_backfill = false;
    bool decision_read = false;
    if (line.rfind("BGEN ", 0) == 0 || line.rfind("BGENI ", 0) == 0) {
        const bool bimg = line.rfind("BGENI ", 0) == 0;
        char* e1 = nullptr;
        const long b = std::strtol(line.c_str() + (bimg ? 6 : 5), &e1, 10);
        char* e2 = nullptr;
        const long long mn = std::strtoll(e1, &e2, 10);
        // a slotless decision (past the engine's slots, a decision the model has a root for): only the model's pass can answer it
        if (!bs.empty() && !bimg && b >= (long) bs.size() && b < kVirtualSlots && mn == 1 && e2 != e1 && slot_session(0).decision_batch() >= 1) {
            const BusyScope busy_scope("decision pass");
            const BusyClock busy(busy_s, busy_on, busy_from);
            if (decision_pass(line, (int) b, true)) return Flow::next;
            drop_gent_ref(*this, e2);
            std::printf("ERR BGEN: no slotless answer for slot %ld (a decision with a mark and a root of its own, in the pass's pockets)\n", b);
            std::fflush(stdout);
            return Flow::next;
        }
        if (bs.empty() || b < 0 || b >= (long) bs.size() || bs[(size_t) b].active || mn < 1 || e2 == e1) {
            drop_gent_ref(*this, e2);
            std::printf("ERR BGEN: no such free slot (%d slots) or a bad max_new\n", o.batch);
            std::fflush(stdout);
            return Flow::next;
        }
        admit_slot = (int) b;
        admit_max_new = mn;
        std::string rest(e2);
        const size_t more = rest.find(" more=1");
        admit_hold = more != std::string::npos;
        if (admit_hold) rest.erase(more, 7);
        const size_t backfill = rest.find(" backfill=1");
        admit_backfill = backfill != std::string::npos;
        if (admit_backfill) {
            rest.erase(backfill, sizeof(" backfill=1") - 1);
            // Reject before bind can move the parked read's running state and checkpoint chain.
            if (bs[(size_t) b].partial) {
                drop_gent_ref(*this, e2);
                basalt::log::info("basalt batch", "backfill waits: slot %ld holds a partial read", b);
                std::printf("BWAIT %ld\n", b);
                admit_slot = -1;
                admit_hold = false;
                std::fflush(stdout);
                return Flow::next;
            }
        }
        if (!bimg && !admit_hold && !admit_backfill) {   // a decision: the model's slotless pass may answer it (with the ones waiting)
            const BusyScope busy_scope("decision pass");
            const BusyClock busy(busy_s, busy_on, busy_from);
            if (decision_pass(line, (int) b)) {
                admit_slot = -1;
                return Flow::next;
            }
        }
        line = std::string(bimg ? "GENI 1" : "GEN 1") + rest;
        decision_read = !bimg && !admit_hold && !admit_backfill && mn == 1 && decision_gated_line("BGEN " + std::to_string(b) + " 1" + rest);
    }
    if (line == "QUIT") return Flow::quit;
    // the watchdog watches a request from here until this iteration ends, whichever way it ends
    const BusyScope busy_scope("request");
    const BusyClock busy(busy_s, busy_on, busy_from);
    if (!decision_read) {
        const Flow flow = run_request();
        if (flow == Flow::next && !batch_on()) slot_session(0).between_requests();
        return flow;
    }
    // a decision read on a real slot (no pass answered it): beside decoding slots its run time counts against the gate's budget
    const bool chat = batch_on();
    decision_held_since = Clock::time_point{};
    const Clock::time_point t0 = Clock::now();
    const Flow flow = run_request();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    decision_gate.ran(chat, gate_now_ms(), ms);
    if (chat) basalt::log::info("basalt serve", "decision read: %.1f ms; chat active, the next decision waits %.0f ms", ms, decision_gate.wait_ms(true, gate_now_ms()));
    if (flow == Flow::next && !batch_on()) slot_session(0).between_requests();
    return flow;
}

}  // namespace basalt::program::serve

// src/program/serve/decision_pass.cpp - decisions answered by the model's slotless pass, ahead of the request flow.
//
// A decision (decision_batch.hpp: a one-token greedy pick among label ids, its system prompt a stored root of the model) that the
// engine takes while others wait in the input queue is read together with them in one pass (ModelSession::decide), no slot touched.
// The pass answers the request it took and the waiting ones at once; each answer is kept by its prompt's handle and printed when
// that request's own line is taken, the lines in the order the serial path prints them, so every request keeps its own PT / RESUME
// / REUSED / P / T / DONE / BADM block and the order of the queue.  A prompt of which more has to be read first (its system prompt is new, or it is
// long) is read in parts, one pass each, and its line goes back to the head of the queue after each (decision_part), so that the chats' windows
// run in between.  Anything else (no waiting decision for a real slot, another profile, an error of the pass) takes the ordinary path.
#include "decision_batch.hpp"
#include "logprobs.hpp"
#include "state.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <map>

namespace basalt::program::serve {

namespace {
constexpr size_t kDoneMax = 64;      // answers kept for lines that never come
constexpr int kPassMax = 16;         // decisions in one pass
}  // namespace

// the lines of a decision the pass answered, as the serial path prints them
void Runtime::decision_emit(int slot, const DecisionDone& r) {
    if (r.pt) std::printf("PT %lld 1\n", (long long) r.n);
    std::printf("RESUME %lld\n", (long long) r.mark);
    std::printf("REUSED %lld\n", (long long) r.mark);
    std::printf("P%s\n", r.fields.c_str());
    std::printf("T %d\n", (int) r.tok);
    std::printf("DONE 1 %lld %.1f 0.0 %s 0 0 %lld 0 0 0 0 0.0 %lld 0 1\n", (long long) r.n, r.ms, r.stop ? "stop" : "length",
                (long long) r.mark, (long long) (r.n - r.mark));
    std::printf("BADM %d 0\n", slot);
    std::fflush(stdout);
}

// the request's tokenized prompt is spent, and the unclaimed ones before it (as the request's parse does)
static void drop_gent(Runtime& rt, uint64_t seq) {
    std::lock_guard<std::mutex> lk(rt.gent_mu);
    const auto it = rt.gent_ids.find(seq);
    if (it != rt.gent_ids.end()) rt.gent_ids.erase(rt.gent_ids.begin(), std::next(it));
}

// `line`: a BGEN line the engine took, `slot` its slot (a free one; or, with `virt`, a number past the engine's slots: a slotless
// decision, which only the pass can answer, alone too).  True: the request is answered (its lines are out, or its answer was kept
// from a pass an earlier request led); false: the ordinary path takes it (never for `virt`: its caller says there is no answer),
// nothing has changed.
bool Runtime::decision_pass(const std::string& line, int slot, bool virt) {
    DecisionLine d;
    if (!decision_shape(line, d) || !d.plain) return false;
    basalt::model::ModelSession& ses = slot_session(0);
    const int cap = std::min(ses.decision_batch(), kPassMax);
    if (cap < (virt ? 1 : 2)) return false;   // a pass of one is the serial path's (a slotless decision has no other)
    const bool cards = ses.has_quality_modes() && (d.mode < 0 ? default_dmode : d.mode) == 2;   // (one mode a pass: it is in the profile)
    const int made = ses.runs_made();
    const auto runs_of = [made](const DecisionLine& l) { return l.runs == made ? 0 : l.runs; };   // (as Request: all of them is the model itself)
    const auto slot_free = [&](int s) {   // a slot of the engine: idle; past them: a slotless decision's number
        return s >= 0 && ((size_t) s < bs.size() ? !bs[(size_t) s].active && !bs[(size_t) s].partial : s < kVirtualSlots);
    };
    // an answer an earlier pass kept for this line
    if (const auto it = decision_done.find(d.key()); it != decision_done.end()) {
        const DecisionDone r = std::move(it->second);
        decision_done.erase(it);
        if (d.seq != 0) drop_gent(*this, d.seq);
        decision_emit(slot, r);
        return true;
    }
    if (!slot_free(slot)) return false;
    // the prompts and marks of this request and of the waiting ones, by the line's key
    struct Ask { std::vector<int32_t> ids; int64_t mark = 0, rows = 0; };
    std::map<uint64_t, Ask> ask_of;
    const auto ready = [&](const DecisionLine& l, int sl) -> int64_t {   // ModelSession::decision_ready of a line
        if (!l.plain || l.runs > made) return -1;
        std::vector<int32_t> ids;
        int64_t mark = l.mark;
        {
            std::lock_guard<std::mutex> lk(gent_mu);
            if (l.seq != 0) {
                const auto it = gent_ids.find(l.seq);
                if (it == gent_ids.end()) return -1;
                ids = it->second;
            } else {
                const auto it = prompts.find(l.handle);
                if (it == prompts.end() || it->second.media) return -1;
                ids = it->second.ids;
                if (mark < 0) mark = it->second.mark;
            }
        }
        const int64_t n = (int64_t) ids.size();
        if (mark < 2 || mark >= n || n + 9 > slot_context((size_t) sl < bs.size() ? sl : 0)) return -1;
        const int64_t rows = ses.decision_ready(ids.data(), n, mark, l.ucen, l.lora, l.lora_w.w.data(), cards, runs_of(l));
        if (rows >= 0) ask_of[l.key()] = {std::move(ids), mark, rows};
        return rows;
    };
    const auto prompt_of = [&](const DecisionLine& l) {
        const Ask& a = ask_of[l.key()];
        return basalt::model::ModelSession::DecisionPrompt{a.ids.data(), (int64_t) a.ids.size(), a.mark, l.ucen, l.lora, l.lora_w.w.data(), cards, runs_of(l)};
    };
    const int64_t lead_rows = ready(d, slot);
    if (lead_rows < 0 || (lead_rows == 0 && !virt)) return false;
    if (lead_rows == 0) return decision_part(line, d.key(), prompt_of(d));
    const auto shares = [&](const DecisionLine& l) { return (int64_t) ask_of[l.key()].ids.size() <= ses.decision_cap(); };
    std::deque<std::string> waiting;
    {
        std::lock_guard<std::mutex> lk(in_mu);
        waiting = in_lines;
    }
    GatherLimits lim;
    lim.max_seqs = shares(d) ? cap : 1;
    lim.max_rows = ses.decision_rows();
    if (lead_rows > lim.max_rows) return false;
    const std::vector<size_t> take = gather_decisions(
        waiting, d, lead_rows, lim,
        slot_free, [&](const DecisionLine& l) { const int64_t rows = ready(l, l.slot); return rows > 0 && !shares(l) ? 0 : rows; },
        [&](int s) { return s >= 0 && (size_t) s < bs.size() && bs[(size_t) s].active; });
    if (take.empty() && !virt) return false;
    // the pass: this request first, then the waiting ones in queue order
    std::vector<DecisionLine> lines{d};
    for (const size_t i : take) {
        DecisionLine l;
        decision_shape(waiting[i], l);
        lines.push_back(l);
    }
    std::vector<basalt::model::ModelSession::DecisionPrompt> asks;
    std::vector<std::vector<int32_t>> lpids(lines.size());
    for (size_t i = 0; i < lines.size(); ++i) {
        std::string err;
        if (!parse_lpids(lines[i].lpids, n_vocab, lpids[i], err)) return false;   // (the ordinary path says why)
        asks.push_back(prompt_of(lines[i]));
    }
    std::vector<basalt::model::ModelSession::DecisionPick> picks;
    const bool chat = batch_on();   // a slot decodes: the gate's budget (decision_batch.hpp) counts this pass
    const double waited = decision_held_since == Clock::time_point{}
                              ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - decision_held_since).count();
    decision_held_since = Clock::time_point{};
    const auto t0 = std::chrono::steady_clock::now();
    const basalt::model::Result res = ses.decide(asks, [&] { return halted(); }, picks);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!res.ok() || picks.size() != lines.size()) {
        basalt::log::warn("basalt serve", "decision pass of %zu failed (%s); the requests take the ordinary path", lines.size(),
                          res.message.c_str());
        return false;
    }
    int64_t rows = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
        const float row[2] = {picks[i].lp, picks[i].lse};
        DecisionDone r;
        r.fields = lpid_fields(row, picks[i].logits, picks[i].pick, lpids[i]);
        r.tok = picks[i].pick;
        r.n = asks[i].n;
        const int64_t read = ask_of[lines[i].key()].rows;
        const bool parts = decision_under_way.key == lines[i].key();
        r.mark = parts ? decision_under_way.from : r.n - read;
        r.ms = ms + (parts ? decision_under_way.ms : 0.0);
        if (parts) decision_under_way = {};
        r.pt = lines[i].seq != 0;
        r.stop = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) picks[i].pick) != o.eos_ids.end();
        rows += read;
        if (i == 0) {
            if (lines[0].seq != 0) drop_gent(*this, lines[0].seq);
            decision_emit(slot, r);
        } else {
            decision_done[lines[i].key()] = std::move(r);
        }
    }
    while (decision_done.size() > kDoneMax) decision_done.erase(decision_done.begin());
    decision_gate.ran(chat, gate_now_ms(), ms);
    if (chat)
        basalt::log::info("basalt serve", "decision pass: %zu decisions, %lld rows, %.1f ms; chat active, waited %.0f ms for chat, next in %.0f ms",
                          lines.size(), (long long) rows, ms, waited, decision_gate.wait_ms(true, gate_now_ms()));
    else
        basalt::log::info("basalt serve", "decision pass: %zu decisions, %lld rows, %.1f ms", lines.size(), (long long) rows, ms);
    return true;
}

// One part of the read of `line`'s prompt (ModelSession::decision_grow), then the line waits at the head of the queue again: an idle engine takes it at
// once, beside chats the gate opens when their windows have had as long.  False: the part failed, nothing was answered.
bool Runtime::decision_part(const std::string& line, uint64_t key, const basalt::model::ModelSession::DecisionPrompt& prompt) {
    const bool chat = batch_on();
    const double t0 = gate_now_ms();
    int64_t have = 0;
    const basalt::model::Result res = slot_session(0).decision_grow(prompt, [&] { return halted(); }, have);
    const double ms = gate_now_ms() - t0;
    if (!res.ok()) {
        decision_under_way = {};
        basalt::log::warn("basalt serve", "decision pass: reading ahead failed (%s); the request takes the ordinary path", res.message.c_str());
        return false;
    }
    if (decision_under_way.key != key) decision_under_way = {key, have, 0.0};
    decision_under_way.ms += ms;
    decision_gate.part(chat, t0 + ms, ms);
    basalt::log::info("basalt serve", "decision pass: a part of a prompt of %lld tokens, on from %lld, %.1f ms%s", (long long) prompt.n, (long long) have, ms,
                      chat ? "; chat active" : "");
    std::lock_guard<std::mutex> lk(in_mu);
    in_lines.push_front(line);
    if (!chat) --requests_taken;   // (it is taken, and counted, once more)
    return true;
}

}  // namespace basalt::program::serve

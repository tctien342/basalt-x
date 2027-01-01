// src/program/serve/decision_batch.hpp - which waiting requests read their prompts in one pass (header-only, CPU).
//
// The server sends every decision (a one-token answer picked among a few label ids) as `BGEN <slot> 1 lpids=... wread=0
// turn=0 keep=0 [mark=N] [more=1] @<seq>`: its prompt is read whole through the prompt path and the slot is released after
// the pick.  Such requests may share one slotless pass (the model's decide: each prompt resumes from a stored root of its
// first `mark` tokens in a pocket of its own, no slot).  This file is the pure part: whether a line has that shape, which of
// the lines waiting in the input queue join the request the engine just took, and the rows' layout.  It touches no queue and
// no session.
#pragma once

#include "basalt/model/segments.hpp"
#include "basalt/model/lora_weights.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <string>
#include <string_view>
#include <vector>

namespace basalt::program::serve {

/// `rope_profile=` of GEN and PMATCH/LEFT, -1 when it is no profile; admission checks which ones this engine has.
inline int parse_rope_profile(std::string_view value) {
    return value.size() == 1 && value[0] >= '0' && value[0] <= '2' ? value[0] - '0' : -1;
}
/// The RoPE profile in a conversation profile (`cvec`, state.hpp): rows rotated by another profile are another model's cells.
/// Profile 0 has no bit. Bit 29 is an adapter's in an engine without a profile 2.
inline constexpr uint32_t kRopeProfile1Bit = 0x40000000u;
inline constexpr uint32_t kRopeProfile2Bit = 0x20000000u;
inline constexpr uint32_t rope_profile_bits(int profile) {
    return profile == 1 ? kRopeProfile1Bit : profile == 2 ? kRopeProfile2Bit : 0u;
}
/// The bits an engine with `profiles` RoPE profiles keeps for them (without profiles bit 30 is nobody's).
inline constexpr uint32_t rope_profile_mask(int profiles) { return kRopeProfile1Bit | (profiles == 3 ? kRopeProfile2Bit : 0u); }
/// What a conversation's files say its profile stood for (`content`: the adapters' digest). With three profiles, 1 and 2 are
/// marked: the same bits stand for the run's own scaling (1) or for an adapter (2) in files of an engine started otherwise.
/// Profile 0 is never marked, so its files are the ones every engine reads and writes.
inline constexpr uint64_t rope_profile_content(uint64_t content, uint32_t cvec, int profiles) {
    return profiles == 3 && (cvec & rope_profile_mask(profiles)) != 0 ? content ^ 0x9d3f5b1c72e8a647ull : content;
}

/// A decision request line, parsed.
struct DecisionLine {
    int slot = -1;
    uint64_t seq = 0;       ///< the tokenized prompt's handle (`@<seq>`, a GENT request's text)
    uint64_t handle = 0;    ///< or the held prompt's (`#<handle>`, no ids after it: what the bridge sends); the mark is then the prompt's
    /// what the answer of the line is kept under
    uint64_t key() const { return seq != 0 ? seq : (handle | (1ull << 63)); }
    int mode = -1;          ///< `qmode=`: 0 quality, 2 performance (-1: the engine's setting)
    int runs = 0;           ///< `runs=N`: fewer repeated runs than the model was made with (ModelSession::runs_made), 0: all
    std::string profile;    ///< the keys that change how the prompt is read: ucen, lora, cvec, qmode, runs; equal for one pass
    int64_t mark = -1;      ///< `mark=N`: the first N tokens are the system prompt every decision of its arm shares (-1: none)
    std::string lpids;      ///< the `lpids=` value: the label token ids
    bool plain = false;     ///< no control vector (`cvec=1`): the settings a stored root is read with are the ucen flag and the LoRA mask
    bool ucen = false;      ///< `ucen=1`
    uint32_t lora = 0;      ///< the `lora=` mask (hex)
    basalt::model::LoraWeights lora_w;   ///< the `lweights=` factors
};

/// Whether `line` is a decision: `BGEN <slot> 1` with a tokenized prompt, `lpids=`, `wread=0`, `turn=0` and `keep=0`, greedy, and no
/// key that changes what the read or the pick does (a reply, a score, a looped read, a backfill that may wait, a bias, a grammar, a
/// penalty or a sampling filter).  A mark is allowed (a stop the read makes anyway).
inline bool decision_shape(const std::string& line, DecisionLine& out) {
    if (line.rfind("BGEN ", 0) != 0) return false;
    const char* p = line.c_str() + 5;
    char* e = nullptr;
    const long slot = std::strtol(p, &e, 10);
    if (e == p || slot < 0) return false;
    p = e;
    const long long max_new = std::strtoll(p, &e, 10);
    if (e == p || max_new != 1) return false;
    out = DecisionLine{};
    bool lpids = false, wread0 = false, turn0 = false, keep0 = false;
    std::string ucen = "0", lora = "0", cvec = "1", lweights;
    uint64_t seq = 0, handle = 0;
    for (p = e; *p != '\0';) {
        while (*p == ' ') ++p;
        const char* t = p;
        while (*p != '\0' && *p != ' ') ++p;
        if (p == t) break;
        const std::string tok(t, (size_t) (p - t));
        if (tok[0] == '@') { seq = std::strtoull(tok.c_str() + 1, nullptr, 10); continue; }
        if (tok[0] == '#') {   // a held prompt (its ids and mark are the engine's to look up), with no ids of the request's own after it
            if (tok.find('+') != std::string::npos) return false;
            handle = std::strtoull(tok.c_str() + 1, nullptr, 10);
            continue;
        }
        if (tok == "more=1") continue;
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) return false;
        const std::string key = tok.substr(0, eq), val = tok.substr(eq + 1);
        if (key == "lpids") { lpids = !val.empty(); out.lpids = val; }
        else if (key == "wread") wread0 = val == "0";
        else if (key == "turn") turn0 = val == "0";
        else if (key == "keep") keep0 = val == "0";
        else if (key == "ucen") ucen = val;
        else if (key == "lora") lora = val;
        else if (key == "lweights") {
            const std::string stored = val;
            std::string werr;
            if (!basalt::model::lora_weights_parse(stored, out.lora_w, werr)) return false;
            lweights = stored;
        }
        else if (key == "cvec") cvec = val;
        else if (key == "qmode") {
            if (val != "0" && val != "2") return false;
            out.mode = val == "2" ? 2 : 0;
        }
        else if (key == "runs") {
            if (val.size() != 1 || val[0] < '1' || val[0] > '9') return false;
            out.runs = val[0] - '0';
        }
        else if (key == "rscale") return false;   // (a test's factor: no root is read with it)
        else if (key == "packs" || key == "experts" || key == "expkeep") return false;   // knowledge packs, an expert set: the ordinary path reads them
        else if (key == "rope_profile") { if (parse_rope_profile(val) != 0) return false; }   // the slotless pass reads with profile 0 only
        else if (key == "mark") out.mark = std::strtoll(val.c_str(), nullptr, 10);
        else if (key == "temperature") { if (std::strtof(val.c_str(), nullptr) != 0.0f) return false; }
        else if (key == "reply" || key == "gprompt" || key == "ppl" || key == "ppl_t" || key == "score" || key == "score_top" ||
                 key == "backfill" || key == "loop" || key == "loop_mode" || key == "loop_phase" || key == "loop_close" ||
                 key == "loop_tool" || key == "logit_bias" || key == "grammar" || key == "think_wide" || key == "think_hold" || key == "qcall" || key == "penalty_last_n" ||
                 key == "penalty_repeat" || key == "penalty_freq" || key == "penalty_present" || key == "tfs" || key == "typ" ||
                 key == "top_a" || key == "xtc_p" || key == "xtc_t" || key == "dyna_lo" || key == "dyna_hi" || key == "dyna_exp" ||
                 key == "sm_f" || key == "sm_c")
            return false;
        // (top_p, top_k, min_p, seed, relax, clip, logprobs: nothing of a greedy pick of one token)
    }
    if (!lpids || !wread0 || !turn0 || !keep0 || (seq == 0 && handle == 0) || (seq != 0 && handle != 0)) return false;
    out.slot = (int) slot;
    out.seq = seq;
    out.handle = handle;
    out.profile = "ucen=" + ucen + " lora=" + lora + " cvec=" + cvec + (lweights.empty() ? "" : " lweights=" + lweights) +
                  (out.mode < 0 ? "" : " qmode=" + std::to_string(out.mode)) + (out.runs == 0 ? "" : " runs=" + std::to_string(out.runs));
    out.ucen = ucen == "1";
    out.lora = (uint32_t) std::strtoul(lora.c_str(), nullptr, 16);
    out.plain = cvec == "1";
    return true;
}

struct GatherLimits {
    int max_seqs = 8;           ///< sequences in one pass, the first included
    int64_t max_rows = 2048;    ///< rows in one pass: what one chunk of the prompt path holds
};

/// The lines after the request the engine took, in queue order, that read in the same pass: indexes into `lines`, ascending.
/// A line joins when it is a decision of the same profile for a slot that is not the request's, not taken already, and
/// `free_slot` (the slot is idle), `rows_of(line)` (the rows it reads; 0: not in this pass, < 0: never in one)
/// and the limits allow.  The queue keeps its order: the first line that does not join (any other command, a decision that
/// does not fit) ends the search, except a decision the pass cannot read at all (`rows_of` < 0: too long for a pocket, its prompt
/// gone), which is passed over and left for the ordinary path, except the lines that change nothing a read runs (`TRACE`, `PFREE`, and a `BSTOP` of a slot
/// that is not running), which are passed over as prompt_window_queue does.  The request's own rows (`lead_rows`) count.
template <class FreeSlot, class RowsOf, class Running>
inline std::vector<size_t> gather_decisions(const std::deque<std::string>& lines, const DecisionLine& lead, int64_t lead_rows,
                                            const GatherLimits& lim, FreeSlot free_slot, RowsOf rows_of, Running running) {
    std::vector<size_t> take;
    std::vector<int> slots{lead.slot};
    int64_t rows = lead_rows;
    for (size_t i = 0; i < lines.size() && (int) slots.size() < lim.max_seqs; ++i) {
        const std::string& l = lines[i];
        if (l == "TRACE" || l == "DNOW" || l.rfind("PFREE ", 0) == 0) continue;
        if (l.rfind("BSTOP ", 0) == 0) {
            if (running(std::atoi(l.c_str() + 6))) break;
            continue;
        }
        DecisionLine d;
        if (!decision_shape(l, d) || d.profile != lead.profile) break;
        bool again = false;
        for (const int s : slots) again = again || s == d.slot;
        const int64_t n = rows_of(d);
        if (n == 0) break;      // more of it has to be read first, or it is read alone: its turn comes, and no answer goes out before its own
        if (n < 0) continue;    // too long for a pocket, or its prompt is gone: the serial path answers it when its line comes; the ones behind it still join
        if (again || !free_slot(d.slot) || rows + n > lim.max_rows) break;
        slots.push_back(d.slot);
        rows += n;
        take.push_back(i);
    }
    return take;
}

/// While a chat request decodes, a decision waits for the window that runs and no longer; only a long run of decisions is held to this share of the
/// engine's time: one in kDecisionDutyOneIn.  A pass of `ms` (a part of a long read, or a decision read on a real slot) owes the chats' windows
/// (kDecisionDutyOneIn - 1) * ms, and the next one is held back while more than kDecisionOweMs is owed.  Fixed constants of the engine: no key, no flag.
inline constexpr int kDecisionDutyOneIn = 3;
inline constexpr double kDecisionOweMs = 10000;
/// After each pass the gate is shut for a moment, in which the batch loop finds every decision held and runs a window: never two passes in a row.
inline constexpr double kDecisionGapMs = 5;

/// The gate: decisions wait only while chat is active.  Times in ms on one clock.
struct DecisionGate {
    double next_at = 0;
    double paid_at = 0;   ///< when the windows have had what the passes so far owe them
    double wait_ms(bool chat, double now) const { return chat ? std::max({0.0, next_at - now, paid_at - kDecisionOweMs - now}) : 0.0; }
    bool open(bool chat, double now) const { return wait_ms(chat, now) == 0; }
    /// A run of `ms` that ended at `end`: with no chat it changes nothing.
    void ran(bool chat, double end, double ms) {
        if (!chat) return;
        next_at = end + kDecisionGapMs;
        paid_at = std::max(paid_at, end - ms) + kDecisionDutyOneIn * ms;   // (the pass's own time and what it owes)
    }
    /// DNOW: the next pass waits for nothing.
    void open_once() { next_at = paid_at = 0; }
};

/// A line the gate holds back while it is shut: a decision the pass or the serial read answers (`plain`, no `more=1` hold: that
/// line belongs to the admission after it).  The caller also exempts a decision whose answer is already kept.
inline bool decision_gated_line(const std::string& line) {
    DecisionLine d;
    return decision_shape(line, d) && d.plain && line.find(" more=1") == std::string::npos;
}

/// `DNOW` (the server's: a chat request is waiting for the decision pipeline's control): no reply, the gate opens once.  The line is
/// consumed wherever it is in the queue; true if there was one (the caller then opens the gate: `DecisionGate::open_once`).
inline bool take_dnow(std::deque<std::string>& lines) {
    const size_t before = lines.size();
    for (auto it = lines.begin(); it != lines.end();) it = *it == "DNOW" ? lines.erase(it) : it + 1;
    return lines.size() != before;
}

/// The index of the line the engine takes next from the queue: the first when the gate is open, else the first line that is not
/// held back (a chat request does not wait behind decisions); npos: every line is held, the engine runs a decode window instead.
template <class Held>
inline size_t next_line_index(const std::deque<std::string>& lines, bool open, Held held) {
    for (size_t i = 0; i < lines.size(); ++i)
        if (open || !held(lines[i])) return i;
    return std::string::npos;
}

/// One sequence of a pass: its slot, the position it resumes at, the rows it reads, and the two tokens before its first row.
struct DecisionRead {
    int slot = -1;
    int64_t pos = 0;
    int64_t rows = 0;
    int32_t prev[2] = {-1, -1};
};

/// The rows' layout of a pass: the sequences' rows one after the other, in the order given (the request the engine took first).
inline std::vector<basalt::model::RowSegment> decision_segments(const std::vector<DecisionRead>& reads) {
    std::vector<basalt::model::RowSegment> out;
    int64_t row = 0;
    for (const DecisionRead& r : reads) {
        basalt::model::RowSegment g;
        g.row0 = row;
        g.n = r.rows;
        g.pos = r.pos;
        g.prev[0] = r.prev[0];
        g.prev[1] = r.prev[1];
        out.push_back(g);
        row += r.rows;
    }
    return out;
}

}  // namespace basalt::program::serve

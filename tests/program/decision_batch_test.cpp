// tests/program/decision_batch_test.cpp - which waiting requests share one prompt pass, and the rows' layout (header-only, CPU).
#include "program/serve/decision_batch.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace basalt::program::serve;
using basalt::model::RowSegment;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

std::string dec(int slot, int seq, const std::string& extra = "") {
    return "BGEN " + std::to_string(slot) + " 1 lpids=1,2,3 wread=0 turn=0 keep=0" + extra + " @" + std::to_string(seq);
}

void test_rope_profiles() {
    check(parse_rope_profile("0") == 0 && parse_rope_profile("1") == 1 && parse_rope_profile("2") == 2, "the three profiles parse");
    check(parse_rope_profile("") < 0 && parse_rope_profile("3") < 0 && parse_rope_profile("-1") < 0 && parse_rope_profile("2x") < 0 &&
              parse_rope_profile("02") < 0,
          "anything else is no profile");
    check(rope_profile_bits(0) == 0 && rope_profile_bits(1) == 1u << 30 && rope_profile_bits(2) == 1u << 29,
          "profile 0 has no bit, 1 the bit it always had, 2 its own");
    // the adapters' bits (mask bit i is profile bit i + 1): 28 of them end below profile 2's, 29 below profile 1's; bit 31 is the loop's
    check((((1u << 28) - 1) << 1 & rope_profile_mask(3)) == 0 && (((1u << 29) - 1) << 1 & rope_profile_mask(2)) == 0 &&
              (rope_profile_mask(3) & 0x80000001u) == 0,
          "no adapter, loop or ucen bit is a profile's");
    // what the files of a parked conversation say
    const uint64_t adapters = 0x1234;
    bool same = true;
    for (const uint32_t cvec : {0u, 1u, 7u, 1u | 1u << 29, 1u | 1u << 30, 0x80000001u})
        for (const int profiles : {1, 2})
            same = same && rope_profile_content(0, cvec, profiles) == 0 && rope_profile_content(adapters, cvec, profiles) == adapters;
    check(same, "an engine with one or two profiles names its files as it did");
    check(rope_profile_content(0, 1, 3) == 0 && rope_profile_content(adapters, 7, 3) == adapters && rope_profile_content(0, 0x80000001u, 3) == 0,
          "with three profiles, profile 0's files are still the ones every engine reads");
    check(rope_profile_content(0, 1u | rope_profile_bits(1), 3) != 0 && rope_profile_content(adapters, 1u | rope_profile_bits(2), 3) != adapters,
          "with three profiles, 1 and 2 never match files whose bits 30 and 29 meant something else");
}

void test_shape() {
    DecisionLine d;
    check(decision_shape(dec(3, 7), d) && d.slot == 3 && d.seq == 7, "a decision line parses: slot and handle");
    check(decision_shape(dec(3, 7, " more=1"), d), "more=1 is the server's hold flag, not a key of the read");
    check(decision_shape(dec(3, 7, " temperature=0 seed=4 top_k=5 top_p=0.9"), d), "a greedy pick: the filters and the seed change nothing");
    check(!decision_shape(dec(3, 7, " temperature=0.5"), d), "a sampled pick is the request's own");
    check(!decision_shape(dec(3, 7, " penalty_repeat=1.1"), d) && !decision_shape(dec(3, 7, " logit_bias=1:2"), d) &&
              !decision_shape(dec(3, 7, " grammar=x"), d),
          "a penalty, a bias or a grammar changes the pick");
    check(!decision_shape("BGEN 3 2 lpids=1 wread=0 turn=0 keep=0 @7", d), "max_new 2 is not a decision");
    check(!decision_shape("BGEN 3 1 wread=0 turn=0 keep=0 @7", d), "no lpids: not a decision");
    check(!decision_shape("BGEN 3 1 lpids=1 turn=0 keep=0 @7", d), "wread not 0: the tail goes through windows");
    check(!decision_shape("BGEN 3 1 lpids=1 wread=0 keep=0 @7", d), "turn not 0: a turn checkpoint stop");
    check(!decision_shape("BGEN 3 1 lpids=1 wread=0 turn=0 @7", d), "keep not 0: the slot would keep the conversation");
    check(decision_shape(dec(3, 7, " mark=40"), d) && d.mark == 40 && d.lpids == "1,2,3", "a mark is the root's length; the label ids are kept");
    check(decision_shape(dec(3, 7), d) && d.mark == -1 && d.plain && !d.ucen && d.lora == 0, "no mark: -1; no control vector: plain");
    check(decision_shape(dec(3, 7, " ucen=1"), d) && d.plain && d.ucen && decision_shape(dec(3, 7, " lora=1f"), d) && d.plain && d.lora == 0x1f &&
              !(decision_shape(dec(3, 7, " cvec=2"), d) && d.plain),
          "ucen and a LoRA mask are read by the pass; a control vector is not");
    check(!decision_shape(dec(3, 7, " backfill=1"), d), "a backfill may wait: no");
    {
        DecisionLine own, best, fast;
        check(decision_shape(dec(3, 7), own) && own.mode == -1 && decision_shape(dec(3, 7, " qmode=0"), best) && best.mode == 0 &&
                  decision_shape(dec(3, 7, " qmode=2"), fast) && fast.mode == 2 && !decision_shape(dec(3, 7, " qmode=1"), d),
              "a decision's mode: quality, performance, or the engine's setting");
        check(own.profile != best.profile && best.profile != fast.profile && own.profile != fast.profile, "a pass has one mode");
    }
    {
        DecisionLine all, one, two;
        check(decision_shape(dec(3, 7), all) && all.runs == 0 && decision_shape(dec(3, 7, " runs=1"), one) && one.runs == 1 &&
                  decision_shape(dec(3, 7, " runs=2"), two) && two.runs == 2,
              "fewer repeated runs: the line says how many");
        check(all.profile != one.profile && one.profile != two.profile && all.profile != two.profile, "a pass has one count of runs");
        check(!decision_shape(dec(3, 7, " runs=0"), d) && !decision_shape(dec(3, 7, " runs=x"), d) && !decision_shape(dec(3, 7, " runs=12"), d) &&
                  !decision_shape(dec(3, 7, " runs=1 rscale=2"), d),
              "a count the request would refuse, or a test's factor: not for the pass");
    }
    check(!decision_shape(dec(3, 7, " loop=1"), d), "a looped read: no");
    check(decision_shape(dec(3, 7, " rope_profile=0"), d) && d.plain, "native RoPE (profile 0): the slotless pass reads it");
    check(!decision_shape(dec(3, 7, " rope_profile=1"), d) && !decision_shape(dec(3, 7, " rope_profile=2"), d) &&
              !decision_shape(dec(3, 7, " rope_profile=3"), d),
          "a stretched profile's read: not for the pass (it reads with native RoPE)");
    check(!decision_shape(dec(3, 7, " packs=00000000000000aa:1"), d), "a read with knowledge packs: not for the pass (it reads the stock table)");
    check(decision_shape("BGEN 3 1 lpids=1 wread=0 turn=0 keep=0 #5", d) && d.handle == 5 && d.seq == 0 && d.mark == -1 &&
              d.key() == (5ull | (1ull << 63)),
          "a held prompt (what the bridge sends): its handle is the key, the mark is the prompt's");
    check(!decision_shape("BGEN 3 1 lpids=1 wread=0 turn=0 keep=0 #5+9,10", d), "a held prompt with ids of the request's own: no");
    check(!decision_shape("BGEN 3 1 lpids=1 wread=0 turn=0 keep=0 #5 @7", d), "a handle and a text handle: no");
    check(!decision_shape("BGEN 3 1 lpids=1 wread=0 turn=0 keep=0 1,2,3", d), "ids on the line, not a tokenized text: no");
    check(!decision_shape("BGENI 3 1 lpids=1 wread=0 turn=0 keep=0 @7", d), "a picture request: no");
    check(!decision_shape("GEN 1 lpids=1 wread=0 turn=0 keep=0 @7", d), "a solo GEN: no");
    DecisionLine a, b, c;
    decision_shape(dec(1, 1), a);
    decision_shape(dec(2, 2, " ucen=1"), b);
    decision_shape(dec(3, 3, " lora=1f"), c);
    check(a.profile != b.profile && a.profile != c.profile && b.profile != c.profile, "ucen and lora change the profile");
}

struct Env {
    std::map<uint64_t, int64_t> rows;
    std::map<int, bool> busy;   // slot -> not idle
    std::map<int, bool> run;    // slot -> running (BSTOP matters)
    std::vector<size_t> gather(const std::deque<std::string>& q, const DecisionLine& lead, int64_t lead_rows, GatherLimits lim = {}) {
        return gather_decisions(
            q, lead, lead_rows, lim, [&](int s) { return !busy[s]; },
            [&](const DecisionLine& d) { return rows.count(d.seq) ? rows[d.seq] : (int64_t) -1; }, [&](int s) { return run[s]; });
    }
};

void test_gather() {
    DecisionLine lead;
    decision_shape(dec(0, 1), lead);
    Env env;
    for (uint64_t s = 1; s < 20; ++s) env.rows[s] = 100;

    std::deque<std::string> q = {dec(1, 2), dec(2, 3), dec(3, 4)};
    check(env.gather(q, lead, 100) == std::vector<size_t>({0, 1, 2}), "three waiting decisions join in queue order");

    GatherLimits lim;
    lim.max_seqs = 3;
    check(env.gather(q, lead, 100, lim) == std::vector<size_t>({0, 1}), "the sequence cap counts the request itself");

    lim = {};
    lim.max_rows = 250;
    check(env.gather(q, lead, 100, lim) == std::vector<size_t>({0}), "the row cap counts the request's own rows and stops at the first that does not fit");

    q = {dec(1, 2), "STATS", dec(2, 3)};
    check(env.gather(q, lead, 100) == std::vector<size_t>({0}), "another command ends the search: the order is kept");

    q = {dec(1, 2), "TRACE", "PFREE 9", dec(2, 3)};
    check(env.gather(q, lead, 100) == std::vector<size_t>({0, 3}), "TRACE and PFREE are passed over, not popped");

    q = {dec(1, 2), "BSTOP 5", dec(2, 3)};
    env.run[5] = false;
    check(env.gather(q, lead, 100) == std::vector<size_t>({0, 2}), "a BSTOP of a slot that is not running is passed over");
    env.run[5] = true;
    check(env.gather(q, lead, 100) == std::vector<size_t>({0}), "a BSTOP of a running slot ends the search");

    q = {dec(1, 2), dec(1, 3)};
    check(env.gather(q, lead, 100) == std::vector<size_t>({0}), "two lines for one slot: the second waits for its own pass");

    q = {dec(0, 2)};
    check(env.gather(q, lead, 100).empty(), "a line for the request's own slot does not join");

    env.busy[2] = true;
    q = {dec(1, 2), dec(2, 3), dec(3, 4)};
    check(env.gather(q, lead, 100) == std::vector<size_t>({0}), "a slot that is not idle ends the search");
    env.busy[2] = false;

    q = {dec(1, 2), dec(2, 3, " ucen=1")};
    check(env.gather(q, lead, 100) == std::vector<size_t>({0}), "another profile (ucen) does not share the pass");

    q = {dec(1, 2), dec(2, 3, " runs=1")};
    check(env.gather(q, lead, 100) == std::vector<size_t>({0}), "nor does one of fewer repeated runs");

    env.rows[3] = -1;
    q = {dec(1, 2), dec(2, 3), dec(3, 4)};
    check(env.gather(q, lead, 100) == std::vector<size_t>({0, 2}), "a decision the pass never reads is passed over: the ones behind it join");
    env.rows[3] = 0;
    check(env.gather(q, lead, 100) == std::vector<size_t>({0}), "one that is not ready, or is read alone, ends the search: no answer before its own");
    env.rows[3] = 100;

    q = {dec(1, 2, " mark=30"), dec(2, 3)};
    check(env.gather(q, lead, 100) == std::vector<size_t>({0, 1}), "a request with a mark joins: its root is the model's to find");
    q = {dec(1, 2, " loop=1"), dec(2, 3)};
    check(env.gather(q, lead, 100).empty(), "a looped request ends the search");

    q.clear();
    check(env.gather(q, lead, 100).empty(), "an empty queue: a pass of one");
}

// (ple_prev_at reads tokens below the run's first row only when the row is past its sequence's second: gcc's inlining of the
// constant calls below cannot tell, and warns about the branch it keeps for the generic case)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Warray-bounds"
void test_segments() {
    std::vector<DecisionRead> reads(3);
    reads[0] = {0, 0, 4, {-1, -1}};
    reads[1] = {1, 43, 3, {8, 9}};   // resumes after its own 43-token system prompt
    reads[2] = {2, 0, 1, {-1, -1}};
    const auto segs = decision_segments(reads);
    check(segs.size() == 3 && segs[0].row0 == 0 && segs[1].row0 == 4 && segs[2].row0 == 7, "rows follow each other");
    check(basalt::model::segments_valid(segs, 8), "the layout tiles the rows");
    check(!basalt::model::segments_valid(segs, 9), "a layout that stops short is not valid");
    check(basalt::model::segment_at(segs, 0) == 0 && basalt::model::segment_at(segs, 3) == 0 &&
              basalt::model::segment_at(segs, 4) == 1 && basalt::model::segment_at(segs, 7) == 2 &&
              basalt::model::segment_at(segs, 8) == segs.size() && basalt::model::segment_at(segs, -1) == segs.size(),
          "segment_at finds each row's sequence, none past the end");

    int64_t pos[8];
    basalt::model::row_positions(segs, pos);
    check(pos[0] == 0 && pos[3] == 3 && pos[4] == 43 && pos[6] == 45 && pos[7] == 0, "positions restart at each sequence's own");

    // the tokens of the run: seq 0 = 10 11 12 13, seq 1 = 20 21 22 (after history 8 9), seq 2 = 30
    const std::vector<int64_t> tok = {10, 11, 12, 13, 20, 21, 22, 30};
    int32_t o[2];
    basalt::model::ple_prev_at(segs[0], tok.data(), 0, o);
    check(o[0] == -1 && o[1] == -1, "the first row of the first sequence has no history");
    basalt::model::ple_prev_at(segs[0], tok.data(), 1, o);
    check(o[0] == -1 && o[1] == 10, "its second row sees one token");
    basalt::model::ple_prev_at(segs[0], tok.data(), 3, o);
    check(o[0] == 11 && o[1] == 12, "later rows see the two before");
    basalt::model::ple_prev_at(segs[1], tok.data(), 4, o);
    check(o[0] == 8 && o[1] == 9, "a resumed sequence's first row reads its own history, not the previous sequence's tokens");
    basalt::model::ple_prev_at(segs[1], tok.data(), 5, o);
    check(o[0] == 9 && o[1] == 20, "its second row: history then its own first token");
    basalt::model::ple_prev_at(segs[1], tok.data(), 6, o);
    check(o[0] == 20 && o[1] == 21, "then its own two");
    basalt::model::ple_prev_at(segs[2], tok.data(), 7, o);
    check(o[0] == -1 && o[1] == -1, "a one-row sequence starts from nothing, whatever ran before it");

    basalt::model::ple_prev_after(segs[0], tok.data(), o);
    check(o[0] == 12 && o[1] == 13, "a sequence's history after its rows: its last two tokens");
    basalt::model::ple_prev_after(segs[2], tok.data(), o);
    check(o[0] == -1 && o[1] == 30, "a one-row sequence keeps the newer of its history");
    basalt::model::ple_prev_after(segs[1], tok.data(), o);
    check(o[0] == 21 && o[1] == 22, "three rows: the last two");
}

// The decision reads' MoE launch: one block a tile whatever the launch's size (a stream-k split sums a tile's K in an order that
// follows the number of tiles, i.e. the other rows of the run); every other read keeps llama.cpp's rule.
void test_moe_plan() {
    using basalt::prefill::mmq::stream_k_blocks;
    int diff = 0, split = 0;
    bool same_old = true, one_a_tile = true;
    for (int nsm = 1; nsm <= 128; nsm += 3)
        for (int tiles = 1; tiles <= 600; ++tiles) {
            const int waves = (tiles + nsm - 1) / nsm;
            const int old_blocks = 100 * tiles / (nsm * waves) >= 90 ? tiles : nsm;   // the rule before the flag
            same_old = same_old && stream_k_blocks(tiles, nsm, false) == old_blocks;
            one_a_tile = one_a_tile && stream_k_blocks(tiles, nsm, true) == tiles;
            diff += old_blocks != tiles;
            split += old_blocks == nsm && tiles > nsm;
        }
    check(same_old, "without the flag the grid is the stream-k rule as before");
    check(one_a_tile, "with the flag every tile is one block, for a pass of 60 rows and of 1960 alike");
    check(diff > 0 && split > 0, "the flag changes launches that would have split a tile's K");
    check(basalt::prefill::mmq::kMmqOnlyRows == 1023, "a decision pass stays below the NVFP4 switch (1024 rows)");
    // the LoRA hooks: a run of 60 rows took the window kernels and one of 199 the row kernels (DB3e: record 0 of lora=4 differed by
    // 0.78 nats of log probability alone); a decision's run takes the row kernels at every size
    using basalt::kernels::lora_window_path;
    bool rows_always = true, window_kept = lora_window_path(60, false) && lora_window_path(64, false) && !lora_window_path(65, false);
    for (int t = 1; t <= 2048; ++t) rows_always = rows_always && !lora_window_path(t, true);
    check(rows_always, "a decision's LoRA hooks take the row kernels for a run of 60 rows and of 1960 alike");
    check(window_kept, "every other read keeps the window kernels up to 64 rows");
}
#pragma GCC diagnostic pop
}  // namespace

// the gate: beside a decoding chat a decision waits for one window; only a long run of them is held to one in kDecisionDutyOneIn of the time
void test_gate() {
    DecisionGate g;
    check(g.open(false, 0) && g.open(false, 1e9) && g.wait_ms(false, 5) == 0, "no chat active: the gate is open, whatever it holds");
    g.ran(false, 1000, 87);
    check(g.next_at == 0 && g.paid_at == 0 && g.open(false, 1001), "a pass that ran with no chat sets nothing (idle behaviour unchanged)");
    check(g.open(true, 0), "chat active and no pass yet: the first decision starts at once");
    g.ran(true, 1000, 400);
    check(!g.open(true, 1000) && g.open(true, 1000 + kDecisionGapMs), "after a pass the gate is shut for a moment (a window runs), then the next may start");
    check(g.wait_ms(true, 1000) == kDecisionGapMs && g.open(false, 1000), "the wait is the time left; chat ends: open at once");
    // decisions of 400 ms without end, a window of 80 ms after each: the first ones follow each other, then two thirds of the time are the chats'
    double now = 1000, used = 0, first = 0;
    DecisionGate f;
    for (int i = 0; now < 600000; ++i) {
        now += std::max(80.0, f.wait_ms(true, now));
        if (i == 5) first = now;
        now += 400;
        used += 400;
        f.ran(true, now, 400);
    }
    check(first < 1000 + 6 * 480 + 1, "a few decisions one after the other wait for nothing but a window each");
    check(used / now < 1.0 / kDecisionDutyOneIn + 0.02 && used / now > 1.0 / kDecisionDutyOneIn - 0.02, "a long run of them gets its share and no more");
    check(!g.open(true, 1001), "a chat request that starts again while the gate is shut: decisions wait");

    // the queue: while the gate is shut a chat request is not held behind the decisions; every line held: a decode window runs
    const std::string chat = "BGEN 1 400 temperature=0.7 @9";
    const std::deque<std::string> q{dec(70, 1), dec(71, 2), chat, dec(72, 3)};
    const auto held = [](const std::string& l) { return decision_gated_line(l); };
    check(next_line_index(q, true, held) == 0, "gate open: the queue's first line, as before");
    check(next_line_index(q, false, held) == 2, "gate shut: the first line that is not a held decision (the chat request)");
    check(next_line_index(std::deque<std::string>{dec(70, 1), dec(71, 2)}, false, held) == std::string::npos, "gate shut, only decisions: none (a window runs)");
    check(next_line_index(std::deque<std::string>{}, false, held) == std::string::npos, "an empty queue: none");
    check(!decision_gated_line(dec(3, 7, " more=1")) && decision_gated_line(dec(70, 1)) && !decision_gated_line(dec(3, 7, " cvec=2")) &&
              !decision_gated_line(chat) && !decision_gated_line("BSTOP 3"),
          "held: a plain decision with no more=1; not a chat request, a control line or a decision the pass cannot read");
    // DNOW: a chat request waits for the decisions' control, the held decisions run now (once)
    {
        DecisionGate s;
        s.ran(true, 1000, 87);
        std::deque<std::string> dq{dec(70, 1), dec(71, 2), "DNOW"};
        check(!s.open(true, 1001) && next_line_index(dq, false, held) == 2, "queue [decision, decision, DNOW], gate shut: the decisions are held, only DNOW comes out");
        check(take_dnow(dq) && dq.size() == 2 && dq[0] == dec(70, 1), "DNOW is consumed wherever it is, the decisions keep their order");
        s.open_once();
        check(s.open(true, 1001) && next_line_index(dq, s.open(true, 1001), held) == 0, "the next take returns the first decision");
        s.ran(true, 1300, 130);
        check(!s.open(true, 1300), "the pass that ran sets the next wait as usual: DNOW opened the gate once");
        std::deque<std::string> one{"DNOW"};
        check(take_dnow(one) && one.empty() && !take_dnow(one), "DNOW alone: consumed, nothing else changes");
        std::deque<std::string> mid{dec(70, 1), "DNOW", chat, "DNOW"};
        check(take_dnow(mid) && mid.size() == 2 && mid[1] == chat, "every DNOW is consumed, the other lines stay in order");
        DecisionLine ld;
        decision_shape(dec(69, 100), ld);
        Env e2;
        e2.rows[1] = 96; e2.rows[2] = 96;
        const std::deque<std::string> wq{dec(71, 1), "DNOW", dec(72, 2)};
        check(e2.gather(wq, ld, 96).size() == 2, "a DNOW between waiting decisions does not end a pass's search");
        check(!decision_gated_line("DNOW"), "DNOW is not a held decision");
    }
    // coalescing: the pass that is allowed takes every decision waiting (up to the pass's limits), the lines behind a gate shut for long
    Env env;
    for (int i = 1; i <= 12; ++i) env.rows[(uint64_t) i] = 96;
    std::deque<std::string> w;
    for (int i = 1; i <= 12; ++i) w.push_back(dec(70 + i, i));
    DecisionLine lead;
    decision_shape(dec(69, 100), lead);
    GatherLimits lim;
    lim.max_seqs = 16;
    lim.max_rows = 1023;
    check(env.gather(w, lead, 96, lim).size() == 9, "12 decisions of 96 rows wait: one pass takes the lead and 9 more (960 rows, <= 1023), the rest go in the next");
    lim.max_rows = 2000;
    check(env.gather(w, lead, 96, lim).size() == 12, "with room for them all, one pass takes everything that waits");
}

int run_decision_batch_test() {
    failures = 0;
    test_rope_profiles();
    test_shape();
    test_gather();
    test_segments();
    test_moe_plan();
    test_gate();
    std::printf("%s\n", failures == 0 ? "decision_batch: all ok" : "decision_batch: FAILED");
    return failures == 0 ? 0 : 1;
}

// tests/program/prompt_parts_test.cpp - where a prompt read from token 0 places the chain's root (header-only, CPU).
#include "program/serve/prompt_parts.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/program/conv_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <string_view>
#include <vector>

using basalt::program::conv_cache::eviction_victim;
using basalt::program::serve::root_boundary;
using basalt::program::serve::kTailGap;
using basalt::program::serve::kTailGrid;
using basalt::program::serve::tail_stops;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
constexpr int64_t kTurn = 9, kSystem = 1, kUser = 2, kReply = 3, kText = 5, kBos = 7;
// a turn: the turn token, its role, `len` tokens of text
void turn(std::vector<int64_t>& ids, int64_t role, int len) {
    ids.push_back(kTurn);
    ids.push_back(role);
    ids.insert(ids.end(), (size_t) len, kText);
}
}  // namespace

int run_prompt_parts_test() {
    {
        using basalt::program::serve::fixed_prefix_span_start;
        const std::vector<int64_t> planned{-1, 4096, 12288, 30000, 300000};
        check(fixed_prefix_span_start(0, 258600, planned, 2, false, false) == 30000,
              "fixed prefix starts after the latest existing turn or shared stop");
        check(!fixed_prefix_span_start(0, 30000, planned, 2, false, false),
              "an existing stop at the first media row needs no extra cut");
        check(!fixed_prefix_span_start(0, 258600, planned, 65, false, false) &&
                  !fixed_prefix_span_start(0, 258600, planned, 2, true, false) &&
                  !fixed_prefix_span_start(0, 258600, planned, 2, false, true),
              "capped, partial and yielding spans decline a fixed-prefix cut");
        check(!fixed_prefix_span_start(0, 258600, planned, 0, false, false) &&
                  !fixed_prefix_span_start(7, 7, planned, 1, false, false),
              "missing media and empty spans decline a fixed-prefix cut");
    }
    {
        using basalt::program::serve::late_edit_boundary;
        using basalt::program::serve::stride_stops;
        check(late_edit_boundary(0, 66559, 66558, 2048, 2048) == 65536 &&
                  stride_stops(0, 66558, -1, 2048, 4) == std::vector<int64_t>({57344, 59392, 61440, 63488}),
              "the last complete chunk is inside the interval's half-stride exclusion");
        check(late_edit_boundary(57344, 67584, 67584, 2048, 2048) == 65536 &&
                  late_edit_boundary(57345, 67584, 67584, 2048, 2048) < 0,
              "a distinct save must cover at least 8192 new tokens even after a restore");
        check(late_edit_boundary(0, 67585, 67584, 2048, 2048) < 0 &&
                  late_edit_boundary(0, 66559, 66558, 2048, 1022) < 0,
              "reading through the turn can overwrite the last distinct boundary by one row");
        check(late_edit_boundary(0, 66559, 66558, 0, 2048) < 0 &&
                  late_edit_boundary(0, 66559, 66558, 2048, 0) < 0 &&
                  late_edit_boundary(0, 65536, 66558, 2048, 2048) < 0,
              "no grid, no retained window or an incomplete read means no extra checkpoint");
    }
    {
        using basalt::program::serve::fold_turn_prefix;
        using basalt::program::serve::folded_prompt_rows;
        std::vector<int64_t> ids;
        turn(ids, kUser, 40);
        turn(ids, kReply, 4);
        const int64_t last = (int64_t) ids.size() - 1;
        const int64_t cut = basalt::program::serve::turn_boundary(ids, last + 1, 0, kTurn, kReply, true);
        check(cut == 42 && fold_turn_prefix(0, cut, cut, 42, 8, true), "fresh turn at the model's short-read limit folds");
        check(!fold_turn_prefix(0, cut, cut, 64, 1, true) && !fold_turn_prefix(0, cut, cut, 64, 8, false),
              "a single slot with a queue or a lone request with spare slots keeps its admission read");
        check(!fold_turn_prefix(0, cut, cut, 41, 8, true) && !fold_turn_prefix(0, cut, cut, 0, 8, true),
              "a prefill part or disabled prefix folding stays on the admission path");
        check(!fold_turn_prefix(0, 10, cut, 64, 8, true) && !fold_turn_prefix(10, cut, cut, 64, 8, true),
              "an earlier checkpoint or a restored prefix keeps the turn on the admission path");
        const auto stops = [&](int64_t checkpoint) {
            std::vector<int64_t> ends;
            for (int64_t p = 0; p < last;) {
                const int rows = folded_prompt_rows(p, last - p, checkpoint, 8);
                if (rows <= 0) break;
                p += rows;
                ends.push_back(p);
            }
            return ends;
        };
        check(stops(cut) == std::vector<int64_t>{8, 16, 24, 32, 40, 42, 47},
              "a forced window ends exactly before the reply header, then the slot reads the header");
        const std::vector<int64_t> full = {8, 16, 24, 32, 40, 47};
        check(stops(40) == full && stops(last) == full && stops(-1) == full,
              "an aligned turn, a final checkpoint and an uncached read keep the full windows");
        // the slot's position walk (slot_window_begin's rows, slot_window_end's take at sl.p == pend_check): it
        // reaches a checkpoint inside the read exactly - a non-final position too - and never an absent or
        // past-the-read one; the sentinel -1 is no position
        const auto reaches = [&](int64_t checkpoint) {
            for (int64_t p = 0; p < last;) {
                p += folded_prompt_rows(p, last - p, checkpoint, 8);
                if (p == checkpoint) return true;
            }
            return false;
        };
        check(reaches(cut) && reaches(last) && !reaches(-1) && !reaches(last + 1),
              "the slot takes the checkpoint when it reaches it, mid-read or at the last token, and never without one");
    }
    {
        using basalt::program::serve::lag_turn_checkpoint;
        check(lag_turn_checkpoint(2060, 2060, 2061, 1),
              "a one-row turn tail is read with the part before it when the checkpoint lags a row");
        check(!lag_turn_checkpoint(2060, 2060, 2062, 1), "a tail longer than the lag stays its own part");
        check(lag_turn_checkpoint(100, 100, 140, 40) && !lag_turn_checkpoint(100, 100, 141, 40),
              "a turn tail fits the lag at the limit and not past it");
        check(!lag_turn_checkpoint(100, 100, 100, 2048) && !lag_turn_checkpoint(100, 101, 101, 2048),
              "a turn at the last token and an earlier stop keep their part");
        check(!lag_turn_checkpoint(0, 0, 10, 2048) && !lag_turn_checkpoint(-1, -1, 10, 2048),
              "the prompt's start or no turn checkpoint is no turn tail");
        check(!lag_turn_checkpoint(100, 100, 101, 0), "a model without a checkpoint lag reads the tail as its own part");
    }
    {
        using Groups = std::vector<std::vector<size_t>>;
        struct Slot { int64_t p, pend_check; std::vector<int> pend; };
        std::vector<Slot> slots(8, Slot{8, 24, std::vector<int>(20)});
        const auto limit = [&](Groups groups, int cap) {
            basalt::program::serve::limit_turn_groups(groups, std::vector<int>(8, 8), cap,
                                                      [&](size_t i) -> const Slot& { return slots[i]; });
            return groups;
        };
        const Groups full = {{0, 1, 2, 3, 4, 5, 6, 7}};
        check(limit(full, 32) == Groups{{0, 1, 2, 3}, {4, 5, 6, 7}} && limit(full, 64) == full,
              "eight forced prefixes stay within the preferred rows or share a full resident window");
        slots[0].pend_check = -1;
        slots[1].pend_check = 28;
        slots[2].pend_check = 8;
        slots[3].pend_check = 4;
        slots[4].pend.clear();
        const Groups mixed = {{0, 1, 2, 3, 4}, {5, 6, 7}};
        check(limit(mixed, 16) == Groups{{0, 1, 2, 3, 4}, {5, 6}, {7}} &&
              limit(full, 16) == Groups{{0, 1, 2, 3, 4}, {5, 6}, {7}},
              "headers, final checkpoints, uncached reads and decoders retain their group");
        check(limit({{7, 2, 1, 5}}, 4) == Groups{{7}, {2, 1}, {5}},
              "an oversized forced window runs alone without dropping or reordering slots");
        // Shared-prefix folded tails without a pending turn checkpoint also stay within preferred rows.
        Groups shared = {{0, 1, 2, 3, 4, 5}};
        basalt::program::serve::limit_folded_groups(
            shared, {6, 8, 8, 8, 8, 8}, 32, [](size_t i) { return i >= 1; });
        check(shared == Groups{{0, 1, 2, 3}, {4, 5}},
              "concurrent folded shared-prefix tails split to stay within the device-planned row cap");
    }
    {
        struct Image { int64_t start; uint64_t hash; };
        using basalt::program::serve::media_prefix_boundary;
        std::vector<Image> imgs{{10, 100}, {30, 200}};
        check(media_prefix_boundary(imgs, 0, 60) == 30, "media prefix stops before the last image, excluding its identity");
        imgs.back().hash = 300;
        check(media_prefix_boundary(imgs, 0, 60) == 30, "changing a same-sized final image leaves the cut unchanged");
        check(media_prefix_boundary(imgs, 30, 60) == -1, "an already restored media prefix is not read again");
        check(media_prefix_boundary(imgs, 40, 60) == -1, "a cut never moves behind the restored prefix or root");
        check(media_prefix_boundary(imgs, 0, 30) == -1, "a media cut stays below the turn boundary");
        imgs.resize(1);
        check(media_prefix_boundary(imgs, 0, 60) == -1, "one image retains only the existing after-media checkpoint");
        imgs.clear();
        check(media_prefix_boundary(imgs, 0, 60) == -1, "text requests add no checkpoint");
    }
    {
        using basalt::program::serve::document_question;
        using basalt::program::serve::document_pass;
        using basalt::program::serve::document_pass_room;
        check(document_pass_room(7, 6, false, false) && !document_pass_room(6, 6, false, false) &&
              !document_pass_room(5, 6, false, false), "a spare checkpoint beyond the regular slots is required");
        check(!document_pass_room(9, 6, true, false) && !document_pass_room(9, 6, false, true) &&
              !document_pass_room(9, 6, true, true), "a parked pass must not compete with other conversations");
        check(document_pass(98304, 131072) && document_pass(32768, 81920) && document_pass(32768, 40960),
              "an interior pass can cover a late edit");
        check(!document_pass(32767, 65536) && !document_pass(32768, 81921) && !document_pass(32768, 40959) &&
              !document_pass(131072, 131072), "skip early passes and the document tail");
        const auto bytes = [](int32_t token) -> std::string_view {
            switch (token) {
                case 10: return ".\r\n";
                case 11: return "now?";
                case 12: return "\nWhat";
                case 13: return {};
                default: return "word";
            }
        };
        std::vector<int32_t> ids(402, kText);
        ids[13] = kTurn;
        ids[396] = 10;
        ids[400] = 11;
        const auto cut = [&] { return document_question(ids, (int64_t) ids.size() - 1, kTurn, bytes); };
        check(document_question(ids, 401, kTurn, bytes, 392) == 397 &&
              document_question(ids, 401, kTurn, bytes, 397) < 0 && document_question(ids, 401, kTurn, bytes, 399) < 0,
              "checkpoint the revised document only beyond the restored prefix");
        check(cut() == 397, "save through the newline after 384 tokens including the unique user marker");
        check(document_question(ids, 400, kTurn, bytes) < 0 && document_question(ids, 401, -1, bytes) < 0,
              "a partial turn or disabled marker adds no document checkpoint");
        ids[13] = kText;
        check(cut() < 0, "missing user marker");
        ids[14] = kTurn;
        check(cut() < 0, "a long system header cannot count towards the document");
        ids[13] = kTurn;
        check(cut() < 0, "more than one user turn");
        ids[14] = kText;
        ids[396] = 12;
        check(cut() < 0, "a newline inside a token cannot split the question from the document");
        ids[396] = 10;
        ids[397] = 13;
        check(cut() < 0, "a special token or missing tokenizer bytes interrupts the question");
        ids[397] = 10;
        check(cut() < 0, "a three-token final line is too short");
        ids[397] = ids[400] = kText;
        ids[395] = 11;
        check(cut() < 0, "a question mark in the document does not qualify the last line");
        ids[400] = 11;
        ids.insert(ids.begin() + 399, 60, kText);
        check(cut() == 397, "a 64-token question fits");
        ids.insert(ids.begin() + 399, kText);
        check(cut() < 0, "a 65-token question stays with the document");
    }
    {
        using basalt::program::serve::document_question;
        std::vector<int32_t> ids(384, kText);
        ids.front() = kTurn;
        ids.insert(ids.end(), {0, 1, 2, 3, kText});
        const auto cut = [&](std::string_view a, std::string_view b,
                             std::string_view c, std::string_view d, int64_t from = 0) {
            const std::string_view line[]{a, b, c, d};
            return document_question(ids, 388, kTurn, [&](int32_t id) -> std::string_view {
                return id >= 0 && id < 4 ? line[id] : "\n";
            }, from);
        };
        check(cut("Task: Return", " the", " code", ".") == 384, "a labeled task needs no question mark");
        check(cut("Task: Return", " the", " code", ".", 383) == 384 &&
              cut("Task: Return", " the", " code", ".", 384) < 0 &&
              cut("Task: Return", " the", " code", ".", 385) < 0,
              "a labeled request can only create a document checkpoint beyond the restored prefix");
        check(cut("Query", ":", " code", ".") == 384, "a query can split before the colon and space");
        check(cut("Re", "quest", ":", " code") == 384, "a request label can span several tokens");
        check(cut("Re", "quest", ":", " ") < 0, "a label alone does not qualify");
        check(cut("task: Return", " the", " code", ".") < 0, "a label is case sensitive");
        check(cut("Query", ":", "code", ".") < 0, "a colon without a space does not start a query");
        check(cut("Task", ":", " ", " code") < 0, "a label requires exactly one space");
        check(cut("My ", "Task: ", "code", ".") < 0, "a label in the middle of a line is ordinary text");
    }
    {
        using basalt::program::serve::repeated_document_boundary;
        std::vector<int32_t> previous(1410, 5), prompt = previous;
        const auto cut = [&](int64_t root, int64_t end) {
            return repeated_document_boundary(previous, prompt, root, end);
        };
        check(cut(347, 1408) == -1, "an identical turn needs no document checkpoint");
        prompt[1397] = 6;
        check(cut(347, -1) == -1 && cut(347, 1411) == -1, "ignore turn positions outside the prompt");
        check(cut(347, 1408) == 1397, "a new question cuts before the first changed token");
        check(cut(1397, 1408) == -1, "an already restored document is not checkpointed again");
        prompt[12] = 6;
        check(cut(347, 1408) == -1, "a changed system prefix cannot supply a document boundary");
        prompt[12] = 5;
        prompt[512] = 6;
        check(cut(256, 640) == 512, "a 256-token document followed by 128 changed tokens qualifies");
        check(cut(256, 641) == -1 && cut(257, 640) == -1 && cut(255, 640) == -1,
              "a longer suffix, a shorter document or a short root leaves the read intact");
        previous.resize(512);
        check(cut(256, 640) == -1, "a previous prompt ending at the match supplies no changed token");
    }
    // Qwen: the turn token opens every turn, the reply's too
    std::vector<int64_t> chat;
    turn(chat, kSystem, 3000);
    const int64_t user_at = (int64_t) chat.size();
    turn(chat, kUser, 500);
    const int64_t reply_at = (int64_t) chat.size();
    turn(chat, kReply, 4);
    const int64_t n = (int64_t) chat.size();
    check(root_boundary(chat, n - 1, kTurn, kReply, 2048) == user_at, "a system prompt: the root at its end, read from the last token");
    check(root_boundary(chat, reply_at, kTurn, kReply, 2048) == user_at, "a system prompt: the root at its end, read to the reply header");
    check(root_boundary(chat, n - 1, kTurn, kReply, 4096) == -1, "a system prompt shorter than the minimum: no root");

    // Qwen4: a short reasoning-effort system turn before the client's own system prompt
    std::vector<int64_t> effort;
    turn(effort, kSystem, 12);
    turn(effort, kSystem, 3000);
    const int64_t effort_user_at = (int64_t) effort.size();
    turn(effort, kUser, 500);
    turn(effort, kReply, 4);
    const int64_t en = (int64_t) effort.size();
    check(root_boundary(effort, en - 1, kTurn, kReply, 2048) == -1,
          "leading system turns, no system role known: the first boundary is too early, no root");
    check(root_boundary(effort, en - 1, kTurn, kReply, 2048, kSystem) == effort_user_at,
          "leading system turns: the root at the end of the last of them");
    check(root_boundary(chat, n - 1, kTurn, kReply, 2048, kSystem) == user_at,
          "one system turn with the system role known: the root at its end as before");
    check(root_boundary(chat, n - 1, kTurn, kReply, 0) == -1, "a minimum of 0: never a root");

    std::vector<int64_t> lone;   // a user turn and the reply's header, no system turn
    turn(lone, kUser, 5000);
    turn(lone, kReply, 4);
    check(root_boundary(lone, (int64_t) lone.size() - 1, kTurn, kReply, 2048) == -1,
          "no system turn: the reply's header is no root");
    check(root_boundary(lone, (int64_t) lone.size() - 1, kTurn, -1, 2048) == 5002,
          "a template whose turn token opens no reply: the first boundary is the root");

    // Gemma 4 and ERNIE-5.5: a token opens the prompt (a BOS), then the turn token opens every turn
    std::vector<int64_t> gemma{kBos};
    turn(gemma, kSystem, 3000);
    const int64_t gemma_user_at = (int64_t) gemma.size();
    turn(gemma, kUser, 500);
    turn(gemma, kReply, 4);
    check(root_boundary(gemma, (int64_t) gemma.size() - 1, kTurn, kReply, 2048) == gemma_user_at,
          "a BOS before the system turn: the root at the system prompt's end");
    std::vector<int64_t> gemma_lone{kBos};
    turn(gemma_lone, kUser, 5000);
    turn(gemma_lone, kReply, 4);
    check(root_boundary(gemma_lone, (int64_t) gemma_lone.size() - 1, kTurn, kReply, 2048) == -1,
          "a BOS and no system turn: the reply's header is no root");

    // DeepSeek: the turn token opens the user's turn only, so a first chat's root is the system prompt's end
    std::vector<int64_t> ds(3000, kText);
    ds.push_back(kTurn);
    ds.insert(ds.end(), 400, kText);
    ds.push_back(kReply);
    check(root_boundary(ds, (int64_t) ds.size() - 1, kTurn, -1, 2048) == 3000, "a user-turn token: the root at the system prompt's end");
    std::vector<int64_t> ds_bos{kBos, kTurn};   // a BOS, an empty system prompt, then two user turns
    ds_bos.insert(ds_bos.end(), 5000, kText);
    ds_bos.push_back(kTurn);
    ds_bos.insert(ds_bos.end(), 400, kText);
    check(root_boundary(ds_bos, (int64_t) ds_bos.size() - 1, kTurn, -1, 2048) == -1,
          "a BOS and a user-turn token at 1: an empty system prompt, no root");

    // Batch-slot checkpoint admission: an in_slot admission leaves live at n - 1 (no decode step yet), which equals
    // the turn checkpoint taken at n - 1; the slot must keep that checkpoint so a later thinking-budget wrap-up matches.
    struct FakeCk {
        std::vector<int32_t> ids;
        std::vector<int32_t> imgs;
        uint64_t used = 0;
        bool anchor = false;
        basalt::core::ConversationCheckpoint::Source source = basalt::core::ConversationCheckpoint::kTurnEnd;
    };
    {
        struct Tagged {
            enum Source { kTurnEnd, kPeriodic, kRoot };
            std::vector<int32_t> ids;
            std::vector<int32_t> imgs;
            Source source;
            bool anchor = false;
            uint64_t used = 0;
        };
        std::vector<Tagged> checks{{{1}, {}, Tagged::kPeriodic}, {{1, 2}, {}, Tagged::kRoot},
                                  {{1, 2, 3}, {}, Tagged::kTurnEnd}, {{1, 2, 3, 4}, {}, Tagged::kTurnEnd}};
        check(basalt::program::serve::checkpoint_root(checks) == 1,
              "an earlier sharing anchor does not replace the declared system root");
        check(basalt::program::serve::slot_checkpoint_victim(checks) == 2,
              "slot turn rotation keeps both the system root and its earlier shared anchor");
        std::vector<Tagged> kept;
        basalt::program::serve::select_slot_checkpoints(checks, std::vector<int32_t>{1, 2, 3, 4},
            [](const int32_t* a, size_t n, const int32_t* b) { return std::equal(a, a + n, b); }, kept);
        check(kept.size() == 4 && kept[0].ids.size() == 1 && kept[1].source == Tagged::kRoot && kept[3].ids.size() == 4,
              "sharing keeps periodic cuts in the stride budget without displacing the system root");
    }
    auto eq = [](const int32_t* a, size_t n_ids, const int32_t* b) {
        return std::equal(a, a + n_ids, b);
    };
    {
        std::vector<FakeCk> checks;
        check(basalt::program::serve::stopped_prompt_checkpoint(checks) == nullptr,
              "a stop before any completed part offers no prefix to cache");
        checks = {{{1, 2, 3, 4}, {7}}, {{1, 2}, {}}, {{}, {}}};
        const FakeCk* ck = basalt::program::serve::stopped_prompt_checkpoint(checks);
        check(ck == &checks[0] && ck->imgs == std::vector<int32_t>{7},
              "a stopped prompt keeps its longest completed part and its image identity, regardless of checkpoint order");
    }
    {
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        std::vector<FakeCk> checks = {
            {{1, 2}, {}},
            {{1, 2, 3, 4, 5}, {}},        // turn checkpoint at live.size() == n - 1
            {{1, 2, 3, 4, 5, 6}, {}},     // longer than live: ignored
            {{1, 9, 3}, {}},              // different branch: ignored
        };
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 2 && kept[0].ids.size() == 2 && kept[1].ids.size() == 5,
              "in_slot admission keeps both root and turn checkpoint at live.size()");
        check(checks.size() == 2 && checks[0].ids.size() == 6 && checks[1].ids.size() == 3,
              "the kept checkpoints leave the chain (moved, not copied); the others stay in order");
    }
    {
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        std::vector<FakeCk> checks = {{{1, 2, 3, 4, 5}, {}}};
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 1 && kept[0].ids.size() == 5,
              "single turn checkpoint at live.size() is kept once without root duplication");
        check(checks.empty(), "a lone kept checkpoint leaves the chain once");
    }
    {
        // --prompt-cache 6: the slot keeps every checkpoint on live's path (earlier turns' ends), not just root and turn
        struct UsedCk {
            std::vector<int32_t> ids;
            std::vector<int32_t> imgs;
            uint64_t used;
            bool anchor = false;
            basalt::core::ConversationCheckpoint::Source source = basalt::core::ConversationCheckpoint::kTurnEnd;
        };
        const std::vector<int32_t> live = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<UsedCk> checks = {
            {{1, 2}, {}, 1},
            {{1, 2, 3, 4, 5, 6, 7, 8}, {}, 5},   // this turn's checkpoint at live.size()
            {{1, 2, 3, 4}, {}, 2},
            {{1, 9, 3}, {}, 3},                // different branch: stays behind
            {{1, 2, 3, 4, 5, 6}, {}, 4},
        };
        std::vector<UsedCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept, -1, -1, 6);
        check(kept.size() == 4 && checks.size() == 1 && checks[0].ids.size() == 3,
              "--prompt-cache 6: every checkpoint on live's path moves to the slot, the others stay");
        std::vector<UsedCk> many;
        for (int n = 1; n <= 8; ++n) many.push_back({std::vector<int32_t>(live.begin(), live.begin() + n), {}, (uint64_t) n});
        std::vector<UsedCk> capped;
        basalt::program::serve::select_slot_checkpoints(many, live, eq, capped, -1, -1, 6);
        size_t shortest = 99, longest = 0;
        for (const UsedCk& c : capped) {
            shortest = std::min(shortest, c.ids.size());
            longest = std::max(longest, c.ids.size());
        }
        check(capped.size() == 6 && many.empty() && shortest == 1 && longest == 8,
              "--prompt-cache 6: at most six kept, the root and the deepest among them");
    }
    {
        // mark=: a shared-prefix checkpoint (tokens 1..3) with the turn checkpoint at n - 1 stays with its slot at either budget
        const std::vector<int32_t> live = {1, 2, 3, 4, 5, 6, 7};
        std::vector<FakeCk> a = {{{1, 2, 3}, {}}, {{1, 2, 3, 4, 5, 6}, {}}, {{1, 2, 3, 8, 9, 10}, {}}};
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(a, live, eq, kept);
        check(kept.size() == 2 && kept[0].ids.size() == 3 && kept[1].ids.size() == 6 && a.size() == 1,
              "a mark checkpoint on the live path is kept at --prompt-cache below 4 (it is the root when no system root exists)");
        std::vector<FakeCk> b = {{{1, 2, 3}, {}}, {{1, 2, 3, 4, 5, 6}, {}}, {{1, 2, 3, 8, 9, 10}, {}}};
        std::vector<FakeCk> kept6;
        basalt::program::serve::select_slot_checkpoints(b, live, eq, kept6, -1, -1, 6);
        check(kept6.size() == 2 && kept6[0].ids.size() == 3 && b.size() == 1,
              "a mark checkpoint on the live path is kept at --prompt-cache 6, the other prompt's branch stays behind");
    }
    {
        // the root and the two latest turn ends: a turn after a side request (a guess at the next message, sent with
        // the chat so far) resumes from the turn end before the side request's
        const std::vector<int32_t> live = {1, 2, 3, 4, 5, 6};
        std::vector<FakeCk> checks = {
            {{1, 2}, {}},              // the root
            {{1, 2, 3}, {}},           // an older turn end
            {{1, 2, 3, 4}, {}},        // the turn end before the side request's
            {{1, 2, 3, 4, 5}, {}},     // the side request's turn end
            {{1, 9}, {}},              // another branch
        };
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 3 && kept[0].ids.size() == 2 && kept[1].ids.size() == 4 && kept[2].ids.size() == 5,
              "a slot keeps its root and its two latest turn ends, shortest first");
        check(checks.size() == 2 && checks[0].ids.size() == 3 && checks[1].ids == std::vector<int32_t>({1, 9}),
              "the older turn end and the other branch stay in the chain, in order");
    }
    {
        struct Image { int64_t start; };
        using basalt::program::serve::media_end_boundary;
        std::vector<Image> imgs{{10}, {30}};
        std::vector<int32_t> ids(65, 1);
        std::fill(ids.begin() + 30, ids.begin() + 40, 8);
        check(media_end_boundary(imgs, ids, 8, -1) == 40, "after-media anchor is the exact final pad edge");
        std::vector<int32_t> adj(65, 1);
        std::fill(adj.begin() + 10, adj.begin() + 25, 8);
        check(media_end_boundary(std::vector<Image>{{10}, {16}}, adj, 8, -1) == 25,
              "adjacent images place the after-media anchor at the end of the final image");
        check(media_end_boundary(imgs, ids, 7, -1) == -1, "a missing pad run creates no after-media anchor");
        check(media_end_boundary(imgs, ids, 7, 8) == 40, "video pads use the same media edge");
        check(media_end_boundary(std::vector<Image>{}, ids, 8, -1) == -1, "text has no media edge");
        check(media_end_boundary(std::vector<Image>{{30}}, ids, 8, -1) == 40, "a single image retains its media edge");
        check(media_end_boundary(std::vector<Image>{{-1}}, ids, 8, -1) == -1, "negative media starts are rejected");
        check(media_end_boundary(std::vector<Image>{{65}}, ids, 8, -1) == -1, "media starts beyond the prompt are rejected");
        auto ck = [](size_t n) { return FakeCk{std::vector<int32_t>(n, 1), {}}; };
        std::vector<int32_t> live(70, 1);
        std::vector<FakeCk> chain{ck(5), ck(10), ck(30), ck(40), ck(50), ck(60)}, kept;
        basalt::program::serve::select_slot_checkpoints(chain, live, eq, kept, 40);
        check(kept.size() == 4 && kept[1].ids.size() == 40 &&
                  kept[2].ids.size() == 50 && kept[3].ids.size() == 60,
              "slot admission retains the media end and two latest turn ends");
        std::vector<FakeCk> text_chain{ck(5), ck(10), ck(30), ck(40), ck(50), ck(60)}, text_kept;
        basalt::program::serve::select_slot_checkpoints(text_chain, live, eq, text_kept);
        check(text_kept.size() == 3 && text_kept[1].ids.size() == 50,
              "text admission retains its three-checkpoint policy");
        check(basalt::program::serve::slot_checkpoint_victim(text_kept, -1) == 1,
              "text turn rotation still replaces the oldest non-root checkpoint");
        for (size_t end = 61; end < 70; ++end) {
            size_t victim = basalt::program::serve::slot_checkpoint_victim(kept, 40);
            check(victim < kept.size() && kept[victim].ids.size() >= 50,
                  "question edits rotate turn ends without losing the media checkpoint");
            kept.erase(kept.begin() + (std::ptrdiff_t) victim);
            kept.push_back(ck(end));
        }
    }
    {
        const std::vector<int32_t> live(60, 1);
        auto ck = [](size_t n) { return FakeCk{std::vector<int32_t>(n, 1), {}}; };
        std::vector<FakeCk> checks{ck(5), ck(10), ck(30), ck(40), ck(50)}, kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept, 30);
        check(kept.size() == 4 && kept[0].ids.size() == 5 && kept[1].ids.size() == 30 &&
                  kept[2].ids.size() == 40 && kept[3].ids.size() == 50,
              "media admission keeps root, before-last, after-media and turn in the existing pool");
        check(basalt::program::serve::slot_checkpoint_victim(kept, 30) == 2,
              "a later turn rotates a leaf while preserving the media prefix");
        kept.erase(kept.begin() + 2);
        kept.push_back(ck(60));
        check(basalt::program::serve::slot_checkpoint_victim(kept, 30) == 2,
              "media prefix survives repeated turn rotation");
        std::vector<FakeCk> text{ck(5), ck(10), ck(30), ck(40), ck(50)}, text_kept;
        basalt::program::serve::select_slot_checkpoints(text, live, eq, text_kept);
        check(text_kept.size() == 3 && text_kept[1].ids.size() == 40,
              "text admission retains its unchanged three-checkpoint policy");
        std::vector<FakeCk> both_src{ck(5), ck(10), ck(30), ck(40), ck(50), ck(60)}, both_kept;
        basalt::program::serve::select_slot_checkpoints(both_src, std::vector<int32_t>(70, 1), eq, both_kept, 30, 40);
        check(both_kept.size() == 5 && both_kept[1].ids.size() == 30 && both_kept[2].ids.size() == 40,
              "both before-last and after-media checkpoints can be retained together");
        check(basalt::program::serve::slot_checkpoint_victim(both_kept, 30, 40) == 3,
              "turn rotation preserves both media boundaries");
    }
    {
        // a chain whose root is not first: the slot still takes it first
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        std::vector<FakeCk> checks = {{{1, 2, 3}, {}}, {{1, 2}, {}}, {{1, 2, 3, 4}, {}}};
        std::vector<FakeCk> kept;
        basalt::program::serve::select_slot_checkpoints(checks, live, eq, kept);
        check(kept.size() == 3 && kept[0].ids.size() == 2 && kept[1].ids.size() == 3 && kept[2].ids.size() == 4 &&
                  checks.empty(),
              "the kept checkpoints leave the chain shortest first, whatever their order in it");
    }
    {
        std::vector<FakeCk> dst = {{{1, 2}, {}}, {{1, 2, 3, 4}, {}}};
        std::vector<FakeCk> src = {{{1, 2}, {}}, {{1, 2, 3, 4}, {7}}, {{1, 2, 3, 4, 5}, {}}};
        basalt::program::serve::merge_slot_checkpoints(src, dst, eq);
        check(src.empty() && dst.size() == 4 && dst[2].imgs == std::vector<int32_t>{7} && dst[3].ids.size() == 5,
              "merging idle slot 0 checkpoints back skips exact duplicates and preserves distinct checkpoints");
    }
    {
        // slot 0's root back from its slot: first in the chain again, ahead of the turn ends its admission left there
        std::vector<FakeCk> dst = {{{1, 2, 3}, {}}, {{1, 2, 3, 4}, {}}};
        std::vector<FakeCk> src = {{{1, 2}, {}}, {{1, 2, 3, 4, 5}, {}}};
        basalt::program::serve::merge_slot_checkpoints(src, dst, eq);
        check(dst.size() == 4 && dst[0].ids.size() == 2 && dst[1].ids.size() == 3 && dst[2].ids.size() == 4 &&
                  dst[3].ids.size() == 5,
              "merging slot 0's checkpoints back keeps the chain shortest first: its root first");
    }
    {
        // slot 0's turns as the serve loop runs them: each request merges the slot's checkpoints back into the solo
        // chain and checkpoints its turn end there (past --prompt-cache the evictor drops one, pinning the chain's
        // first), and its admission moves the slot's share out again.  No turn mounts the root, so its stamp is the
        // stalest of all: it outlives the turns only where the evictor pins it.
        struct StampedCk {
            std::vector<int32_t> ids;
            std::vector<int32_t> imgs;
            uint64_t used;
            bool anchor = false;
            basalt::core::ConversationCheckpoint::Source source = basalt::core::ConversationCheckpoint::kTurnEnd;
        };
        std::vector<StampedCk> chain, slot;
        uint64_t clock = 0;
        const int64_t cap = 6;   // --prompt-cache's default
        std::vector<int32_t> live(100, 1);   // the system prompt
        chain.push_back({live, {}, ++clock});
        bool root_kept = true;
        for (int32_t t = 0; t < 12; ++t) {
            basalt::program::serve::merge_slot_checkpoints(slot, chain, eq);
            live.insert(live.end(), 10, 2 + t);   // the turn
            chain.push_back({live, {}, ++clock});
            while ((int64_t) chain.size() > cap) {
                std::vector<uint64_t> stamps;
                for (const StampedCk& c : chain) stamps.push_back(c.used);
                chain.erase(chain.begin() + (std::ptrdiff_t) eviction_victim(stamps.data(), stamps.size(), cap));
            }
            basalt::program::serve::select_slot_checkpoints(chain, live, eq, slot);
            root_kept = root_kept && !slot.empty() && slot.front().ids.size() == 100;
        }
        check(root_kept, "slot 0's root outlives any number of turns: merged back first, it stays pinned");
    }
    {
        // Slot 0 parked after batch admission: middle checkpoint left behind in solo chain travels into the parked
        // slot image if it is a valid prefix, mismatched/longer checkpoints are dropped, and solo chain is emptied.
        const std::vector<int32_t> live = {1, 2, 3, 4, 5};
        const std::vector<int32_t> live_imgs = {2};
        auto imgs_below = [](const std::vector<int32_t>& imgs, int64_t pos) {
            std::vector<int32_t> out;
            for (int32_t x : imgs)
                if (x < pos) out.push_back(x);
            return out;
        };
        std::vector<FakeCk> dst = {{{1, 2}, {}}, {{1, 2, 3, 4, 5}, {2}}};
        std::vector<FakeCk> src = {
            {{1, 2}, {}},                   // duplicate of root in dst
            {{1, 2, 3}, {2}},               // orphaned middle checkpoint: valid prefix + matching images -> merged
            {{1, 2, 3, 4}, {}},             // wrong image identity -> dropped
            {{1, 9, 3}, {2}},               // diverged branch -> dropped
            {{1, 2, 3, 4, 5, 6}, {2}},      // past live -> dropped
        };
        basalt::program::serve::merge_prefix_checkpoints(src, dst, live, live_imgs, imgs_below, eq);
        check(src.empty() && dst.size() == 3 && dst[2].ids == std::vector<int32_t>({1, 2, 3}) && dst[2].imgs == std::vector<int32_t>{2},
              "merge_prefix_checkpoints keeps only valid unique prefixes and empties solo chain");
    }
    {
        // A conversation taken back from its batch slot at one of the slot's checkpoints (a client that sent the last
        // reply back in other tokens resumes at the turn end before it) keeps the slot's root too: without it the next
        // prompt that shared only the system prompt (a client that rewrote its history) was read from token 0.
        using basalt::program::serve::slot_root_checkpoint;
        auto imgs_below = [](const std::vector<int32_t>& imgs, int64_t pos) {
            std::vector<int32_t> out;
            for (int32_t x : imgs)
                if (x < pos) out.push_back(x);
            return out;
        };
        const std::vector<FakeCk> slot = {
            {{1, 2, 3, 4}, {}},           // the turn end the resume starts at
            {{1, 2}, {}},                 // the root, not first
            {{1, 2, 3}, {}},              // an older turn end
            {{1, 9}, {}},                 // another branch
        };
        const std::vector<int32_t> none;
        check(slot_root_checkpoint(slot, &slot[0], slot[0].ids, none, imgs_below, eq) == 1,
              "resumed at a turn end: the slot's shortest prefix of it is the root kept");
        const std::vector<int32_t> live = {1, 2, 3, 4, 5, 6};
        check(slot_root_checkpoint(slot, (const FakeCk*) nullptr, live, none, imgs_below, eq) == 1,
              "resumed at the slot's last token: the same root");
        const std::vector<FakeCk> lone = {{{1, 2}, {}}, {{1, 9, 9}, {}}};
        check(slot_root_checkpoint(lone, &lone[0], lone[0].ids, none, imgs_below, eq) == lone.size(),
              "resumed at the root itself: nothing shorter to add");
        const std::vector<FakeCk> pictured = {{{1, 2}, {1}}, {{1, 2, 3}, {}}, {{1, 2, 3, 4}, {}}};
        const std::vector<int32_t> with_picture = {1};
        check(slot_root_checkpoint(pictured, &pictured[2], pictured[2].ids, with_picture, imgs_below, eq) == 0,
              "a root with the conversation's picture below it is kept");
        check(slot_root_checkpoint(pictured, &pictured[2], pictured[2].ids, none, imgs_below, eq) == 1,
              "one whose picture the conversation does not have is not");
    }
    {
        // the turn checkpoint: Qwen's last turn token opens the reply's header, which the next turn may write differently
        // (#1152); Inkling's opens the user's turn only, and the next turn writes the whole prompt back (#1551)
        using basalt::program::serve::turn_boundary;
        std::vector<int64_t> q;
        turn(q, kSystem, 30);
        turn(q, kUser, 50);
        const int64_t header = (int64_t) q.size();
        turn(q, kReply, 4);
        const int64_t qn = (int64_t) q.size();
        check(turn_boundary(q, qn, 0, kTurn, kReply, true) == header, "a turn token that opens the reply: before its header");
        std::vector<int64_t> ink;
        turn(ink, kSystem, 30);
        turn(ink, kUser, 50);
        const int64_t in = (int64_t) ink.size();
        check(turn_boundary(ink, in, 0, kTurn, -1, true) == in - 1,
              "a turn token that opens the user's turn only: before a session model's last token");
        check(turn_boundary(ink, in, 0, kTurn, -1, false) == 32, "the same without a last-token read: before the last turn token");
        check(turn_boundary(ink, in, in - 1, kTurn, -1, true) == -1, "nothing past the resume: no checkpoint");
        using basalt::program::serve::tail_role_boundary;
        // two-token <turn><tail_role> opener
        std::vector<int64_t> two;
        turn(two, kSystem, 20);
        turn(two, kUser, 20);
        const int64_t two_tail = (int64_t) two.size();
        turn(two, kSystem, 5);
        const int64_t two_reply = (int64_t) two.size();
        turn(two, kReply, 2);
        check(tail_role_boundary(two, two_reply, 0, kTurn, kReply, kSystem) == two_tail,
              "two-token tail role opener steps turn_at back before the tail turn");
        // two-token template: bare tail_role_token in user prose must NOT match
        std::vector<int64_t> prose;
        turn(prose, kSystem, 10);
        turn(prose, kUser, 5);
        prose.push_back(kSystem);
        prose.insert(prose.end(), 5, 7);
        const int64_t prose_reply = (int64_t) prose.size();
        turn(prose, kReply, 2);
        check(tail_role_boundary(prose, prose_reply, 0, kTurn, kReply, kSystem) == prose_reply,
              "two-token template ignores bare tail_role_token inside user prose");
        // two-token template: leading [kTurn, kSystem] at index 0 with resume == 0 must not return 0
        std::vector<int64_t> lead = {kTurn, kSystem, 7, 7, 7, kTurn, kReply};
        check(tail_role_boundary(lead, 5, 0, kTurn, kReply, kSystem) == 5,
              "two-token opener at index 0 with resume == 0 stays at turn_at");
        // single-token <tail_role> opener (reply_role_token < 0) at exact distance 64
        std::vector<int64_t> exact64(10, 7);
        const int64_t exact64_tail = (int64_t) exact64.size();
        exact64.push_back(999);
        exact64.insert(exact64.end(), 63, 7);
        const int64_t exact64_reply = (int64_t) exact64.size();
        exact64.push_back(kTurn);
        check(tail_role_boundary(exact64, exact64_reply, 0, kTurn, -1, 999) == exact64_tail,
              "single-token tail role opener at exact distance 64 steps turn_at back");
        // single-token <tail_role> opener at distance 65 must not match
        std::vector<int64_t> far(10, 7);
        far.push_back(999);
        far.insert(far.end(), 64, 7);
        const int64_t far_reply = (int64_t) far.size();
        far.push_back(kTurn);
        check(tail_role_boundary(far, far_reply, 0, kTurn, -1, 999) == far_reply,
              "single-token tail role opener at distance 65 is ignored");
        // single-token <tail_role> at index 0 with resume == 0 must stay at turn_at
        std::vector<int64_t> single0 = {999, 7, 7, kTurn};
        check(tail_role_boundary(single0, 3, 0, kTurn, -1, 999) == 3,
              "single-token opener at index 0 with resume == 0 stays at turn_at");
        // earlier turn_token stops the scan before an older single-token occurrence
        std::vector<int64_t> blocked(10, 7);
        blocked.push_back(999);
        blocked.push_back(kTurn);
        blocked.push_back(kUser);
        blocked.insert(blocked.end(), 5, 7);
        const int64_t blocked_reply = (int64_t) blocked.size();
        blocked.push_back(kTurn);
        check(tail_role_boundary(blocked, blocked_reply, 0, kTurn, -1, 999) == blocked_reply,
              "a preceding turn_token stops the scan before an earlier tail_role_token");
        // negative resume and out-of-range turn_at are clamped safely
        check(tail_role_boundary(single0, 100, -5, kTurn, -1, 999) == 100,
              "negative resume and turn_at > ids.size() are safe");
    }
    {
        using basalt::program::serve::idle_tail;
        struct Slot {
            bool cached = true, active = false, partial = false, swapped = false, stop = false;
            int64_t p = 5;
            int32_t x = 6;
            std::vector<int32_t> ids{1, 2, 3, 4, 5}, imgs, pend;
        } sl;
        std::vector<int32_t> ids{1, 2, 3, 4, 5, 6, 7};
        bool held = true;
        auto eligible = [&](int, const auto& prefix, const auto&) { return held && std::equal(prefix.begin(), prefix.end(), ids.begin()); };
        const auto good = [&] { return idle_tail(sl, 0, 2, ids, 4, eligible); };
        check(good(), "an idle reply can extend its checkpoint through the short-read limit");
        check(!idle_tail(sl, 0, 2, ids, 3, eligible), "one row past the short-read limit keeps the original checkpoint");
        for (bool* blocked : {&sl.active, &sl.partial, &sl.swapped, &sl.stop}) {
            *blocked = true;
            check(!good(), "a busy, partial, swapped or stopped slot never lends its end");
            *blocked = false;
        }
        sl.x = 7; check(!good(), "a different next pick cannot borrow the shifted draft state"); sl.x = 6;
        held = false; check(!good(), "a lost draft window cannot be borrowed"); held = true;
        sl.ids.back() = 8; check(!good(), "an earlier divergence keeps the checkpoint"); sl.ids.back() = 5;
        sl.imgs.push_back(1); check(!good(), "media stays on checkpoint restore"); sl.imgs.clear();
        sl.pend.push_back(1); check(!good(), "deferred reads stay on checkpoint restore"); sl.pend.clear();
        check(!idle_tail(sl, 0, 5, ids, 4, eligible), "a tie keeps the selected checkpoint");
        ids.resize(5); check(!good(), "the prompt needs a token beyond the committed prefix");
    }
    {
        // another slot's start of a prompt: a decoding slot's turn checkpoint, the cells below it unchanged
        struct FakeSlot {
            bool active = false, cached = false;
            uint32_t cvec = 1, wtag = 0;
            std::vector<int32_t> ids, imgs;
            std::vector<FakeCk> checks;
        };
        const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
        const auto starts = [&](const std::vector<int32_t>& ids, const std::vector<int32_t>& imgs) {
            return imgs.empty() && ids.size() <= prompt.size() && std::equal(ids.begin(), ids.end(), prompt.begin());
        };
        const auto eligible = [&](int, const auto& ids, const auto& imgs) { return starts(ids, imgs); };
        std::vector<FakeSlot> slots(3);
        slots[0].active = true;   // decodes on past its turn checkpoint
        slots[0].ids = {1, 2, 3, 4, 5, 6, 9, 9, 9};
        slots[0].checks = {{{1, 2}, {}}, {{1, 2, 3, 4, 5, 6}, {}}, {{1, 2, 3, 9}, {}}};
        auto s = basalt::program::serve::slot_start(slots, 1, true, 0, false, eligible);
        check(s.slot == 0 && s.tokens == 6 && s.at == &slots[0].checks[1],
              "a decoding slot's turn checkpoint starts a request in another slot; another branch's does not");
        check(basalt::program::serve::slot_start(slots, 0, true, 0, false, eligible).slot == -1, "the request's own slot is no source");
        check(basalt::program::serve::slot_start(slots, 1, false, 0, false, eligible).slot == -1, "another control vector setting: none");
        check(basalt::program::serve::slot_start(slots, 1, 5, 0, false, eligible).slot == -1, "an adapter's conversation does not go on from a base slot");
        slots[0].cvec = 5;
        check(basalt::program::serve::slot_start(slots, 1, 5, 0, false, eligible).slot == 0, "nor passes over a slot of its own profile");
        slots[0].cvec = 1;
        check(basalt::program::serve::slot_start(slots, 1, true, 6, false, eligible).slot == -1, "nothing longer than the start already held");
        check(basalt::program::serve::slot_start(slots, 1, true, 0, true, eligible).at == &slots[0].checks[1],
              "a decoding slot's live end is never a source");
        const auto reject_deep = [&](int slot, const auto& ids, const auto& imgs) {
            return (slot != 0 || ids.size() < 6) && starts(ids, imgs);
        };
        const auto short_start = basalt::program::serve::slot_start(slots, 1, true, 0, false, reject_deep);
        check(short_start.slot == 0 && short_start.at == &slots[0].checks[0],
              "a refused checkpoint leaves the slot's shorter eligible checkpoint");
        check(basalt::program::serve::slot_start(slots, 1, true, 2, false, reject_deep).slot == -1,
              "a refused checkpoint leaves the already held resume point");
        slots[0].active = false;
        check(basalt::program::serve::slot_start(slots, 1, true, 0, false, eligible).slot == -1, "a slot that neither decodes nor keeps its conversation: none");
        slots[2].cached = true;   // idle, its whole conversation a start of the prompt
        slots[2].ids = {1, 2, 3, 4, 5, 6, 7};
        slots[2].checks = {{{1, 2, 3, 4}, {}}};
        s = basalt::program::serve::slot_start(slots, 1, true, 0, false, eligible);
        check(s.slot == 2 && s.tokens == 4 && s.at == &slots[2].checks[0], "without live ends an idle slot gives its checkpoint");
        s = basalt::program::serve::slot_start(slots, 1, true, 0, true, eligible);
        check(s.slot == 2 && s.tokens == 7 && s.at == nullptr, "with live ends an idle slot gives its whole conversation");
        slots[0].active = true;
        slots[2].checks = {{{1, 2, 3, 4, 5, 6}, {}}};
        s = basalt::program::serve::slot_start(slots, 1, true, 0, false, eligible);
        check(s.slot == 0 && s.at == &slots[0].checks[1], "two slots with the same start: the first one");
        check(basalt::program::serve::slot_start(slots, 1, true, 0, false, reject_deep).at == &slots[2].checks[0],
              "the second slot wins an equal match refused by the first slot");
        // a request in slot 1 whose only match is in the solo chain (slot 0's conversation): the longest past the floor
        const std::vector<FakeCk> solo = {{{1, 2}, {}}, {{1, 2, 3, 4, 5}, {}}, {{1, 2, 3, 9, 9, 9}, {}}, {{1, 2, 3, 4, 5}, {}}};
        check(basalt::program::serve::chain_start(solo, 0, starts) == &solo[1],
              "the solo chain: its longest checkpoint on the prompt's path, the first of equals");
        check(basalt::program::serve::chain_start(solo, 5, starts) == nullptr, "the solo chain: nothing past a longer start");
        check(basalt::program::serve::chain_start(solo, 2, starts) == &solo[1], "the solo chain past a slot's shorter start");
        // the chain a start comes from, where the restore looks up the source's root: the slot's own chain, or the solo
        // chain when that holds the longest start (slot 0's own chain is not the solo chain)
        using basalt::program::serve::chain_or_slot;
        using basalt::program::serve::slot_root_checkpoint;
        check(s.chain == &slots[0].checks, "a slot's start carries that slot's chain");
        const std::vector<FakeCk> solo_root = {{{1, 2}, {}}, {{1, 2, 3, 4, 5, 6, 7}, {}}};
        const auto t = chain_or_slot(s, 0, solo_root, 0, eligible);
        check(t.slot == 0 && t.tokens == 7 && t.at == &solo_root[1] && t.chain == &solo_root,
              "a longer start in the solo chain: that checkpoint and the solo chain");
        const auto u = chain_or_slot(s, 0, solo, 0, eligible);
        check(u.at == &slots[0].checks[1] && u.chain == &slots[0].checks,
              "a shorter start in the solo chain: the slot's start");
        const auto refused_solo = chain_or_slot(short_start, 0, solo_root, 0, reject_deep);
        check(refused_solo.at == short_start.at && refused_solo.chain == short_start.chain,
              "a refused longer start in the solo chain leaves the eligible slot start");
        const auto below = [](const std::vector<int32_t>& imgs, int64_t pos) {
            std::vector<int32_t> out;
            for (int32_t x : imgs)
                if (x < pos) out.push_back(x);
            return out;
        };
        const auto same = [](const int32_t* a, size_t n_ids, const int32_t* b) { return std::equal(a, a + n_ids, b); };
        const std::vector<int32_t> no_imgs;
        check(slot_root_checkpoint(*t.chain, t.at, t.at->ids, no_imgs, below, same) == 0,
              "from the solo chain: the root comes from the solo chain");
        const std::vector<FakeCk> slot0_own;   // slot 0's own chain while the solo session holds its conversation
        check(slot_root_checkpoint(slot0_own, t.at, t.at->ids, no_imgs, below, same) == slot0_own.size(),
              "slot 0's own chain gives no root for a solo-chain start");
        check(slot_root_checkpoint(*s.chain, s.at, s.at->ids, no_imgs, below, same) == 0,
              "from another slot: the root comes from that slot's chain");
    }
    {
        // #2885: a user turn, then tool calls that send every reply back with its reasoning (exact continuations), then
        // the next user turn, whose history the template renders without those replies' reasoning: it parts from the
        // held ids right after the first reply's header, at the user turn's own turn end.  The slot keeps that turn end
        // (the anchor) through any number of tool calls, and it counts as the session's turn for the slot pick.
        using Ck = basalt::core::ConversationCheckpoint;
        const auto ck = [](int n, Ck::Source source) {
            Ck c;
            c.source = source;
            c.ids.assign((size_t) n, 1);
            return c;
        };
        std::vector<Ck> slot{ck(100, Ck::kRoot), ck(200, Ck::kTurnEnd)};   // the system prompt; the user turn's end
        basalt::program::serve::mark_turn_anchor(slot, 200);
        check(slot[1].anchor && !slot[0].anchor, "the user turn's end is the chain's anchor, the root is not");
        constexpr size_t most = basalt::program::conv_cache::kSlotCheckpoints + 1;   // with an anchor, one more
        for (int t = 1; t <= 6; ++t) {   // tool calls: each request's turn end, the anchor left where it is
            while (slot.size() >= most) slot.erase(slot.begin() + (std::ptrdiff_t) basalt::program::serve::slot_checkpoint_victim(slot));
            slot.push_back(ck(200 + 300 * t, Ck::kTurnEnd));
        }
        check(slot.size() == 4 && slot[0].ids.size() == 100 && slot[1].ids.size() == 200 && slot[1].anchor &&
                  slot[2].ids.size() == 1700 && slot[3].ids.size() == 2000,
              "six tool calls later the slot still holds the root, the anchor and the two latest turn ends");
        check(!basalt::core::conversation_keeps_latest_turn(slot, 200),
              "the latest turn rule alone does not see the next user turn (turn ends past it)");
        check(basalt::core::conversation_keeps_anchor(slot, 200) && basalt::core::conversation_keeps_anchor(slot, 203),
              "the next user turn keeps the anchor, also when it shares a reply header's first tokens past it");
        check(!basalt::core::conversation_keeps_anchor(slot, 100) && !basalt::core::conversation_keeps_anchor(slot, 199),
              "a prompt that parts before the anchor (a shared system prompt) does not keep it");
        std::vector<Ck> chain = std::move(slot), kept;
        const std::vector<int32_t> live(2100, 1);
        const auto same = [](const int32_t* a, size_t n_ids, const int32_t* b) { return std::equal(a, a + n_ids, b); };
        basalt::program::serve::select_slot_checkpoints(chain, live, same, kept);
        check(kept.size() == 4 && kept[1].ids.size() == 200 && kept[1].anchor,
              "an admission keeps the anchor beside the root and the latest turn ends");
        basalt::program::serve::mark_turn_anchor(kept, 2000);
        check(!kept[1].anchor && kept[3].anchor, "the next run of tool calls starts at its own turn end");
        std::vector<Ck> only{ck(100, Ck::kRoot), ck(200, Ck::kTurnEnd)};
        only[1].anchor = true;
        check(basalt::program::serve::slot_checkpoint_victim(only) == 1, "with nothing else left the anchor can go");
    }
    {
        using basalt::program::serve::stride_stops;
        using V = std::vector<int64_t>;
        constexpr int64_t kEvery = 16384;
        check(stride_stops(0, 104310, -1, kEvery, 4) == V({32768, 49152, 65536, 81920}),
              "a long message: its four deepest multiples, none within half a stride of its end");
        check(stride_stops(81920, 104312, -1, kEvery, 4).empty(), "resumed at the deepest: no stop is read again");
        check(stride_stops(65536, 104320, -1, kEvery, 4) == V({81920}),
              "resumed at an earlier one: the stops after it are those of a fresh read");
        check(stride_stops(60000, 104310, -1, kEvery, 4) == V({81920}) && stride_stops(50000, 104310, -1, kEvery, 4) == V({65536, 81920}),
              "a read that starts between multiples keeps their grid, and takes none within half a stride");
        check(stride_stops(0, 104310, 50000, kEvery, 4) == V({16384, 32768, 65536, 81920}), "none beside the root");
        check(stride_stops(0, 16384 + 8191, -1, kEvery, 4).empty() && stride_stops(0, 16384 + 8192, -1, kEvery, 4) == V({16384}),
              "a message shorter than a stride and a half is read whole");
        check(stride_stops(0, 104310, -1, 0, 4).empty() && stride_stops(200, 100, -1, kEvery, 4).empty() &&
                  stride_stops(0, 0, -1, kEvery, 4).empty(), "off, or nothing to read: none");
        check(stride_stops(0, 1000, -1, 1, 2) == V({998, 999}), "a stride of one");
        check(stride_stops(0, 1000, -1, INT64_MAX, 4).empty() && stride_stops(0, INT64_MAX, -1, INT64_MAX, 4).empty(),
              "the largest stride overflows nothing");
    }
    {
        using Ck = basalt::core::ConversationCheckpoint;
        using namespace basalt::program::serve;
        const auto ck = [](int n, Ck::Source source, uint64_t used = 0) {
            Ck c;
            c.source = source;
            c.used = used;
            c.ids.assign((size_t) n, 1);
            return c;
        };
        const auto lens = [](const std::vector<Ck>& v) {
            std::vector<size_t> n;
            for (const Ck& c : v) n.push_back(c.ids.size());
            return n;
        };
        using L = std::vector<size_t>;
        const auto same = [](const int32_t* a, size_t n_ids, const int32_t* b) { return std::equal(a, a + n_ids, b); };
        const auto P = Ck::kPeriodic, T = Ck::kTurnEnd, R = Ck::kRoot;
        std::vector<Ck> chain{ck(10, R), ck(20, T), ck(30, T), ck(40, P), ck(50, P), ck(60, P), ck(70, P), ck(80, P), ck(90, T)}, kept;
        check(chain_stride_victim(chain) == 3, "a chain past its strides drops the shallowest");
        select_slot_checkpoints(chain, std::vector<int32_t>(95, 1), same, kept);
        check(lens(kept) == L({10, 30, 50, 60, 70, 80, 90}) && lens(chain) == L({20, 40}),
              "a slot keeps its root and two latest turn ends as without strides, and the four deepest strides");
        check(chain_stride_victim(kept) == kept.size(), "four strides are no more than a chain holds");
        check(slot_checkpoint_victim(kept) == 1, "turn ends rotate past the strides");
        std::vector<Ck> headless{ck(40, P), ck(50, P), ck(90, T), ck(95, T)};
        check(slot_checkpoint_victim(headless) == 3, "no root: the shortest turn end stands for it, not a stride");
        kept.clear();
        std::vector<Ck> cut{ck(10, R), ck(40, P), ck(50, P), ck(90, T)};
        select_slot_checkpoints(cut, std::vector<int32_t>(45, 1), same, kept);
        check(lens(kept) == L({10, 40}), "a stride past the slot's tokens is not kept");

        kept.clear();
        std::vector<Ck> bare{ck(40, P), ck(50, P)};
        select_slot_checkpoints(bare, std::vector<int32_t>(95, 1), same, kept);
        check(lens(kept) == L({40, 50}) && bare.empty(), "strides alone (the turn end still to come) go to the slot too");

        std::vector<Ck> a{ck(10, R, 1), ck(40, P, 5), ck(90, T, 2)}, b{ck(40, P, 4), ck(50, P, 6), ck(90, T, 3)}, none;
        using At = std::pair<size_t, size_t>;
        check(pool_stride_victim(std::vector<std::vector<Ck>*>{&none, &a, &b}) == At{2, 0},
              "a full pool drops the least recently used stride first, before any older turn end");
        std::vector<Ck> turns{ck(10, R, 1), ck(90, T, 2)};
        check(pool_stride_victim(std::vector<std::vector<Ck>*>{&turns, &none}) == At{2, 0}, "no stride left: none");

        const std::vector<basalt::core::ConversationImageKey> no_imgs;
        const auto below = [&](const std::vector<basalt::core::ConversationImageKey>&, int64_t) { return no_imgs; };
        const std::vector<Ck> source{ck(40, P), ck(50, P), ck(90, T)};
        check(slot_root_checkpoint(source, &source[1], source[1].ids, no_imgs, below, same) == source.size(),
              "a conversation resumed in another slot takes no stride for its root");

        kept.clear();
        std::vector<Ck> many{ck(10, R), ck(20, T), ck(30, T), ck(40, T), ck(50, T), ck(60, T)};
        select_slot_checkpoints(many, std::vector<int32_t>(70, 1), same, kept, -1, -1, 3);
        check(lens(kept) == L({10, 50, 60}) && lens(many) == L({20, 30, 40}),
              "a limit below 4 keeps the root and the latest turn ends up to it (from 4 on: chain_victim)");
    }
    std::printf("%s\n", failures ? "FAILED" : "all ok");
    // near-tail stops of a long read: a turn boundary 8K and 32K back, else the plain position on the chunk grid
    {
        std::vector<int64_t> agent;
        turn(agent, kSystem, 3000);
        std::vector<int64_t> starts;
        for (int i = 0; i < 60; ++i) {   // 60 tool rounds of ~1000 tokens each
            starts.push_back((int64_t) agent.size());
            turn(agent, i % 2 ? kUser : kReply, 998);
        }
        const int64_t end = (int64_t) agent.size();
        agent.push_back(kTurn);
        agent.push_back(kReply);
        const auto last_at_or_before = [&](int64_t t) {
            int64_t b = -1;
            for (const int64_t s0 : starts) if (s0 <= t) b = s0;
            return b;
        };
        const std::vector<int64_t> st = tail_stops(agent, 0, end, kTurn);
        check(st.size() == 2 && st[0] == last_at_or_before(end - 32768) && st[1] == last_at_or_before(end - 8192),
              "a long read: stops at the turn boundaries 8K and 32K before its end");
        check(tail_stops(agent, end - 8000, end, kTurn).empty(), "a read shorter than 8K: no stop");
        const std::vector<int64_t> one = tail_stops(agent, end - 20000, end, kTurn);
        check(one.size() == 1 && one[0] == last_at_or_before(end - 8192), "a read of 20K: one stop, 8K back");
        // no turn token: the plain positions, on the chunk grid
        const std::vector<int64_t> plain = tail_stops(agent, 0, end, -1);
        check(plain.size() == 2 && plain[1] % kTailGrid == 0 && plain[1] <= end - 8192 && plain[1] > end - 8192 - kTailGrid &&
                  plain[0] % kTailGrid == 0 && plain[0] <= end - 32768 && plain[0] > end - 32768 - kTailGrid,
              "no turn token: stops at the plain positions 8K and 32K back, on the chunk grid");
        // one long message (a 40K tool output) before the end: the 8K stop has no boundary in [16K, 8K] back, so it is the
        // plain position inside the message; the 32K one is the message's boundary
        std::vector<int64_t> big;
        turn(big, kSystem, 3000);
        for (int i = 0; i < 20; ++i) turn(big, kUser, 998);
        const int64_t big_at = (int64_t) big.size();
        turn(big, kUser, 40000);
        const int64_t big_end = (int64_t) big.size();
        const std::vector<int64_t> bs = tail_stops(big, 0, big_end, kTurn);
        check(bs.size() == 2 && bs[0] == big_at && bs[1] % kTailGrid == 0 && bs[1] <= big_end - 8192 &&
                  bs[1] > big_end - 8192 - kTailGrid,
              "a 40K message at the end: the 8K stop inside it (plain, on the grid), the 32K one at its start");
        // stops stay 2K above `from` and below each other
        const std::vector<int64_t> near = tail_stops(big, big_end - 9000, big_end, kTurn);
        check(near.empty(), "no room 2K above the read's start: no stop");
        const std::vector<int64_t> part = tail_stops(big, big_at - 1000, big_end, kTurn);
        check(part.size() == 2 && part[0] > big_at - 1000 + kTailGap && part[1] - part[0] >= kTailGap,
              "a read that starts just below the message: both stops inside it, 2K above the start and apart");
        // one long user message (no turn boundary inside): what the chat's generation prompt leaves for the next request
        std::vector<int64_t> one_msg;
        turn(one_msg, kUser, 100000);
        const int64_t last_text = (int64_t) one_msg.size() - 20;   // a retry that edits the message's last words, 20 tokens from its end
        one_msg.push_back(kTurn);
        one_msg.push_back(kReply);
        one_msg.insert(one_msg.end(), 3, kText);
        const int64_t n_one = (int64_t) one_msg.size();
        const int64_t turn_one = basalt::program::serve::turn_boundary(one_msg, n_one, 0, kTurn, kReply, true);
        check(turn_one == n_one - 5 && turn_one <= n_one - 1,
              "one message: the turn checkpoint is before the generation prompt, so an identical resend restores there");
        const std::vector<int64_t> om = tail_stops(one_msg, 0, turn_one, kTurn);
        check(om.size() == 2 && om[1] <= last_text && om[1] % kTailGrid == 0 && om[0] < om[1] - kTailGap && om[0] > 0,
              "one message: two plain stops below the turn checkpoint, so an edit of its last words goes back to the 8K stop");
        check(basalt::program::serve::turn_boundary(one_msg, n_one, 0, kTurn, -1, true) == n_one - 1,
              "a template with no reply header: the turn checkpoint is at the last token, still an identical resend's restore");
    }
    {   // the donor of a prefix fork (slots that share the host K/V pool), with and without pictures
        using basalt::program::serve::fork_chain;
        using basalt::program::serve::fork_start;
        using Ids = std::vector<int32_t>;
        using Imgs = std::vector<std::pair<int64_t, int>>;   // {start, content}
        struct Ck {
            Ids ids;
            Imgs imgs;
            std::vector<uint8_t> state_a = {1};
        };
        struct Slot {
            bool active = false, cached = false, partial = false, swapped = false;
            uint32_t cvec = 1, wtag = 0;
            Ids ids;
            Imgs imgs;
            std::vector<Ck> checks;
        };
        const auto first = [](int n) {
            Ids v;
            for (int i = 1; i <= n; ++i) v.push_back(i);
            return v;
        };
        const auto below = [](const Imgs& all, int64_t L) {
            Imgs v;
            for (const auto& k : all)
                if (k.first < L) v.push_back(k);
            return v;
        };
        // the request: 20 tokens, a picture at 4 and one at 10 (their pads are the same tokens whatever they show)
        const Ids prompt = first(20);
        Imgs asks = {{4, 'A'}, {10, 'B'}};
        const auto starts = [&](const Ids& ids, const Imgs& imgs) {
            return !ids.empty() && ids.size() < prompt.size() && std::equal(ids.begin(), ids.end(), prompt.begin()) &&
                   below(asks, (int64_t) ids.size()) == imgs;
        };
        const auto all = [](int) { return true; };
        std::vector<Slot> slots(3);
        Slot& d = slots[0];
        d.ids = first(16);
        d.imgs = {{4, 'A'}, {10, 'B'}};
        d.checks = {{first(3), {}}, {first(8), {{4, 'A'}}}, {first(14), d.imgs}};
        const auto pick = [&] { return fork_start(slots, 1, 1u, 0u, 0, all, starts, below); };

        check(pick().slot == -1, "fork: a slot that neither decodes nor keeps its conversation is no donor");
        d.cached = true;
        auto from = pick();
        check(from.slot == 0 && from.tokens == 16 && from.at == nullptr, "fork: an idle donor gives its whole conversation");
        d.cached = false;
        d.active = true;
        d.ids.insert(d.ids.end(), {99, 98});   // it decodes on past the request's path
        from = pick();
        check(from.slot == 0 && from.tokens == 14 && from.at == &d.checks[2] && from.chain == &d.checks,
              "fork: a decoding donor gives its deepest checkpoint, after both pictures");
        asks = {{4, 'A'}, {10, 'X'}};
        check(pick().at == &d.checks[1], "fork: another second picture: the checkpoint between the pictures");
        asks = {{4, 'X'}, {10, 'B'}};
        check(pick().at == &d.checks[0], "fork: another first picture: the checkpoint before both");
        asks = {{4, 'A'}, {10, 'B'}};
        d.imgs = {{4, 'A'}, {10, 'C'}};   // rewound and read another picture in the same pads since that checkpoint
        check(pick().at == &d.checks[1], "fork: a checkpoint whose picture the donor no longer holds is not forked");
        d.imgs = {{4, 'A'}, {10, 'B'}};
        d.ids = first(9);   // rewound below the deep checkpoint
        check(pick().at == &d.checks[1], "fork: nor one past the donor's conversation");
        d.ids = first(16);

        d.wtag = basalt::core::mode_tag(0, 2);
        check(pick().slot == -1, "fork: a slot that writes in performance is no donor of a quality request");
        d.wtag = 0;
        check(fork_start(slots, 1, 1u, basalt::core::mode_tag(0, 2), 0, all, starts, below).slot == 0, "fork: a quality slot is one of a performance request");

        d.checks[2].state_a.clear();
        check(pick().at == &d.checks[1], "fork: a checkpoint without running state is no source");
        d.checks[2].state_a = {1};
        d.partial = true;
        check(pick().slot == -1, "fork: a partial read is no donor");
        d.partial = false;
        d.swapped = true;
        check(pick().slot == -1, "fork: nor a swapped slot");
        d.swapped = false;
        check(fork_start(slots, 0, 1u, 0u, 0, all, starts, below).slot == -1, "fork: nor the request's own slot");
        check(fork_start(slots, 1, 1u, 0u, 14, all, starts, below).slot == -1, "fork: nothing past a longer own start");
        check(fork_start(slots, 1, 1u, 0u, 0, [](int b) { return b != 0; }, starts, below).slot == -1,
              "fork: nor a slot whose session cannot fork");
        check(fork_start(slots, 1, 3u, 0u, 0, all, starts, below).slot == -1, "fork: nor another control-vector / adapter profile");
        check(fork_start(slots, 1, 1u | 1u << 30, 0u, 0, all, starts, below).slot == -1, "fork: nor a looped request");
        check(fork_start(slots, 1, 1u, 7u, 0, all, starts, below).slot == -1, "fork: nor other adapter weights");

        // slot 0's solo book, beside the slots: its checkpoints only, under the same rules
        const Ids book_ids = first(18);
        const Imgs book_imgs = d.imgs;
        const std::vector<Ck> book = {{first(12), {{4, 'A'}, {10, 'B'}}}, {first(17), book_imgs}};
        const auto with_book = fork_chain(pick(), 0, book_ids, book_imgs, book, 0, starts, below);
        check(with_book.tokens == 17 && with_book.at == &book[1] && with_book.chain == &book,
              "fork: the solo book's longer checkpoint wins");
        check(fork_chain(pick(), 0, first(12), book_imgs, book, 0, starts, below).at == &d.checks[2],
              "fork: a book checkpoint past what the book holds leaves the slot's");
    }
    return failures ? 1 : 0;
}

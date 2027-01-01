#include "models/qwen4exp/serve/slot_read.hpp"

#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace {
using basalt::models::qwen4exp::serve::prompt_draft_kv_write;
using basalt::models::qwen4exp::serve::prompt_store;

// A distinct prefix per prompt, with only the current store in the working buffer.
struct Draft {
    int current = 2, prefix = 0, saved[3]{};
    int base = 64, fallback = 0, before = -1;
    int64_t first = -1;
    bool fail = false;

    void select(int id) {
        saved[current] = prefix;
        current = id;
        prefix = saved[id];
    }
    bool prefill_store(int id, const float*, const int32_t* next, int64_t, int64_t, std::string& err, int64_t needed) {
        ++fallback;
        before = current;
        first = needed;
        if (base != 0 || fail) { err = "fallback"; return false; }
        select(id);
        prefix = *next;
        return true;
    }
};

struct Prompt {
    int calls = 0, owner = -1;
    int64_t first = -1;
    bool fail = false;

    bool draft_kv(Draft& draft, int id, int64_t needed, const float*, const int32_t* next, int64_t n, int64_t,
                  std::string& err) {
        ++calls;
        owner = id;
        first = needed;
        if (fail) { err = "batched"; return false; }
        if (n < 64) return false;
        draft.select(id);
        draft.prefix = *next;
        return true;
    }
};

bool check_prompt_writes() {
    for (int slot : {0, 1}) {
        if (prompt_store(false, slot, 2) != 2 || prompt_store(true, slot, 2) != slot) return false;
    }
    for (int n : {18, 37, 63, 64, 65, 255}) {
        Draft draft;
        for (int slot : {0, 1}) {
            Prompt sp;
            std::string err;
            const int32_t token = 11 + slot;
            const int before = draft.current;
            int moves = 0;
            if (!prompt_draft_kv_write(sp, draft, prompt_store(true, slot, 2), 5, nullptr, &token, n, 9, err, 64,
                                       [&](int32_t off) { ++moves; draft.base = off; })) return false;
            if (!err.empty() || sp.calls != 1 || sp.owner != slot || sp.first != 5 || draft.current != slot ||
                draft.base != 64 || moves != (n < 64 ? 2 : 0) || draft.fallback != (n < 64 ? slot + 1 : 0) ||
                (n < 64 && (draft.before != before || draft.first != sp.first))) {
                std::fprintf(stderr, "rows=%d slot=%d owner=%d current=%d moves=%d\n", n, slot, sp.owner, draft.current, moves);
                return false;
            }
        }
        for (int slot : {0, 1}) {
            draft.select(slot);
            if (draft.prefix != 11 + slot) {
                std::fprintf(stderr, "rows=%d slot=%d prefix=%d\n", n, slot, draft.prefix);
                return false;
            }
        }
    }
    for (bool hard : {false, true}) {
        Draft draft;
        Prompt sp;
        sp.fail = hard;
        draft.fail = true;
        std::string err;
        int moves = 0;
        if (prompt_draft_kv_write(sp, draft, 1, 0, nullptr, nullptr, 37, 0, err, 64,
                                  [&](int32_t off) { ++moves; draft.base = off; })) return false;
        if (sp.calls != 1 || draft.fallback != (hard ? 0 : 1) || err != (hard ? "batched" : "fallback") ||
            draft.base != 64 || moves != (hard ? 0 : 2) || draft.current != 2) return false;
    }
    return true;
}

struct Card {
    int dev;
    int32_t* mrope;
    int stream;
};

// A text read of a slot with its own table: it may be read across the cards, and every card's table (the main card's,
// a layer-split stage's and a prompt stage's) reads the slot's rows during the read and the base rows after it,
// whether the part ends well, fails or gives way and is resumed by the next part.
bool check_own_table_split_read() {
    using namespace basalt::models::qwen4exp::serve;
    static int32_t tables[3][32];
    std::vector<std::unique_ptr<Card>> stages, prompt_stages;
    stages.push_back(std::make_unique<Card>(Card{1, tables[1], 11}));
    prompt_stages.push_back(std::make_unique<Card>(Card{2, tables[2], 12}));
    prompt_stages.push_back(std::make_unique<Card>(Card{3, nullptr, 13}));   // a stage that did not set up
    for (int shift : {-6, 9}) for (int success : {0, 1}) {
        const int32_t* current[4] = {tables[0], tables[1], tables[2], nullptr};
        const auto set_table = [&](bool select) {
            for_each_mrope_table(tables[0], 10, stages, prompt_stages, [&](int dev, int32_t* table, int stream) {
                current[dev] = stream == 10 + dev ? table + (select ? shift : 0) : nullptr;
                return true;
            });
        };
        for (int part = 0; part < 2; ++part) {
            bool moved = false;
            const bool ok = slot_read_with_mrope(false, true, set_table, [] { return false; }, [&] {
                moved = current[0] == tables[0] + shift && current[1] == tables[1] + shift &&
                        current[2] == tables[2] + shift && current[3] == nullptr &&
                        picture_split_refusal(nullptr) == nullptr;
                return success != 0;
            });
            if (!moved || ok != (success != 0) || current[0] != tables[0] || current[1] != tables[1] ||
                current[2] != tables[2] || current[3] != nullptr) {
                std::fprintf(stderr, "shift=%d success=%d part=%d moved=%d\n", shift, success, part, moved);
                return false;
            }
        }
    }
    const float* rows[1] = {nullptr};
    if (const char* why = picture_split_refusal(rows);
        why == nullptr || std::string(why) != "the read has picture rows") {
        std::fprintf(stderr, "a read with picture rows is not refused\n");
        return false;
    }
    // no table on the main card (no --vision), and a failure on one card stops the walk
    int seen = 0;
    const std::vector<std::unique_ptr<Card>> none;
    if (!for_each_mrope_table(nullptr, 10, none, none, [&](int, int32_t*, int) { ++seen; return false; }) || seen != 0 ||
        for_each_mrope_table(tables[0], 10, stages, prompt_stages, [&](int, int32_t*, int) { return ++seen < 2; }) ||
        seen != 2) {
        std::fprintf(stderr, "walk: seen=%d\n", seen);
        return false;
    }
    return true;
}

struct Weights {
    std::array<float, 4> w{1, 1, 1, 1};
};
struct Packs { const int* packs = nullptr; };
struct SlotSession {
    bool ucen = false;
    uint8_t runs = 0;
    float run_scale = 1.0f;
    Packs ple;
    uint32_t lora = 0;
    Weights lora_w;
    uint8_t rope_prof = 0;
    uint32_t experts = 0;
};
struct StagePath {
    bool ucen = false, decision = false;
    uint32_t lora = 0;
    float w1 = 1.0f;
    void set_ucen(bool on) { ucen = on; }
    void set_lora(uint32_t mask, const float* w) {
        lora = mask;
        w1 = w != nullptr ? w[1] : 1.0f;
    }
    void set_decision_moe(bool on, bool = false) { decision = on; }
};
struct SplitStage {
    SlotSession ss;
    StagePath sp;
};

bool stage_has(const SplitStage& st, bool ucen, uint32_t lora, float w1, int rope, bool decision) {
    return st.ss.ucen == ucen && st.sp.ucen == ucen && st.ss.lora == lora && st.sp.lora == lora &&
           st.ss.lora_w.w[1] == w1 && st.sp.w1 == w1 && st.ss.rope_prof == rope && st.sp.decision == decision;
}

// Every stage of a split read computes with the slot's adapters, weights, ucen and rope profile, and keeps none of
// them for the next read, whether the read ends well or fails; a slot whose adapters a stage cannot run is refused.
bool check_stage_slot_state() {
    using namespace basalt::models::qwen4exp::serve;
    SplitStage stages[2];
    SlotSession slot;
    slot.ucen = true;
    slot.runs = 2;
    slot.run_scale = 1.5f;
    slot.lora = 6;
    slot.lora_w.w[1] = 0.25f;
    slot.rope_prof = 2;
    const int pack = 0;
    slot.ple.packs = &pack;
    for (int success : {0, 1}) {
        const auto read = [&] {
            StageSlotState<SplitStage> bound;
            for (SplitStage& st : stages) {
                bound.bind(st, slot, true, false);
                if (!stage_has(st, true, 6, 0.25f, 2, true) || st.ss.ple.packs != &pack || st.ss.runs != 2 || st.ss.run_scale != 1.5f) return false;
                if (success == 0) return false;   // the read fails with only some stages bound
            }
            return true;
        };
        if (read() != (success != 0)) return false;
        for (const SplitStage& st : stages)
            if (!stage_has(st, false, 0, 1.0f, 0, false) || st.ss.ple.packs != nullptr || st.ss.runs != 0) {
                std::fprintf(stderr, "success=%d: a stage keeps the slot's state\n", success);
                return false;
            }
    }
    const char* expert = adapter_split_refusal(2, 0);
    const char* missing = adapter_split_refusal(0, 4);
    if (adapter_split_refusal(0, 0) != nullptr || expert == nullptr || missing == nullptr ||
        std::string(expert).find("routed-expert") == std::string::npos ||
        std::string(missing).find("no tables") == std::string::npos) {
        std::fprintf(stderr, "adapter refusal\n");
        return false;
    }
    return true;
}

// A short prompt part read as decode windows, in a slot whose last reply left its own settings behind.
struct WindowResult {
    int status = 0;
    bool ok() const { return status == 0; }
};
struct WindowRequest { int n_tokens = 0; };
struct WindowSession {
    bool wide = true;   // the last reply was cut off while it thought at max
    int mode = 2;       // ... or a window of its quality mode was refused
    int adapt_k = 14, q2 = 2, q2_ran = -1;
    bool refuse = false;
    int held = 0;
    void set_think_wide(bool on) { wide = on; }
    void set_quality_mode(int m) { mode = m; }
    void set_adapt_k(int k) { adapt_k = k; }
    void set_q2_misses(int rows) { q2 = rows; }
    WindowResult decode_window(const WindowRequest&) { q2_ran = q2; return {refuse || wide || mode != 0 || adapt_k != 0 ? 2 : 0}; }
    WindowResult decode_kept(WindowSession* const* s, const int* kept, int) { s[0]->held += kept[0]; return {}; }
};

bool check_prompt_window() {
    using basalt::models::qwen4exp::serve::prompt_window;
    using basalt::models::qwen4exp::serve::slot_read_answer;
    WindowSession s;
    if (!prompt_window(s, WindowRequest{5}).ok() || s.held != 5 || s.q2_ran != 0) {
        std::fprintf(stderr, "a prompt's window ran with what the slot's last reply left\n");
        return false;
    }
    if (!prompt_window(s, WindowRequest{5}, true).ok() || s.q2_ran != 3 || s.q2 != 0) {
        std::fprintf(stderr, "a prompt's window in performance mode: copies %d, left %d\n", s.q2_ran, s.q2);
        return false;
    }
    WindowSession none;
    none.refuse = true;
    const WindowResult r = prompt_window(none, WindowRequest{5});
    if (r.status != 2 || none.held != 0) { std::fprintf(stderr, "a refused window: status %d, %d rows kept\n", r.status, none.held); return false; }
    if (slot_read_answer(true, false) != 0 || slot_read_answer(false, false) != 1 || slot_read_answer(false, true) != 2) {
        std::fprintf(stderr, "a refused read is answered as a failed one\n");
        return false;
    }
    return true;
}

// A prompt read in parts into a slot that admission backed and a reset, restore or rewind then cut: no part may write past
// the cells the slot holds, and the cells never move while a loan is out.
bool check_read_cells() {
    using basalt::models::qwen4exp::serve::read_backed;
    using basalt::models::qwen4exp::serve::read_positions;
    constexpr int64_t kMargin = 128;   // a slot backs a little past what it is asked for
    constexpr int64_t kPart = 8192;
    for (const int64_t total : {int64_t{4710}, 3 * kPart, 5 * kPart + 17})
        for (const int64_t part : {kPart, int64_t{4394}})
            for (const int64_t from : {int64_t{0}, int64_t{1024}})
                for (const int64_t left : {int64_t{0}, from + kMargin, from + part + kMargin, total + kMargin}) {
                    int64_t cells = left;
                    bool lent = false;
                    int backs = 0;
                    for (int64_t at = from; at < total;) {
                        const int64_t n = std::min(part, total - at);
                        const bool ok = read_backed(read_positions(at, n, total - at), lent,
                            [&](int64_t want) { return cells >= want + kMargin; },
                            [&] { lent = false; return true; },
                            [&](int64_t want) {
                                if (lent) return false;
                                ++backs;
                                cells = want + kMargin;
                                return true;
                            });
                        if (!ok || at + n > cells) {
                            std::fprintf(stderr, "a part [%lld, %lld) of %lld written into %lld cells\n", (long long) at,
                                         (long long) (at + n), (long long) total, (long long) cells);
                            return false;
                        }
                        lent = true;   // the part's buffers stay borrowed until the prompt ends
                        at += n;
                    }
                    if (backs != (left < total + kMargin ? 1 : 0)) return false;   // once for the prompt, never when admission's stand
                }
    // a picture's part knows only its own rows: the text after it has to grow the slot, and the loan goes back first
    int64_t cells = 0;
    bool lent = false;
    int returned = 0;
    const auto read = [&](int64_t at, int64_t n, int64_t total, bool returns, bool room) {
        const bool ok = read_backed(read_positions(at, n, total), lent, [&](int64_t want) { return cells >= want; },
            [&] { ++returned; lent = !returns; return returns; },
            [&](int64_t want) { if (room) cells = want; return room && !lent; });
        lent = lent || ok;
        return ok;
    };
    if (!read(0, 256, 256, true, true) || cells != 256 || returned != 0) return false;
    if (read(256, 100, 5000, false, true) || cells != 256 || returned != 1) return false;   // the loan stays out: nothing moves
    if (read(256, 100, 5000, true, false) || cells != 256) return false;                    // no room: the read is refused
    return read(256, 100, 5000, true, true) && cells == 5256;
}
}  // namespace

// Model the row address at capture time, not the contents of the position table.
// A window supplies the slot offset in its index; prompt kernels supply only the cell.
int main() {
    if (!check_prompt_writes()) {
        std::fprintf(stderr, "prompt draft K/V dispatch or store round trip failed\n");
        return 1;
    }
    if (!check_own_table_split_read()) return 1;
    if (!check_stage_slot_state()) return 1;
    if (!check_prompt_window()) return 1;
    if (!check_read_cells()) {
        std::fprintf(stderr, "a prompt read past its slot's cells\n");
        return 1;
    }
    constexpr int offset = 64, cell = 7;
    for (int window : {0, 1}) for (int own : {0, 1}) for (int success : {0, 1}) {
        int base = 0, selections = 0, windows = 0, prompts = 0, row = -1;
        const bool ok = basalt::models::qwen4exp::serve::slot_read_with_mrope(window, own,
            [&](bool select) { ++selections; base = select ? offset : 0; },
            [&] { ++windows; row = base + (own ? offset : 0) + cell; return success != 0; },
            [&] { ++prompts; row = base + cell; return success != 0; });
        if (row != cell + (own ? offset : 0) || base != 0 || selections != (own && !window ? 2 : 0) ||
            windows != window || prompts != 1 - window || ok != (success != 0)) {
            std::fprintf(stderr, "window=%d own=%d success=%d: row=%d base=%d selections=%d\n",
                         window, own, success, row, base, selections);
            return 1;
        }
    }

    // The drafter's prompt prefill stages offset + cell and its prefill graphs keep the table pointer they were
    // given: under the moved table the row would be cell + 2*offset, past the identity range and the slot's picture
    // range. drafter_prefill_at_base puts the base back for the call and moves the slot's rows back after it.
    constexpr int32_t cells = 64;        // rows of one range: the identity rows and the slot's picture rows
    constexpr int32_t slot_off = cells;  // the slot's picture range, as vis_set takes it
    if (cell + 2 * slot_off < 2 * cells) {   // or the moved read below would still land inside the table
        std::fprintf(stderr, "cell=%d slot_off=%d cells=%d: the model does not leave the table\n",
                     cell, slot_off, cells);
        return 1;
    }
    for (int fail : {0, 1}) {
        int32_t base = slot_off;         // a picture read has the table moved to the slot's rows
        int moves = 0;
        int64_t row = -1;
        const bool ok = basalt::models::qwen4exp::serve::drafter_prefill_at_base(slot_off,
            [&](int32_t off) { ++moves; base = off; },
            [&] { row = (int64_t) base + slot_off + cell; return fail == 0; });
        if (row != slot_off + cell || base != slot_off || moves != 2 || ok != (fail == 0)) {
            std::fprintf(stderr, "fail=%d: row=%lld base=%d moves=%d\n",
                         fail, (long long) row, base, moves);
            return 1;
        }
    }
    {   // a text read (no picture range) leaves the table alone
        int moves = 0;
        const bool ok = basalt::models::qwen4exp::serve::drafter_prefill_at_base(0,
            [&](int32_t) { ++moves; }, [] { return true; });
        if (!ok || moves != 0) {
            std::fprintf(stderr, "text: moves=%d\n", moves);
            return 1;
        }
    }
    return 0;
}

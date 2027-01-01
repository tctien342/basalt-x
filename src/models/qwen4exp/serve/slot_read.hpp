#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

constexpr int prompt_store(bool batch_spec, int slot, int main_store) {
    return batch_spec ? slot : main_store;
}

// Why a part is read on the main card whatever its length: nullptr when it may be read across the cards. Picture
// rows go through the main card's prompt path alone. A slot's own position table is no reason: every card's table
// moves with it (for_each_mrope_table).
inline const char* picture_split_refusal(const float* const* embd_rows) {
    return embd_rows != nullptr ? "the read has picture rows" : nullptr;
}

// Why a slot's adapters keep a read off a prompt stage: nullptr when they don't. `expert`: its adapters with
// routed-expert modules (the prompt path runs them only on a read that hands no chunk on, Prefill::Run::xl_begin);
// `missing`: its adapters with modules in the stage's layers whose tables are not on the stage's card.
inline const char* adapter_split_refusal(uint32_t expert, uint32_t missing) {
    if (expert != 0) return "the slot's routed-expert adapter runs on CUDA0 alone";
    if (missing != 0) return "an adapter of the slot has no tables on the stage's card";
    return nullptr;
}

// What a split read's stages take from the slot it reads, beside the state copied to them: the rope profile (their
// session's), ucen, the repeated runs, the adapters and their weights, the knowledge packs, the expert set, and the main path's decision mode (their prompt paths'). Bound
// per stage, all taken back when the object goes, however the read ends: a stage keeps its session between reads.
template <class Stage>
class StageSlotState {
public:
    StageSlotState() = default;
    StageSlotState(const StageSlotState&) = delete;
    StageSlotState& operator=(const StageSlotState&) = delete;
    ~StageSlotState() {
        for (Stage* st : bound_) {
            st->ss.ucen = false;
            st->ss.runs = 0;
            st->ss.lora = 0;
            st->ss.lora_w = {};
            st->ss.rope_prof = 0;
            st->ss.ple.packs = nullptr;
            st->ss.experts = 0;
            st->sp.set_ucen(false);
            st->sp.set_lora(0, nullptr);
            st->sp.set_decision_moe(false);
        }
    }
    template <class SlotState>
    void bind(Stage& st, const SlotState& slot, bool decision_moe, bool decision_cards) {
        bound_.push_back(&st);
        st.ss.ucen = slot.ucen;
        st.ss.runs = slot.runs;
        st.ss.run_scale = slot.run_scale;
        st.ss.lora = slot.lora;
        st.ss.lora_w = slot.lora_w;
        st.ss.rope_prof = slot.rope_prof;
        st.ss.ple.packs = slot.ple.packs;
        st.ss.experts = slot.experts;
        st.sp.set_ucen(st.ss.ucen);
        st.sp.set_lora(st.ss.lora, st.ss.lora_w.w.data());
        st.sp.set_decision_moe(decision_moe, decision_cards);
    }

private:
    std::vector<Stage*> bound_;
};

// Every card's image-position table: the main card's (device 0), each layer-split stage's and each prompt-split
// stage's, with the stream its uploads go on. A card without one (no --vision, or a prompt stage that did not set up)
// is passed over. `f(dev, table, stream)` returns false to stop.
template <class Stream, class Stages, class PromptStages, class F>
bool for_each_mrope_table(int32_t* main_table, Stream main_stream, const Stages& stages,
                          const PromptStages& prompt_stages, F f) {
    if (main_table != nullptr && !f(0, main_table, main_stream)) return false;
    for (const auto& st : stages)
        if (st->mrope != nullptr && !f(st->dev, st->mrope, st->stream)) return false;
    for (const auto& st : prompt_stages)
        if (st->mrope != nullptr && !f(st->dev, st->mrope, st->stream)) return false;
    return true;
}

// One window of a prompt's rows through its slot's session, every row kept (Engine::read_windows). They are the prompt's
// rows, so the model's own expert count and full quality, whatever the slot's last reply left set; `copies`: missed experts from their Q2_0 copies.
template <class Session, class Request>
auto prompt_window(Session& s, const Request& d, bool copies = false) {
    s.set_think_wide(false);
    s.set_quality_mode(0);
    s.set_adapt_k(0);
    s.set_q2_misses(copies ? 3 : 0);
    Session* const one = &s;
    const int keep = d.n_tokens;
    auto r = s.decode_window(d);
    if (r.ok()) r = s.decode_kept(&one, &keep, 1);
    if (copies) s.set_q2_misses(0);
    return r;
}

// Engine::slot_read's answer: 0 the part is read, 1 the read failed (the engine ends), 2 it was refused (the request
// ends or waits, the engine serves on).
constexpr int64_t slot_read_answer(bool ok, bool refused) { return ok ? 0 : refused ? 2 : 1; }

// The positions a slot backs before a part of its prompt is read: the whole of what is left of the prompt, not this
// part's end. A later part finds the cells in place, while the cache slots an earlier one borrowed are still out.
constexpr int64_t read_positions(int64_t pos, int64_t n_tokens, int64_t total_tokens) {
    return pos + std::max(n_tokens, total_tokens);
}

// A part is read only into cells its slot backs. Admission backs them, but what comes between it and the read may give
// shared pages back (a reset, a restore, a copy or a rewind of the slot). The K/V cannot move while a loan is out: a
// part that has to back cells gives the loan back first.
template <class Backed, class GiveBack, class Back>
bool read_backed(int64_t positions, bool lent, Backed backed, GiveBack give_back, Back back) {
    if (backed(positions)) return true;
    if (lent && !give_back()) return false;
    return back(positions);
}

// Verify windows stage offset + cell and capture the base table. Only prompt reads
// index by the raw cell and need the table itself moved to the slot's rows.
template <class SetSlotTable, class WindowRead, class PromptReader>
bool slot_read_with_mrope(bool window, bool own_table, SetSlotTable set_slot_table,
                          WindowRead read_window, PromptReader read_prompt) {
    if (window) return read_window();
    if (!own_table) return read_prompt();
    set_slot_table(true);
    struct Restore {
        SetSlotTable& set;
        ~Restore() { set(false); }
    } restore{set_slot_table};
    return read_prompt();
}

// The drafter's prompt prefill stages offset + cell, as a window does, and its prefill graphs keep the table
// pointer they were given. A picture read has the table moved to the slot's rows, so the prefill runs with the
// base put back and the slot's rows restored after: a graph captured under the moved pointer would bake it and
// read the row twice as far, past the table.
template <class SetTable, class Prefill>
bool drafter_prefill_at_base(int32_t slot_off, SetTable set_table, Prefill prefill) {
    if (slot_off != 0) set_table(0);
    const bool ok = prefill();
    if (slot_off != 0) set_table(slot_off);
    return ok;
}

template <class Prefill, class Drafter, class SetTable>
bool prompt_draft_kv_write(Prefill& sp, Drafter& mtp, int owner, int64_t first_needed, const float* rows,
                           const int32_t* next, int64_t n, int64_t cell0, std::string& err, int32_t slot_off, SetTable set_table) {
    const bool batched = sp.draft_kv(mtp, owner, first_needed, rows, next, n, cell0, err);
    if (!err.empty()) return false;
    return batched || drafter_prefill_at_base(slot_off, set_table, [&] {
        return mtp.prefill_store(owner, rows, next, n, cell0, err, first_needed);
    });
}

}  // namespace basalt::models::qwen4exp::serve

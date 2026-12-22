#pragma once

#include <cstdint>
#include <string>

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

// src/program/serve/quality_rows.hpp - a reply's quality mode, window by window: which of its rows may leave out experts.
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::program::serve {

/// The mode a reply asks for (request key qmode=) and where it does not apply. Every place that starts a window asks rows(); only
/// it decides what a session is told (ModelSession::set_quality_mode).
struct QualityRows {
    int mode = 0;                       ///< 0 quality, 1 balance, 2 performance
    int32_t call_open = -1, call_close = -1;   ///< qcall=: the tokens around a tool call (-1: the model has no single ones)
    bool in_call = false;               ///< the text so far ends inside one
    int prior = 0;                      ///< prior=: the strength of the route prior, 0 none to 3 (kernels/route_swap.hpp); it rests where the mode does

    /// The prompt's tokens: a reply may go on inside a call the prompt opened.
    template <class Id>
    void read(const Id* ids, int64_t n) {
        in_call = false;
        for (int64_t i = n; call_open >= 0 && i-- > 0;)
            if (ids[i] == call_open || ids[i] == call_close) { in_call = ids[i] == call_open; break; }
    }
    /// The reply's next token.
    void wrote(int32_t id) {
        if (id < 0) return;
        if (id == call_open) in_call = true;
        else if (id == call_close) in_call = false;
    }
    /// The mode of the next window's rows, plus 4 x the prior (ModelSession::set_quality_mode). Quality for prompt rows, for a reply that thinks at max (`wide`), inside a tool call, and
    /// while a grammar holds the text (`held`: JSON, its thinking included).
    int rows(bool prompt, bool wide, bool held) const { return prompt || wide || held || in_call ? 0 : mode | prior << 2; }
    /// How far from the model's own routing its rows may be written, as a conversation's tag says it (core::written_mode): a prior as performance.
    int written() const { return prior > 0 ? std::max(mode, 2) : mode; }
    /// Whether one of a window's drafts opens a call: such a window runs without drafts, so that no row behind the opener takes the
    /// mode of the rows before it (once a call).
    bool opens_call(const int32_t* drafts, int n) const { return call_open >= 0 && std::find(drafts, drafts + n, call_open) != drafts + n; }
};

}  // namespace basalt::program::serve

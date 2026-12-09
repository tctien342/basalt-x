// src/program/serve/slot_lend.hpp - when an idle batch slot's VRAM is lent to the model's expert cache (slot lending, ModelSession::kv_lend).
#pragma once

namespace basalt::program::serve {

/// Wall-clock seconds a slot must have been idle before it is lent (an agent's pause between tool calls is a few seconds; a wake costs
/// about a tenth of one).
inline constexpr double kLendIdleS = 20.0;

/// What the policy reads of one slot.
struct LendView {
    bool lendable = false;   ///< the model can lend this slot now (the feature is on, the slot is backed, it takes no loop seat)
    bool active = false;     ///< a request runs in it
    bool partial = false;    ///< a prompt read that gave way (BYIELD) will continue in it
    bool keep = false;       ///< the request being admitted continues its conversation (park_keep)
    double idle_s = 0;       ///< wall-clock seconds since the slot last became idle
};

/// Slot 0 is the solo session (it holds the scratch and the solo graphs): never lent. Another slot is lent once it is idle for
/// kLendIdleS, whether it keeps a conversation (its state goes to a shelf in RAM) or nothing.
inline bool lend_candidate(int b, const LendView& v) { return b >= 1 && v.lendable && !v.active && !v.partial && !v.keep; }
inline bool lend_due(int b, const LendView& v) { return lend_candidate(b, v) && v.idle_s >= kLendIdleS; }

}  // namespace basalt::program::serve

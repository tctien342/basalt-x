// src/models/qwen4exp/serve/qfn_decision.hpp - the slotless decision pass's state (qfn_decision.cpp): the stored roots and, from S3b, the
// pockets and scratch a pass runs on.  See decision_root.hpp for the layout arithmetic.
#pragma once

#include "decision_root.hpp"
#include "basalt/core/conversation_cache.hpp"

#include <cstdint>
#include <vector>

namespace basalt::models::qwen4exp::serve {

/// The state of a decision prompt's shared prefix, kept in host memory: the running state `slot_running_state` lists (its head, then each
/// stage's regions: GDN rows, PLE history, per QSA layer the indexer's tail, dead key and block positions) and the K/V cells of every
/// stage's QSA layers (`slot_save_cells`' order, the draft layer's last when the engine keeps one).
struct DecisionRoot {
    std::vector<int32_t> ids;                          ///< the prefix's tokens
    basalt::core::CheckpointBytes blob;                ///< the running state, `layout.total` bytes
    std::vector<basalt::core::ConversationKv> kv;      ///< per stage's QSA layers, stage by stage
    std::vector<RootStageSizes> sizes;                 ///< per stage
    RootLayout layout;
    bool pinned = false;                               ///< `blob` is page-locked: the passes read its GDN rows from the device
    uint64_t used = 0;                                 ///< passes that resumed from it
    DecisionRoot() = default;
    DecisionRoot(const DecisionRoot&) = delete;
    DecisionRoot& operator=(const DecisionRoot&) = delete;
    ~DecisionRoot();
};

}  // namespace basalt::models::qwen4exp::serve

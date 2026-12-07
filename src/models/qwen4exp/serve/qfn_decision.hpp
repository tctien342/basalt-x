// src/models/qwen4exp/serve/qfn_decision.hpp - the slotless decision pass's state (qfn_decision.cpp): the stored roots and, from S3b, the
// pockets and scratch a pass runs on.  See decision_root.hpp for the layout arithmetic.
#pragma once

#include "decision_root.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"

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

/// The device memory a decision pass runs on, per stage (the main card first): `n` pockets (a sequence's state without GDN rows: its K/V
/// cells and indexer state for `cap` cells, its PLE history) and, per pocket, one layer of GDN scratch.  Made once at start; a pass restores
/// the roots into the pockets it uses and nothing is kept in them (they hold no lease of the shared pool: nothing to give back).
struct DecisionKit {
    struct Stage {
        int dev = 0;
        uint8_t* mem = nullptr;                          ///< the pockets' memory, `pocket_bytes` each
        uint64_t pocket_bytes = 0;
        float* gdn_work = nullptr;                       ///< `n` x gdn_state_floats
        std::vector<basalt::core::SessionState> pocket;  ///< n
        std::vector<basalt::core::SessionState> view;    ///< n: the stage's solo session carrying the pocket (what the prompt path binds)
    };
    int n = 0;
    int64_t cap = 0;
    std::vector<Stage> stage;
    uint64_t bytes = 0;                                  ///< device memory taken, all stages
};

/// One decision of a pass: the prompt (`ids`, `n` tokens) and the root its first `root->ids.size()` tokens are.
struct DecisionRead {
    const DecisionRoot* root = nullptr;
    const int32_t* ids = nullptr;
    int64_t n = 0;
};

}  // namespace basalt::models::qwen4exp::serve

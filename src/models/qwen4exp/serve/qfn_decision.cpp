// src/models/qwen4exp/serve/qfn_decision.cpp - decisions read slotless: the roots (a decision prompt's shared prefix, kept in host
// memory) and the pass that reads several decisions' rows at once from them.  The model's side of the program layer's
// decision batch (program/serve/decision_batch.hpp).  Flash-Next's engine.
#include "qfn_engine.hpp"
#include "qfn_decision.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <numeric>

namespace basalt::models::qwen4exp::serve {

DecisionRoot::~DecisionRoot() {
    if (pinned && !blob.empty()) (void) cudaHostUnregister(blob.data());
}

// The roots kept at most: the system prompts of the arms a server runs are a handful; the oldest goes first.
static constexpr size_t kMaxRoots = 8;

// The state after the request's first `n` tokens (a decision's mark: the end of its system prompt, read in slot `b`) kept as a root, unless
// the engine has one for these ids already.  Only for the plain profile (no pictures, no adapter, no control vector, no seat of the
// loop): the passes read every sequence with the run's one profile.
bool QfnEngine::decision_capture_root(int b, const int32_t* ids, int64_t n, std::string& e) {
    if (o.decision_batch <= 0 || n < 2 || bslot_ss.empty()) return true;
    for (const std::unique_ptr<DecisionRoot>& r : dec_roots_)
        if ((int64_t) r->ids.size() == n && std::equal(r->ids.begin(), r->ids.end(), ids)) return true;
    basalt::core::SessionState& u = slot_state(b);
    if (u.ucen || u.lora != 0 || slot_looped(b) || !mrope_host.empty() || vis_rope_offset(b) != 0) return true;
    auto root = std::make_unique<DecisionRoot>();
    root->ids.assign(ids, ids + n);
    // the running state: as a checkpoint saves it
    basalt::core::RunningState rs;
    if (!slot_running_state(b, n, true, rs, e)) return false;
    root->blob.resize(rs.bytes());
    std::memcpy(root->blob.data(), rs.head.data(), rs.head.size());
    if (!basalt::core::running_copy_out(rs, root->blob.data(), e)) return false;
    // each stage's sizes and where they sit
    for (size_t k = 0; k < snapshot_stages(); ++k) {
        const basalt::core::SessionState& shard = stage_slot_state(k, b);
        basalt::core::ConversationStateSizes z;
        if (!basalt::core::conversation_session_sizes(g, shard, z, e)) return false;
        root->sizes.push_back({z.gdn, k == 0 && shard.ple_hist ? z.ple : 0, z.tail, z.dead, z.block_pos, shard.qsa_alloc});
    }
    root->layout = root_layout(rs.head.size(), root->sizes);
    if (root->layout.total != root->blob.size()) {
        e = "decision root: the running state's bytes do not add up";
        return false;
    }
    // the cells of the QSA layers (the engine's draft layer, when it keeps one, is the last entry: no pocket reads it)
    if (!slot_save_cells(b, root->kv, n, e)) return false;
    root->pinned = cudaHostRegister(root->blob.data(), root->blob.size(), cudaHostRegisterPortable) == cudaSuccess;
    if (!root->pinned) (void) cudaGetLastError();
    if (dec_roots_.size() >= kMaxRoots) dec_roots_.erase(dec_roots_.begin());
    basalt::log::info("basalt serve", "decision root: %lld tokens kept (%.1f MiB running state, %.2f MiB cells)", (long long) n,
                      (double) root->blob.size() / 1048576.0, (double) std::accumulate(root->kv.begin(), root->kv.end(), (size_t) 0,
                                                                                         [](size_t a, const basalt::core::ConversationKv& k) { return a + k.bytes(); }) / 1048576.0);
    dec_roots_.push_back(std::move(root));
    return true;
}

// The stored root of a prompt whose first `mark` tokens are its shared prefix (the plain profile only), or null.
const DecisionRoot* QfnEngine::decision_root_for(const int32_t* ids, int64_t n, int64_t mark) const {
    for (const std::unique_ptr<DecisionRoot>& r : dec_roots_)
        if (root_fits(r->ids, ids, n, mark)) return r.get();
    return nullptr;
}

}  // namespace basalt::models::qwen4exp::serve

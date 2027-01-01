// src/models/qwen4exp/serve/qfn_decision.cpp - decisions read slotless: the roots (a decision prompt's shared prefix, kept in host
// memory) and the pass that reads several decisions' rows at once from them.  The model's side of the program layer's
// decision batch (program/serve/decision_batch.hpp).  Flash-Next's engine.
#include "engine.hpp"
#include "prompt_read.hpp"
#include "qfn_decision.hpp"
#include "embed_pool.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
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

// The roots kept at most: the system prompts of the arms a server runs are a handful; the least recently used goes first.
static constexpr size_t kMaxRoots = 8;

// The running state `rs` as one blob: the head, then the regions of every card in the order slot_running_state lists them.  The blob is the
// whole state (rs.bytes()); running_copy_out takes its start and puts the regions after the head itself.
bool Engine::running_blob(const basalt::core::RunningState& rs, basalt::core::CheckpointBytes& blob, std::string& e) {
    blob.resize(rs.bytes());
    std::memcpy(blob.data(), rs.head.data(), rs.head.size());
    return basalt::core::running_copy_out(rs, blob.data(), e);
}

// The state after the request's first `n` tokens (a decision's mark: the end of its system prompt, read in slot `b`) kept as a root, unless
// the engine has one for these ids already.  Only for the plain profile (no pictures, no adapter, no control vector, no seat of the
// loop), with all the repeated runs or fewer: the passes read every sequence with the run's one profile.
bool Engine::decision_capture_root(int b, const int32_t* ids, int64_t n, bool cards, std::string& e) {
    if (o.decision_batch <= 0 || n < 2 || bslot_ss.empty()) return true;
    for (const std::unique_ptr<DecisionRoot>& r : dec_roots_)
        if (r->read_with(slot_state(b).ucen, slot_state(b).lora, slot_state(b).lora_w.w, slot_state(b).runs) &&
            (!r->cards || cards) && (int64_t) r->ids.size() == n && std::equal(r->ids.begin(), r->ids.end(), ids)) return true;
    basalt::core::SessionState& u = slot_state(b);
    if (u.ple.packs != nullptr || u.experts != 0 || u.wide || u.run_scale != g.run_scale(u.runs) || u.rope_prof != 0 || slot_looped(b) || vis_rope_offset(b) != 0) return true;
    if (!dec_seen_.again(root_key(ids, n, u.ucen, u.lora, basalt::core::mode_tag(basalt::core::experts_tag(basalt::model::lora_weight_tag(u.lora, u.lora_w), basalt::core::runs_name(u.runs, 0)), cards ? 2 : 0)))) return true;   // the first time a prefix shows: nothing kept yet (see RootSeen)
    auto root = std::make_unique<DecisionRoot>();
    root->ids.assign(ids, ids + n);
    root->ucen = u.ucen;
    root->cards = cards;
    root->runs = u.runs;
    root->lora = u.lora;
    root->lora_w = u.lora_w;
    // the running state: as a checkpoint saves it
    basalt::core::RunningState rs;
    if (!slot_running_state(b, n, true, rs, e)) return false;
    {   // a slot that holds pictures is no root of a text pass
        int32_t pics = 0;
        std::memcpy(&pics, rs.head.data() + 2 * sizeof(int32_t), sizeof pics);
        if (pics != 0) return true;
    }
    if (!running_blob(rs, root->blob, e)) return false;
    // each stage's sizes and where they sit
    for (size_t k = 0; k < snapshot_stages(); ++k) {
        const basalt::core::SessionState& shard = stage_state(k, b);
        basalt::core::ConversationStateSizes z;
        if (!basalt::core::conversation_session_sizes(g, shard, z, e)) return false;
        root->sizes.push_back({z.gdn, shard.ple_hist ? z.ple : 0, z.tail, z.dead, z.block_pos, shard.qsa_alloc});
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
    root->stamp = ++dec_clock_;
    if (dec_roots_.size() >= kMaxRoots) {
        std::vector<uint64_t> stamps;
        for (const std::unique_ptr<DecisionRoot>& r : dec_roots_) stamps.push_back(r->stamp);
        dec_roots_.erase(dec_roots_.begin() + (std::ptrdiff_t) lru_victim(stamps));
    }
    basalt::log::info("basalt serve", "decision root: %lld tokens kept (%.1f MiB running state, %.2f MiB cells)", (long long) n,
                      (double) root->blob.size() / 1048576.0, (double) std::accumulate(root->kv.begin(), root->kv.end(), (size_t) 0,
                                                                                         [](size_t a, const basalt::core::ConversationKv& k) { return a + k.bytes(); }) / 1048576.0);
    dec_roots_.push_back(std::move(root));
    return true;
}

// The stored root of a prompt whose first `mark` tokens are its shared prefix, read with the same ucen and LoRA settings and as many runs, or null.
const DecisionRoot* Engine::decision_root_for(const int32_t* ids, int64_t n, int64_t mark, bool ucen, uint32_t lora,
                                              const float* lora_w, bool cards, int runs) const {
    basalt::model::LoraWeights want;
    if (lora_w != nullptr)
        for (int i = 0; i < basalt::model::kLoraAdapters; ++i) want.w[(size_t) i] = lora_w[i];
    for (const std::unique_ptr<DecisionRoot>& r : dec_roots_)
        if (r->read_with(ucen, lora, want.w, runs) && (!r->cards || cards) && root_fits(r->ids, ids, n, mark)) {
            r->stamp = ++dec_clock_;
            return r.get();
        }
    return nullptr;
}


// ---- the pockets
//
// A pocket is a sequence's state without its GDN rows: the K/V cells and the indexer's state of `cap` cells on each stage, and the PLE
// history on the stage that runs layer 1.  One layer of GDN scratch per pocket (a pass copies the layer's rows from the root into it and
// runs the recurrence there; the root is never written).  Whole in VRAM as plain cells, and no lease of the shared host pool: a pocket's
// cells are its own memory, so nothing of it is ever given back to a pool.

// the pockets' memory, per stage: `n` states and `n` layers of GDN scratch
bool Engine::decision_init(std::string& e) {
    if (o.decision_batch <= 0 && o.embed_batch <= 0) return true;
    if (bslot_ss.empty()) { e = "decisions are read from roots saved from batch slots: this start has no slots"; return false; }
    if (cvec_summary != "0") { e = "a control vector is loaded"; return false; }
    if (ss.qsa_states == nullptr || ss.qsa_states[ss.qsa_primary()].kv_arena != nullptr ||
        ss.qsa_states[ss.qsa_primary()].kv_group != nullptr) { e = "not with the elastic KV"; return false; }
    auto kit = std::make_unique<DecisionKit>();
    kit->n = (int) std::max(o.decision_batch, o.embed_batch);   // (the pockets serve decisions and EMB both)
    kit->cap = (std::max(o.decision_batch > 0 ? o.decision_cap : 0, o.embed_batch > 0 ? o.embed_cap : 0) + 3) / 4 * 4;
    const uint64_t floats = basalt::core::gdn_layer_floats(g);
    const size_t n_stages = stages.size() + 1;
    kit->stage.resize(n_stages);
    for (size_t k = 0; k < n_stages; ++k) {
        DecisionKit::Stage& sk = kit->stage[k];
        sk.dev = k == 0 ? 0 : stages[k - 1]->dev;
        const basalt::core::OnDevice on(sk.dev);
        const int64_t lo = k == 0 ? 0 : stages[k - 1]->lb;
        const int64_t hi = k == 0 ? (multi_gpu ? split_at[0] : -1) : stages[k - 1]->le;
        sk.pocket_bytes = basalt::core::slot_state_bytes(g, kit->cap, lo, hi, false);
        size_t free_b = 0, total_b = 0;
        (void) basalt::core::gpu_mem_info(&free_b, &total_b);
        const bool last = k + 1 == n_stages;
        const uint64_t emb_row = last && o.embed_batch > 0 ? (uint64_t) g.n_embd * 4 : 0;
        const uint64_t emb_work = emb_row > 0 ? basalt::core::lm_head_mix_work_floats(g) * 4 : 0;
        const uint64_t emb_bytes = (uint64_t) kEmbedBlockRows * emb_row + emb_work;
        const uint64_t head_bytes = !last ? 0 : (uint64_t) kit->n * ((uint64_t) n_vocab * 4 + (uint64_t) basalt::kernels::kLogprobStride * 4 + 4) +
                                                basalt::kernels::row_logprobs_scratch_floats(kit->n, (int) n_vocab) * 4 + emb_bytes;
        const uint64_t want = sk.pocket_bytes * (uint64_t) kit->n + (uint64_t) kit->n * floats * 4 + head_bytes;
        // the pockets are tens of MiB: a card that cannot spare them with room left says so, and decisions keep the serial path
        if (want + (64ull << 20) > free_b) {
            e = "CUDA" + std::to_string(sk.dev) + " has " + std::to_string(free_b >> 20) + " MiB free, the pockets want " +
                std::to_string(want >> 20) + " MiB";
            decision_release(*kit);
            return false;
        }
        if (cudaMalloc((void**) &sk.mem, sk.pocket_bytes * (size_t) kit->n) != cudaSuccess ||
            cudaMalloc((void**) &sk.gdn_work, (size_t) kit->n * floats * 4) != cudaSuccess) {
            e = std::string("CUDA") + std::to_string(sk.dev) + ": " + cudaGetErrorString(cudaGetLastError());
            (void) cudaGetLastError();
            decision_release(*kit);
            return false;
        }
        (void) cudaMemset(sk.mem, 0, sk.pocket_bytes * (size_t) kit->n);
        (void) cudaMemset(sk.gdn_work, 0, (size_t) kit->n * floats * 4);
        sk.pocket.resize((size_t) kit->n);
        sk.view.resize((size_t) kit->n);
        for (int i = 0; i < kit->n; ++i) {
            if (basalt::core::slot_state_init(g, kit->cap, K, sk.mem + (uint64_t) i * sk.pocket_bytes, sk.pocket[(size_t) i],
                                              lo, hi, {}, nullptr, false, false) == 0 ||
                !decision_pocket_ok(sk.pocket[(size_t) i], e)) {
                if (e.empty()) e = "a pocket's state did not initialize";
                decision_release(*kit);
                return false;
            }
        }
        if (last) {
            DecisionKit::Head& h = kit->head;
            h.dev = sk.dev;
            if (cudaMalloc((void**) &h.logits, (size_t) kit->n * (size_t) n_vocab * 4) != cudaSuccess ||
                cudaMalloc((void**) &h.lp, (size_t) kit->n * basalt::kernels::kLogprobStride * 4) != cudaSuccess ||
                cudaMalloc((void**) &h.scratch, basalt::kernels::row_logprobs_scratch_floats(kit->n, (int) n_vocab) * 4) != cudaSuccess ||
                cudaMalloc((void**) &h.picks, (size_t) kit->n * 4) != cudaSuccess ||
                cudaMemset(h.picks, 0, (size_t) kit->n * 4) != cudaSuccess ||
                cudaHostAlloc((void**) &h.h_logits, (size_t) kit->n * (size_t) n_vocab * 4, cudaHostAllocPortable) != cudaSuccess ||
                cudaHostAlloc((void**) &h.h_lp, (size_t) kit->n * basalt::kernels::kLogprobStride * 4, cudaHostAllocPortable) != cudaSuccess ||
                (emb_bytes > 0 && (cudaMalloc((void**) &h.emb, (uint64_t) kEmbedBlockRows * emb_row) != cudaSuccess || cudaMalloc((void**) &h.emb_work, emb_work) != cudaSuccess ||
                                   cudaHostAlloc((void**) &h.h_emb, (uint64_t) (o.embed_batch * std::min<int64_t>(o.embed_cap, kit->cap)) * emb_row, cudaHostAllocPortable) != cudaSuccess))) {
                e = std::string("the head's buffers: ") + cudaGetErrorString(cudaGetLastError());
                (void) cudaGetLastError();
                decision_release(*kit);
                return false;
            }
        }
        kit->bytes += (uint64_t) kit->n * (sk.pocket_bytes + floats * 4) + head_bytes;
        size_t free_after = 0;
        (void) basalt::core::gpu_mem_info(&free_after, &total_b);
        basalt::log::info("basalt serve", "decision pockets CUDA%d: %d x %.2f MiB (cells, indexer, PLE history) + %d x %.2f MiB GDN scratch + %.2f MiB head = %.1f MiB; free %zu -> %zu MiB",
                          sk.dev, kit->n, (double) sk.pocket_bytes / 1048576.0, kit->n, (double) floats * 4 / 1048576.0, (double) head_bytes / 1048576.0,
                          (double) (sk.pocket_bytes * (uint64_t) kit->n + (uint64_t) kit->n * floats * 4 + head_bytes) / 1048576.0, free_b >> 20, free_after >> 20);
    }
    basalt::log::info("basalt serve", "decision pockets: %d x %lld cells on %zu card(s), %.1f MiB of VRAM (GDN state: one layer of scratch each)",
                      kit->n, (long long) kit->cap, n_stages, (double) kit->bytes / 1048576.0);
    dec_ = std::move(kit);
    return true;
}

// whole in VRAM as plain cells: a state that streams from the pool, rotates or grows is not one the pass reads
bool Engine::decision_pocket_ok(const basalt::core::SessionState& p, std::string& e) {
    for (int64_t j = 0; j < p.qsa_alloc; ++j) {
        const basalt::core::QsaState& st = p.qsa_states[p.qsa_ord0 + j];
        if (st.kv_mode != 0 || st.kv_arena != nullptr || st.kv_group != nullptr || st.kv_rot || st.kv_hybrid || st.kv_q4 || st.host.host_pages != nullptr || st.host_n_pages != 0 ||
            st.page_table == nullptr) {
            e = "the KV is not whole in VRAM as plain cells";
            return false;
        }
    }
    return true;
}

// the kit's memory back: a start that failed half way, or the exit.  A pocket holds no lease and no table of the shared pool.
void Engine::decision_release(DecisionKit& kit) {
    for (DecisionKit::Stage& sk : kit.stage) {
        const basalt::core::OnDevice on(sk.dev);
        (void) cudaDeviceSynchronize();
        for (basalt::core::SessionState& p : sk.pocket) {
            if (p.qsa_states == nullptr) continue;
            basalt::core::session_release(p);
            delete[] p.qsa_states;
            p.qsa_states = nullptr;
        }
        sk.pocket.clear();
        sk.view.clear();
        if (sk.mem != nullptr) (void) cudaFree(sk.mem);
        if (sk.gdn_work != nullptr) (void) cudaFree(sk.gdn_work);
        sk.mem = nullptr;
        sk.gdn_work = nullptr;
    }
    DecisionKit::Head& h = kit.head;
    if (h.logits != nullptr || h.h_logits != nullptr) {
        const basalt::core::OnDevice on(h.dev);
        (void) cudaDeviceSynchronize();
        if (h.logits != nullptr) (void) cudaFree(h.logits);
        if (h.lp != nullptr) (void) cudaFree(h.lp);
        if (h.scratch != nullptr) (void) cudaFree(h.scratch);
        if (h.picks != nullptr) (void) cudaFree(h.picks);
        if (h.h_logits != nullptr) (void) cudaFreeHost(h.h_logits);
        if (h.h_lp != nullptr) (void) cudaFreeHost(h.h_lp);
        if (h.emb != nullptr) (void) cudaFree(h.emb);
        if (h.emb_work != nullptr) (void) cudaFree(h.emb_work);
        if (h.h_emb != nullptr) (void) cudaFreeHost(h.h_emb);
        h = DecisionKit::Head{};
    }
}

void Engine::decision_free() {
    if (emb_gdn0_ != nullptr) { (void) cudaFreeHost(emb_gdn0_); emb_gdn0_ = nullptr; }
    if (dec_ == nullptr) return;
    decision_release(*dec_);
    dec_.reset();
    dec_roots_.clear();
}

// Pocket i of stage k takes the root's state: the PLE history, the indexer's tail, dead key and block positions from the root's bytes, the K/V
// cells and pooled keys from the root's cells, or from pocket `copy_from` (which took them already) by one device copy.
bool Engine::decision_restore(const DecisionRoot& r, size_t k, int i, int copy_from, std::string& e) {
    DecisionKit::Stage& sk = dec_->stage[k];
    const basalt::core::OnDevice on(sk.dev);
    basalt::core::SessionState& p = sk.pocket[(size_t) i];
    const RootStageSizes& z = r.sizes[k];
    const uint8_t* blob = r.blob.data();
    const int64_t root_len = (int64_t) r.ids.size();
    if (z.ple > 0 && p.ple_hist != nullptr &&
        cudaMemcpyAsync(p.ple_hist, blob + r.layout.ple_at(k, r.sizes), z.ple, cudaMemcpyHostToDevice, nullptr) != cudaSuccess) {
        e = "decision pocket: the PLE history";
        return false;
    }
    size_t kv_at = 0;
    for (size_t q = 0; q < k; ++q) kv_at += (size_t) r.sizes[q].qsa_layers;
    const size_t row = (size_t) root_len / (size_t) basalt::kernels::qsa_real_shapes().idx_block;
    for (int64_t j = 0; j < p.qsa_alloc; ++j) {
        const basalt::core::QsaState& st = p.qsa_states[p.qsa_ord0 + j];
        if (cudaMemcpyAsync(st.idx_tail, blob + r.layout.tail_at(k, j, r.sizes), z.tail, cudaMemcpyHostToDevice, nullptr) != cudaSuccess ||
            cudaMemcpyAsync(st.idx_dead, blob + r.layout.dead_at(k, j, r.sizes), z.dead, cudaMemcpyHostToDevice, nullptr) != cudaSuccess ||
            cudaMemcpyAsync(st.idx_block_pos, blob + r.layout.pos_at(k, j, r.sizes), z.block_pos, cudaMemcpyHostToDevice, nullptr) != cudaSuccess) {
            e = "decision pocket: the indexer state";
            return false;
        }
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) { e = "decision pocket: the state copies"; return false; }   // (the host bytes are read)
        if (copy_from >= 0) {
            if (!basalt::core::conversation_kv_copy(sk.pocket[(size_t) copy_from].qsa_states[p.qsa_ord0 + j], st, g, root_len, true, e)) return false;
        } else if (!basalt::core::conversation_kv_restore(r.kv[kv_at + (size_t) j], st, g, root_len, true, e)) {
            return false;
        }
        // the indexer's spare pooled row is a copy of the partial block's dead keys, as a checkpoint's restore makes it
        if (z.dead > 0 && cudaMemcpyAsync(st.idx_pooled + row * (size_t) st.idx_pooled_stride, st.idx_dead, z.dead,
                                          cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess) {
            e = "decision pocket: the spare pooled row";
            return false;
        }
    }
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) { e = "decision pocket: the restore did not finish"; return false; }
    return true;
}

// the stage's solo session carrying pocket `p`: what the prompt path binds for a sequence (as make_view does for a slot's), with no
// GDN rows of its own (the pass's scratch takes their place) and no pages of the shared host pool
void Engine::decision_view(basalt::core::SessionState& v, const basalt::core::SessionState& p, size_t k, const int32_t* prev, bool ucen, uint32_t lora,
                           const basalt::model::LoraWeights& lora_w, int runs) {
    v = k == 0 ? ss : stages[k - 1]->ss;
    v.ucen = ucen;
    v.runs = (uint8_t) runs;
    v.run_scale = g.run_scale(runs);
    v.rope_prof = 0;   // (the slotless pass reads with native RoPE: a nonzero profile never takes it)
    v.lora = lora;
    v.lora_w = lora_w;
    v.wide = false;
    v.experts = 0;   // (nor does one with an expert set)
    v.ple.packs = nullptr;   // (a decision or an embedding of the pockets reads the stock table: a request with packs never takes them)
    v.gdn_state = nullptr;
    v.gdn_alloc = 0;
    v.qsa_states = p.qsa_states;
    v.host_pages = nullptr;
    v.host_lease = nullptr;
    if (k > 0) return;   // the PLE block runs on the stage that holds layer 1
    v.ple_hist = p.ple_hist;
    v.ple.hist = p.ple_hist;
    v.ple_prev[0] = prev[0];
    v.ple_prev[1] = prev[1];
    v.ple_token = -1;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

// The rows of `reads` (each: its root and its prompt, of which the rows after the root's prefix are read) in one pass of the prompt path
// over the pockets: no slot is touched and nothing is kept.  The last stage's chunk hook runs the head over each sequence's last row
// (decision_head); `out` has each sequence's pick, its log probability, the row's logsumexp and logits.
// The prompt paths' bindings are the stages' own again on every exit, the error and cancellation ones included; the pockets keep nothing
// to give back.
bool Engine::pocket_read(const std::vector<DecisionRead>& reads, const std::function<bool()>& stop, int64_t cut, bool det_moe,
                            const PocketRows& on_pass, std::string& e) {
    if (dec_ == nullptr) { e = "the decision pockets are not made"; return false; }
    const size_t n = reads.size();
    if (n == 0 || (int) n > dec_->n) { e = "decision pass: the number of sequences does not fit the pockets"; return false; }
    solo_leave(e);
    if (const cudaError_t pending = cudaGetLastError(); pending != cudaSuccess)
        basalt::log::warn("basalt serve", "a CUDA error was pending before a decision pass: %s", cudaGetErrorString(pending));
    apply_pending(true);
    if (!xq_drain()) { e = "an adaptive refill failed"; return false; }
    res_audit("pre-pocket");
    std::vector<int64_t> tok;
    std::vector<basalt::model::RowSegment> rows;
    int64_t total = 0;
    for (const DecisionRead& d : reads) total += d.n - (d.root == nullptr ? 0 : (int64_t) d.root->ids.size());
    if (total > (det_moe ? decision_rows() : embed_rows())) { e = "decision pass: the rows do not fit one chunk"; return false; }
    // a read with no root (EMB) starts from an empty sequence: base weights, the engine's zero state (decision_zero), PLE window -1 -1
    const bool pass_ucen = reads[0].root != nullptr && reads[0].root->ucen;
    const uint32_t pass_lora = reads[0].root != nullptr ? reads[0].root->lora : 0;
    const basalt::model::LoraWeights pass_lora_w = reads[0].root != nullptr ? reads[0].root->lora_w : basalt::model::LoraWeights{};
    const int pass_runs = reads[0].root != nullptr ? reads[0].root->runs : 0;   // (an EMB text runs the whole model)
    for (const DecisionRead& d : reads) {
        if ((d.root == nullptr) != (reads[0].root == nullptr)) { e = "decision pass: rooted and root-less reads do not mix"; return false; }
        if (d.root != nullptr && !d.root->read_with(pass_ucen, pass_lora, pass_lora_w.w, pass_runs)) {
            e = "decision pass: the prompts differ in their ucen or LoRA setting or their repeated runs";
            return false;
        }
        const int64_t root_len = d.root == nullptr ? 0 : (int64_t) d.root->ids.size();
        if (!pocket_fits(root_len, d.n, dec_->cap) || (d.root != nullptr && !root_fits(d.root->ids, d.ids, d.n, root_len))) {
            e = "decision pass: a prompt does not fit its pocket or its root";
            return false;
        }
        basalt::model::RowSegment sg;
        sg.row0 = (int64_t) tok.size();
        sg.n = d.n - root_len;
        sg.pos = root_len;
        if (d.root != nullptr) std::memcpy(sg.prev, d.root->blob.data(), 2 * sizeof(int32_t));   // the root's PLE hash window (its running state's head)
        else sg.prev[0] = sg.prev[1] = -1;
        rows.push_back(sg);
        for (int64_t t = root_len; t < d.n; ++t) tok.push_back((int64_t) d.ids[t]);
    }
    // from here on the prompt paths' bindings are undone on every exit
    struct Rebind {
        Engine& rt;
        int64_t cut;
        ~Rebind() {
            rt.sp.set_decision_moe(false);
            rt.sp.set_undrafted(false);
            rt.sp.set_segments({}, {});
            rt.sp.set_session(rt.ss);
            rt.sp.set_ucen(rt.ss.ucen);
            rt.sp.set_lora(rt.ss.lora, rt.ss.lora_w.w.data());
            for (auto& st : rt.stages) {
                st->sp.set_decision_moe(false);
                st->sp.set_undrafted(false);
                st->sp.set_segments({}, {});
                st->sp.set_session(st->ss);
                st->sp.set_ucen(st->ss.ucen);
                st->sp.set_lora(st->ss.lora, st->ss.lora_w.w.data());
            }
            rt.sp.should_stop = nullptr;
            if (cut > 0) rt.sp.set_stage(0, -1, nullptr);   // (a cut pass ran the chain's first layers only: the whole chain again)
            // a layout this pass laid out was carved for the pockets' sessions (their few cells size the attention scratch and
            // the KV staging): no slot read may run on it, so every part lays its buffers out again for the slot's own session
            for (PfPart& p : rt.pf_parts) {
                p.first_now = -1;
                p.own_now = false;
            }
        }
    } rebind{*this, cut};
    if (cut > 0) {   // EMB at an inner layer: the chain ends after layer cut - 1 and its final rows go to the hook as the last layer's would
        if (multi_gpu || cut >= g.n_layers) { e = "decision pass: a cut needs the one-card chain and a layer inside it"; return false; }
        sp.set_stage(0, cut, nullptr);
    }
    // the pockets take their roots: the first of each root from its cells, the others by a device copy from it
    for (size_t k = 0; k < dec_->stage.size(); ++k)
        for (size_t i = 0; i < n; ++i) {
            int from = -1;
            for (size_t j = 0; j < i; ++j)
                if (reads[j].root == reads[i].root) { from = (int) j; break; }
            if (!(reads[i].root != nullptr ? decision_restore(*reads[i].root, k, (int) i, from, e) : decision_zero(k, (int) i, e))) return false;
        }
    const uint64_t floats = basalt::core::gdn_layer_floats(g);
    for (size_t k = 0; k < dec_->stage.size(); ++k) {
        DecisionKit::Stage& sk = dec_->stage[k];
        std::vector<basalt::core::SessionState*> views;
        std::vector<basalt::prefill::Prefill::SegGdn> gdn;
        for (size_t i = 0; i < n; ++i) {
            decision_view(sk.view[i], sk.pocket[i], k, rows[i].prev, pass_ucen, pass_lora, pass_lora_w, pass_runs);
            views.push_back(&sk.view[i]);
            gdn.push_back({reads[i].root != nullptr ? reinterpret_cast<const float*>(reads[i].root->blob.data() + reads[i].root->layout.gdn_at(k)) : emb_gdn0_,
                           sk.gdn_work + i * floats});
        }
        basalt::prefill::Prefill& pf = k == 0 ? sp : stages[k - 1]->sp;
        pf.set_session(sk.view[0]);
        pf.set_ucen(pass_ucen);
        pf.set_lora(pass_lora, pass_lora_w.w.data());
        pf.set_decision_moe(det_moe, reads[0].cards);
        pf.set_undrafted(true);   // (no chat's rows: nothing for a drafter)
        std::string why;
        if (!pf.segments_ok(why)) { e = "decision pass: " + why; return false; }
        pf.set_segments(rows, std::move(views), std::move(gdn));
    }
    sp.should_stop = stop;
    PromptRead rd(*this, &dec_->stage[0].view[0], tok.data(), (int64_t) tok.size() - 1);
    const auto on_rows = [&](const float* R, int64_t T, int64_t, std::string& err) { return on_pass(R, T, rows, err); };
    bool ok = false;
    {
        const CopiesRead copies(*this, reads[0].copies, -1);
        ok = rd.read_many(tok.data(), (int64_t) tok.size(), 0, (int64_t) tok.size(), e, on_rows);
    }
    res_audit("pocket-read-done");
    std::string fe;
    const bool fin = PromptRead(*this, nullptr, nullptr, 0).finish({}, fe);   // the read's loans go back before any window runs
    if (ok && !fin) e = fe;
    return ok && fin;
}

// The decisions' pass: pocket_read with the head over each prompt's last row (decision_head), then what it found for each.
bool Engine::decision_read(const std::vector<DecisionRead>& reads, const std::function<bool()>& stop, std::vector<DecisionOut>& out,
                              std::string& e) {
    for (const DecisionRead& d : reads)
        if (d.root == nullptr) { e = "decision pass: a prompt has no root"; return false; }
    const size_t n = reads.size();
    const auto head_of = [this](const float* R, int64_t T, const std::vector<basalt::model::RowSegment>& rows, std::string& err) {
        return decision_head(R, T, rows, err);
    };
    if (!pocket_read(reads, stop, 0, true, head_of, e)) return false;
    const DecisionKit::Head& h = dec_->head;
    out.assign(n, DecisionOut{});
    for (size_t i = 0; i < n; ++i) {
        const float* row = h.h_lp + i * (size_t) basalt::kernels::kLogprobStride;
        std::memcpy(&out[i].pick, row + 2, sizeof(int32_t));   // the likeliest id; its log probability follows
        out[i].lp = row[3];
        out[i].lse = row[1];
        out[i].logits = h.h_logits + i * (size_t) n_vocab;
    }
    return true;
}

// The head over the pass's final rows (the last stage's chunk hook, on that stage's worker thread, its stream synchronized): the logits of
// each sequence's last row from the card's own head (the single-row path of the token loop: the output mix, then the native head, or
// the canonical one), then the likeliest id of each row, its log probability and the row's logsumexp (kernels::row_logprobs), and the
// logits and those values to pinned host memory.
bool Engine::decision_head(const float* R, int64_t T, const std::vector<basalt::model::RowSegment>& rows, std::string& err) {
    DecisionKit::Head& h = dec_->head;
    const basalt::core::OnDevice on(h.dev);
    basalt::core::SessionState& hs = multi_gpu ? stages.back()->ss : ss;
    const basalt::core::WeightTable& hwt = multi_gpu ? stages.back()->wt : wt;
    const basalt::core::NativeHead& head = multi_gpu ? stages.back()->head : native_head;
    void* const stream = multi_gpu ? (void*) stages.back()->stream : (void*) main_stream;
    const int64_t row_floats = g.hc * g.n_embd;
    for (size_t i = 0; i < rows.size(); ++i) {
        const int64_t r = rows[i].row0 + rows[i].n - 1;
        if (r < 0 || r >= T) { err = "decision head: a sequence's last row is outside the chunk"; return false; }
        basalt::core::BlockBuffers bb = hs.block;
        bb.R = const_cast<float*>(R) + r * row_floats;
        float* logits = h.logits + i * (size_t) n_vocab;
        if (head.loaded() ? !(basalt::core::lm_head_mix(hwt, g, bb, stream, err) && head.run(bb.mixed, logits, stream, err))
                          : !basalt::core::lm_head(hwt, g, bb, logits, stream, err))
            return false;
    }
    const int n = (int) rows.size();
    basalt::kernels::row_logprobs(h.logits, n, (int) n_vocab, h.picks, 1, h.lp, h.scratch, stream);
    if (cudaMemcpyAsync(h.h_logits, h.logits, (size_t) n * (size_t) n_vocab * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream) != cudaSuccess ||
        cudaMemcpyAsync(h.h_lp, h.lp, (size_t) n * basalt::kernels::kLogprobStride * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream) != cudaSuccess ||
        cudaStreamSynchronize((cudaStream_t) stream) != cudaSuccess) {
        err = std::string("decision head: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool Engine::decision_ready(const int32_t* ids, int64_t n, int64_t mark, bool ucen, uint32_t lora, const float* lora_w, bool cards, int runs) const {
    if (dec_ == nullptr) return false;
    if (lora_pool_on_ && (lora & ~lora_pool_.loaded()) != 0) return false;   // (the pass has no admission: the request's own read loads the adapter)
    const DecisionRoot* r = decision_root_for(ids, n, mark, ucen, lora, lora_w, cards, runs);
    return r != nullptr && pocket_fits((int64_t) r->ids.size(), n, dec_->cap);
}

// the rows one pass takes in all: one chunk of the prompt path
int64_t Engine::decision_rows() const {
    return dec_ == nullptr ? 0 : std::min<int64_t>({o.prefill_chunk, read_cap(), basalt::prefill::mmq::kMmqOnlyRows});
}

}  // namespace basalt::models::qwen4exp::serve

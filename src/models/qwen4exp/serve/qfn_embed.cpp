// src/models/qwen4exp/serve/qfn_embed.cpp - EMB: prefill-only embeddings on the decision pockets (qfn_decision.cpp's pass), Flash-Next's engine.
//
// Each text is read from an EMPTY sequence (position 0, the engine's zero state, PLE window -1 -1) with the base weights (no ucen, no LoRA, RoPE
// profile 0) in one pass over the pockets: no slot, no KV lease, no checkpoint, no conversation-cache entry, no drafter rows, no decode.  The last
// stage's chunk hook reads the used rows through the output mix (`lm_head_mix_rows`: the hyper-connection streams to n_embd, the final norm), and the host
// pools (the last row or the mean) and L2-normalizes (embed_pool.hpp).  `layer` L < n_layers cuts the chain after layer L - 1 (Prefill::set_stage) and reads
// the same way.  Wire form: program/serve/embed_line.hpp; the contract is documented in serve/README.md.
#include "engine.hpp"
#include "qfn_decision.hpp"
#include "embed_pool.hpp"

#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace basalt::models::qwen4exp::serve {

// EMB needs the pockets (decision_init), the one-card chain (a cut pass has no later stage to hand to) and zero GDN rows for an empty sequence
bool Engine::embed_init(std::string& e) {
    if (o.embed_batch <= 0) return true;
    if (dec_ == nullptr) { e = "EMB: the pockets are not made"; return false; }
    if (multi_gpu || !stages.empty()) { e = "EMB: not with a layer split"; return false; }
    basalt::core::ConversationStateSizes z;
    if (!basalt::core::conversation_session_sizes(g, stage_state(0, 0), z, e)) return false;
    if (z.gdn == 0 || cudaHostAlloc((void**) &emb_gdn0_, z.gdn, cudaHostAllocPortable) != cudaSuccess) {
        e = "EMB: the empty sequence's GDN rows";
        (void) cudaGetLastError();
        emb_gdn0_ = nullptr;
        return false;
    }
    std::memset(emb_gdn0_, 0, z.gdn);
    // a call of the most texts at their longest always fits one pass
    const int64_t cap = std::min<int64_t>(o.embed_cap, dec_->cap);
    if (const int64_t fit = embed_rows() / cap; fit < o.embed_batch) {
        if (fit < 1) { e = "EMB: a text of " + std::to_string(cap) + " tokens does not fit a prompt chunk"; return false; }
        o.embed_batch = fit;
    }
    char tag[24];
    std::snprintf(tag, sizeof tag, "%016llx", (unsigned long long) basalt::core::conversation_store_hash_file(model_file.path(), 1));
    emb_tag_ = tag;
    basalt::log::info("basalt serve", "EMB on: up to %lld texts of %lld tokens (%lld rows a call), dim %lld, %lld layers, pack %s", (long long) o.embed_batch,
                      (long long) cap, (long long) embed_rows(),
                      (long long) g.n_embd, (long long) g.n_layers, emb_tag_.c_str());
    return true;
}

// Pocket i of stage k to an empty sequence: what a slot's zeroing does to its cells, indexer and PLE history, the GDN rows come from emb_gdn0_.
bool Engine::decision_zero(size_t k, int i, std::string& e) {
    DecisionKit::Stage& sk = dec_->stage[k];
    const basalt::core::OnDevice on(sk.dev);
    basalt::core::SessionState& p = sk.pocket[(size_t) i];
    for (int64_t j = 0; j < p.qsa_alloc; ++j) basalt::core::qsa_state_zero(p.qsa_states[p.qsa_ord0 + j], g, nullptr);
    if (p.ple_hist != nullptr) {
        basalt::core::ConversationStateSizes z;
        if (!basalt::core::conversation_session_sizes(g, stage_state(0, 0), z, e)) return false;
        if (cudaMemsetAsync(p.ple_hist, 0, z.ple, nullptr) != cudaSuccess) { e = "EMB pocket: the PLE history"; return false; }
    }
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) { e = std::string("EMB pocket: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    return true;
}

// The last stage's chunk hook: the output mix of each used row (a text's last row, or all of them for the mean), in text order, to pinned host
// memory a block at a time; `used[i]` is how many rows text i took.
bool Engine::embed_head(const float* R, int64_t T, const std::vector<basalt::model::RowSegment>& rows, bool mean, std::vector<int64_t>& used,
                           std::string& err) {
    DecisionKit::Head& h = dec_->head;
    const basalt::core::OnDevice on(h.dev);
    const int64_t row_floats = g.hc * g.n_embd;
    const cudaStream_t stream = (cudaStream_t) main_stream;
    std::vector<const float*> from;
    used.assign(rows.size(), 0);
    for (size_t i = 0; i < rows.size(); ++i) {
        used[i] = mean ? rows[i].n : 1;
        for (int64_t r = rows[i].row0 + rows[i].n - used[i]; r < rows[i].row0 + rows[i].n; ++r) {
            if (r < 0 || r >= T) { err = "EMB: a row is outside the chunk"; return false; }
            from.push_back(R + r * row_floats);
        }
    }
    const int64_t total = (int64_t) from.size();
    if (total > embed_rows()) { err = "EMB: more rows than the host buffer holds"; return false; }
    for (int64_t at = 0; at < total; at += kEmbedBlockRows) {
        const int64_t n = std::min(kEmbedBlockRows, total - at);
        if (!basalt::core::lm_head_mix_rows(wt, g, from.data() + at, n, h.emb_work, h.emb, stream, err)) return false;
        if (cudaMemcpyAsync(h.h_emb + at * g.n_embd, h.emb, (size_t) (n * g.n_embd) * 4, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            err = std::string("EMB: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = std::string("EMB: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

// One chunk that routes its experts: past it every missing expert streams over one link and neither the second card nor the copies have a share.
int64_t Engine::embed_rows() const {
    return dec_ == nullptr ? 0 : std::min<int64_t>({o.prefill_chunk, read_cap(), basalt::prefill::Prefill::stream_all_from() - 1,
                                                    o.embed_batch * std::min<int64_t>(o.embed_cap, dec_->cap)});
}

bool Engine::embed_read(const std::vector<std::vector<int32_t>>& texts, int64_t layer, bool mean, bool copies, const std::function<bool()>& stop,
                           std::vector<float>& out, std::string& e) {
    if (o.embed_batch <= 0 || emb_gdn0_ == nullptr || dec_ == nullptr) { e = "EMB is off"; return false; }
    std::vector<int64_t> lens;
    for (const auto& t : texts) lens.push_back((int64_t) t.size());
    if (!embed_fits(lens, o.embed_batch, std::min<int64_t>(o.embed_cap, dec_->cap), embed_rows(), e)) return false;
    if (layer < 0 || layer > g.n_layers) { e = "layer " + std::to_string(layer) + " is outside 0.." + std::to_string(g.n_layers); return false; }
    const int64_t cut = layer == 0 || layer == g.n_layers ? 0 : layer;
    for (const auto& t : texts)
        for (const int32_t id : t)
            if (id < 0 || id >= n_vocab) { e = "a token id is outside the vocabulary"; return false; }
    std::vector<DecisionRead> reads;
    for (const auto& t : texts) reads.push_back({nullptr, t.data(), (int64_t) t.size(), false, copies});
    std::vector<int64_t> used;
    const auto head_of = [&](const float* R, int64_t T, const std::vector<basalt::model::RowSegment>& rows, std::string& err) {
        return embed_head(R, T, rows, mean, used, err);
    };
    const auto s0 = sp.stats();
    if (!pocket_read(reads, stop, cut, false, head_of, e)) return false;
    const auto& s1 = sp.stats();
    basalt::log::info("basalt serve", "EMB read: %.0f%% of the experts' rows on the second card, %lld experts on the CPU, %lld over the main card's link%s",
                      100.0 * (double) (s1.expert_rows_peer - s0.expert_rows_peer) /
                          (double) (std::accumulate(lens.begin(), lens.end(), (int64_t) 0) * g.n_expert_used * (cut > 0 ? cut : g.n_layers)),
                      (long long) (s1.experts_cpu - s0.experts_cpu), (long long) (s1.experts_streamed - s0.experts_streamed), copies ? ", performance mode" : "");
    const int64_t dim = g.n_embd;
    out.assign(texts.size() * (size_t) dim, 0.0f);
    int64_t at = 0;
    for (size_t i = 0; i < texts.size(); ++i) {
        if (!embed_pool(dec_->head.h_emb + at * dim, used[i], dim, mean, out.data() + i * (size_t) dim)) {
            e = "degenerate vector for text " + std::to_string(i);
            return false;
        }
        at += used[i];
    }
    return true;
}

}  // namespace basalt::models::qwen4exp::serve

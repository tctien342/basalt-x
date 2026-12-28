// src/models/qwen4exp/prefill/copies.cpp - a short prompt part in performance mode (`Prefill::set_copies`): every expert that no card
// holds and that has a Q2_0 copy in RAM (core/q2_experts.hpp) is computed from the copy, by the CPU or over a card's link.
#include "experts.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/q2_experts.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include <atomic>

namespace basalt::prefill {
using namespace detail;

// Whether layer L's products take copies beside the pack's experts: MMQ groups of this pack's activations, and buffers a copy fits in.
bool Prefill::Run::Chunk::takes_copies(int64_t L) const {
    if (owner.copies_ == nullptr || stream_all) return false;
    const auto& f = owner.copies_->fmt(L);
    const auto& own = lay0.fmt[(size_t) L];
    const MmqPlan& plan = mmq_plan();
    const size_t gu = mmq::gu_slot_bytes(f.gu_type, f.up_type, FF, N);
    const bool ok = lay0.native && plan.any && plan.layer[(size_t) L] && !(plan.mx8_any && plan.mx8[(size_t) L]) && f.tail == 0 &&
                    !lay0.has_per_expert(L) && m.cache != nullptr && f.up_off == mmq::matrix_bytes(f.gu_type, FF, N) && gu <= plan.gu_max &&
                    mmq::matrix_bytes(f.d_type, N, FF) <= plan.d_max && f.bytes + MMQ_TAIL <= (size_t) MAXBLOB() &&
                    mmq::same_activations(own.gu_type, f.gu_type);
    static std::atomic<bool> said{false};
    if (!ok && !said.exchange(true))
        basalt::log::info("basalt prefill", "performance mode for short prompts: layer %lld is read as in quality (this pack's format there takes no Q2_0 copies beside it)", (long long) L);
    return ok;
}

// A card holds (L, e): its own rows are computed from the pack's weights, also where this read lent the slot or leaves that card out.
bool Prefill::Run::Chunk::on_card(int64_t L, int32_t e) const {
    const size_t at = (size_t) (L * m.g->n_expert + e);
    return (m.host_res != nullptr && m.host_res[at] >= 0) || (m.cache != nullptr && m.cache->slot_of(L, e) >= 0) ||
           (m.pp && m.pp->peer != nullptr && m.pp->peer->has(L, e)) || (m.ring_peer != nullptr && m.ring_peer->has(L, e)) ||
           (m.remote_res != nullptr && m.remote_res[at] >= 0);
}

// A link may bring the copy: it is page-locked, and the cards' products of this chunk read its format (the FP4 ones do not: there only
// the CPU computes from copies).
bool Prefill::Run::Chunk::link_takes(int64_t L, const uint8_t* copy) const { return owner.copies_->linked(copy) && !fp4_layer(L); }

// The copy a card's link may bring for (L, e), or null.
const uint8_t* Prefill::Run::Chunk::linked_copy(int64_t L, int32_t e) const {
    const uint8_t* const c = on_card(L, e) ? nullptr : owner.copies_->find(L, e);
    return c != nullptr && link_takes(L, c) ? c : nullptr;
}

// A page-locked copy into a ring slot, with zeroed bytes behind it: the products read its down matrix in place, past the last row's end.
void Prefill::Run::Chunk::stage_copy(int64_t L, int slot, const uint8_t* copy) {
    const size_t bytes = owner.copies_->fmt(L).bytes;
    cudaMemcpyAsync(m.stage_dev[slot], copy, bytes, cudaMemcpyHostToDevice, m.copy);
    cudaMemsetAsync(m.stage_dev[slot] + bytes, 0, MMQ_TAIL, m.copy);
}

// Before the misses are divided: which of the layer's experts have a copy.
void Prefill::Run::Chunk::Experts::Group::find_copies() {
    if (!chunk.takes_copies(l)) return;
    const auto& q = *owner.copies_;
    copies.assign((size_t) m.g->n_expert, nullptr);
    for (int32_t e = 0; e < (int32_t) m.g->n_expert; ++e) {
        if (m.cnt[(size_t) e] == 0 || chunk.on_card(l, e)) continue;
        missed.push_back(e);
        if (!copied_ahead(e) || m.ahead_copy[l & 1][(size_t) e]) copies[(size_t) e] = q.find(l, e);   // (a guess that brought the pack's expert serves it)
    }
}

// After: an expert that goes over a link comes as its copy only when the link takes it.
void Prefill::Run::Chunk::Experts::Group::settle_copies() {
    for (const int32_t e : missed) {
        const uint8_t*& c = copies[(size_t) e];
        if (c != nullptr && (on_cpu.empty() || !on_cpu[(size_t) e]) && !copied_ahead(e) && !chunk.link_takes(l, c)) c = nullptr;
        owner.copies_->missed(l, e, c != nullptr);
    }
}

}  // namespace basalt::prefill

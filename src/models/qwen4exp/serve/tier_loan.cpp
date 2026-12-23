// src/models/qwen4exp/serve/tier_loan.cpp - card 1's expert tier lent to another process while the engine serves from CUDA0.
#include "basalt/core/diag.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/model/beside.hpp"
#include "engine.hpp"

#include <cstring>

namespace basalt::models::qwen4exp::serve {

using basalt::model::LoanAsk;
using basalt::model::LoanState;

// one plain tier whose every expert has a place in the RAM copy: anything else could not come back, or not be served meanwhile
bool Engine::tier_lendable() const {
    return stages.empty() && xpeers.empty() && peer.valid() && !peer.exclusive() && peer.cache().segmented() && srcp == &src &&
           src.complement_ready();
}

bool Engine::tier_loan(LoanAsk ask, basalt::model::TierLoan& now, std::string& e) {
    if (!tier_lendable()) { e = "this engine has no expert tier to lend"; return false; }
    if (ask == LoanAsk::lend && !peer.asleep() && !tier_lend(e)) return false;
    if (ask == LoanAsk::home && peer.asleep() && !tier_returning_) {
        const auto t0 = Clock::now();
        // (the RAM copy stayed registered: the copies need no wait, only a thread of their own)
        if (!peer.wake(e, [](const void*, uint64_t) { return true; })) return false;   // lent as before: ask again
        tier_returning_ = true;
        tier_home_at_ = t0;
        basalt::log::info("basalt serve", "PEER HOME: CUDA%d's tier mapped again in %.0f ms; its experts are being copied back",
                          peer.device(), std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    } else if (tier_returning_ && !tier_land(e)) {
        return false;
    }
    now.state = !peer.asleep() ? LoanState::home : tier_returning_ ? LoanState::returning : LoanState::lent;
    const basalt::core::OnDevice on(peer.device());
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, peer.device()) != cudaSuccess) { e = "the card does not say its UUID"; return false; }
    const auto* u = (const unsigned char*) prop.uuid.bytes;
    now.card = "GPU-";
    for (int i = 0; i < 16; ++i) {
        char hex[4];
        std::snprintf(hex, sizeof hex, "%s%02x", i == 4 || i == 6 || i == 8 || i == 10 ? "-" : "", u[i]);
        now.card += hex;
    }
    size_t free_b = 0, total_b = 0;
    (void) basalt::core::gpu_mem_info(&free_b, &total_b);
    now.free_mib = (int64_t) (free_b >> 20);
    return true;
}

// --exp peer_loan_check=1 (a gate's): every expert of the tier read back and compared with its RAM copy, which takes seconds
static void check_tier(basalt::core::PeerExperts& peer, const basalt::core::FileExpertSource& src, int64_t n_expert) {
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const basalt::core::OnDevice on(peer.device());
    std::vector<uint8_t> card;
    int64_t read = 0, differ = 0;
    for (size_t i = 0; i < peer.residency().size(); ++i) {
        const int32_t slot = peer.residency()[i];
        if (slot < 0) continue;
        const int64_t l = (int64_t) i / n_expert, e = (int64_t) i % n_expert;
        const size_t bytes = (size_t) lay.blob_size(l, e);
        const uint8_t* ram = src.resident_blob(l, e);
        card.resize(bytes);
        ++read;
        differ += ram == nullptr || cudaMemcpy(card.data(), peer.slot_address(slot), bytes, cudaMemcpyDeviceToHost) != cudaSuccess ||
                  std::memcmp(card.data(), ram, bytes) != 0;
    }
    basalt::log::info("basalt serve", "PEER LEND: check of CUDA%d's tier: %lld experts read back, %lld differ from RAM", peer.device(),
                      (long long) read, (long long) differ);
}

// Between requests. Nothing may still use the tier's slots: an adaptive round, a commit, a prompt's or the image encoder's loan.
bool Engine::tier_lend(std::string& e) {
    if (vis_attached_tokens > 0) vis_detach();
    ba_join();
    if (!commit_settle(e) || !ver.wait_commit(e) || !finish_loan_return(true, e)) return false;
    apply_pending(true);
    if (!xq_drain()) { e = "an adaptive swap failed"; return false; }
    for (const int d : {home_dev(), peer.device()}) {
        const basalt::core::OnDevice on(d);
        if (cudaDeviceSynchronize() != cudaSuccess) { e = std::string("device: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    }
    if (basalt::core::exp_flag("peer_loan_check") != 0) check_tier(peer, src, g.n_expert);
    const auto t1 = Clock::now();
    if (!peer.sleep(e)) return false;
    peer_landing = false;
    sp.set_peer_share(false);   // the prompt path computes on CUDA0 and the CPU alone
    basalt::log::info("basalt serve", "PEER LEND: CUDA%d's tier gave its VRAM back in %.0f ms; answers go on from CUDA0",
                      peer.device(), std::chrono::duration<double, std::milli>(Clock::now() - t1).count());
    return true;
}

// The refill taken into use once every byte landed and nothing reads the residency: true also when it is not yet time.
bool Engine::tier_land(std::string& e) {
    if (!peer.wake_done() || basalt::model::beside_reading().load(std::memory_order_acquire) || !reading_claims.empty()) return true;
    ba_join();
    if (!commit_settle(e) || !ver.wait_commit(e)) return false;
    tier_returning_ = false;
    if (!peer.wake_wait(e)) return false;   // lent still, its VRAM mapped: HOME copies again
    sp.set_peer_share(true);
    std::string se;
    if (!ver.dm_presync(se)) basalt::log::warn("basalt serve", "%s", se.c_str());
    basalt::log::info("basalt serve", "PEER HOME: CUDA%d's tier is in use again, %.2f s after the word", peer.device(),
                      std::chrono::duration<double>(Clock::now() - tier_home_at_).count());
    return true;
}

}  // namespace basalt::models::qwen4exp::serve

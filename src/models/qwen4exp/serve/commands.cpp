// src/models/qwen4exp/serve/commands.cpp - the protocol commands that reach Flash-Next's tiers.
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/qwen4exp/adapter.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "session.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/model/batch_check.hpp"
#include "basalt/vision/ffmpeg_api.hpp"
#include "../../../program/tokenizer/unicode_flags.hpp"
#include "../../../program/cli/tokens.hpp"

#include <thread>

namespace basalt::models::qwen4exp::serve {

int64_t Engine::gpu_slots() const {
    int64_t n = xcache.slots();
    if (tp.active) n += tp.cache.slots();
    for (const auto& st : stages) n += st->cache.slots();
    if (peer.valid()) n += peer.cache().slots();
    for (const auto& xpe : xpeers)
        if (xpe->valid()) n += xpe->cache().slots();
    return n;
}

// the experts each card holds: the main card's cache, each layer split stage's, each tier card's
std::vector<basalt::model::ModelSession::CardExperts> Engine::cards_experts() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    std::vector<basalt::model::ModelSession::CardExperts> out{{dev, (int64_t) xcache.slots(), (uint64_t) xcache.mapped_bytes()}};
    if (tp.active) out.push_back({tp.dev, (int64_t) tp.cache.slots(), (uint64_t) tp.cache.mapped_bytes()});
    for (const auto& st : stages) out.push_back({st->dev, (int64_t) st->cache.slots(), (uint64_t) st->cache.mapped_bytes()});
    if (peer.valid()) out.push_back({peer.device(), (int64_t) peer.cache().slots(), (uint64_t) peer.cache().mapped_bytes()});
    for (const auto& xpe : xpeers)
        if (xpe->valid()) out.push_back({xpe->device(), (int64_t) xpe->cache().slots(), (uint64_t) xpe->cache().mapped_bytes()});
    if (stages.empty() && !tp.active) {   // the main card holds every fixed weight and the draft layer
        out[0].model = fixed_weight_bytes;
        out[0].draft = mtp_on ? mtp.vram_bytes() : 0;
    }
    for (auto& c : out) c.lora = basalt::kernels::lora_arena_state(c.device).total;
    return out;
}

basalt::program::serve::LookupCounts Engine::lookup_counts() {
    const basalt::core::ExpertDispatch& d = drive.d;   // DONE's counts (done_counts)
    return {d.cache_hits, d.cache_hits + d.cache_admitted + d.cache_refused, d.offload_entries, src.file_reads(), d.peer_entries};
}

// the pairs' lookups since the last call, for the Overview's map and the Engine page's matrix
void Engine::count_routed() {
    basalt::core::ExpertMapTally& m = drive.d.map;
    if (!m.is_open()) m.open((int) g.n_layers, (int) g.n_expert);
    const int64_t total = m.total();
    std::vector<uint32_t> lookups;
    m.take(lookups);
    // the zero-doorbell windows plan on the device and never show the host their routing: their counts come from the
    // plan kernels' tally, the lookups since the last call added to the host's own
    if (basalt::core::route_tally_read(total, tally_now_)) {
        if (tally_prev_.size() == tally_now_.size()) {
            for (size_t p = 0; p < tally_now_.size() && p < lookups.size(); ++p)
                lookups[p] += tally_now_[p] - tally_prev_[p];   // wraps as the counts do
        }
        tally_prev_.swap(tally_now_);
    }
    map_lookups_.resize(lookups.size(), 0u);
    for (size_t p = 0; p < lookups.size(); ++p) map_lookups_[p] += lookups[p];
    heat_.add(lookups, std::chrono::duration<double>(Clock::now().time_since_epoch()).count());
}

// an expert's home as the start's tier report (report_expert_tiers) counts it: a card's cache, the peer tier, RAM, the file
bool Engine::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    count_routed();
    total = drive.d.map.total();
    const bool ram_ok = srcp == &src && src.complement_ready(), arena = srcp != &src;
    std::vector<uint8_t> pair_home((size_t) total);
    for (int l = 0; l < (int) g.n_layers; ++l)
        for (int e = 0; e < (int) g.n_expert; ++e) {
            const int64_t p = (int64_t) l * g.n_expert + e, at = basalt::kernels::cpu::expert_layout().row(l) * g.n_expert + e;
            bool on_gpu = (size_t) at < host_res.size() && host_res[(size_t) at] >= 0;
            if (tp.active) on_gpu = on_gpu || ((size_t) p < tp.host_res.size() && tp.host_res[(size_t) p] >= 0);
            for (const auto& st : stages) on_gpu = on_gpu || st->cache.slot_of(l, e) >= 0;
            bool on_peer = peer.valid() && peer.has(l, e);
            for (const auto& xpe : xpeers) on_peer = on_peer || (xpe->valid() && xpe->has(l, e));
            pair_home[(size_t) p] = (uint8_t) (on_gpu ? basalt::core::ExpertHome::Vram : on_peer ? basalt::core::ExpertHome::Peer
                                               : arena || (ram_ok && src.has_resident(l, e)) ? basalt::core::ExpertHome::Ram
                                                                                             : basalt::core::ExpertHome::File);
        }
    basalt::core::expert_map_build(pair_home, map_lookups_, homes, routed);
    std::fill(map_lookups_.begin(), map_lookups_.end(), 0u);
    return true;
}

// every pair's own home, a GPU one by the console's card number
bool Engine::expert_matrix(basalt::core::ExpertMatrix& out) {
    count_routed();
    int n_devices = 0, main_dev = 0;
    if (cudaGetDeviceCount(&n_devices) != cudaSuccess) return false;
    if (cudaGetDevice(&main_dev) != cudaSuccess) main_dev = 0;
    std::vector<std::string> bus((size_t) n_devices);
    for (int d = 0; d < n_devices; ++d) {
        char id[32] = {};
        if (cudaDeviceGetPCIBusId(id, sizeof id, d) == cudaSuccess) bus[(size_t) d] = id;
    }
    const auto card = [&](int d) {   // the matrix has two GPU homes; a third card's experts show as the second's
        return (uint8_t) std::min(basalt::core::pci_card_number(bus[(size_t) d], bus), 1);
    };
    const bool ram_ok = srcp == &src && src.complement_ready(), arena = srcp != &src;
    out.layers = (int) g.n_layers;
    out.experts = (int) g.n_expert;
    out.home.assign((size_t) drive.d.map.total(), (uint8_t) basalt::core::MatrixHome::File);
    for (int l = 0; l < (int) g.n_layers; ++l)
        for (int e = 0; e < (int) g.n_expert; ++e) {
            const size_t p = (size_t) l * (size_t) g.n_expert + (size_t) e;
            const size_t at = (size_t) (basalt::kernels::cpu::expert_layout().row(l) * g.n_expert + e);
            int dev = at < host_res.size() && host_res[at] >= 0 ? main_dev : -1;
            for (const auto& st : stages)
                if (dev < 0 && st->cache.slot_of(l, e) >= 0) dev = st->dev;
            if (dev < 0 && peer.valid() && peer.has(l, e)) dev = peer.device();
            for (const auto& xpe : xpeers)
                if (dev < 0 && xpe->valid() && xpe->has(l, e)) dev = xpe->device();
            // a decoded CPU copy (MatrixHome::CpuCached), if the engine gets one: its query goes here, before plain RAM
            if (dev >= 0) out.home[p] = card(dev);
            else if (arena || (ram_ok && src.has_resident(l, e))) out.home[p] = (uint8_t) basalt::core::MatrixHome::Cpu;
        }
    out.uses = heat_.uses();
    out.window_s = heat_.seconds(std::chrono::duration<double>(Clock::now().time_since_epoch()).count());
    return true;
}

bool Engine::sleep_cache(bool down, int64_t& slots_now, std::string& verr) {
    // Every peer card's tier goes too.  SLEEP then drops the RAM copy's registration with the driver (a process
    // checkpoint would map the copy into every context again on restore), once every card is idle: nothing queued
    // may still read the copy, and an error a card holds fails the SLEEP here instead of the WAKE after it.  WAKE
    // registers the copy again while all caches refill from the ranges already back.  A tier or a registration
    // that cannot come back fails WAKE: the server then starts the engine again.
    if (down && peer.asleep()) { verr = "SLEEP: the second card is lent"; return false; }
    if (!finish_loan_return(true, verr)) return false;
    std::string reply, uerr;
    const auto tp = Clock::now();
    const bool repin = !down && src.complement_unpinned();
    std::function<bool(const void*, uint64_t)> ready;
    if (repin) {
        src.repin_start(4);
        ready = [this](const void* p, uint64_t n) { return src.repin_wait(p, n); };
    }
    std::vector<basalt::core::PeerExperts*> all_peers;
    if (peer.valid()) all_peers.push_back(&peer);
    for (auto& xpe : xpeers)
        if (xpe && xpe->valid()) all_peers.push_back(xpe.get());
    std::vector<uint8_t> peer_ok(all_peers.size(), 1);
    std::vector<std::string> perrs(all_peers.size());
    for (size_t i = 0; i < all_peers.size(); ++i)
        peer_ok[i] = (uint8_t) (down ? all_peers[i]->sleep(perrs[i]) : all_peers[i]->wake(perrs[i], ready));
    bool any_slept = false;
    if (down)
        for (size_t i = 0; i < all_peers.size(); ++i) any_slept = any_slept || peer_ok[i] != 0;
    bool wakes_joined = false;
    std::function<bool(std::string&)> finish_wake;
    if (!down) finish_wake = [&](std::string& err) {
        if (!wakes_joined) {
            for (size_t i = 0; i < all_peers.size(); ++i)
                if (peer_ok[i] && !all_peers[i]->wake_wait(perrs[i])) peer_ok[i] = 0;
            wakes_joined = true;
        }
        for (size_t i = 0; i < all_peers.size(); ++i)
            if (!peer_ok[i]) {
                if (err.empty()) err = "WAKE: the peer card's tier could not come back (" + perrs[i] + ")";
                return false;
            }
        return true;
    };
    vram_command(down ? "VRAM " + std::to_string(1ll << 30) : std::string("VRAM"), verr, true, &reply, finish_wake);
    // Even if the main refill failed or had no homes to reclaim, join before changing the repin state.
    if (finish_wake) (void) finish_wake(verr);
    // after vram_command: its shrink step clears the error string on a path it does not fail on, so a
    // refusal said before it would be wiped before the gates below see it
    if (down && o.diag_sleep_refuse && verr.empty())
        verr = "diag: the sleep is refused after the peer tiers slept";
    if (repin) {
        if (!src.repin_finish(uerr) && verr.empty()) verr = "WAKE: " + uerr;
        basalt::log::info("basalt serve", "WAKE: the RAM copy registered again beside the caches' refill "
                          "in %.0f ms", std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    const bool idle = down && verr.empty() && cards_idle("SLEEP", verr);
    if (idle) q2_.unlink();   // (the next short prompt in performance mode asks for it again)
    if (idle && df_on) dflash2.destroy_batch_graphs();
    if (idle && src.complement_ready()) {
        const auto tu = Clock::now();
        if (src.unpin_complement(uerr))
            basalt::log::info("basalt serve", "SLEEP: the RAM copy's registration dropped in %.0f ms",
                              std::chrono::duration<double, std::milli>(Clock::now() - tu).count());
        else
            basalt::log::info("basalt serve", "SLEEP: the RAM copy stays registered (%s)", uerr.c_str());
    }
    bool any_peer_fail = false;
    for (size_t i = 0; i < all_peers.size(); ++i) {
        if (!peer_ok[i]) {
            any_peer_fail = true;
            if (down)
                basalt::log::warn("basalt serve", "SLEEP: the peer tier on CUDA%d stays as it is (%s)",
                                  all_peers[i]->device(), perrs[i].c_str());
        }
    }
    if (down && !verr.empty() && any_slept) {
        // the sleep was refused after the peer tiers slept: the server does not suspend the process, so no WAKE
        // command follows, and the tiers would stay asleep with their VRAM given back for the rest of the run
        bool undo_ok = true;
        for (size_t i = 0; i < all_peers.size(); ++i) {
            if (!peer_ok[i]) continue;
            std::string uerr;
            if (all_peers[i]->wake(uerr, nullptr)) (void) all_peers[i]->wake_wait(uerr);
            if (!uerr.empty()) {
                undo_ok = false;
                basalt::log::error("basalt serve", "SLEEP: the peer tier on CUDA%d could not come back after the"
                                                   " refusal (%s)", all_peers[i]->device(), uerr.c_str());
            }
        }
        if (undo_ok)
            basalt::log::warn("basalt serve", "SLEEP: %s; the peer tier is back", verr.c_str());
    } else if (down && !verr.empty())
        basalt::log::warn("basalt serve", "SLEEP: %s", verr.c_str());
    if (!all_peers.empty() && !any_peer_fail && !(down && !verr.empty())) {
        basalt::log::info("basalt serve", "%s: the peer tier%s %s; %.0f ms with the main cache",
                          (down ? "SLEEP" : "WAKE"), all_peers.size() > 1 ? "s" : "",
                          down ? "gave VRAM back" : "is back",
                          std::chrono::duration<double, std::milli>(Clock::now() - tp).count());
    }
    vram_line_ = reply;
    slots_now = gpu_slots();
    return verr.empty();
}

uint64_t Engine::release_host() {
    ba_join();
    uint64_t hand = 0;
    const auto release_hand = [&](basalt::prefill::Prefill& p) {
        const int64_t rows = p.release_hand_off();
        if (rows <= 0) return;
        hand_released_.emplace_back(&p, rows);
        hand += 2ull * (uint64_t) rows * (uint64_t) (g.hc * g.n_embd) * sizeof(float);
    };
    release_hand(sp);
    for (const auto& st : pstages) release_hand(st->sp);
    const uint64_t kv = host_kv_pages != nullptr && kv_host != nullptr ? kv_host->release(*host_kv_pages) : 0;
    // The experts last: a copy that stays spares the WAKE reading them again. It stays when 12 GiB stay free beside it
    // (train/pack.py KEEP_FREE), the job's own 4 GiB, what the driver still moves from the cards into RAM (11 GiB
    // measured), and, of a copy the job cannot read, the same experts in the file cache.
    constexpr uint64_t kBesideKept = (12ull + 4ull + 12ull) << 30;
    const uint64_t room = basalt::platform::available_memory();
    const uint64_t need = kBesideKept + (src.shared_fd() >= 0 ? 0 : src.resident_bytes());
    uint64_t experts = 0;
    static int64_t deep = 0;   // --exp refill_check=2, for a gate: every second time it goes whatever the room
    const bool go = basalt::core::exp_flag("refill_check") == 2 && ++deep % 2 == 0;
    if (!go && room >= need && src.keep_complement_pages()) {
        basalt::log::info("basalt serve", "SLEEP: the experts' RAM copy is kept: %.1f GiB are available beside it, %.1f are needed",
                          (double) room / 1073741824.0, (double) need / 1073741824.0);
    } else {
        std::string why;
        experts = src.release_complement_pages(why);
        if (experts == 0) basalt::log::warn("basalt serve", "SLEEP: the experts' RAM copy stays (%s)", why.c_str());
    }
    basalt::log::info("basalt serve", "SLEEP: given back to the OS: %.2f GiB of the experts' RAM copy, %.2f GiB of the prompt "
                      "split's hand-off buffers, %.2f GiB of the host KV pool", (double) experts / 1073741824.0,
                      (double) hand / 1073741824.0, (double) kv / 1073741824.0);
    return experts + hand + kv;
}

bool Engine::restore_host(std::string& e) {
    std::string kv_err;
    bool kv = true;
    std::thread pool([&] { kv = kv_host == nullptr || kv_host->restore(kv_err); });   // beside the read: other memory, no file
    const bool experts = src.refill_complement(e);
    pool.join();
    if (!experts) return false;
    if (!kv) {
        e = kv_err;
        return false;
    }
    for (const auto& [p, rows] : hand_released_)
        if (!p->reserve_hand_off(rows, e)) return false;
    hand_released_.clear();
    return true;
}

bool Engine::vram_reserve(int64_t mib, int64_t& slots_now, std::string& e) {
    const bool ok = vram_command(mib < 0 ? std::string("VRAM") : "VRAM " + std::to_string(mib), e, false, &vram_line_);
    slots_now = gpu_slots();
    return ok;
}

Engine::~Engine() {
    if (ver.fold_on()) {
        const std::string fs = ver.fold_summary();
        if (ver.fold_check_failed()) basalt::log::error("basalt batch", "gdn fold: %s", fs.c_str());
        else basalt::log::info("basalt batch", "gdn fold: %s", fs.c_str());
    }
    if (loan_return_.worker.joinable()) loan_return_.worker.join();
    ba_join();
    decision_free();
    {
        const basalt::core::OnDevice on0(0);
        if (adapt_stream != nullptr) (void) cudaStreamSynchronize(adapt_stream);
        (void) cudaDeviceSynchronize();
        for (cudaEvent_t event : loan_return_.events) cudaEventDestroy(event);
        if (loan_return_.stream != nullptr) cudaStreamDestroy(loan_return_.stream);
        if (adapt_ev != nullptr) { cudaEventDestroy(adapt_ev); adapt_ev = nullptr; }
        if (p2p_ev != nullptr) { cudaEventDestroy(p2p_ev); p2p_ev = nullptr; }
        if (adapt_stream != nullptr) { cudaStreamDestroy(adapt_stream); adapt_stream = nullptr; }
        if (xq_pin != nullptr) { cudaFreeHost(xq_pin); xq_pin = nullptr; }
    }
    for (auto& st : stages) {
        const basalt::core::OnDevice on(st->dev);
        (void) cudaDeviceSynchronize();
    }
    if (tp.active) {
        const basalt::core::OnDevice on1(tp.dev);
        (void) cudaDeviceSynchronize();
    }
    if (rows_host_ != nullptr) cudaFreeHost(rows_host_);   // after the streams: the copy into it is synchronous, but no stream may still read it
    for (PfPart& p : pf_parts) {   // a read beside the decoding slots that ended with its own memory still held
        if (p.own == nullptr) continue;
        const basalt::core::OnDevice on(p.dev);
        (void) cudaDeviceSynchronize();
        cudaFree(p.own);
        p.own = nullptr;
        p.own_bytes = 0;
    }
    loop_free();
    for (float* hh : hand_hosts)
        if (hh != nullptr) cudaFreeHost(hh);
    hand_hosts.clear();
    if (hb_host != nullptr) { cudaFreeHost(hb_host); hb_host = nullptr; }
    for (const auto& [dev, p] : link_vram) {
        const basalt::core::OnDevice on(dev);
        cudaFree(p);
    }
    link_vram.clear();
    for (float* dh : df_tap_hosts)
        if (dh != nullptr) cudaFreeHost(dh);
    df_tap_hosts.clear();
    df_pf_tap_dev.clear();
    df_tap_dev[0] = df_tap_dev[1] = nullptr;
    if (d_hist != nullptr) {
        const basalt::core::OnDevice on_h(hist_dev >= 0 ? hist_dev : 0);
        cudaFree(d_hist);
        d_hist = nullptr;
        if (d_hist_b != nullptr) cudaFree(d_hist_b);
        d_hist_b = nullptr;
    }
    for (auto& [d, p] : fixed_res_d) {
        if (p == nullptr) continue;
        const basalt::core::OnDevice on(d);
        cudaFree(p);
    }
    fixed_res_d.clear();
}

void Engine::at_exit() {
    std::string e;
    (void) finish_loan_return(true, e);
    ba_join();
    apply_pending(true);
    (void) xq_drain();
    for (int st = 0; st < std::max(n_stages, 1); ++st)
        for (const std::string& r : stage_ver(st).route_report()) basalt::log::info("basalt serve", "%s", r.c_str());
    save_profile("exit");   // QUIT, or the server closed stdin
    ple_table.end_fill();
    if (src.kept() != nullptr) src.kept()->at_exit();
}

// what the server's Monitor tab shows (the server skips unknown lines until READY): the engine's own INFO words
std::string Engine::info_words() {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    // "Experts in VRAM" is every stage's cache, not one card's.  The caches hold disjoint pairs, so they add.
    const int64_t slots_primary = (int64_t) xcache.slots();
    const int64_t mib_primary = (int64_t) (xcache.bytes() >> 20);
    const int64_t slots_all = gpu_slots();
    int64_t mib_all = mib_primary;
    if (tp.active) mib_all += (int64_t) (tp.cache.bytes() >> 20);
    for (const auto& st : stages) mib_all += (int64_t) (st->cache.bytes() >> 20);
    char line[1200];
    std::snprintf(line, sizeof line,
                  "kv=%s kv_resident=%lld expert_slots=%lld expert_cache_mib=%lld "
                  "expert_slots_primary=%lld expert_cache_primary_mib=%lld spec=%d "
                  "vram_free_mib=%lld cvec=%s arena_mib=%lld pool_workers=%d pcie_frac=%.2f "
                  "conversation_cache_mib=%lld conversation_cache_slots=%d "
                  "conversation_cache_min_free_mib=%lld conversation_cache_min_tokens=%d tail_role_token=%lld vram_elastic=%d "
                  "ram_experts_mib=%lld ",
                  o.kv.c_str(),
                  (long long) (g.n_qsa_layers() > 0 && ss.qsa_states[ss.qsa_primary()].kv_mode == 1
                                   ? ss.qsa_states[ss.qsa_primary()].n_slots * 4 : 0),
                  (long long) slots_all, (long long) mib_all,
                  (long long) slots_primary, (long long) mib_primary,
                  o.spec,
                  (long long) (free_b >> 20), cvec_summary.c_str(),
                  (long long) ((o.mmap_experts ? src.resident_bytes() : basalt::kernels::cpu::expert_layout().total) >> 20),
                  pool.workers(), o.pcie_frac,
                  (long long) o.conversation_cache_mib, o.conversation_cache_slots,
                  (long long) o.conversation_cache_min_free_mib, o.conversation_cache_min_tokens, (long long) o.tail_role_token,
                  o.vram_elastic && xcache.segmented() ? 1 : 0,
                  // the experts held in RAM: the pinned copy, or the arena of all of them; none when the file's pages are read
                  (long long) ((srcp == &src ? (src.complement_ready() ? src.resident_bytes() : 0)
                                             : basalt::kernels::cpu::expert_layout().total) >> 20));
    const std::string lora = lora_pool_on_ ? lora_pool_.info() : basalt::kernels::lora_info();
    std::string rope;
    const int profiles = basalt::kernels::rope_profile_count();
    if (profiles > 1) {
        rope = "rope_context_profiles=" + std::to_string(profiles - 1) + " rope_ctx=";
        for (int i = 0; i < profiles; ++i) {
            if (i != 0) rope += ',';
            rope += std::to_string(basalt::kernels::rope_profile_context(i));
        }
        rope += ' ';
    }
    return std::string(line) + (o.ucen_artifact.empty() ? "" : "ucen=1 ") + (lora.empty() ? "" : "lora=" + lora + " ") + (lora_pool_on_ ? "lora_lazy=1 " : "") +
           "loop=" + std::to_string(loop_depth) + " " + (loop_depth > 1 ? "loop_min=" + std::to_string(o.loop_all_depths ? 2 : loop_depth) + " " : "") +
           (g.runs_made > 0 ? "runs=" + std::to_string(g.runs_made) + " " : "") +   // the repeated runs: a request may ask runs=1 .. made
           rope +
           // the slotless decision pass is on: decisions may come as BGEN <slot> with a number from --max-running up to 63
           (dec_ && o.decision_batch > 0 ? "decision_batch=" + std::to_string(dec_->n) + " " : "") +
           // EMB is on: <texts per call>,<tokens per text>,<dim>,<layers>,<pack tag>
           (emb_gdn0_ != nullptr ? "embed=" + std::to_string(o.embed_batch) + "," + std::to_string(std::min<int64_t>(o.embed_cap, dec_->cap)) + "," +
                                   std::to_string(g.n_embd) + "," + std::to_string(g.n_layers) + "," + emb_tag_ + " " : "") +
           (basalt::kernels::lora_kv_mask() == 0 ? "" : "lora_kv=" + std::to_string(basalt::kernels::lora_kv_mask()) + " ") +
           // slot lending: the slots past the first hold no VRAM while idle (a new conversation prefers slot 0)
           (slot_lend_on ? "slot_lend=1 " : "") +
           // the peer tier can be lent to another process while the engine serves (PEER LEND, PEER HOME)
           (tier_lendable() ? "peer_lend=1 " : "") +
           // the experts' RAM copy as another process may map it: /proc/<this process>/fd/<n> (core/shared_experts.hpp)
           (srcp == &src && src.shared_fd() >= 0 ? "experts_fd=" + std::to_string(src.shared_fd()) + " " : "") +
           kv_room_info;
}

// The engine's start: what loaded stays where it is; the verifier, the prompt path, the tiers and the slots' sessions are made
// here, and the shared server takes over (it says READY once the sessions are prepared).
int Engine::init() {
    (void) home_dev();   // capture CUDA0 here, on the engine's own thread, before a stage's OnDevice can make the first call
    if (ss.host_lease && multi_gpu) {
        for (size_t k = 0; k <= stages.size(); ++k) {
            const auto& cache = k == 0 ? xcache : stages[k - 1]->cache;
            const int64_t lo = k == 0 ? 0 : stages[k - 1]->lb;
            const int64_t hi = k == 0 ? split_at[0] : stages[k - 1]->le;
            int64_t kept = 0;
            for (int64_t l = lo; l < hi; ++l)
                for (int64_t e = 0; e < g.n_expert; ++e) kept += cache.slot_of(l, e) >= 0;
            if (kept != (hi - lo) * g.n_expert) {
                basalt::log::error("basalt serve", "shared host KV: incomplete expert coverage on CUDA%d", stage_device(k));
                return 2;
            }
            basalt::log::info("basalt serve", "shared host KV: CUDA%d holds all %lld stage experts; no prefill loans",
                              stage_device(k), (long long) kept);
        }
    }
    if (ss.host_lease && o.peer_device >= 1 && !pf_borrow) {
        int64_t main = 0, other = 0;
        for (int64_t l = 0; l < g.n_layers; ++l)
            for (int64_t e = 0; e < g.n_expert; ++e) {
                if (xcache.slot_of(basalt::kernels::cpu::expert_layout().row(l), e) >= 0) ++main;
                else if (peer.valid() && peer.has(l, e)) ++other;
            }
        if (main == 0 || other == 0 || main + other != g.n_layers * g.n_expert) {
            basalt::log::error("basalt serve", "shared host KV: full expert coverage required, CUDA0=%lld peer=%lld of %lld",
                              (long long) main, (long long) other, (long long) (g.n_layers * g.n_expert));
            return 2;
        }
        basalt::log::info("basalt serve", "shared host KV: full expert coverage, CUDA0=%lld peer=%lld of %lld; no prefill loans",
                          (long long) main, (long long) other, (long long) (main + other));
    }
    if (const int code = init_prompt()) return code;
    if (const int code = init_verify()) return code;
    if (const int code = init_lora_pool()) return code;
    if (const int code = init_tiers()) return code;
    if (const int code = init_memory()) return code;
    if (const int code = capture_windows()) return code;
    if (const int code = init_slots()) return code;
    if (ss.host_lease && multi_gpu) {
        for (size_t k = 0; k <= stages.size(); ++k) {
            const basalt::core::OnDevice on(stage_device(k));
            auto& pf = k == 0 ? sp : stages[k - 1]->sp;
            if (!pf.reserve_selected_stage((uint64_t) room_above_reserve(), err)) {
                basalt::log::error("basalt serve", "CUDA%d selected KV stage: %s", stage_device(k), err.c_str());
                return 1;
            }
        }
    }
    return 0;
}

int run(Context& context) {
    Engine engine(context);
    if (const int code = engine.init()) return code;
    return engine.serve();
}

}  // namespace basalt::models::qwen4exp::serve

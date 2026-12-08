// src/models/qwen4exp/serve/batch.cpp - the batch slots' rounds on Flash-Next: the shared rounds (batch_round.cpp) over
// the slots' sessions (slot_session.cpp), with the elastic KV and the adaptive tier between rounds.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_session.hpp"
#include <thread>

namespace basalt::models::qwen4exp::serve {

namespace {
// A swap round's step lets its copies run one window per this many bytes before the next step waits for them: a
// saturated round (4 x --adapt-swaps experts, about 900 MB) took ~70 ms on CUDA0's PCIe 3.0 x16 link (~12 GB/s) and the
// next window's round_begin waited for it; 256 MiB fit in the shortest windows (~25 ms).  The pace counts windows, not
// time, so a step still lands at the same window from run to run; a round of up to 256 MiB steps every window as before.
constexpr uint64_t kXqPaceBytes = 256ull << 20;
}  // namespace

uint64_t QfnEngine::row_hash(int t) {
    lh_buf.resize((size_t) n_vocab);
    if (!ver.copy_logits(t, lh_buf.data())) return 0;
    uint64_t h = 1469598103934665603ull;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(lh_buf.data());
    for (size_t i = 0; i < lh_buf.size(); ++i) { h ^= w[i]; h *= 1099511628211ull; }
    return h;
}

// Before each round of the shared engine: the adaptive tier follows what all the slots' rows route (a round every
// --adapt-every windows).  Its steps are taken once their copies are done; the copies out of the RAM tier (which may read the
// experts file) are queued from a worker thread beside the windows, so no window waits for one.
bool QfnEngine::round_begin(int running, std::string& e) {
    if (!keep_own_ && reading_.empty()) {   // the buffers a read kept for the admission that followed it
        release_kept_own();
    }
    const Clock::time_point rb0 = Clock::now();
    if (last_window_end_ != Clock::time_point{}) bt_gap += std::chrono::duration<double, std::milli>(rb0 - last_window_end_).count();
    if (bt_windows >= 256) {   // the engine's share of a round and the window's, over the last 256 windows
        const double w = (double) bt_windows;
        basalt::log::info("basalt batch", "%lld windows, %.2f rows each: window %.2f ms (commit %.2f, draft %.2f), between windows %.2f ms, "
                          "round upkeep %.2f ms", (long long) bt_windows, bt_rows / w, bt_run / w, bt_commit / w, bt_draft / w,
                          bt_gap / w, bt_up / w);
        {   // the windows' host side by section, and the experts the CPU served, a window and a layer
            const auto& d = drive.d;
            const DispSnap n1{ver.ms_wait, ver.ms_pool, ver.ms_host, d.ms_plan, d.ms_actq, d.ms_jobs, d.ms_run, d.multi_misses, d.multi_entries, d.cache_hits, d.pcie_experts, d.peer_entries};
            const double L = (double) g.n_layers;
            basalt::log::info("basalt batch", "per window: GPU-reach wait %.2f ms, host per layer %.2f ms (plan %.2f, activations %.2f, jobs %.2f, CPU run %.2f), stage %.2f; "
                              "per layer: %.2f CPU experts (%.2f entries), %.2f VRAM hits, %.2f over PCIe, %.2f on the peer GPU; staged copies %.1f GB/s measured",
                              (n1.wait - bt_ds.wait) / w, (n1.pool - bt_ds.pool) / w, (n1.plan - bt_ds.plan) / w, (n1.actq - bt_ds.actq) / w,
                              (n1.jobs - bt_ds.jobs) / w, (n1.run - bt_ds.run) / w, (n1.host - bt_ds.host) / w,
                              (double) (n1.misses - bt_ds.misses) / (w * L), (double) (n1.entries - bt_ds.entries) / (w * L),
                              (double) (n1.hits - bt_ds.hits) / (w * L), (double) (n1.pcie - bt_ds.pcie) / (w * L), (double) (n1.peer - bt_ds.peer) / (w * L), link_gbps_);
            bt_ds = n1;
        }
        const std::string pr = ver.profile_report();   // --profile: the window's GPU stages
        if (!pr.empty()) basalt::log::raw("basalt batch GPU stages (ms/window):%s\n", pr.c_str());
        if (loop_depth > 1)   // Looped-Qwen4: the looped windows' pieces since the last report (empty when none ran)
            if (const std::string lr = ver.loop_report(); !lr.empty()) basalt::log::raw("basalt batch looped windows:\n%s", lr.c_str());
        basalt::log::info("basalt batch", "per window: %.2f slots, %.2f tokens kept, %.2f drafts offered, %.2f accepted",
                          (double) bt_slotwin / w, (double) bt_tokens / w, (double) bt_dr_off / w, (double) bt_dr_acc / w);
        bt_slotwin = bt_tokens = bt_dr_off = bt_dr_acc = 0;
        bt_windows = bt_rows = 0;
        bt_run = bt_commit = bt_draft = bt_gap = bt_up = 0;
    }
    slots_running_ = running;
    kv_keep_routed = running > 1;   // a fit while slots decode keeps their routed experts
    room_take();
    apply_pending(o.reproducible);   // --reproducible: swaps in flight take their next phase at each round, not when their copies happen to be done
    if (batch_adapt) {
        // the step after the last window, unless the drafter's launch took it beside its GPU work (slot_windows arms it)
        if (ba_early == 1) mtp.set_launch_hook(nullptr);
        const int early = ba_early;
        ba_early = 0;
        if (early == 3) { e = "an adaptive refill failed"; return false; }
        if (early != 2 && !adapt_step(e)) return false;
    }
    const double rb_ms = std::chrono::duration<double, std::milli>(Clock::now() - rb0).count();
    bt_up += rb_ms;
    if (pw_on_) pw_up_ += rb_ms;
    return true;
}

// The adaptive tier's step between two batch windows: a swap round every --adapt-every windows, then its copies' steps.
// round_begin takes it, or the drafter's launch after the window (slot_windows arms it) while the draft runs on the GPU:
// the same step at the same window either way.
bool QfnEngine::adapt_step(std::string& e) {
    const Clock::time_point ta = Clock::now();
    bool ok = true, acted = false;
    ++ba_win;
    // the windows the step just taken gives its copies beyond the one every step has: its outstanding bytes (the
    // evictions to RAM after the round, the incoming copies after step 1) at kXqPaceBytes a window
    const auto xq_pace = [&]() -> int {
        const auto& lay = basalt::kernels::cpu::expert_layout();
        uint64_t b = 0;
        for (const XSwap& x : xq)
            b += xq_stage == 1 ? (x.xchg ? (uint64_t) lay.blob_bytes(x.lout) : 0) : (uint64_t) lay.blob_bytes(x.layer);
        return b == 0 ? 0 : (int) ((b - 1) / kXqPaceBytes);
    };
    // --reproducible: each step lands at its window count (paced by its bytes), whether or not the copies are done (the
    // window waits for them): which experts the GPU computes and which the CPU does round differently, so a swap landing
    // when a copy happens to finish would change a row's bits from run to run.  Otherwise a step is taken once its copies
    // are done and no window waits for them, as the peer tiers' swaps land (apply_pending(false)).
    const int st0 = xq_stage;
    const Clock::time_point tj = Clock::now();
    if (ba_job) ba_join();   // (the worker only queues the round's copies: their event is recorded once it returns)
    const Clock::time_point tc = Clock::now();
    const bool landed = xq_stage == 0 || o.reproducible || cudaEventQuery(adapt_ev) != cudaErrorNotReady;
    {
        if (xq_stage != 0 && o.reproducible && xq_hold > 0) {
            --xq_hold;   // the step's copies run on beside this window
        } else if (xq_stage != 0 && !landed) {
            ++ba_unlanded;   // the copies run on beside this window
        } else if (xq_stage != 0) {
            const int was = xq_stage;
            ok = xq_advance(true);
            if (ok) xq_hold = xq_stage != 0 ? xq_pace() : 0;
            // the copies are taken here, on the windows' thread, so the next window's launch cannot reach
            // for them while the worker runs them
            if (ok && was == 1 && xq_stage == 2)
                if (std::function<void()> copies = ver.take_post_launch()) {
                    ba_thr.run(std::move(copies));
                    ba_job = true;
                }
            acted = true;
        } else if (ba_win % o.adapt_every == 0) {
            const int64_t np0 = xq_noplace;
            ok = xq_round();
            xq_hold = ok && xq_stage != 0 ? xq_pace() : 0;
            ba_swaps += (int64_t) xq.size();
            ba_noplace += xq_noplace - np0;
            ++ba_rounds;
            acted = true;
        }
    }
    const Clock::time_point tp = Clock::now();
    std::string perr;
    if (ok && acted && !ver.dm_presync(perr)) basalt::log::warn("basalt serve", "%s", perr.c_str());
    if (!ok) { e = "an adaptive refill failed"; return false; }
    const Clock::time_point te = Clock::now();
    ba_ms += std::chrono::duration<double, std::milli>(te - ta).count();
    {   // a step that held the windows' thread (more than 5 ms): its parts, the first 64 and then every 64th
        static int64_t slow = 0;
        const auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        if (ms(ta, te) > 5.0 && (slow++ < 64 || slow % 64 == 0)) {
            const auto& lay = basalt::kernels::cpu::expert_layout();
            uint64_t b = 0;
            for (const XSwap& x : xq) b += (uint64_t) lay.blob_bytes(x.layer);
            basalt::log::info("basalt batch adapt", "slow step %lld at window %lld: stage %d -> %d, %.2f ms (join %.2f, step %.2f, "
                              "presync %.2f), %zu swaps %.0f MiB, hold %d", (long long) slow, (long long) ba_win, st0, xq_stage,
                              ms(ta, te), ms(tj, tc), ms(tc, tp), ms(tp, te), xq.size(), (double) b / 1048576.0, xq_hold);
        }
    }
    if (ba_win % 2000 == 0 && ba_win > 0) {   // the swap rate and the hit rate over the last 2000 windows
        const int64_t h = drive.d.cache_hits, m = drive.d.multi_misses;
        basalt::log::info("basalt batch adapt", "window %lld: %lld swaps in %lld rounds, VRAM hits %.2f and CPU "
                             "experts %.2f per layer-window, %lld windows a step's copies were still running", (long long) ba_win, (long long) (ba_swaps - ba_swaps_l),
                     (long long) (ba_rounds - ba_rounds_l), (double) (h - ba_h_l) / (2000.0 * g.n_layers),
                     (double) (m - ba_m_l) / (2000.0 * g.n_layers), (long long) (ba_unlanded - ba_unlanded_l));
        ba_unlanded_l = ba_unlanded; ba_swaps_l = ba_swaps; ba_rounds_l = ba_rounds; ba_h_l = h; ba_m_l = m;
    }
    return true;
}

// One window of the slots' segments on the verifier: segment i is reqs[i] in slot ss[i]'s state.  The last window's
// commit lands first; each row's pick goes to win_out.
bool QfnEngine::slot_windows(QfnSession* const* ss, const basalt::model::DecodeRequest* reqs, int n, std::string& e) {
    constexpr int MR = basalt::kernels::kVerifyMaxT;
    solo_leave(e);
    if (!commit_settle(e)) return false;
    int slots[MR] = {}, lens[MR] = {};
    int64_t pos[MR] = {};
    int32_t tok[MR] = {};
    int R = 0, pen_h = 0;
    if (n < 1 || n > MR) { e = "a batch window of " + std::to_string(n) + " segments"; return false; }
    for (int i = 0; i < n; ++i)
        if (!df_rings(ss[i]->b_, e)) return false;
    // Looped-Qwen4: a window may hold looped and plain slots; its segments are laid out looped first (stable within each kind),
    // so the passes >= 1 run the looped prefix: ord[k] = the caller's index of window segment k
    int ord[MR] = {}, S_l = 0;
    for (int i = 0; i < n; ++i) S_l += slot_looped(ss[i]->b_) ? 1 : 0;
    for (int i = 0, kl = 0, kp = S_l; i < n; ++i) ord[S_l == 0 ? i : slot_looped(ss[i]->b_) ? kl++ : kp++] = i;
    for (int k = 0; k < n; ++k) {
        const int i = ord[k];
        const basalt::model::DecodeRequest& r = reqs[i];
        if (r.n_tokens < 1 || R + r.n_tokens > MR) { e = "a batch window of more than " + std::to_string(MR) + " rows"; return false; }
        QfnSession& s = *ss[i];
        slots[k] = s.b_;
        {   // the slot's draws: the request's sampling and its draw counter (greedy without one)
            basalt::kernels::SamplerParams sp;
            sp.greedy = true;
            if (r.sampling != nullptr) sp = *r.sampling;
            ver.set_slot_sampling(s.b_, sp);
        }
        lens[k] = r.n_tokens;
        pos[k] = r.pos;
        s.r0_ = R;
        s.rows_ = r.n_tokens;
        s.pos0_ = r.pos;
        s.own_ = r.drawn_drafts;
        std::copy(r.tokens, r.tokens + r.n_tokens, tok + R);
        R += r.n_tokens;
        if (r.history != nullptr) pen_h = std::max(pen_h, r.history_len);
    }
    // the penalty histories, one row of pen_h per window row: a segment's rows as its window gave them, -1 in front (the
    // sampler reads only a row's last penalty_last_n); a window without penalties hands the sampler no buffer
    if (pen_h > 0) {
        for (int i = 0; i < n; ++i) {
            const basalt::model::DecodeRequest& r = reqs[i];
            const int hl = r.history != nullptr ? r.history_len : 0;
            for (int j = 0; j < r.n_tokens; ++j) {
                int32_t* row = hist_stage.data() + (size_t) (ss[i]->r0_ + j) * (size_t) pen_h;
                std::fill(row, row + (pen_h - hl), -1);
                if (hl > 0) std::copy(r.history + (size_t) j * hl, r.history + (size_t) (j + 1) * hl, row + (pen_h - hl));
            }
        }
        const basalt::core::OnDevice on_h(hist_dev);
        if (basalt::core::device_copy(d_hist, hist_stage.data(), (size_t) R * (size_t) pen_h * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            e = "batch: the penalty histories could not be staged";
            return false;
        }
    }
    ver.set_batch_history(pen_h > 0 ? d_hist : nullptr, pen_h);
    drive.d.layers = 0;
    drive.d.experts = 0;
    drive.d.failed = false;
    // (each looped slot runs its passes on its loop sessions; the plain slots ride the pass-0 pieces and the tail)
    int loop_slots[2 * MR] = {};   // [(pass - 1) * S_l + segment]: the engine slot index of looped segment k's pass-`pass` loop session
    for (int k = 0; k < S_l; ++k)
        for (int p = 1; p < loop_depth; ++p) loop_slots[(p - 1) * S_l + k] = loop_index(slots[k], p);
    pw_begin(false, n, R);
    const Clock::time_point w0 = Clock::now();
    if (!(S_l > 0 ? ver.run_loop_segs(slots, lens, n, tok, pos, loop_slots, S_l, ord, win_pool_fn, win_pool_user, win_out, e)
                  : ver.run_slot_segs(slots, lens, n, tok, pos, win_pool_fn, win_pool_user, win_out, e)) || drive.d.failed) {
        if (drive.d.failed && drive.d.fail) e = drive.d.fail;
        return false;
    }
    if (n > 1 && this->ss.host_lease && bt_windows == 0)
        basalt::log::info("basalt batch", "joint window: %d rows, slots %d and %d", R, slots[0], slots[1]);
    win_rows = R;
    win_segs = n;
    measure_link();
    bt_run += std::chrono::duration<double, std::milli>(Clock::now() - w0).count();
    pw_run_done();
    ++bt_windows;
    bt_rows += R;
    // the next round's adaptive step goes beside the drafts: the drafter's first graph launch after this window takes
    // it on this thread while the draft runs on the GPU (round_begin takes it when no draft follows)
    if (batch_adapt && ba_early == 0) {
        ba_early = 1;
        int dev = 0;
        cudaGetDevice(&dev);   // the drafter switches to its own card (a layer split's last stage): the step runs on this one
        mtp.set_launch_hook([this, dev, tid = std::this_thread::get_id()] {
            if (ba_early != 1 || std::this_thread::get_id() != tid) return;
            const basalt::core::OnDevice on(dev);
            std::string ae;
            ba_early = adapt_step(ae) ? 2 : 3;
            if (ba_early == 3) basalt::log::error("basalt serve", "%s", ae.c_str());
        });
    }
    last_window_end_ = Clock::now();
    return true;
}

void QfnEngine::measure_link() {
    const std::vector<int32_t>& fg = drive.d.fetch_groups;
    if (o.reproducible || fg.empty() || win_rows <= (ver.dm_rows() > 0 ? ver.dm_rows() : basalt::kernels::kVerifyDmMaxT)) return;   // only the host-planned windows copy inline
    std::vector<unsigned long long> st;
    if (!ver.link_stamps(st)) return;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    double bytes = 0.0, ns = 0.0;
    for (size_t l = 0; l < fg.size() && 2 * l + 1 < st.size(); ++l) {
        if (fg[l] <= 0 || st[2 * l] == 0 || st[2 * l + 1] <= st[2 * l]) continue;
        bytes += (double) fg[l] * (double) lay.blob_bytes((int64_t) l);
        ns += (double) (st[2 * l + 1] - st[2 * l]);
    }
    if (bytes < 24e6 || ns <= 0.0) return;   // a few blobs: the copy's launch is most of its time
    const double rate = bytes / ns;           // bytes a ns = GB/s
    link_gbps_ = link_n_ == 0 ? rate : link_gbps_ + 0.05 * (rate - link_gbps_);
    ++link_n_;
    drive.d.bus_gbps = link_gbps_;
    if (link_n_ % 64 == 0) ver.set_staged_link(link_gbps_);
}

// The last window's commit, when it ran beside the drafts, lands (once).
bool QfnEngine::commit_settle(std::string& e) {
    if (!commit_open) return true;
    commit_open = false;
    const Clock::time_point c0 = Clock::now();
    const bool ok = ver.commit_slots_end(e);
    const double cs_ms = std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
    bt_commit += cs_ms;
    pw_.commit += cs_ms;   // (lands in the window whose commit it is: the next window's record opens after this)
    return ok;
}

bool QfnEngine::window_parts(basalt::core::WindowParts& p) const {
    // both chains' stages: the dedup guards against the two chains overlapping or a chain cycling (ver_same can be
    // its own next with split_same), so no Verifier is summed twice and a cycle stops the walk instead of looping
    const basalt::core::Verifier* seen[16];
    int n_seen = 0;
    const auto add = [&](const basalt::core::Verifier* v) {
        for (int i = 0; i < n_seen; ++i) {
            if (seen[i] == v) return false;
        }
        if (n_seen == 16) return false;
        seen[n_seen++] = v;
        p.gpu_wait_ms += v->ms_wait;
        p.cpu_offload_ms += v->ms_pool;
        p.host_ms += v->ms_host;
        p.launch_ms += v->ms_launch;
        return true;
    };
    for (const basalt::core::Verifier* v = &ver; v != nullptr && add(v); v = v->next_stage()) {}
    for (const basalt::core::Verifier* v = &ver_b; v != nullptr && add(v); v = v->next_stage()) {}
    // the side time is not the verifier chains' own: take it from the shared clock's side totals so the gap lines
    // show measured side time instead of 0
    const basalt::core::window_clock::Totals w = basalt::core::window_clock::read();
    p.side_gpu_wait_ms = (double) w.side_gpu_wait / 1e6;
    p.side_cpu_ms = (double) w.side_cpu / 1e6;
    return true;
}

}  // namespace basalt::models::qwen4exp::serve

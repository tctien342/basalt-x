// src/models/qwen4exp/serve/phase_log.cpp - --exp phase_log=1: one `PW` line per decode window in the engine log, every phase
// of the window in ms (read by /root/Strata/fn-decode/phase_table.py).  A window's line is written when the next window begins,
// so it holds the window's commit, its drafts and the host gap that follows it.  Off: no hook below does anything.
//
// Fields (ms unless noted; counters are this window's, not running sums):
//   t=HH:MM:SS.mmm  wall clock of the line.  path=solo|batch  slots  rows (window rows)  kept  drafted  accepted (tokens)
//   cycle   this window's begin -> the next window's begin (host).  run: the window call (host).  gpu: first -> last GPU stamp
//   g<i> / q<i>   GPU stage i summed over the GDN / QSA layers (Verifier --profile stamps: 1 hc-read0, 2 q8+qkv, 3 conv, 4 ab,
//                 5 z, 6 rec, 7 q8+kv-idx, 8 k/v+norm-rope, 9 kv append, 10 q+q-idx, 11 scores+topk, 12 kv-resolve, 13 attention,
//                 14 gate, 16 out-proj, 17 hc-read1+router, 18 shared+quant, 19 waitA, 20 VRAM hits, 21 waitB, 22 PCIe grp,
//                 23 waitCPU, 24 copy+combine, 25 gap between layers, 27-29 hc0 norm/down/up); `head` = the lm_head span
//   The three GPU waits (CUDA0 idle, spinning on a host flag):
//     waitA (19)   the host has not published the layer's GPU plan, the VRAM-hit groups (flagA): the host's dispatch planning
//     waitB (21)   the PCIe groups are not planned yet (flagB)
//     waitCPU (23) the CPU's share is not in the mapped rows yet (flag): the CPU pool's run, then CUDA1 (peer) finish
//   draft_h / draft_g   drafter host ms (the draft call) / drafter GPU span.   commit_h / commit_g   commit host ms / GPU span
//   v2d / d2v   GPU idle verify->draft / draft->verify.   upkeep: round_begin.   between: the rest of the cycle on the host
//   (sampling, emit, the server's turn work) = cycle - run - commit_h - draft_h - upkeep
//   Host-side waits of the verifier, per window (sum over the layers):
//     w_reach  host waiting for the GPU to reach the layer's router (the doorbell): the GPU's critical path, host idle
//     w_pool   host from the doorbell to the layer's CPU result published = p_plan + p_act + p_jobs + p_run + p_peer + publish
//     v_host   host in the window's other host sections (PLE gather, ...)
//     p_plan p_act p_jobs   dispatch planning / activation quantizing / job build.  p_run   CPU pool run (the pool's wait_done)
//     p_peer   host waiting for CUDA1's experts (PeerExperts::finish), after the pool run
//     strag    CPU-pool straggler: per layer batch, last thread's last task end - the median thread's, summed
//     p_peer_busy  CUDA1's own busy span for its expert layers (timing events on its compute stream); CUDA1 idle in the
//              window = p_run + p_peer - p_peer_busy
//   cpu_layers (verify layers with any CPU job) layers (verify layers): the rest needed no CPU pool wait
//   cpu_exp (routed entries the CPU served) cpu_jobs (distinct experts it ran)  vram (CUDA0 resident entries)  peer (CUDA1 entries)
//   pcie (entries CUDA0 read over PCIe)  pcie_ex (distinct experts so read)
//
// --exp phase_log=2 adds, every 256 windows, one `PL` line per layer and one `PLN` line (means over the windows whose stamps and
// dispatch arrays are of one run; see pl_window).  The stamps are the layer's, in ns, taken from door = stage 17 (router end =
// the CPU pool's doorbell); times are us after the door:
//   PL l=<layer> n (windows) any (fraction with a CPU job) jobs cent peer vram (means of the layer's distinct CPU jobs, CPU
//      entries, peer entries, CUDA0 hits)  t20 (CUDA0's VRAM hits done)  t30 n30 (CUDA1's rows seen, stamp 30, over the n30
//      windows where it lies in [door, t24])  t24 (the combine ended: the CPU rows landed)  t24c / t24z (t24 over the windows with /
//      without a CPU job)  run (the dispatch's pool run + peer finish, over the windows with a CPU job)
//      lp0 lp1 lpc  windows the layer waited on CUDA0 / CUDA1 / the CPU: tail = t24 - max(t20, t30); CPU if the layer had a CPU
//      job and tail > 12 us, else CUDA1 if t30 > t20, else CUDA0
//   PLN b0..b8 = count:tail_us:run_us over all layers by their CPU job count (b8 = 8 or more); skip = windows left out
#include "basalt/core/diag.hpp"
#include "qfn_session.hpp"
#include <algorithm>
#include <cstdio>
#include <ctime>

namespace basalt::models::qwen4exp::serve {

namespace {
double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
}  // namespace

QfnEngine::PwSnap QfnEngine::pw_snap() const {
    PwSnap s;
    const basalt::core::Verifier* seen[16];
    int n_seen = 0;
    const auto add = [&](const basalt::core::Verifier* v) {   // both chains, no verifier twice (as window_parts does)
        for (int i = 0; i < n_seen; ++i)
            if (seen[i] == v) return false;
        if (n_seen == 16) return false;
        seen[n_seen++] = v;
        s.wait += v->ms_wait;
        s.pool += v->ms_pool;
        s.host += v->ms_host;
        return true;
    };
    for (const basalt::core::Verifier* v = &ver; v != nullptr && add(v); v = v->next_stage()) {}
    for (const basalt::core::Verifier* v = &ver_b; v != nullptr && add(v); v = v->next_stage()) {}
    const auto& d = drive.d;
    s.plan = d.ms_plan;
    s.actq = d.ms_actq;
    s.jobs = d.ms_jobs;
    s.mrun = d.ms_run;
    s.peerw = d.peer != nullptr ? d.peer->ms_wait : 0.0;
    s.peerb = d.peer != nullptr ? d.peer->ms_busy : 0.0;
    s.cpu_layers = d.cpu_layers;
    s.layers = d.layers;
    s.strag = d.pool != nullptr ? d.pool->ms_straggle : 0.0;
    s.cpu_jobs = d.multi_misses;
    s.cpu_ent = d.multi_entries;
    s.vram = d.cache_hits;
    s.peer = d.peer_entries;
    s.off = d.offload_entries;
    s.pcie_ex = d.pcie_experts;
    const basalt::core::DecodeGaps& dg = basalt::core::decode_gaps();
    s.v2d = dg.v2d / 1e6;
    s.d2v = dg.d2v / 1e6;
    s.dgpu = dg.draft_gpu / 1e6;
    s.cgpu = dg.hms[28];
    return s;
}

// The previous window's line is written, a record for this one opens.  Called after the previous window's commit settled.
void QfnEngine::pw_begin(bool solo, int slots, int rows) {
    if (!pw_on_) return;
    if (drive.d.peer != nullptr) drive.d.peer->timing_on = true;   // CUDA1's busy span (two events per launched layer)
    const Clock::time_point now = Clock::now();
    const PwSnap s1 = pw_snap();
    if (pw_.open) {
        pw_emit(now, s1);
    } else {   // nothing to write: drop the stage times of the runs before the first window
        for (basalt::core::Verifier* v = &ver; v != nullptr; v = v->next_stage()) (void) v->pw_take();
        for (basalt::core::Verifier* v = &ver_b; v != nullptr; v = v->next_stage()) (void) v->pw_take();
        pw_up_ = 0;
    }
    pw_ = PwRec{};
    pw_.open = true;
    pw_.solo = solo;
    pw_.slots = slots;
    pw_.rows = rows;
    pw_.t0 = now;
    pw_.s0 = s1;
}

void QfnEngine::pw_run_done() {
    if (pw_on_ && pw_.open) pw_.run = ms_between(pw_.t0, Clock::now());
}

void QfnEngine::pw_emit(Clock::time_point now, const PwSnap& s1) {
    const PwSnap& s0 = pw_.s0;
    const auto dd = [](double c, double p) { return c >= p ? c - p : c; };   // (the verifier's gap sums restart every 256 batch windows)
    const auto di = [](int64_t c, int64_t p) { return (long long) (c >= p ? c - p : c); };
    basalt::core::Verifier::PwStages st;
    if (pl_level_ < 0) pl_level_ = (int) basalt::core::exp_flag("phase_log", 0);
    const bool pl_on = pl_level_ >= 2;
    const std::vector<unsigned long long>* pl_src[16];
    int pl_n = 0;
    bool pl_bad = false;
    {
        const basalt::core::Verifier* seen[16];
        int n_seen = 0;
        const auto take = [&](basalt::core::Verifier* v) {
            for (int i = 0; i < n_seen; ++i)
                if (seen[i] == v) return false;
            if (n_seen == 16) return false;
            seen[n_seen++] = v;
            const basalt::core::Verifier::PwStages x = v->pw_take();
            if (pl_on && x.runs > 0) {   // a verifier that ran: its last run's stamps (a second run in the window overwrote the first's)
                if (x.runs == 1 && pl_n < 16) pl_src[pl_n++] = &v->prof_host();
                else pl_bad = true;
            }
            for (int k = 0; k < 2; ++k)
                for (int i = 0; i < basalt::core::Verifier::kProfPer; ++i) st.s[k][i] += x.s[k][i];
            st.gpu += x.gpu;
            st.runs += x.runs;
            return true;
        };
        for (basalt::core::Verifier* v = &ver; v != nullptr && take(v); v = v->next_stage()) {}
        for (basalt::core::Verifier* v = &ver_b; v != nullptr && take(v); v = v->next_stage()) {}
    }
    const double cycle = ms_between(pw_.t0, now), up = pw_up_;
    pw_up_ = 0;
    const double between = std::max(0.0, cycle - pw_.run - pw_.commit - pw_.draft - up);
    char b[1000];
    size_t n = 0;
    const auto room = [&] { return n + 24 < sizeof b; };
    const auto putd = [&](const char* k, double v) { if (room()) n += (size_t) std::snprintf(b + n, sizeof b - n, " %s=%.2f", k, v); };
    const auto puti = [&](const char* k, long long v) { if (room()) n += (size_t) std::snprintf(b + n, sizeof b - n, " %s=%lld", k, v); };
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    tm lt{};
    localtime_r(&ts.tv_sec, &lt);
    n += (size_t) std::snprintf(b, sizeof b, "PW t=%02d:%02d:%02d.%03d path=%s", lt.tm_hour, lt.tm_min, lt.tm_sec,
                                (int) (ts.tv_nsec / 1000000), pw_.solo ? "solo" : "batch");
    puti("slots", pw_.slots);
    puti("rows", pw_.rows);
    puti("kept", pw_.kept);
    puti("drafted", pw_.drafted);
    puti("accepted", pw_.accepted);
    putd("cycle", cycle);
    putd("run", pw_.run);
    putd("gpu", st.gpu / 1e6);
    putd("draft_h", pw_.draft);
    putd("draft_g", dd(s1.dgpu, s0.dgpu));
    putd("commit_h", pw_.commit);
    putd("commit_g", dd(s1.cgpu, s0.cgpu));
    putd("v2d", dd(s1.v2d, s0.v2d));
    putd("d2v", dd(s1.d2v, s0.d2v));
    putd("upkeep", up);
    putd("between", between);
    putd("w_reach", dd(s1.wait, s0.wait));
    putd("w_pool", dd(s1.pool, s0.pool));
    putd("v_host", dd(s1.host, s0.host));
    putd("p_plan", dd(s1.plan, s0.plan));
    putd("p_act", dd(s1.actq, s0.actq));
    putd("p_jobs", dd(s1.jobs, s0.jobs));
    const double peerw = dd(s1.peerw, s0.peerw);
    putd("p_run", std::max(0.0, dd(s1.mrun, s0.mrun) - peerw));   // the dispatch's run section holds the pool run and the peer's finish
    putd("p_peer", peerw);
    putd("p_peer_busy", dd(s1.peerb, s0.peerb));
    putd("strag", dd(s1.strag, s0.strag));
    puti("cpu_exp", di(s1.cpu_ent, s0.cpu_ent));
    puti("cpu_jobs", di(s1.cpu_jobs, s0.cpu_jobs));
    puti("vram", di(s1.vram, s0.vram));
    puti("peer", di(s1.peer, s0.peer));
    puti("pcie", std::max(0LL, di(s1.off, s0.off) - di(s1.peer, s0.peer)));   // (offload entries are PCIe or peer)
    puti("pcie_ex", di(s1.pcie_ex, s0.pcie_ex));
    puti("cpu_layers", di(s1.cpu_layers, s0.cpu_layers));
    puti("layers", di(s1.layers, s0.layers));
    char key[8];
    for (int k = 0; k < 2; ++k)
        for (int i = 1; i < basalt::core::Verifier::kProfPer; ++i) {
            const double v = st.s[k][i] / 1e6;
            if (v < 0.005) continue;
            if (k == 0 && i == 26) std::snprintf(key, sizeof key, "head");
            else std::snprintf(key, sizeof key, "%c%d", k == 0 ? 'g' : 'q', i);
            putd(key, v);
        }
    basalt::log::raw("%s\n", b);
    if (pl_on) pl_window(pl_src, pl_n, pl_bad);
}

// phase_log=2: join the window's stamps with the dispatch's per-layer arrays.  Called from pw_emit, i.e. when the NEXT window
// begins, so the last verify run(s) of the window just ended are the last ones that wrote either side: each verifier's
// prof_host() holds its last run's stamps (collect_profile runs after every run) and drive.d.lw_* hold the last dispatch of each
// layer.  They are of one run only if every layer was stamped by one verifier run and dispatched once: a verifier that ran twice,
// a layer stamped by two verifiers (the pair pipeline's two chains) or a different number of dispatch calls than stamped layers
// leaves the window out (pl_skip_).  A layer is joined only with stamps 17, 20 and 24 present and in order.
void QfnEngine::pl_window(const std::vector<unsigned long long>* const* src, int ns, bool bad) {
    constexpr int P = basalt::core::Verifier::kProfPer;
    const basalt::core::ExpertDispatch& d = drive.d;
    const int64_t calls = d.lw_calls - pl_calls_;
    pl_calls_ = d.lw_calls;
    uint8_t seen[256] = {};
    int64_t nst = 0;
    for (int s = 0; s < ns && !bad; ++s) {
        const auto& h = *src[s];
        const int64_t L = h.size() >= 8 ? (int64_t) (h.size() - 8) / P : 0;
        for (int64_t l = 0; l < L; ++l) {
            if (h[(size_t) (l * P + 17)] == 0) continue;
            if (l >= 256 || seen[l]) { bad = true; break; }
            seen[l] = 1;
            ++nst;
        }
    }
    if (bad || ns == 0 || nst != calls) {
        ++pl_skip_;
        return;
    }
    bool any_layer = false;
    for (int s = 0; s < ns; ++s) {
        const auto& h = *src[s];
        const int64_t L = h.size() >= 8 ? (int64_t) (h.size() - 8) / P : 0;
        for (int64_t l = 0; l < L && (size_t) l < d.lw_jobs.size(); ++l) {
            const auto at = [&](int i) { return h[(size_t) (l * P + i)]; };
            const unsigned long long door = at(17), e20 = at(20), e24 = at(24), e30 = at(30);
            if (door == 0 || e20 < door || e24 < e20) continue;   // (0 = not stamped; e20 < door covers e20 == 0)
            if ((size_t) l >= pl_layer_.size()) pl_layer_.resize((size_t) l + 1);
            PlLayer& a = pl_layer_[(size_t) l];
            const int jobs = d.lw_jobs[(size_t) l];
            const double run = (double) d.lw_run_us[(size_t) l];
            const bool v30 = e30 >= door && e30 <= e24;
            const double us20 = (double) (e20 - door) / 1e3, us24 = (double) (e24 - door) / 1e3;
            const double tail = (double) (e24 - (v30 && e30 > e20 ? e30 : e20)) / 1e3;
            ++a.n;
            a.jobs += jobs;
            a.cent += d.lw_cent[(size_t) l];
            a.peer += d.lw_peer[(size_t) l];
            a.vram += d.lw_vram[(size_t) l];
            a.t20 += us20;
            a.t24 += us24;
            if (jobs > 0) { ++a.any; a.run += run; a.t24c += us24; } else a.t24z += us24;
            if (v30) { a.t30 += (double) (e30 - door) / 1e3; ++a.n30; }
            if (jobs > 0 && tail > 12.0) ++a.lpc;
            else if (v30 && e30 > e20) ++a.lp1;
            else ++a.lp0;
            PlBucket& b = pl_hist_[std::min(jobs, 8)];
            ++b.n;
            b.tail += tail;
            b.run += run;
            any_layer = true;
        }
    }
    if (any_layer && ++pl_win_ >= 256) pl_flush();
}

void QfnEngine::pl_flush() {
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    tm lt{};
    localtime_r(&ts.tv_sec, &lt);
    char tb[40], b[480];
    std::snprintf(tb, sizeof tb, "t=%02d:%02d:%02d.%03d", lt.tm_hour, lt.tm_min, lt.tm_sec, (int) (ts.tv_nsec / 1000000));
    const auto mean = [](double s, int64_t n) { return n > 0 ? s / (double) n : 0.0; };
    for (size_t l = 0; l < pl_layer_.size(); ++l) {
        const PlLayer& a = pl_layer_[l];
        if (a.n == 0) continue;
        std::snprintf(b, sizeof b,
                      "PL %s l=%zu n=%lld any=%.3f jobs=%.2f cent=%.2f peer=%.2f vram=%.2f t20=%.1f t30=%.1f n30=%lld t24=%.1f "
                      "t24c=%.1f t24z=%.1f run=%.1f lp0=%lld lp1=%lld lpc=%lld",
                      tb, l, (long long) a.n, mean((double) a.any, a.n), mean((double) a.jobs, a.n), mean((double) a.cent, a.n),
                      mean((double) a.peer, a.n), mean((double) a.vram, a.n), mean(a.t20, a.n), mean(a.t30, a.n30), (long long) a.n30,
                      mean(a.t24, a.n), mean(a.t24c, a.any), mean(a.t24z, a.n - a.any), mean(a.run, a.any), (long long) a.lp0,
                      (long long) a.lp1, (long long) a.lpc);
        basalt::log::raw("%s\n", b);
    }
    size_t n = (size_t) std::snprintf(b, sizeof b, "PLN %s", tb);
    for (int i = 0; i < 9 && n + 48 < sizeof b; ++i)
        n += (size_t) std::snprintf(b + n, sizeof b - n, " b%d=%lld:%.1f:%.1f", i, (long long) pl_hist_[i].n,
                                    mean(pl_hist_[i].tail, pl_hist_[i].n), mean(pl_hist_[i].run, pl_hist_[i].n));
    std::snprintf(b + n, sizeof b - n, " skip=%lld", (long long) pl_skip_);
    basalt::log::raw("%s\n", b);
    pl_layer_.clear();
    for (PlBucket& h : pl_hist_) h = PlBucket{};
    pl_win_ = 0;
    pl_skip_ = 0;
}

}  // namespace basalt::models::qwen4exp::serve

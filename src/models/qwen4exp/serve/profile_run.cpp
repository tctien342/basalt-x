// src/models/qwen4exp/serve/profile_run.cpp - the Engine page's Profile: decode windows measured on request (window_profile.hpp).
// The stage stamps are part of the captured graphs, so a measurement drops the graphs at its start and its end (round_begin) and they
// capture again on their next use; between measurements the graphs hold no stamp.  Stamped windows run without the side-by-side
// branches (record_moe.cpp, record_layer.cpp), so they are a little slower than the others.
#include "session.hpp"
#include "basalt/ngram/ple_reader.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace basalt::models::qwen4exp::serve {

namespace {
using Wp = WindowProfile;
double us_of(Clock::time_point t) { return std::chrono::duration<double, std::micro>(t.time_since_epoch()).count(); }
}  // namespace

bool Engine::window_profile(int windows, std::string& json) {
    if (n_stages > 1) return false;
    if (windows > 0) profile_.start(windows, (int) g.n_layers);
    else if (windows == 0) profile_.stop();
    std::string kinds;
    for (int64_t l = 0; l < g.n_layers; ++l) kinds += basalt::core::is_qsa_layer(g, l) ? 'a' : 'g';
    json = profile_.json(kinds, profile_.wanted());
    return true;
}

// Stamps on or off, between two windows (round_begin).
bool Engine::profile_turn(std::string& e) {
    const bool on = profile_.wanted();
    if (on == stamping_) return true;
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) return true;   // a prompt's loan is out: the next round
    if (!kv_drain(e)) return false;
    stamping_ = on;
    for (basalt::core::Verifier* v : lora_verifiers()) {
        std::string why;
        if (v->stamp_windows(on, why)) continue;
        if (!on) { e = why; return false; }
        basalt::log::warn("basalt profile", "not started: %s", why.c_str());
        profile_.stop();   // the next round takes the stamps off again
        break;
    }
    ple_table.read_spans(on, nullptr);
    pw_on_ = on || pw_log_;
    pw_ = PwRec{};
    pw_up_ = 0;
    basalt::log::info("basalt profile", "%s, %d of %d windows", on ? "started" : "ended", profile_.done(), profile_.want());
    return true;
}

// The window that ended (`now`: the next one begins) as a record: the main card's stamps, the host's and the second card's on one clock.
void Engine::profile_window(Clock::time_point now) {
    const basalt::core::Verifier::WindowStamps* s = nullptr;
    for (basalt::core::Verifier* v : lora_verifiers())
        if (const auto* x = v->take_stamps(); x != nullptr) s = x;
    std::vector<std::pair<double, double>> reads;
    ple_table.read_spans(true, &reads);
    const uint64_t copies = q2_.started() ? q2_.stats().loaded : 0;
    const uint64_t copied = copies - std::exchange(profile_copies_, copies);
    if (s == nullptr) return;
    const double t0 = us_of(pw_.t0);
    const auto ms = [&](double us) { return (us - t0) / 1e3; };
    Wp::Window w;
    w.rows = pw_.rows;
    w.kept = pw_.kept;
    w.drafted = pw_.drafted;
    w.ms = ms(us_of(now));
    w.copies_mib = (double) copied * (double) q2_.copy_bytes() / 1048576.0;

    constexpr int kPer = basalt::core::Verifier::kProfPer;
    const int64_t L = g.n_layers;
    const unsigned long long first = s->gpu[0];
    const auto at = [&](int64_t l, int i) { const unsigned long long x = s->gpu[(size_t) (l * kPer + i)]; return x >= first ? x : 0ull; };
    // One clock: nothing sees a layer's doorbell before the main card has rung it (stamp 17), and the promptest one sees it at once.
    double host = std::numeric_limits<double>::infinity(), peer = -host;   // added to a card's ms
    for (int64_t l = 0; l < L; ++l) {
        const unsigned long long rung = at(l, 17);
        if (rung == 0) continue;
        if (s->host[(size_t) l].seen > 0) host = std::min(host, ms(s->host[(size_t) l].seen) - (double) (rung - first) / 1e6);
    }
    if (first == 0 || !std::isfinite(host)) return;
    const auto gpu = [&](unsigned long long x) { return (double) (x - first) / 1e6 + host; };
    const bool two = !s->peer.empty();
    unsigned long long p_first = 0;
    for (int64_t l = 0; two && l < L; ++l) {
        const unsigned long long seen = s->peer[(size_t) l * 8];
        if (seen == 0 || at(l, 17) == 0) continue;
        if (p_first == 0) p_first = seen;
        peer = std::max(peer, gpu(at(l, 17)) - ((double) seen - (double) p_first) / 1e6);
    }

    std::vector<Wp::Span> path;
    const auto put = [&](Wp::Stage st, int l, double a, double b) {
        if (b <= a) return;
        if (!path.empty() && path.back().stage == st && path.back().layer == l && std::fabs(path.back().to - a) < 1e-3) { path.back().to = (float) b; return; }
        path.push_back({Wp::kGpu0, st, (int16_t) l, (float) a, (float) b});
    };
    const double ple_end = s->ple_end > 0 ? ms(s->ple_end) : -1.0;
    for (int64_t l = 0; l < L; ++l) {
        double cpu_end = -1, peer_end = -1;
        if (const auto& h = s->host[(size_t) l]; h.experts > 0) {
            cpu_end = ms(h.done);
            w.spans.push_back({Wp::kCpu, Wp::kCpuExperts, (int16_t) l, (float) ms(h.seen), (float) cpu_end});
        }
        if (two) {
            const unsigned long long* p = &s->peer[(size_t) l * 8];
            if (p[1] != 0 && p[2] > p[1] && p[3] > p[2]) {
                const auto t = [&](unsigned long long x) { return ((double) x - (double) p_first) / 1e6 + peer; };
                peer_end = t(std::max(p[3], p[4]));
                w.spans.push_back({Wp::kGpu1, Wp::kExperts1, (int16_t) l, (float) t(p[2]), (float) peer_end});
            }
        }
        const auto wait = [&](double a, double b) {
            double rows = b;   // what the wait after it was for: the table's rows, which come behind layer 0's experts
            if (l == 0 && ple_end > std::max(cpu_end, peer_end)) rows = std::clamp(std::max(cpu_end, peer_end), a, b);
            put(Wp::kWait, (int) l, a, rows);
            put(Wp::kNgramWait, (int) l, rows, b);
            (peer_end > cpu_end ? w.wait_gpu1 : w.wait_cpu) += rows - a;
        };
        unsigned long long prev = at(l, 0);
        for (int i = 1; i <= 24; ++i) {
            const unsigned long long x = at(l, i);
            if (x == 0 || x < prev) continue;
            const double a = gpu(prev), b = gpu(x);
            if (i <= 16) put(Wp::kMixer, (int) l, a, b);
            else if (i == 17) put(Wp::kRouter, (int) l, a, b);
            else if (i == 18) put(Wp::kShared, (int) l, a, b);
            else if (i == 19 || i == 21 || i == 23) wait(a, b);
            else if (const unsigned long long seen = at(l, 30); i == 24 && seen > prev && seen < x) {   // the combine polls for the others' rows first
                wait(a, gpu(seen));
                put(Wp::kExperts0, (int) l, gpu(seen), b);
            } else put(Wp::kExperts0, (int) l, a, b);
            prev = x;
        }
    }
    if (at(L, 0) != 0 && at(L, 1) > at(L, 0)) put(Wp::kHead, -1, gpu(at(L, 0)), gpu(at(L, 1)));
    for (const PwRec::Host& h : pw_.host) put(h.stage, -1, ms(us_of(h.from)), ms(us_of(h.to)));
    std::stable_sort(path.begin(), path.end(), [](const Wp::Span& a, const Wp::Span& b) { return a.from < b.from; });

    // Every ms of the window has one stage: what no stamp covers is `other` while the window runs and `between` after it.
    double cursor = 0, between = 0;
    const auto add = [&](Wp::Stage st, int l, double a, double b) {
        if (b > a) w.spans.push_back({st == Wp::kUpkeep || st == Wp::kBetween ? Wp::kCpu : Wp::kGpu0, st, (int16_t) l, (float) a, (float) b});
    };
    const auto fill = [&](double to) {
        const double run = std::clamp(pw_.run, cursor, std::max(cursor, to));
        add(Wp::kOther, -1, cursor, run);
        add(Wp::kBetween, -1, run, to);
        between += std::max(0.0, to - run);
        cursor = std::max(cursor, to);
    };
    for (const Wp::Span& p : path) {
        const double a = std::max<double>(p.from, cursor), b = std::min<double>(p.to, w.ms);
        if (b <= a) continue;
        fill(a);
        add(p.stage, p.layer, a, b);
        cursor = b;
    }
    fill(w.ms);

    std::sort(reads.begin(), reads.end());
    double open = -1, end = -1;
    const auto close = [&] { if (end > open) w.spans.push_back({Wp::kSsd, Wp::kNgram, -1, (float) open, (float) end}); };
    for (const auto& [from, to] : reads) {
        const double a = std::max(0.0, ms(from)), b = std::min(w.ms, ms(to));
        if (b <= a) continue;
        ++w.reads;
        if (a > end) { close(); open = a; }
        end = std::max(end, b);
    }
    close();
    w.mib = w.reads * basalt::ngram::PAGE / 1048576.0;
    profile_.add(std::move(w), between);
}

}  // namespace basalt::models::qwen4exp::serve

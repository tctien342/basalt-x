// src/models/mistral5/phase.cpp - the phase recorder (phase.hpp): the event pools, the graphs' spans by tag, the window's sums and its
// M5PH line.
#include "models/mistral5/phase.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include "basalt/models/mistral5/kvtier_kernels.hpp"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(BASALT_NVTX) && BASALT_NVTX
#include <nvtx3/nvToolsExt.h>
#define M5_PHASE_NVTX 1
#else
#define M5_PHASE_NVTX 0
#endif

namespace basalt::models::mistral5::phase {
namespace {

using Clock = std::chrono::steady_clock;

constexpr const char* kNames[] = {
#define M5_PHASE_NAME(e, s) s,
    M5_PHASE_IDS(M5_PHASE_NAME)
#undef M5_PHASE_NAME
};
static_assert(sizeof(kNames) / sizeof(kNames[0]) == (size_t) kIds, "one name per id");

constexpr int kMaxDev = 8;
constexpr int kPoolFirst = 2048, kPoolMore = 256;

struct Pair {
    cudaEvent_t a = nullptr, b = nullptr;
    int dev = 0;
    Id id = Id::none;
};

struct Open {   // a GPU span's begin, by pool index
    cudaEvent_t a = nullptr;
    int dev = 0;
    bool captured = false;
    bool used = false;
};

struct Tag {   // a captured graph's spans
    unsigned long long capture = 0;   // the capture (cudaStreamGetCaptureInfo id) that recorded them
    std::vector<Pair> pairs;
};

struct Sum {
    int n = 0;
    double ms = 0, max = 0;
    void add(double v) {
        ++n;
        ms += v;
        max = std::max(max, v);
    }
};

struct State {
    std::mutex mu;
    std::vector<cudaEvent_t> pool[kMaxDev];
    std::vector<Open> open;
    std::vector<int> open_free;
    std::vector<Pair> plain;                     // recorded outside a capture, not read yet
    std::unordered_map<uint64_t, Tag> tags;      // captured spans by graph tag
    std::vector<uint64_t> ran;                   // the tags this window ran
    Sum sums[kIds];
    int64_t counts[kIds] = {};
    bool counted[kIds] = {};
    int64_t gauges[kIds] = {};
    bool gauged[kIds] = {};
    std::unordered_map<const void*, TierStats> tier_last;
    // the window
    bool in_window = false;
    Kind kind = Kind::dw;
    int slot = -1;
    int64_t pos = 0;
    Clock::time_point t0{}, last_end{};
    bool has_last_end = false;
    cudaEvent_t e0 = nullptr;
    int e0_dev = 0;
    cudaEvent_t floor = nullptr;   // the last window's end: a graph span recorded after it is this window's (a drafter run between windows)
    int floor_dev = 0;
    uint64_t seq = 0;
};

State& S() {
    static State* s = new State;   // never destroyed: windows may end during the engine's exit
    return *s;
}

void (*g_sink)(const char*) = nullptr;
bool g_forced = false;
thread_local uint64_t t_tag = 0;

int stream_dev(cudaStream_t st) {
    int dev = 0;
#if CUDART_VERSION >= 12080
    if (st && cudaStreamGetDevice(st, &dev) == cudaSuccess) return dev;
    cudaGetLastError();
#endif
    cudaGetDevice(&dev);
    return dev;
}

// an event of device `dev` from the pool (new ones only outside a capture: creating one there is not allowed on every driver)
cudaEvent_t take(State& s, int dev, bool capturing) {
    if (dev < 0 || dev >= kMaxDev) return nullptr;
    std::vector<cudaEvent_t>& p = s.pool[dev];
    if (p.empty() && !capturing) {
        int cur = 0;
        cudaGetDevice(&cur);
        if (cur != dev) cudaSetDevice(dev);
        static bool first[kMaxDev] = {};
        const int n = first[dev] ? kPoolMore : kPoolFirst;
        first[dev] = true;
        for (int i = 0; i < n; ++i) {
            cudaEvent_t e = nullptr;
            if (cudaEventCreate(&e) != cudaSuccess) {
                cudaGetLastError();
                break;
            }
            p.push_back(e);
        }
        if (cur != dev) cudaSetDevice(cur);
    }
    if (p.empty()) return nullptr;
    cudaEvent_t e = p.back();
    p.pop_back();
    return e;
}

void give(State& s, int dev, cudaEvent_t e) {
    if (e && dev >= 0 && dev < kMaxDev) s.pool[dev].push_back(e);
}

bool capturing(cudaStream_t st, unsigned long long* id = nullptr) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    unsigned long long cid = 0;
    if (cudaStreamGetCaptureInfo(st, &cs, &cid) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (id) *id = cid;
    return cs == cudaStreamCaptureStatusActive;
}

bool record(cudaEvent_t e, cudaStream_t st, bool cap) {
    if (cudaEventRecordWithFlags(e, st, cap ? cudaEventRecordExternal : cudaEventRecordDefault) == cudaSuccess) return true;
    cudaGetLastError();
    return false;
}

// ms between two recorded events, or < 0 when either was not recorded (the error is cleared: the caller checked that no other is pending)
double between(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0;
    if (cudaEventElapsedTime(&ms, a, b) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return ms;
}

void reset_window(State& s) {
    for (Sum& x : s.sums) x = Sum{};
    std::fill(std::begin(s.counts), std::end(s.counts), 0);
    std::fill(std::begin(s.counted), std::end(s.counted), false);
    std::fill(std::begin(s.gauged), std::end(s.gauged), false);
    s.ran.clear();
}

void put(std::string& o, const char* fmt, ...) BASALT_PRINTF_FORMAT(2, 3);
void put(std::string& o, const char* fmt, ...) {
    char b[256];
    va_list ap;
    va_start(ap, fmt);
    const int n = std::vsnprintf(b, sizeof b, fmt, ap);
    va_end(ap);
    if (n > 0) o.append(b, (size_t) std::min<int>(n, (int) sizeof b - 1));
}

}  // namespace

const char* name(Id id) { return (int) id < kIds ? kNames[(int) id] : "none"; }
const char* kind_name(Kind k) { return k == Kind::dw ? "dw" : k == Kind::pf ? "pf" : "mtp"; }

void set_sink(void (*sink)(const char*)) { g_sink = sink; }
void force_on_for_test() { g_forced = true; }
bool forced() { return g_forced; }

namespace detail {

int read_mode() {
    const auto env1 = [](const char* n) {
        const char* v = std::getenv(n);
        return v && v[0] == '1';
    };
    const bool rec = g_forced || env1("MISTRAL5_PHASE") || core::exp_flag("phase_log") != 0.0;
    const bool nvtx = M5_PHASE_NVTX && (rec || env1("MISTRAL5_PHASE_NVTX"));
    if (rec && !g_forced)
        basalt::log::info("basalt mistral5", "phase recorder on: one M5PH line per window (event spans change timing: not for A/B)");
    return (rec ? 1 : 0) | (nvtx ? 2 : 0);
}

void begin(Id id, cudaStream_t st, int& slot, Clock::time_point& t0) {
#if M5_PHASE_NVTX
    if (mode() & 2) nvtxRangePushA(name(id));
#endif
    slot = Scope::kNvtx;
    if (!on()) return;
    if (!st) {
        slot = Scope::kHost;
        t0 = Clock::now();
        return;
    }
    State& s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    const bool cap = capturing(st);
    const int dev = stream_dev(st);
    cudaEvent_t a = take(s, dev, cap);
    if (!a || !record(a, st, cap)) {
        if (a) give(s, dev, a);
        s.counts[(int) Id::ph_dropped] += 1, s.counted[(int) Id::ph_dropped] = true;
        return;
    }
    int k;
    if (!s.open_free.empty()) {
        k = s.open_free.back();
        s.open_free.pop_back();
    } else {
        k = (int) s.open.size();
        s.open.push_back({});
    }
    s.open[(size_t) k] = Open{a, dev, cap, true};
    slot = k;
}

void end(Id id, cudaStream_t st, int slot, Clock::time_point t0) {
#if M5_PHASE_NVTX
    if (mode() & 2) nvtxRangePop();
#endif
    if (slot == Scope::kNvtx) return;
    if (slot == Scope::kHost) {
        host_ms(id, std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        return;
    }
    State& s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    Open o = s.open[(size_t) slot];
    s.open[(size_t) slot].used = false;
    s.open_free.push_back(slot);
    unsigned long long cid = 0;
    const bool cap = capturing(st, &cid);
    cudaEvent_t b = cap == o.captured ? take(s, o.dev, cap) : nullptr;   // (a span that crosses a capture's edge is dropped)
    if (!b || !record(b, st, cap)) {
        if (b) give(s, o.dev, b);
        if (!o.captured) give(s, o.dev, o.a);   // (a captured begin is the graph's node now: leaked with it)
        s.counts[(int) Id::ph_dropped] += 1, s.counted[(int) Id::ph_dropped] = true;
        return;
    }
    const Pair p{o.a, b, o.dev, id};
    if (!cap) {
        s.plain.push_back(p);
        return;
    }
    if (t_tag == 0) {   // a capture nobody tagged: its spans could never be matched to a launch
        s.counts[(int) Id::ph_dropped] += 1, s.counted[(int) Id::ph_dropped] = true;
        return;
    }
    Tag& t = s.tags[t_tag];
    if (t.capture != cid) {   // a new capture under the tag: the old graph's spans are its nodes (left to it)
        t.capture = cid;
        t.pairs.clear();
    }
    t.pairs.push_back(p);
}

}  // namespace detail

void count(Id id, int64_t n) {
    if ((int) id >= kIds) return;
    State& s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    s.counts[(int) id] += n;
    s.counted[(int) id] = true;
}

void gauge(Id id, int64_t v) {
    if ((int) id >= kIds) return;
    State& s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    s.gauges[(int) id] = v;
    s.gauged[(int) id] = true;
}

void host_ms(Id id, double ms) {
    if ((int) id >= kIds) return;
    State& s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    s.sums[(int) id].add(ms);
}

void graph_tag(uint64_t tag) {
    t_tag = tag;
    State& s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    if (std::find(s.ran.begin(), s.ran.end(), tag) == s.ran.end()) s.ran.push_back(tag);
}

void window_begin(Kind k, cudaStream_t st, int slot, int64_t pos) {
    State& s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    if (s.in_window) {   // the last one never ended (an error return): its sums are dropped, its spans not read
        for (const Pair& p : s.plain) give(s, p.dev, p.a), give(s, p.dev, p.b);
        s.plain.clear();
        if (s.e0) give(s, s.e0_dev, s.e0);
        s.e0 = nullptr;
        reset_window(s);
        s.counts[(int) Id::ph_dropped] += 1, s.counted[(int) Id::ph_dropped] = true;
    }
    s.in_window = true;
    s.kind = k, s.slot = slot, s.pos = pos;
    s.t0 = Clock::now();
    if (k == Kind::dw && s.has_last_end) s.sums[(int) Id::dw_host_gap].add(std::chrono::duration<double, std::milli>(s.t0 - s.last_end).count());
    s.e0 = nullptr;
    if (st && !capturing(st)) {
        s.e0_dev = stream_dev(st);
        s.e0 = take(s, s.e0_dev, false);
        if (s.e0 && !record(s.e0, st, false)) {
            give(s, s.e0_dev, s.e0);
            s.e0 = nullptr;
        }
    }
}

void window_end(cudaStream_t st, int rows, int segs) {
    State& s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    if (!s.in_window) return;
    s.in_window = false;
    const Clock::time_point t1 = Clock::now();
    double gpu_ms = -1;
    // an engine error not yet read stays for the engine: the spans are not read (their calls would clear it)
    const bool clean = !st || cudaPeekAtLastError() == cudaSuccess;
    cudaEvent_t e1 = nullptr;
    if (st && clean && s.e0) {
        e1 = take(s, s.e0_dev, false);
        if (e1 && record(e1, st, false) && cudaEventSynchronize(e1) == cudaSuccess) gpu_ms = between(s.e0, e1);
        cudaGetLastError();
    }
    if (clean) {
        for (const Pair& p : s.plain) {
            cudaEventSynchronize(p.b);
            const double ms = between(p.a, p.b);
            if (ms >= 0) s.sums[(int) p.id].add(ms);
        }
        // a graph's span counts when recorded after the last window's end (else after this one's start): a capture that has not
        // run yet, or a graph launched in an earlier window, is skipped
        const cudaEvent_t ref = s.floor && s.floor_dev == s.e0_dev ? s.floor : s.e0;
        for (const uint64_t tag : s.ran) {
            auto it = s.tags.find(tag);
            if (it == s.tags.end() || !ref) continue;
            for (const Pair& p : it->second.pairs) {
                if (p.dev != s.e0_dev) continue;
                cudaEventSynchronize(p.b);
                cudaGetLastError();
                if (between(ref, p.a) < 0) continue;
                const double ms = between(p.a, p.b);
                if (ms >= 0) s.sums[(int) p.id].add(ms);
            }
        }
    }
    for (const Pair& p : s.plain) give(s, p.dev, p.a), give(s, p.dev, p.b);
    s.plain.clear();
    if (s.e0) give(s, s.e0_dev, s.e0);
    if (e1 && gpu_ms >= 0) {   // the next window's floor
        if (s.floor) give(s, s.floor_dev, s.floor);
        s.floor = e1, s.floor_dev = s.e0_dev;
    } else if (e1) {
        give(s, s.e0_dev, e1);
    }
    s.e0 = nullptr;

    std::string o;
    o.reserve(2048);
    const long long unix_ms = (long long) std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::system_clock::now().time_since_epoch())
                                  .count();
    put(o, "M5PH {\"v\":1,\"k\":\"%s\",\"seq\":%llu,\"t\":%lld,\"slot\":%d,\"rows\":%d,\"segs\":%d,\"pos\":%lld,\"wall_ms\":%.3f,\"gpu_ms\":%.3f",
        kind_name(s.kind), (unsigned long long) s.seq++, unix_ms, s.slot, rows, segs, (long long) s.pos,
        std::chrono::duration<double, std::milli>(t1 - s.t0).count(), gpu_ms);
    if (!clean) o += ",\"unread\":1";
    o += ",\"ph\":{";
    bool first = true;
    for (int i = 0; i < kIds; ++i) {
        const Sum& x = s.sums[i];
        if (x.n == 0) continue;
        put(o, "%s\"%s\":[%d,%.4f,%.4f]", first ? "" : ",", kNames[i], x.n, x.ms, x.max);
        first = false;
    }
    o += "},\"c\":{";
    first = true;
    for (int i = 0; i < kIds; ++i) {
        if (!s.counted[i]) continue;
        put(o, "%s\"%s\":%lld", first ? "" : ",", kNames[i], (long long) s.counts[i]);
        first = false;
    }
    o += "},\"g\":{";
    first = true;
    for (int i = 0; i < kIds; ++i) {
        if (!s.gauged[i]) continue;
        put(o, "%s\"%s\":%lld", first ? "" : ",", kNames[i], (long long) s.gauges[i]);
        first = false;
    }
    o += "}}\n";
    if (g_sink) g_sink(o.c_str());
    else basalt::log::raw_text(o);
    reset_window(s);
    s.last_end = Clock::now();
    s.has_last_end = true;
}

void tier_counters(const void* stats_dev, uint64_t row_bytes) {
    if (!stats_dev) return;
    TierStats now{};
    if (cudaMemcpy(&now, stats_dev, sizeof now, cudaMemcpyDeviceToHost) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    State& s = S();
    std::lock_guard<std::mutex> lk(s.mu);
    TierStats& last = s.tier_last[stats_dev];
    if (now.calls < last.calls) last = TierStats{};   // the stats were cleared
    const auto add = [&](Id id, unsigned long long v) {
        s.counts[(int) id] += (int64_t) v;
        s.counted[(int) id] = true;
    };
    add(Id::kv_calls, now.calls - last.calls);
    add(Id::kv_hits_sink, now.sink_hits - last.sink_hits);
    add(Id::kv_hits_ring, now.ring_hits - last.ring_hits);
    add(Id::kv_hits_lru, now.lru_hits - last.lru_hits);
    add(Id::kv_miss, now.miss_entries - last.miss_entries);
    add(Id::dw_kvt_fetch, now.fetched_rows - last.fetched_rows);
    add(Id::kv_bytes_pcie, (now.fetched_rows - last.fetched_rows) * row_bytes);
    if (now.errors != last.errors) add(Id::kv_errors, now.errors - last.errors);
    last = now;
}

}  // namespace basalt::models::mistral5::phase

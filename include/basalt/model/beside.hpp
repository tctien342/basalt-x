// include/basalt/model/beside.hpp - a prompt read beside decode windows: the serving thread and the chunk's worker thread
// share these (session_request_read.cpp read_beside, a model's paced prefill_chunk).
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>

namespace basalt::model {

/// Set while the serving thread runs a round's short serial work (each session's drafts and their reads): a prompt chunk
/// reading beside (on another thread) launches no further layers until it clears, so those small launches find the card
/// free instead of queueing behind the chunk's long blocks. The chunk's bits do not change: the same launches, later.
inline std::atomic<bool>& beside_yield() {
    static std::atomic<bool> yield{false};
    return yield;
}

/// The step budget of a prompt read beside decode windows, in prompt tokens: each step serves every running request's
/// decode rows first, drafts included, then prompt tokens up to the model's step (`ModelSession::beside_step_tokens`,
/// by default kStepTokens). A positive floor keeps concurrent reads making bounded progress even when a wide decode
/// batch equals or exceeds `step`.
constexpr int64_t kStepTokens = 2048;
inline int64_t step_tokens(int rows, int64_t step) {
    if (step <= 0) return 0;
    const int64_t used = rows > 0 ? (int64_t) rows : 0;
    const int64_t floor = std::max<int64_t>(1, step / 4);
    return step - used > floor ? step - used : floor;
}

/// Prefix depth at which global attention KV scans add 1x the base layer-projection cost to a paced slice, and the
/// maximum depth multiplier applied to extreme contexts.
constexpr int64_t kDepthCostScale = 65536;
constexpr int64_t kMaxDepthMultiplier = 16;

/// Effective prompt-token cost of a paced slice covering `slice_layers` of `total_layers` for `rows` chunk tokens
/// starting at KV position `pos`. Scales linearly with `pos` above 0 so deep-context KV scans spend more of the step
/// budget per slice and yield to concurrent decode windows more frequently.
inline int64_t beside_slice_cost(int rows, int slice_layers, int total_layers, int64_t pos = 0) {
    if (rows <= 0 || slice_layers <= 0 || total_layers <= 0) return 0;
    const int64_t n = std::min<int64_t>(slice_layers, total_layers);
    const int64_t base = ((int64_t) rows * n + total_layers - 1) / total_layers;
    if (pos <= 0) return base;
    const int64_t max_pos = kDepthCostScale * (kMaxDepthMultiplier - 1);
    const int64_t depth = std::min<int64_t>(pos, max_pos);
    return (base * (kDepthCostScale + depth) + kDepthCostScale - 1) / kDepthCostScale;
}

/// Bounds on the serving thread's wait between decode rounds while a prompt chunk runs beside them: decode waits at
/// most 2x its baseline round duration, clamped to [kMinWaitUs, kMaxWaitUs], even while token credit remains.
constexpr int64_t kMinWaitUs = 20000;
constexpr int64_t kMaxWaitUs = 80000;

inline int64_t beside_initial_credit(int64_t share, bool window_ready) { return window_ready ? 0 : share; }

inline int64_t beside_credit_cap(int64_t share, int64_t need) {
    const int64_t s = share > 0 ? share : 0;
    const int64_t carry = std::max<int64_t>(need > 0 ? need : 0, s / 4);
    return s + carry;
}

inline int64_t beside_refill(int64_t cur, int64_t share, int64_t need) {
    if (share <= 0) return cur;
    const int64_t cap = beside_credit_cap(share, need);
    if (cur >= cap) return cap;
    return cur > cap - share ? cap : cur + share;
}

inline int64_t beside_wait_budget_us(int64_t baseline_round_us) {
    if (baseline_round_us <= 0) return kMaxWaitUs;
    const int64_t target = baseline_round_us > kMaxWaitUs / 2 ? kMaxWaitUs : baseline_round_us * 2;
    return std::clamp(target, kMinWaitUs, kMaxWaitUs);
}

inline int64_t beside_update_round_us(int64_t baseline_us, int64_t sample_us) {
    if (sample_us <= 0) return baseline_us;
    if (baseline_us <= 0) return sample_us;
    if (sample_us < baseline_us) return (baseline_us + sample_us) / 2;
    return baseline_us + (sample_us - baseline_us) / 8;
}

inline bool beside_should_run_round(int64_t credit, int64_t share, int64_t need, int64_t waited_us,
                                    int64_t wait_budget_us) {
    if (need > 0 && credit < need) return true;
    if (credit <= share / 4) return true;
    return wait_budget_us > 0 && waited_us >= wait_budget_us;
}

inline std::atomic<int64_t>& beside_credit() {
    static std::atomic<int64_t> credit{0};
    return credit;
}
/// Non-zero while the concurrent prompt chunk is blocked waiting for at least this many tokens of credit.
inline std::atomic<int64_t>& beside_need() {
    static std::atomic<int64_t> need{0};
    return need;
}
/// Set while no decode window can run beside the chunk (all slots done, stopped, or failed): the chunk drains unpaced.
inline std::atomic<bool>& beside_unpaced() {
    static std::atomic<bool> unpaced{false};
    return unpaced;
}

/// Refills the step credit after a decode round, capped so unused budget never accumulates across rounds while still
/// allowing heavy slices (`need > share`) to accumulate enough credit to advance.
inline int64_t beside_grant(int64_t share) {
    auto& credit = beside_credit();
    const int64_t need = beside_need().load(std::memory_order_acquire);
    int64_t cur = credit.load(std::memory_order_acquire);
    int64_t next = 0;
    do {
        next = beside_refill(cur, share, need);
    } while (!credit.compare_exchange_weak(cur, next, std::memory_order_acq_rel, std::memory_order_acquire));
    return next;
}

/// A slice of a chunk read beside decode windows: waits while a round's short work runs (beside_yield) or the step's credit
/// holds less than `cost` prompt tokens (beside_need set to `cost` meanwhile), then spends them.
inline void beside_take(int64_t cost) {
    if (cost <= 0) return;
    auto& yield = beside_yield();
    auto& unpaced = beside_unpaced();
    auto& credit = beside_credit();
    auto& need = beside_need();
    for (;;) {
        if (unpaced.load(std::memory_order_acquire)) {
            need.store(0, std::memory_order_release);
            return;
        }
        if (yield.load(std::memory_order_acquire)) {
            need.store(0, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
            continue;
        }
        int64_t cur = credit.load(std::memory_order_acquire);
        if (cur >= cost) {
            if (credit.compare_exchange_weak(cur, cur - cost, std::memory_order_acq_rel, std::memory_order_acquire)) {
                need.store(0, std::memory_order_release);
                return;
            }
            continue;
        }
        need.store(cost, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

// ---- An unpaced chunk beside the windows (qwen4exp `--exp ovl_beside=1`).
// The serving thread holds beside_mutex() for each window; the chunk's worker holds it while it touches engine state the
// windows also touch (its read's set-up and end, the drafter rows after each chunk) and lets go of it only while the
// prompt path's layers run on the card (BesideRelease), so the windows' kernels run beside the chunk's.  The chunk spends
// no credit (beside_free): the serving thread runs the next window as soon as one is ready and the lock is free.

/// The lock between the serving thread's windows and a beside chunk's engine work.
inline std::mutex& beside_mutex() {
    static std::mutex mu;
    return mu;
}
/// A window of the serving thread while a chunk is on its worker: always under the lock.  Whether the chunk is unpaced
/// (beside_free) is only known once its worker has started, so the first window can come before that; without the lock it
/// ran beside the read's set-up.  A chunk that never takes the lock leaves it free.
template <class Window>
bool beside_window(Window&& window) {
    const std::lock_guard<std::mutex> lk(beside_mutex());
    return window();
}
/// Set by a model's chunk that reads unpaced beside the windows (cleared by read_beside at the end).
inline std::atomic<bool>& beside_free() {
    static std::atomic<bool> f{false};
    return f;
}
/// Set while read_beside runs a chunk on its worker: the rounds take no step that moves experts or VRAM (swaps,
/// residency landing, cache regrow, slot lending), which the chunk's layers read without the lock.
inline std::atomic<bool>& beside_reading() {
    static std::atomic<bool> r{false};
    return r;
}
/// Set by the serving thread once no slot decodes any more while an unpaced chunk reads (none can start before the read ends):
/// the chunk keeps the lock from its next layer on and reads as it would alone.
inline std::atomic<bool>& beside_alone() {
    static std::atomic<bool> a{false};
    return a;
}
/// Set by the worker while it waits for beside_mutex(): the serving thread lets it in before its next window.
inline std::atomic<bool>& beside_want() {
    static std::atomic<bool> w{false};
    return w;
}
/// This thread is a beside chunk's worker / holds beside_mutex() now.
inline bool& beside_worker() {
    thread_local bool w = false;
    return w;
}
inline bool& beside_held() {
    thread_local bool h = false;
    return h;
}
/// The worker's hook, called right after it takes the lock (true) and right before it lets go (false).
inline std::function<void(bool)>& beside_hook() {
    thread_local std::function<void(bool)> h;
    return h;
}
inline void beside_lock() {
    beside_want().store(true, std::memory_order_release);
    beside_mutex().lock();
    beside_want().store(false, std::memory_order_release);
    beside_held() = true;
    if (beside_hook()) beside_hook()(true);
}
inline void beside_unlock() {
    if (beside_hook()) beside_hook()(false);
    beside_held() = false;
    beside_mutex().unlock();
}
/// On the worker, while it holds the lock: lets go of it for the scope (the windows run), takes it again at the end.
struct BesideRelease {
    const bool did = beside_worker() && beside_held();
    BesideRelease() { if (did) beside_unlock(); }
    ~BesideRelease() { if (did) beside_lock(); }
    BesideRelease(const BesideRelease&) = delete;
    BesideRelease& operator=(const BesideRelease&) = delete;
};
// ---- A short chunk that takes turns with the windows instead (qwen4exp SET prompt-turn-ms).  Its worker keeps the lock over
// its layers too, so it has the CPU pool and the links to itself, and gives way for one window every beside_turn_ms().

/// On the worker: how long its layers run between two windows; 0 lets the windows run beside them.
inline double& beside_turn_ms() {
    thread_local double ms = 0;
    return ms;
}
/// Counted by the serving thread while an unpaced chunk reads: once a window, or once a look with none ready.
inline std::atomic<int64_t>& beside_turns() {
    static std::atomic<int64_t> n{0};
    return n;
}
/// On the worker, while it holds the lock: lets go of it until one window has run (or none was ready).
inline void beside_turn() {
    if (!beside_worker() || !beside_held()) return;
    const int64_t n = beside_turns().load(std::memory_order_acquire);
    beside_unlock();
    while (beside_turns().load(std::memory_order_acquire) == n) std::this_thread::sleep_for(std::chrono::microseconds(20));
    beside_lock();
}
/// On the worker, while it does not hold the lock: takes it for the scope.
struct BesideHold {
    const bool did = beside_worker() && !beside_held();
    BesideHold() { if (did) beside_lock(); }
    ~BesideHold() { if (did) beside_unlock(); }
    BesideHold(const BesideHold&) = delete;
    BesideHold& operator=(const BesideHold&) = delete;
};

}  // namespace basalt::model

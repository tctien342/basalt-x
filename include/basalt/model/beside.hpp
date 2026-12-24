// include/basalt/model/beside.hpp - a prompt read beside decode windows: the serving thread and the chunk's worker thread
// share these (session_engine.cpp read_beside, a model's paced prefill_chunk).
#pragma once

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

/// The step budget of a prompt read beside decode windows, in prompt tokens: vLLM's chunked-prefill policy (each step
/// serves every running request's rows first, drafts included, then prompt tokens up to max_num_batched_tokens, 2048 on a
/// card of this class). After each round of `rows` rows the chunk may read step_tokens(rows) prompt tokens, then the next
/// round runs, so no decoder waits longer than one step. A chunk reading beside spends a slice of its layers' share of its
/// rows from the credit and waits while it is spent.
constexpr int64_t kStepTokens = 2048;
inline int64_t step_tokens(int rows) { return kStepTokens > rows ? kStepTokens - rows : 0; }
inline std::atomic<int64_t>& beside_credit() {
    static std::atomic<int64_t> credit{0};
    return credit;
}
/// Set by the chunk while it waits for credit: the serving thread then runs the next step's round.
inline std::atomic<bool>& beside_waiting() {
    static std::atomic<bool> waiting{false};
    return waiting;
}

/// A slice of a chunk read beside decode windows: waits while a round's short work runs (beside_yield) or the step's credit
/// holds less than `cost` prompt tokens (beside_waiting set meanwhile), then spends them.
inline void beside_take(int64_t cost) {
    while (beside_yield().load(std::memory_order_acquire) || beside_credit().load(std::memory_order_acquire) < cost) {
        beside_waiting().store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
    beside_waiting().store(false, std::memory_order_release);
    beside_credit().fetch_sub(cost, std::memory_order_acq_rel);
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

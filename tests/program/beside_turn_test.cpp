// tests/program/beside_turn_test.cpp - a prompt read that takes turns with the decode windows (model/beside.hpp beside_turn):
// a turn lets a window run when one is ready, does not wait for one when none is, holds the lock again at its end, and is
// nothing for a thread that is no beside worker.  A read beside the windows takes the lock at its next layer once nothing decodes
// any more (beside_alone) and keeps it.  A window that comes before the read has said it is unpaced waits for its set-up.
#include "basalt/model/beside.hpp"

#include <algorithm>
#include <cstdio>
#include <optional>

using namespace basalt::model;

int main() {
    int fails = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) { std::printf("FAIL %s\n", what); ++fails; }
    };
    beside_turn();   // not a worker: returns at once
    std::atomic<bool> ready{true}, done{false};
    int windows = 0, layers = 0;   // both only touched under the lock
    int least = 1 << 30;
    bool held = true;
    std::thread worker([&] {
        beside_worker() = true;
        beside_lock();
        for (int i = 0; i < 400; ++i) {
            if (i == 200) ready.store(false);
            ++layers;
            const int before = windows;
            beside_turn();
            held = held && beside_held();
            if (i < 200) least = std::min(least, windows - before);
        }
        beside_unlock();
        done.store(true);
    });
    while (!done.load()) {   // the serving thread's loop (session_request_read.cpp read_beside)
        if (ready.load() && !beside_want().load()) {
            beside_window([&] { ++windows; return true; });
            beside_turns().fetch_add(1);
        } else {
            if (!ready.load()) beside_turns().fetch_add(1);
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
    worker.join();
    check(layers == 400, "every layer ran");
    check(least >= 1, "a turn with a window ready ran one");
    check(held, "the lock is held after a turn");
    // the layers run without the lock until the serving thread says that nothing decodes any more
    std::atomic<int> layer{0};
    bool free_before = true, kept = true;
    beside_alone().store(false);
    std::thread reader([&] {
        beside_worker() = true;
        beside_lock();
        {
            std::optional<BesideRelease> release;
            release.emplace();
            for (int l = 0; l < 40; ++l) {
                if (release && beside_alone().load()) release.reset();
                (release ? free_before : kept) &= release ? !beside_held() : beside_held();
                ++layer;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        kept = kept && beside_held();
        beside_unlock();
    });
    while (layer.load() < 10) std::this_thread::sleep_for(std::chrono::microseconds(50));
    { const std::lock_guard<std::mutex> lk(beside_mutex()); check(layer.load() < 40, "a window ran beside the layers"); }
    beside_alone().store(true);
    const int at = layer.load();
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    { const std::lock_guard<std::mutex> lk(beside_mutex()); check(at < 40 && layer.load() == 40, "the lock stayed with the read to its end"); }
    reader.join();
    check(free_before && kept, "without the lock before, with it after");
    // the read's set-up is under way and beside_free() not seen yet: the window waits for the set-up's end
    std::atomic<bool> setting_up{false};
    beside_free().store(false);
    std::thread setup([&] {
        beside_worker() = true;
        beside_lock();
        setting_up.store(true);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        setting_up.store(false);
        beside_unlock();
    });
    while (!setting_up.load()) std::this_thread::yield();
    check(beside_window([&] { return !setting_up.load(); }), "no window beside a read's set-up");
    setup.join();
    std::printf("beside_turn_test: %d windows in 200 turns, %d failures\n", windows, fails);
    return fails != 0;
}

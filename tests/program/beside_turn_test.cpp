// tests/program/beside_turn_test.cpp - a prompt read that takes turns with the decode windows (model/beside.hpp beside_turn):
// a turn lets a window run when one is ready, does not wait for one when none is, holds the lock again at its end, and is
// nothing for a thread that is no beside worker.
#include "basalt/model/beside.hpp"

#include <algorithm>
#include <cstdio>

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
            const std::lock_guard<std::mutex> lk(beside_mutex());
            ++windows;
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
    std::printf("beside_turn_test: %d windows in 200 turns, %d failures\n", windows, fails);
    return fails != 0;
}

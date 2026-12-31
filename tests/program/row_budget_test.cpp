// tests/program/row_budget_test.cpp - the limit of the requests marked aside=1 while others run (row_budget.hpp), with a made-up
// clock, alone and under the loops that run windows beside a prompt read (header-only, CPU).
#include "program/serve/prompt_window.hpp"
#include "program/serve/row_budget.hpp"

#include <chrono>
#include <cstdio>
#include <deque>
#include <string>
#include <vector>

namespace {
using basalt::program::serve::RowBudget;
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}
bool near(double a, double b, double part) { return a >= b * (1 - part) && a <= b * (1 + part); }

struct Slot {
    bool active = true, aside = false, stop = false, held = false, swapped = false, rests = false;
    int produced = 100, max_new = 1000;
    bool sits_out() const { return held || rests; }
};
struct Machine {   // rounds of 30 ms for one slot and 15 ms for each more; every slot writes 3 tokens a round
    std::vector<Slot> slots;
    RowBudget budget;
    double now = 0;
    std::vector<double> ran, wrote;
    std::vector<int> order;     // the marked slot of each round that had one
    int most = 0, empty = 0;    // most marked slots in one round; rounds in which nothing ran
    bool reads = false;
    explicit Machine(std::vector<Slot> s) : slots(std::move(s)), ran(slots.size()), wrote(slots.size()) {}
    void turn() { budget.turn(slots, reads, now, [](int) { return true; }); }
    bool on() { turn(); for (const Slot& s : slots) if (s.active && !s.sits_out()) return true; return false; }
    bool round() {
        turn();
        std::vector<int> act;
        for (int b = 0; b < (int) slots.size(); ++b) if (slots[(size_t) b].active && !slots[(size_t) b].sits_out()) act.push_back(b);
        if (act.empty()) { ++empty; return true; }
        const double ms = 15 + 15.0 * (double) act.size();
        now += ms;
        int marked = 0;
        for (const int b : act) {
            ran[(size_t) b] += ms / (double) act.size();
            wrote[(size_t) b] += 3;
            if (!slots[(size_t) b].aside) continue;
            ++marked;
            order.push_back(b);
            budget.window(ms / (double) act.size(), 3);
        }
        most = std::max(most, marked);
        return true;
    }
    void run(double ms) { for (const double end = now + ms; now < end;) round(); }
};
const Slot kPlain{}, kAside{true, true};
}  // namespace

int run_row_budget_test() {
    failures = 0;
    {
        Machine m({kPlain, kAside, kAside, kAside});
        m.budget.set_share(10);
        m.run(60000);
        check(near(m.ran[1] + m.ran[2] + m.ran[3], 6000, 0.03), "10 %: three marked slots together get a tenth of the time");
        check(m.most == 1 && m.empty == 0, "one marked slot a round, and no round without a window");
        bool in_turn = m.order.size() > 9;
        for (size_t i = 0; i < m.order.size(); ++i) in_turn = in_turn && m.order[i] == 1 + (int) (i % 3);
        check(in_turn, "they join in turn");
        const double before = m.ran[1] + m.ran[2] + m.ran[3];
        m.budget.set_share(25);
        m.run(60000);
        check(near(m.ran[1] + m.ran[2] + m.ran[3] - before, 15000, 0.03), "a new share holds from then on");
        m.budget.set_tokens(10);
        check(m.budget.share() == 0 && m.budget.tokens() == 10, "one limit at a time");
        const double wrote = m.wrote[1] + m.wrote[2] + m.wrote[3];
        m.run(60000);
        check(near(m.wrote[1] + m.wrote[2] + m.wrote[3] - wrote, 600, 0.03), "10 tokens a second");
        m.budget.read(5000);
        m.order.clear();
        m.run(1000);
        check(!m.order.empty(), "with a limit in tokens a prompt's read costs nothing");
        m.budget.set_tokens(0);
        m.round();
        check(m.budget.share() == 0 && m.most == 3, "no limit: all run");
    }
    {
        Machine m({kPlain, kAside});
        m.budget.set_share(10);
        m.run(1000);
        m.budget.read(5000);
        m.order.clear();
        m.run(45000);
        check(m.order.empty(), "a read of 5 s is paid back for 50 s");
        m.run(7000);
        check(!m.order.empty(), "... and then the slot goes on");
        m.budget.read(5000);
        m.budget.set_share(20);
        m.order.clear();
        m.run(20000);
        check(m.order.empty(), "a changed share keeps what is owed");
        m.budget.set_share(0);      // as the server does it: off, both lines, and later the other limit
        m.budget.set_tokens(0);
        m.budget.set_tokens(10);
        const double wrote = m.wrote[1];
        m.run(10000);
        check(near(m.wrote[1] - wrote, 100, 0.05), "time owed is no debt of tokens once the limit was off");
        m.budget.set_share(10);
        m.now += 600000;
        m.order.clear();
        m.run(300);
        check(m.order.size() <= 2, "a long pause saves up no more than 100 ms' worth");
    }
    {
        Machine m({kPlain, kAside, kAside});
        m.budget.set_share(10);
        m.budget.read(5000);
        m.run(1000);
        m.slots[0].active = false;
        m.most = 0;
        m.run(1000);
        check(m.most == 2 && !m.budget.applies(), "nothing else runs: every marked slot runs in every round");
        m.slots[0] = Slot{true, false, false, true};
        m.round();
        check(!m.slots[1].rests && !m.slots[2].rests, "a held request beside them is none that runs");
        m.slots[0] = Slot{true, false, false, false, true};
        m.round();
        check(!m.slots[1].rests && !m.slots[2].rests, "nor is one swapped out for room");
        m.slots[0] = kPlain;
        m.budget.turn(m.slots, false, m.now, [](int b) { return b != 0; });
        check(!m.slots[1].rests && !m.slots[2].rests, "nor one that waits for room");
    }
    {   // an unmarked prompt read with marked slots only
        Machine m({kAside, kAside});
        m.budget.set_share(50);
        m.run(500);
        m.now += 1000;
        m.reads = true;
        check(!m.on() && m.slots[0].rests && m.slots[1].rests, "they rest while it is read, whatever is saved up");
        m.now += 1000;
        check(!m.on(), "... to its end");
        m.budget.set_share(0);
        check(!m.on(), "... also when the limit is taken off meanwhile");
        m.reads = false;
        check(m.on() && !m.slots[0].rests && !m.slots[1].rests && !m.budget.applies(), "and go on after it");
        m.reads = true;
        check(m.on(), "with no limit they run beside a read");
        m.budget.set_share(50);
        check(!m.on(), "a limit set during a read stops them");
    }
    {   // the loops that run windows beside a read never run an empty round
        Machine m({kPlain, kAside, kAside});
        m.budget.set_share(10);
        m.reads = true;
        std::deque<std::string> lines;
        const auto ready = [&] { return m.on() && basalt::program::serve::prompt_read_queue(lines, m.slots); };
        const auto since = std::chrono::steady_clock::now() - std::chrono::milliseconds(4);
        int rounds = 0;
        check(basalt::program::serve::prompt_decode_windows(since, ready, [&] { ++rounds; return m.round(); }) && rounds > 0 && m.empty == 0,
              "windows beside a read: the other request's, none empty");
        m.slots[0].active = false;
        rounds = 0;
        check(basalt::program::serve::prompt_decode_windows(since, ready, [&] { ++rounds; return m.round(); }) && rounds == 0,
              "it ended: no window beside the read, and no loop without one");
        m.slots[0].active = true;
        m.slots[1].produced = 0;
        m.budget.read(100000);
        (void) m.on();
        check(basalt::program::serve::prompt_first_windows(m.slots, [] { return false; }, ready, [&] { ++rounds; return m.round(); }) && rounds == 0,
              "a read does not wait for the first tokens of a marked slot that rests");
    }
    {   // no limit, or nothing marked
        Machine m({kPlain, kPlain});
        m.budget.set_share(10);
        m.run(1000);
        check(!m.slots[0].rests && !m.slots[1].rests && m.ran[0] == m.ran[1] && m.order.empty(), "unmarked slots never rest");
        Machine free({kPlain, kAside});
        free.run(1000);
        check(!free.slots[1].rests && free.ran[0] == free.ran[1], "without a limit a marked slot runs as any other");
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}

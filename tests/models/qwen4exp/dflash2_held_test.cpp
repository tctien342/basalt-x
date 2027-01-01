// tests/models/qwen4exp/dflash2_held_test.cpp - Dflash2Held beside a ring of tags: whatever a slot goes through (windows with
// rejected rows, drafts, long prompt reads, rewinds, restores, forks), a draft reads only cells that hold its own conversation's
// positions, and a conversation that stays in its slot keeps a full window (host only).
#include "basalt/models/qwen4exp/decode/dflash2_held.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using basalt::core::Dflash2Held;

namespace {

constexpr int64_t kWindow = 2048, kCap = kWindow + 64;
constexpr int kBlock = 8, kTapRows = 2048;
int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

struct Slot {
    std::vector<int64_t> cell = std::vector<int64_t>((size_t) kCap, -1);   // the tag of the row a cell holds
    std::vector<int64_t> text;                                              // the conversation: a tag a position
    Dflash2Held held;
    static inline int64_t next = 0;

    void put(int64_t pos, int64_t tag) { cell[(size_t) (pos % kCap)] = tag; }
    int64_t end() const { return (int64_t) text.size(); }
    void window(int rows, int kept, bool early) {   // early: committed before the host knows what it keeps
        const int64_t p = end();
        for (int i = 0; i < rows; ++i) {
            const int64_t tag = next++;
            put(p + i, tag);
            if (i < kept) text.push_back(tag);
        }
        held.commit(p, early ? rows : kept, rows, kCap);
    }
    void read(int64_t n) {   // a prompt chunk: its last rows are committed
        held.rewind(end());
        const int64_t p = end(), nt = std::min<int64_t>(n, kTapRows);
        for (int64_t i = 0; i < n; ++i) text.push_back(next++);
        for (int64_t q = p + n - nt; q < p + n; ++q) put(q, text[(size_t) q]);
        held.commit(p + n - nt, nt, nt, kCap);
    }
    void gap(int64_t n) { held.rewind(end()); for (int64_t i = 0; i < n; ++i) text.push_back(next++); }   // rows another card read, no taps
    int64_t stale(int64_t floor) const {   // cells a draft at the end would read that are not the conversation's
        int64_t bad = 0;
        for (int64_t q = std::max<int64_t>({0, floor, end() - kWindow}); q < end(); ++q) bad += cell[(size_t) (q % kCap)] != text[(size_t) q];
        return bad;
    }
    int64_t draft() {
        const int64_t bad = stale(held.floor(end()));
        for (int i = 0; i < kBlock; ++i) put(end() + i, next++);
        held.wrote(end() + kBlock, kCap);
        return bad;
    }
    int64_t reads() const { return end() - std::max(held.floor(end()), std::max<int64_t>(0, end() - kWindow)); }
};

void restored_chat() {
    Slot s;
    s.read(5000);
    std::vector<int64_t> other;   // a saved chat of 3000 tokens comes into the slot without rings
    for (int i = 0; i < 3000; ++i) other.push_back(Slot::next++);
    s.text = other;
    check(s.stale(0) > 0, "a floor of 0 after a restore reads the chat before it");
    s.held.reset(3000);
    check(s.draft() == 0 && s.reads() == 0, "a restored chat starts with no rows");
    s.window(8, 5, true);
    check(s.draft() == 0 && s.reads() == 5, "then drafts from the rows committed since");
    s.read(200);
    check(s.draft() == 0 && s.reads() == 205, "a short new message joins them");
}

void decided() {   // a decision in the slot of a chat: its rows leave no taps, but for the window of its last one
    Slot s;
    s.read(3000);
    s.text.resize(1200);   // it shares the chat's first 1200 positions
    s.gap(400);
    check(s.reads() == 0 && s.stale(0) > 0, "a decision's read leaves the ring without its rows, and no draft may read there");
    s.window(1, 1, true);
    s.text.resize(1300);   // the slot goes back to the decision's mark, and a chat goes on from there
    s.read(50);
    check(s.draft() == 0 && s.reads() == 50, "a chat that goes on from a decision's mark drafts from its own rows alone");
}

void same_slot() {
    Slot s;
    s.read(6000);
    check(s.reads() == kWindow, "a prompt longer than the window fills it");
    for (int i = 0; i < 50; ++i) { s.draft(); s.window(8, 1 + i % 8, i % 2); }
    s.read(300);   // the next turn
    check(s.draft() == 0 && s.reads() == kWindow, "the next turn of a chat still in its slot keeps the whole window");
    s.text.resize(s.text.size() - 1000);
    s.read(1);
    check(s.draft() == 0 && s.reads() > 1000, "a rewind keeps the rows below it that were not overwritten");
    s.text.resize(s.text.size() - 1000);
    s.gap(500);
    s.read(100);
    check(s.draft() == 0 && s.reads() == 100, "rows read without taps end the run");
}

void random_walk() {
    std::mt19937 rng(7);
    auto r = [&](int n) { return (int) (rng() % (unsigned) n); };
    Slot s[3];
    int64_t bad = 0, short_runs = 0, steps = 0;
    for (int k = 0; k < 60000; ++k) {
        Slot& a = s[r(3)];
        switch (r(40)) {
            case 0: a.text.clear(); a.held.reset(0); a.read(1 + r(6000)); break;
            case 1: a.read(1 + r(r(2) ? 50 : 5000)); break;
            case 2: if (a.end() > 10) { a.text.resize((size_t) (a.end() - 1 - r((int) std::min<int64_t>(a.end() - 1, 4000)))); a.read(1 + r(3000)); } break;
            case 3: {   // restored: another conversation's text, none of its rows
                a.text.clear();
                const int n = 1 + r(5000);
                for (int i = 0; i < n; ++i) a.text.push_back(Slot::next++);
                a.held.reset(n);
                break;
            }
            case 4: {   // forked from another slot below a position of it, with its rings
                Slot& d = s[r(3)];
                if (&d == &a || d.end() < 2) break;
                const int64_t n = 1 + r((int) d.end() - 1);
                a.cell = d.cell;
                a.held = d.held;
                if (n > a.held.hi) a.held.reset(n);
                else a.held.rewind(n);
                a.text.assign(d.text.begin(), d.text.begin() + n);
                break;
            }
            case 5: a.gap(1 + r(3000)); a.read(1 + r(3000)); break;
            default: {
                const int rows = 1 + r(kBlock);
                a.window(rows, 1 + r(rows), r(2));
            }
        }
        bad += a.draft();
        ++steps;
        short_runs += a.reads() < std::min(kWindow, a.end());
    }
    check(bad == 0, "60000 random steps: no draft reads a cell of another text");
    check(short_runs < steps, "and not every run is short");
}

}  // namespace

int main() {
    restored_chat();
    decided();
    same_slot();
    random_walk();
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}

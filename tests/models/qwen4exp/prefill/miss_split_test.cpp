// miss_split_test - the split of a short chunk's missed experts between the CPU and the cards' links (prefill/miss_split.hpp).
#include "models/qwen4exp/prefill/miss_split.hpp"

#include <algorithm>
#include <cstdio>

using basalt::prefill::MissedExpert;
using basalt::prefill::split_misses;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++fails; }
}

// the rule before copies existed, kept here: without copies the split must be the same to the expert
static basalt::prefill::MissSplit plain_split(std::vector<MissedExpert> misses, double link_cost, bool peer_link, int64_t peer_rows) {
    std::sort(misses.begin(), misses.end(), [](const MissedExpert& a, const MissedExpert& b) { return a.rows != b.rows ? a.rows < b.rows : a.expert < b.expert; });
    const double each = peer_link ? link_cost / 2 : link_cost;
    double cpu = 0, link = each * (double) misses.size();
    basalt::prefill::MissSplit out;
    std::vector<MissedExpert> rest;
    bool more = true;
    for (const MissedExpert& x : misses) {
        const double cost = 4.0 * ((x.rows + 7) / 8) + x.rows;
        if (more && x.cpu && x.rows <= basalt::prefill::kMissCpuRows) {
            more = cpu + cost <= link - each;
            if (more) { cpu += cost; link -= each; out.cpu.push_back(x.expert); continue; }
        }
        rest.push_back(x);
    }
    if (!peer_link) return out;
    std::erase_if(rest, [](const MissedExpert& x) { return !x.peer; });
    for (size_t i = 0; i < rest.size() / 2 && rest[i].rows <= peer_rows; ++i) { peer_rows -= rest[i].rows; out.peer.push_back(rest[i].expert); }
    return out;
}

static void with_copies() {
    uint32_t seed = 1;
    const auto next = [&](uint32_t n) { seed = seed * 1664525u + 1013904223u; return (int32_t) ((seed >> 8) % n); };
    for (int round = 0; round < 2000; ++round) {
        std::vector<MissedExpert> m;
        const int n = next(300);
        for (int32_t e = 0; e < n; ++e) m.push_back({1 + next(1 + next(90)), e, next(10) != 0, next(9) != 0});
        const bool two = next(2) != 0;
        const int64_t room = next(4) == 0 ? next(400) : 1 << 20;
        const double cost = 20 + 10 * next(8);
        const auto want = plain_split(m, cost, two, room), got = split_misses(m, cost, two, room);
        if (want.cpu != got.cpu || want.peer != got.peer) { check(false, "without copies the split is what it was"); return; }

        for (MissedExpert& x : m)
            if (next(100) < 85) { x.copy = true; x.link = next(5) != 0 ? 0.6 : 1.0; }   // (1.0: not page-locked, the link carries the pack's expert)
        const auto c = split_misses(m, cost, two, room);
        double cpu = 0, link = 0, per = two ? cost / 2 : cost;
        std::vector<int> seen((size_t) n, 0);
        for (const MissedExpert& x : m) link += per * x.link;
        for (int32_t e : c.cpu) { const auto& x = m[(size_t) e]; ++seen[(size_t) e]; cpu += basalt::prefill::miss_cpu_cost(x.rows, x.copy); link -= per * x.link; check(x.cpu && x.rows <= basalt::prefill::kMissCpuRows, "copies: the CPU takes only what it may"); }
        int64_t rows = 0;
        double over = 0, rest = 0;
        for (int32_t e : c.peer) { ++seen[(size_t) e]; rows += m[(size_t) e].rows; over += m[(size_t) e].link; check(m[(size_t) e].peer, "copies: the second card takes only what it can read"); }
        for (const MissedExpert& x : m) { check(seen[(size_t) x.expert] <= 1, "copies: an expert has one owner"); if (x.peer && !std::count(c.cpu.begin(), c.cpu.end(), x.expert)) rest += x.link; }
        check(c.cpu.empty() || cpu <= link + 1e-6, "copies: the CPU ends no later than the links");
        check(over <= rest / 2 + 1e-6 && rows <= room, "copies: the second card carries at most half, and what it has room for");
        if (fails) return;
    }
    // a copy of few rows goes to the CPU before a pack expert of as few, and copies let the CPU take more
    std::vector<MissedExpert> m;
    for (int32_t e = 0; e < 40; ++e) m.push_back({8, e, true, true});
    const size_t before = split_misses(m, 60, true, 1 << 20).cpu.size();
    for (int32_t e = 20; e < 40; ++e) m[(size_t) e].copy = true;
    const auto s = split_misses(m, 60, true, 1 << 20);
    check(s.cpu.size() > before, "the CPU takes more with copies");
    check(!s.cpu.empty() && s.cpu[0] >= 20, "... and those first");
}

int main() {
    with_copies();
    std::vector<MissedExpert> m;
    for (int32_t e = 0; e < 100; ++e) m.push_back({1 + (e * 37) % 60, e, e % 10 != 0, e % 7 != 0});
    const auto rows = [&](int32_t e) { return m[(size_t) e].rows; };

    const auto a = split_misses(m, 40, true, 1 << 20);
    std::vector<int> seen(100, 0);
    int32_t cpu_most = 0;
    for (int32_t e : a.cpu) {
        ++seen[(size_t) e];
        cpu_most = std::max(cpu_most, rows(e));
        check(m[(size_t) e].cpu && rows(e) <= basalt::prefill::kMissCpuRows, "the CPU takes only what it may");
    }
    for (int32_t e : a.peer) {
        ++seen[(size_t) e];
        check(m[(size_t) e].peer, "the second card takes only what it can read");
    }
    for (int s : seen) check(s <= 1, "an expert has one owner");
    check(!a.cpu.empty() && !a.peer.empty(), "both take a part");
    for (const auto& x : m)
        if (x.cpu && x.rows < cpu_most) check(seen[(size_t) x.expert] == 1, "the CPU has the fewest rows");
    double cpu = 0;
    for (int32_t e : a.cpu) cpu += 4.0 * ((rows(e) + 7) / 8) + rows(e);
    check(cpu <= 20.0 * (double) (100 - a.cpu.size()), "the CPU ends no later than the links");

    auto shuffled = m;
    std::reverse(shuffled.begin(), shuffled.end());
    const auto b = split_misses(shuffled, 40, true, 1 << 20);
    check(a.cpu == b.cpu && a.peer == b.peer, "the split does not follow the order");

    check(split_misses(m, 40, false, 1 << 20).peer.empty(), "no second link, no second card");
    check(split_misses(m, 40, false, 0).cpu.size() > a.cpu.size(), "one link leaves the CPU more");
    int64_t taken = 0;
    const auto room = split_misses(m, 40, true, 50);
    for (int32_t e : room.peer) taken += rows(e);
    check(taken <= 50, "the second card's room holds");
    check(split_misses({}, 40, true, 10).cpu.empty(), "nothing missed");
    check(split_misses({{1, 5, true, true}}, 40, true, 10).cpu.empty(), "a single miss goes over the main link");
    std::printf(fails ? "%d failed\n" : "miss_split_test: ok\n", fails);
    return fails != 0;
}

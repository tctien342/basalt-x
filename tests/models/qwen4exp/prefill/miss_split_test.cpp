// miss_split_test - the split of a short chunk's missed experts between the CPU and the cards' links (prefill/miss_split.hpp).
#include "models/qwen4exp/prefill/miss_split.hpp"

#include <cstdio>

using basalt::prefill::MissedExpert;
using basalt::prefill::split_misses;

static int fails = 0;
static void check(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++fails; }
}

int main() {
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

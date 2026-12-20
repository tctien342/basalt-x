// tests/models/qwen4exp/xlora_cache_test.cpp - the routed-expert LoRA's VRAM slice cache decisions (kernels/xlora_cache.hpp): promotion by
// count, free slots first, LRU eviction of slots not hit in the span, bounded moves per plan, hit / miss accounting (host only).
#include "kernels/xlora_cache.hpp"

#include <cstdio>
#include <vector>

using namespace basalt::kernels;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

int main() {
    XlCache c;
    c.reset(10, 3);
    std::vector<uint32_t> n(10, 0);
    check(c.plan(n.data(), 8).empty() && c.used() == 0, "no hits: no moves");
    n[2] = 5; n[7] = 9; n[4] = 1; n[9] = 9;
    auto m = c.plan(n.data(), 8);
    check(m.size() == 3 && m[0].slice == 7 && m[1].slice == 9 && m[2].slice == 2 && m[0].evict == -1, "three slots: the hottest three, ties by index, free slots first");
    check(c.used() == 3 && c.slot_of(7) == 0 && c.slot_of(9) == 1 && c.slot_of(2) == 2 && c.slot_of(4) == -1, "the slots are taken");
    check(c.misses == 24 && c.hits == 0 && c.promotions == 3, "24 flagged entries were misses (5 + 9 + 1 + 9), 3 promotions");
    // span 2: slice 4 hot, 7 and 9 still hit, 2 idle -> 2 is the LRU victim
    std::fill(n.begin(), n.end(), 0);
    n[4] = 20; n[7] = 3; n[9] = 1;
    m = c.plan(n.data(), 8);
    check(m.size() == 1 && m[0].slice == 4 && m[0].slot == 2 && m[0].evict == 2, "an idle slice is evicted for the hot one");
    check(c.slot_of(2) == -1 && c.slot_of(4) == 2 && c.hits == 4 && c.evictions == 1, "state and accounting follow");
    // span 3: every cached slice hit, a new one hot: nothing is evicted
    std::fill(n.begin(), n.end(), 0);
    n[4] = 1; n[7] = 1; n[9] = 1; n[5] = 50;
    m = c.plan(n.data(), 8);
    check(m.empty() && c.slot_of(5) == -1, "when every slot was hit in the span, nothing is evicted");
    // span 4: only 4 hit; two uncached hot ones: victims are the older of 7 / 9 (both last hit in span 3 -> lower slot first), max_n 1
    std::fill(n.begin(), n.end(), 0);
    n[4] = 1; n[5] = 50; n[3] = 40;
    m = c.plan(n.data(), 1);
    check(m.size() == 1 && m[0].slice == 5 && m[0].slot == 0 && m[0].evict == 7, "max_n bounds the moves; the oldest slot (ties: lower) is the victim");
    c.reset(10, 0);
    n[1] = 3;
    check(c.plan(n.data(), 8).empty(), "no slots: everything is a miss, no moves");
    std::printf("%s\n", failures == 0 ? "all passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}

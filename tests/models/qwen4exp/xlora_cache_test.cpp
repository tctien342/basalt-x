// tests/models/qwen4exp/xlora_cache_test.cpp - the routed-expert LoRA's VRAM slice cache decisions (kernels/xlora_cache.hpp): heat with decay,
// free slots filled in one round, replacement of the coldest slot only past a margin and within a cap, heat kept across an unload, hit / miss
// accounting (host only).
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
    // the heat decays by half per plan
    std::fill(n.begin(), n.end(), 0);
    c.plan(n.data(), 8);
    check(c.heat(7) == 4 && c.heat(2) == 2 && c.heat(4) == 0, "heat halves each plan (9 -> 4, 5 -> 2, 1 -> 0)");

    // a cold cache fills in one round whatever max_replace says
    XlCache f;
    f.reset(100, 60);
    std::vector<uint32_t> k(100, 0);
    for (int i = 0; i < 50; ++i) k[(size_t) i] = 1 + (uint32_t) i;
    m = f.plan(k.data(), 1);
    check(m.size() == 50 && f.used() == 50 && m[0].slice == 49, "free slots: every hit slice in one round (max_replace 1 does not cap it), hottest first");

    // replacement: full cache, slices 0..3 cached with heat 100/50/20/10
    XlCache r;
    r.reset(10, 4);
    std::vector<uint32_t> z(10, 0);
    z[0] = 100; z[1] = 50; z[2] = 20; z[3] = 10;
    r.plan(z.data(), 8);
    std::fill(z.begin(), z.end(), 0);
    z[0] = 100; z[1] = 50; z[2] = 20; z[3] = 10;   // (keeps them warm: heat 150 / 75 / 30 / 15)
    z[5] = 16;                                      // a candidate at 16 against the coldest victim 15: inside the margin
    check(r.plan(z.data(), 8).empty() && r.slot_of(5) == -1, "a candidate only a little hotter than the coldest slot does not replace it");
    std::fill(z.begin(), z.end(), 0);
    z[0] = 100; z[1] = 50; z[2] = 20; z[3] = 10; z[5] = 60; z[6] = 40;   // 5 -> 60 + 8 = 68 vs the victim 3 (heat 15 / 2 + 10 = 17); 6 -> 40 vs the next victim
    m = r.plan(z.data(), 1);
    check(m.size() == 1 && m[0].slice == 5 && m[0].evict == 3 && r.slot_of(3) == -1, "past the margin the coldest slot is replaced; max_replace bounds the replacements");
    std::fill(z.begin(), z.end(), 0);
    z[0] = 100; z[1] = 50; z[2] = 20; z[5] = 30; z[6] = 40;
    m = r.plan(z.data(), 8);
    check(m.size() == 1 && m[0].slice == 6 && m[0].evict == 2, "the next replacement takes the next coldest victim, and stops when the margin is not met");
    // no thrash: two slices of equal heat never swap
    XlCache t;
    t.reset(4, 1);
    std::vector<uint32_t> q(4, 0);
    q[0] = 10;
    t.plan(q.data(), 8);
    int swaps = 0;
    for (int round = 0; round < 20; ++round) {
        q.assign(4, 0);
        q[0] = 10; q[1] = 10;
        swaps += (int) t.plan(q.data(), 8).size();
    }
    check(swaps == 0 && t.slot_of(0) == 0, "two equally hot slices do not swap (no thrash)");

    // heat across an unload: a reload preloads the hottest slices without any hit
    XlCache h;
    h.reset(10, 2);
    std::vector<uint32_t> w(10, 0);
    w[3] = 30; w[8] = 90; w[1] = 5;
    h.plan(w.data(), 8);
    h.unload();
    check(h.n_slots() == 0 && h.used() == 0 && h.slot_of(8) == -1, "unloaded: no slots");
    h.reset(10, 2);
    check(h.wants_fill(), "reloaded with heat: wants a fill");
    std::fill(w.begin(), w.end(), 0);
    m = h.plan(w.data(), 8);
    check(m.size() == 2 && m[0].slice == 8 && m[1].slice == 3 && !h.wants_fill(), "the reload preloads the hottest slices (8, then 3)");
    h.reset(7, 2);
    check(!h.wants_fill() && h.heat(3) == 0, "a different slice count forgets the heat");
    // the pool's size: grow adds free slots, shrink drops the slices of the slots above
    XlCache g;
    g.reset(10, 2);
    std::vector<uint32_t> u(10, 0);
    u[1] = 9; u[2] = 8; u[3] = 7;
    g.plan(u.data(), 8);
    check(g.used() == 2 && g.slot_of(3) == -1, "2 slots: the hottest two");
    g.grow(4);
    std::fill(u.begin(), u.end(), 0);
    m = g.plan(u.data(), 8);
    check(g.n_slots() == 4 && m.size() == 1 && m[0].slice == 3 && m[0].slot == 2 && m[0].evict == -1, "grown: the new slots are free and the heat fills them");
    const std::vector<int> dropped = g.shrink(3);
    check(g.n_slots() == 3 && dropped.size() == 0 && g.slot_of(3) == 2, "shrunk to 3: the empty slot goes");
    const std::vector<int> d2 = g.shrink(2);
    check(g.n_slots() == 2 && d2.size() == 1 && d2[0] == 3 && g.slot_of(3) == -1 && g.slot_of(1) == 0 && g.heat(3) > 0, "shrunk to 2: the slice of the last slot is dropped, its heat stays");
    check(xl_sz_slots(2097152, 104960, 100) == 19 && xl_sz_slots(2097152, 104960, 5) == 5 && xl_sz_slots(100, 104960, 5) == 0, "slots of a pool: whole slots, at most the cache's");
    check(xl_sz_min_granules(100, 2097152) == 8 && xl_sz_min_granules(3, 2097152) == 3 && xl_sz_min_granules(100, 6291456) == 3, "minimum pool: 16 MiB in granules, never above the maximum");
    check(xl_sz_grow(8, 128, 100, 8) == 92 && xl_sz_grow(8, 20, 100, 8) == 12 && xl_sz_grow(8, 20, 8, 8) == 0 && xl_sz_grow(20, 20, 100, 0) == 0, "growth: up to the maximum, from the free granules above the reserve");
    check(xl_sz_shrink(20, 8, 5) == 5 && xl_sz_shrink(20, 8, 50) == 12 && xl_sz_shrink(8, 8, 3) == 0, "shrink: what is needed, down to the minimum");
    c.reset(10, 0);
    n[1] = 3;
    check(c.plan(n.data(), 8).empty(), "no slots: everything is a miss, no moves");
    std::printf("%s\n", failures == 0 ? "all passed" : "FAILED");
    return failures == 0 ? 0 : 1;
}

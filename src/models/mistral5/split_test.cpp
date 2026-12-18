// src/models/mistral5/split_test.cpp - the two cards' split of a layer's experts for a prompt chunk (prompt_split.hpp). CPU only.
#include "models/mistral5/prompt_split.hpp"

#include <cstdio>
#include <set>

namespace {
using namespace basalt::models::mistral5;

int failures = 0;
#define CHECK(c)                                                                  \
    do {                                                                          \
        if (!(c)) {                                                               \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);              \
            ++failures;                                                           \
        }                                                                         \
    } while (0)

// every expert exactly once, rank inverts order, groups in the stated sequence
void whole(const SplitPlan& p, int n) {
    CHECK((int) p.order.size() == n && (int) p.rank.size() == n);
    std::set<int> seen(p.order.begin(), p.order.end());
    CHECK((int) seen.size() == n);
    for (int i = 0; i < n; ++i) CHECK(p.rank[(size_t) p.order[(size_t) i]] == i);
    CHECK(p.main_res + p.main_stage + p.peer_res + p.peer_stage == n);
}

void nano_like() {   // 512 experts, 60 on the main card, 164 on the second, 288 in RAM; links 6 and 12 GB/s
    const int n = 512;
    std::vector<uint8_t> m((size_t) n, 0), s((size_t) n, 0);
    for (int e = 0; e < n; e += 8) m[(size_t) e] = 1;                       // 64 on the main card
    for (int e = 1; e < n; e += 3) s[(size_t) e] = 1;                       // ~171 on the second (some also on main: none, e%8==0 vs e%3==1)
    const SplitPlan p = plan_split(m, s, 6e9, 12e9);
    whole(p, n);
    int mc = 0, sc = 0;
    for (int e = 0; e < n; ++e) { mc += m[(size_t) e]; sc += s[(size_t) e] && !m[(size_t) e]; }
    CHECK(p.main_res == mc && p.peer_res == sc);
    const int ram = n - mc - sc;
    CHECK(p.main_stage + p.peer_stage == ram);
    CHECK(p.peer_stage == (int) (ram * 12.0 / 18.0 + 0.5));                // the wider link takes two thirds of the RAM experts
    // groups in order: main-resident ids first, the second card's staged ones last
    for (int i = 0; i < p.main_res; ++i) CHECK(m[(size_t) p.order[(size_t) i]]);
    for (int i = p.main_res + p.main_stage + p.peer_res; i < n; ++i) CHECK(!m[(size_t) p.order[(size_t) i]] && !s[(size_t) p.order[(size_t) i]]);
}

void both_cards_hold() {   // held by both: the main card's
    std::vector<uint8_t> m = {1, 1, 0, 0, 0, 0}, s = {1, 0, 1, 1, 0, 0};
    const SplitPlan p = plan_split(m, s, 1, 1);
    whole(p, 6);
    CHECK(p.main_res == 2 && p.peer_res == 2 && p.main_stage + p.peer_stage == 2 && p.peer_stage == 1);
    CHECK(p.order[0] == 0 && p.order[1] == 1);
}

void no_peer() {   // no second card / no link / no staging room: everything stays on the main card, order = resident then RAM
    std::vector<uint8_t> m = {0, 1, 0, 1}, s = {0, 0, 0, 0};
    for (const SplitPlan& p : {plan_split(m, s, 6e9, 0), plan_split(m, s, 0, 6e9), plan_split(m, s, 6e9, 12e9, 0)}) {
        whole(p, 4);
        CHECK(p.peer_stage == 0 && p.peer_res == 0 && p.main_stage == 2 && p.main_res == 2);
    }
}

void cap_and_rounding() {
    std::vector<uint8_t> m((size_t) 100, 0), s((size_t) 100, 0);
    const SplitPlan a = plan_split(m, s, 1, 1);          // 100 RAM experts, equal links: 50 each
    CHECK(a.peer_stage == 50 && a.main_stage == 50);
    const SplitPlan b = plan_split(m, s, 1, 1, 30);      // the second card's staging holds 30
    CHECK(b.peer_stage == 30 && b.main_stage == 70);
    const SplitPlan c = plan_split(m, s, 1, 1e-9);       // a negligible link takes none
    CHECK(c.peer_stage == 0);
    const SplitPlan d = plan_split({}, {}, 1, 1);        // nothing at all
    CHECK(d.order.empty());
    whole(a, 100); whole(b, 100); whole(c, 100);
}

void unreadable_ram() {   // RAM experts the second card cannot read stay with the main card, and the share is of all the RAM experts
    std::vector<uint8_t> m(10, 0), s(10, 0), ok(10, 1);
    ok[0] = ok[1] = 0;   // two of the ten cannot be taken
    const SplitPlan p = plan_split(m, s, 1, 1, -1, &ok);
    whole(p, 10);
    CHECK(p.peer_stage == 5 && p.main_stage == 5);
    CHECK(p.order[0] == 0 && p.order[1] == 1);                       // the unreadable ones are the main card's, first of its staged
    for (int i = p.main_experts() + p.peer_res; i < 10; ++i) CHECK(ok[(size_t) p.order[(size_t) i]]);
    ok.assign(10, 0);                                                // none readable: nothing goes to the second card
    const SplitPlan q = plan_split(m, s, 1, 1, -1, &ok);
    whole(q, 10);
    CHECK(q.peer_stage == 0 && q.main_stage == 10);
}
}  // namespace

int main() {
    nano_like();
    both_cards_hold();
    no_peer();
    cap_and_rounding();
    unreadable_ram();
    std::printf(failures == 0 ? "mistral5 split_test: PASS\n" : "mistral5 split_test: FAIL (%d)\n", failures);
    return failures == 0 ? 0 : 1;
}

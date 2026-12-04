#include "../src/models/qwen4exp/decode/verify/cold_stage_policy.hpp"
#include "../src/models/qwen4exp/serve/decode_budget.hpp"
#include "basalt/models/qwen4exp/kernels/cold_stage_contract.hpp"

#include <cassert>
#include <cstdio>

using namespace basalt::core;

int main() {
    assert(cold_stage_limit(5, 16, .18) == 0);
    assert(cold_stage_limit(6, 16, .18) == 1);
    assert(cold_stage_limit(128, 3, .18) == 3);
    assert(cold_stage_limit(128, 16, NAN) == 0);
    ColdStageMix m;
    m.misses = 10; m.eligible = 3; m.rows = 15; m.blob = 2'000'000; m.peer_room = 1;
    m.prefix_rows[1] = 3; m.prefix_rows[2] = 5; m.prefix_rows[3] = 6;
    ColdStageCost c;
    c.cpu_valid = c.main_valid = c.peer_valid = true;
    c.cpu_bytes_per_us = 50'000; c.cpu_per_row = 3;
    c.main_resident = 80; c.main_bw = 3000; c.main_per_row = 10;
    c.peer_visible = 80; c.peer_resident = 80; c.peer_bw = 14'000; c.peer_per_row = 10;
    c.shared_bw = 75'000;
    const ColdStageAction pinned{1,0}, peer{0,1};
    assert(!(cold_stage_nominate(m, c, pinned, 4, .24, true, 10) == peer));
    c.peer_service_valid = true;
    assert(cold_stage_nominate(m, c, pinned, 4, .24, true, 10) == peer);
    auto saturated = c; saturated.shared_bw = 5000;
    assert(cold_stage_nominate(m, saturated, pinned, 4, .24, true, 10) == pinned);
    const ColdStageAction dense{2,0}, split{1,1};
    assert(cold_stage_finish(m, saturated, dense) == cold_stage_finish(m, saturated, split));
    assert(cold_stage_nomination_margin(m, saturated, dense, split) > 10);
    assert(cold_stage_nominate(m, saturated, dense, 4, .24, true, 10) == split);
    assert(cold_stage_nominate(m, saturated, dense, 4, .24, false, 10) == dense);
    assert(cold_stage_nominate(m, saturated, dense, 4, .18, true, 10) == dense);
    auto saturated_slow_peer = saturated; saturated_slow_peer.peer_bw = 1000;
    assert(cold_stage_nominate(m, saturated_slow_peer, dense, 4, .24, true, 10) == dense);
    auto unknown = c; unknown.peer_valid = false;
    assert(cold_stage_nominate(m, unknown, pinned, 4, .24, true, 10) == pinned);
    auto slower = m; slower.blob *= 4;
    assert(cold_stage_finish(slower, c, peer) > cold_stage_finish(m, c, peer));
    auto ineligible = m; ineligible.peer_room = 0;
    assert(!std::isfinite(cold_stage_finish(ineligible,c,peer)));
    auto no_stage = c; no_stage.main_start = no_stage.peer_start = 1e7;
    assert(cold_stage_finish(m,no_stage,{}) == cold_stage_finish(m,c,{}));
    ColdStageTrial s;
    s.good = pinned;
    for (int i = 0; i < 12; ++i) assert(s.observe(true, 100, 20) == ColdStageTrial::hold);
    s.start(peer);
    assert(s.observe(false, 70, 18) == ColdStageTrial::rejected && s.good == pinned);
    s.start(peer);
    assert(s.observe(true, 70, 22) == ColdStageTrial::backed_off && s.good == pinned);
    s.start(peer);
    for (int i = 0; i < 7; ++i) assert(s.observe(true, i < 6 ? 70 : 100, 18) == ColdStageTrial::hold);
    assert(s.observe(true, 100, 18) == ColdStageTrial::rejected && s.good == pinned);
    s.start(peer);
    for (int i = 0; i < 7; ++i) assert(s.observe(true, 70, 18) == ColdStageTrial::hold);
    assert(s.observe(true, 100, 18) == ColdStageTrial::promoted && s.good == peer);

    ColdStageEvidence rare, recurring;
    m.baseline = 1;
    assert(!rare.observe(1, m, peer, 100, 20));
    for (unsigned i = 1; i <= 12; ++i)
        assert(recurring.observe(i * 3, m, i % 4 == 0 ? peer : pinned, 100, 20) == (i == 12));
    assert(rare.trial.count == 1 && recurring.trial.count == 12 && recurring.votes == 3);
    assert(!rare.observe(386, m, peer, 100, 20) && rare.trial.count == 1);
    auto contended = m;
    ++contended.eligible;
    assert(!recurring.observe(37, contended, peer, 100, 20) && recurring.trial.count == 1);
    ColdStageTrial intermittent;
    intermittent.gap = 20; intermittent.ref = 100;
    intermittent.start(peer);
    for (unsigned i = 0; i < 96; ++i)
        assert(intermittent.observe(false, 100, 20, false) == ColdStageTrial::hold);
    assert(intermittent.count == 0 && intermittent.observe(false, 100, 20, false) == ColdStageTrial::rejected);
    assert(intermittent.reason == ColdStageTrial::expired);
    intermittent.start(peer);
    assert(intermittent.observe(false, 100, 23, false) == ColdStageTrial::backed_off);
    assert(intermittent.reason == ColdStageTrial::gap_guard);
    intermittent.start(peer);
    assert(intermittent.observe(false, 100, 20) == ColdStageTrial::rejected);
    assert(intermittent.reason == ColdStageTrial::invalid_observation);
    intermittent.start(peer);
    assert(intermittent.observe(true, 105, 20) == ColdStageTrial::backed_off);
    assert(intermittent.reason == ColdStageTrial::join_guard);

    basalt::models::qwen4exp::serve::DecodeRowBudget<4> mtp;
    int committed[4] = {1, 1, 1, 1};
    double sent[4] = {};
    for (int i = 0; i < 24; ++i) {
        assert(mtp.choose(1, 4, 8, 8) == 8);
        mtp.observe(8, 20, committed, sent);
    }
    assert(mtp.choose(1, 4, 8, 8, 0, true) == 8 && mtp.trial() == 0);
    assert(mtp.choose(1, 4, 8, 8) == 8 && mtp.trial() == 7);
    mtp.reanchor();
    assert(mtp.choose(1, 4, 8, 8) == 8 && mtp.trial() == 0);
    assert(mtp.choose(2, 3, 7, 7, 0, true) == 7 && mtp.trial() == 0);

    using namespace basalt::kernels;
    assert(cold_descriptor_valid(1, 97, 128, 97, 2, 2, 3, 8, 128));
    assert(!cold_descriptor_valid(1, 97, 128, 98, 2, 2, 3, 8, 128)); // same slot reused, stale epoch
    assert(cold_descriptor_valid(1, 98, 128, 98, 2, 2, 3, 8, 128));
    assert(!cold_descriptor_valid(0, 98, 128, 98, 2, 2, 3, 8, 128));
    assert(!cold_descriptor_valid(1, 98, 128, 98, 3, 3, 3, 8, 128));
    assert(!cold_descriptor_valid(1, 98, 127, 98, 2, 2, 3, 8, 128));
    assert(!cold_descriptor_valid(1, 98, 144, 98, 2, 2, 3, 8, 128));
    assert(cold_ack(0, 1) == ColdAck::pending);
    assert(cold_ack(1, 1) == ColdAck::ready);
    assert(cold_ack(2, 1) == ColdAck::aborted);
    assert(cold_ack(UINT32_MAX, 1) == ColdAck::aborted);
    std::puts("cold stage: cost, sparse/cap, censored timing, 7/8 promotion, row freeze/reanchor, stale descriptor and ACK PASS");
}

// tests/models/qwen4exp/serve/vision_card_test.cpp - the card the in-engine image encoder runs on and the tier slots it
// borrows there (host only).
#include "models/qwen4exp/serve/vision_card.hpp"

#include <cstdio>

using basalt::models::qwen4exp::serve::vision_card;
using basalt::models::qwen4exp::serve::vision_loan_first;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}
}  // namespace

int main() {
    // (peer_device, ram_copy, peer_exclusive, main_card)
    check(vision_card(1, true, false, false) == 1, "a tier card with RAM copies runs the encoder");
    check(vision_card(3, true, false, false) == 3, "the first tier card is the one asked for");
    check(vision_card(-1, true, false, false) == 0, "no tier card: CUDA0");
    check(vision_card(0, true, false, false) == 0, "peer_device 0 is not a tier card");
    check(vision_card(1, false, false, false) == 0, "no RAM copy of the experts: CUDA0");
    check(vision_card(1, true, true, false) == 0, "--peer-exclusive: the tier's experts have no RAM copy: CUDA0");
    check(vision_card(1, true, false, true) == 0, "--exp vision_main=1: CUDA0");

    check(vision_loan_first(1000, 120, 0) == 880, "the tail of the tier");
    check(vision_loan_first(1000, 120, 880) == 880, "exactly the room above the floor");
    check(vision_loan_first(1000, 120, 881) == -1, "one slot short of the room");
    check(vision_loan_first(1000, 1000, 0) == 0, "the whole tier");
    check(vision_loan_first(1000, 1001, 0) == -1, "more than the tier has");
    check(vision_loan_first(1000, 0, 0) == -1, "nothing to lend");
    check(vision_loan_first(0, 1, 0) == -1, "an empty tier");

    if (g_fail == 0) std::printf("vision_card_test: ok\n");
    return g_fail == 0 ? 0 : 1;
}

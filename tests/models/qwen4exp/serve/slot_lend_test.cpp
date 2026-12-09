// Slot lending, the host part (program/serve/slot_lend.hpp, models/qwen4exp/serve/slot_lend.hpp): which idle slots are lent and when, and what the
// shelf of a lent slot holds at Flash-Next's geometry.
#include "program/serve/slot_lend.hpp"
#include "models/qwen4exp/serve/slot_lend.hpp"

#include <cstdio>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++fails;
}
}  // namespace

int main() {
    using namespace basalt::program::serve;
    using namespace basalt::models::qwen4exp::serve;

    // ---- the policy: slot 0 never; a lendable slot that is not active, partial or kept, once idle for kLendIdleS
    LendView idle;
    idle.lendable = true;
    idle.idle_s = kLendIdleS;
    check(kLendIdleS == 20.0, "20 s wall-clock idle");
    check(lend_due(1, idle) && lend_due(3, idle), "an idle backed slot past the first is due at 20 s");
    check(!lend_due(0, idle) && !lend_candidate(0, idle), "slot 0 (the solo session) is never lent");
    LendView soon = idle;
    soon.idle_s = kLendIdleS - 0.01;
    check(lend_candidate(2, soon) && !lend_due(2, soon), "before 20 s it only waits");
    LendView v = idle;
    v.active = true;
    check(!lend_candidate(1, v) && !lend_due(1, v), "an active slot is not lent");
    v = idle;
    v.partial = true;
    check(!lend_candidate(1, v) && !lend_due(1, v), "a slot whose prompt read gave way (BYIELD) is not lent");
    v = idle;
    v.keep = true;
    check(!lend_candidate(1, v) && !lend_due(1, v), "the slot a request being admitted continues is not lent");
    v = idle;
    v.lendable = false;   // a lent, looped or plain-allocated slot
    check(!lend_candidate(1, v) && !lend_due(1, v), "a slot the model cannot lend is skipped");
    v = idle;
    v.idle_s = 3600;
    check(lend_due(1, v), "any longer idle time stays due");
    v.idle_s = 0;
    check(!lend_due(1, v) && lend_candidate(1, v), "a slot idle for no time is a candidate, not due");

    // ---- the shelf at Flash-Next's geometry: 12 QSA layers, one pooled row (128 f16 keys) per 4 cells, a spare row, 524288 cells
    constexpr int64_t kBlock = 4, kLayers = 12, kMaxRows = 524288 / 4 + 2;
    constexpr size_t kRow = 128 * 2;
    constexpr size_t kRunning = 112 * 1024 * 1024;   // the GDN rows, the PLE history and the layers' tails (about 112 MiB)
    check(shelf_pooled_rows(0, kBlock, kMaxRows) == 0 && shelf_pooled_rows(-5, kBlock, kMaxRows) == 0, "no position, no pooled rows");
    check(shelf_pooled_rows(3, kBlock, kMaxRows) == 1, "a partial first block keeps its spare row");
    check(shelf_pooled_rows(4, kBlock, kMaxRows) == 2, "a whole block and the next one's spare row");
    check(shelf_pooled_rows(100000, kBlock, kMaxRows) == 25001, "100K positions: 25,001 rows");
    check(shelf_pooled_rows(1 << 30, kBlock, kMaxRows) == kMaxRows, "never more rows than the layer holds");
    check(shelf_bytes(kRunning, kLayers, kRow, 0, kBlock, kMaxRows) == kRunning, "no conversation: the running state only");
    const size_t at100k = shelf_bytes(kRunning, kLayers, kRow, 100000, kBlock, kMaxRows);
    check(at100k == kRunning + (size_t) 12 * 25001 * 256, "100K positions: the running state and 12 layers of 25,001 rows");
    check(at100k > 180ull << 20 && at100k < 190ull << 20, "about 185 MiB at 100K positions");
    const size_t full = shelf_bytes(kRunning, kLayers, kRow, 524288, kBlock, kMaxRows);
    check(full < 500ull << 20, "under 500 MiB for a full context");
    check(shelf_bytes(kRunning, kLayers, kRow, 200000, kBlock, kMaxRows) > at100k, "the shelf grows with the position");

    if (fails == 0) std::puts("slot_lend_test: ok");
    return fails == 0 ? 0 : 1;
}

#include "basalt/models/qwen4exp/decode/shared_kv_pages.hpp"

#include <cstdio>

using basalt::core::SharedKvPages;
static_assert(SharedKvPages::pages_for(0) == 0 && SharedKvPages::pages_for(1) == 1 &&
              SharedKvPages::pages_for(3) == 1 && SharedKvPages::pages_for(4) == 1 &&
              SharedKvPages::pages_for(5) == 2 && SharedKvPages::pages_for(131071) == 32768 &&
              SharedKvPages::pages_for(131072) == 32768 && SharedKvPages::pages_for(1048576) == 262144 &&
              SharedKvPages::pages_for(1048577) == 262145);

int main() {
    int fails = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) { std::printf("FAIL %s\n", what); ++fails; }
    };
    SharedKvPages pool(4), other(4);
    SharedKvPages::Lease a(pool), b(pool);
    const auto back = [&](SharedKvPages::Lease& lease, uint32_t cells) {
        return pool.resize(lease, SharedKvPages::pages_for(cells));
    };
    check(!back(a, 17) && a.pages().empty() && pool.available() == 4, "oversize leaves the empty lease alone");
    if (!back(a, 5) || !back(b, 8)) return 1;
    const auto a0 = a.pages()[0], a1 = a.pages()[1], b0 = b.pages()[0], b1 = b.pages()[1];
    check(a0 != a1 && a0 != b0 && a0 != b1 && a1 != b0 && a1 != b1 && b0 != b1, "exclusive IDs");
    check(!other.resize(a, 0) && other.available() == 4, "wrong owner rejected");
    check(!back(a, 9) && pool.available() == 0 && a.pages().size() == 2 &&
          a.pages()[0] == a0 && a.pages()[1] == a1, "exhaustion preserves prefix and accounting");
    check(back(b, 1) && pool.available() == 1 && b.pages()[0] == b0, "trim returns just the suffix");
    if (!back(a, 9)) return 1;
    check(a.pages()[0] == a0 && a.pages()[1] == a1 && a.pages()[2] == b1, "reuse without prefix remap");
    check(back(a, 0) && back(a, 0) && pool.available() == 3, "duplicate cleanup returns no additional pages");
    check(back(b, 0) && pool.available() == 4, "all pages returned");

    using basalt::core::publish_shared_kv_suffix;
    using basalt::core::SharedKvPublish;
    int32_t tables[2][4]{{-1, -1, -1, -1}, {-1, -1, -1, -1}};
    bool publish_second = true, clear_second = true;
    const auto publish = [&](size_t stage, size_t offset, std::span<const int32_t> ids) {
        for (size_t j = 0; j < ids.size(); ++j) tables[stage][offset + j] = ids[j];
        return stage == 0 || publish_second;  // failure may have already altered the destination
    };
    const auto clear = [&](size_t stage, size_t offset, size_t n) {
        if (stage == 1 && !clear_second) return false;
        for (size_t j = offset; j < offset + n; ++j) tables[stage][j] = -1;
        return true;
    };
    check(publish_shared_kv_suffix(a, 1, 2, publish, clear) == SharedKvPublish::Ready &&
          tables[0][0] == a.pages()[0] && tables[1][0] == a.pages()[0] && pool.available() == 3,
          "one lease publishes identical IDs to two tables");
    const int32_t prefix = tables[0][0];
    publish_second = false;
    check(publish_shared_kv_suffix(a, 4, 2, publish, clear) == SharedKvPublish::RolledBack &&
          tables[0][0] == prefix && tables[1][0] == prefix && tables[0][1] == -1 && tables[1][1] == -1 &&
          a.pages().size() == 1 && pool.available() == 3 && back(b, 12),
          "second-stage failure invalidates both suffixes before another slot can reuse the pages");
    check(back(b, 0), "release the pressure slot");
    clear_second = false;
    check(publish_shared_kv_suffix(a, 4, 2, publish, clear) == SharedKvPublish::Uncertain &&
          a.pages().size() == 4 && pool.available() == 0 && !back(b, 1),
          "failed rollback does not credit any uncertain IDs (caller must fail closed)");
    return fails != 0;
}

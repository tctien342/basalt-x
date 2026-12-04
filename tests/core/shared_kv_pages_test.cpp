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
    return fails != 0;
}

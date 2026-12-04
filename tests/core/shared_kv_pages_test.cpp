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

    for (bool donor_first : {false, true}) {
        SharedKvPages p(4);
        SharedKvPages::Lease donor(p), receiver(p), waiter(p);
        if (!p.resize(donor, 2) || !p.resize(receiver, 2)) return 1;
        const int32_t shared = donor.pages()[0];
        check(p.take_spare_page() == -1 && p.available() == 0 && p.physical_available() == 0,
              "no spare may consume logical headroom");
        if (!p.pin_page(shared) || !p.remap_page(receiver, 0, shared)) return 1;
        check(receiver.pages()[0] == shared && p.refs(shared) == 2 && p.physical_available() == 1 &&
              p.available() == 0 && !p.resize(waiter, 1), "sharing frees physical pages, not logical admission");
        auto& first = donor_first ? donor : receiver;
        auto& last = donor_first ? receiver : donor;
        check(p.resize(first, 0) && p.refs(shared) == 1 && last.pages()[0] == shared &&
              p.physical_available() == 2 && p.available() == 2, "either first release keeps shared page alive");
        check(p.resize(last, 0) && p.refs(shared) == 0 && p.available() == 4 && p.physical_available() == 4,
              "last owner returns page exactly once");
    }
    {
        SharedKvPages p(1);
        SharedKvPages::Lease donor(p), waiter(p);
        if (!p.resize(donor, 1)) return 1;
        const auto id = donor.pages()[0];
        if (!p.pin_page(id)) return 1;
        check(!p.resize(donor, 0) && p.available() == 0 && p.refs(id) == 2,
              "outstanding pin blocks trim before commit or rollback");
        check(p.unpin_page(id) && p.resize(donor, 0) && p.resize(waiter, 1) && waiter.pages()[0] == id,
              "dropping a provisional reference allows immediate re-admission after retirement");
        check(p.resize(waiter, 0) && !p.pin_page(id) && !p.unpin_page(id), "a free page cannot be pinned or unpinned");
    }
    {
        SharedKvPages p(3);
        SharedKvPages::Lease donor(p), receiver(p);
        if (!p.resize(donor, 1) || !p.resize(receiver, 2)) return 1;
        const int32_t page = donor.pages()[0];
        if (!p.pin_page(page) || !p.remap_page(receiver, 0, page)) return 1;
        const auto spare = p.take_spare_page();
        check(spare >= 0 && spare != page && p.take_spare_page() == -1 && p.available() == 0 &&
              p.physical_available() == 0 && !p.pin_page(spare), "COW can pin one replacement at full logical capacity");
        check(p.unpin_page(spare) && receiver.pages()[0] == page && p.refs(page) == 2 &&
              p.physical_available() == 1, "aborting an unpublished COW leaves both mappings intact");
        const auto replacement = p.take_spare_page();
        check(replacement == spare && !p.remap_page(receiver, 2, replacement) &&
              !p.remap_page(receiver, 0, page) && p.remap_page(receiver, 0, replacement) &&
              donor.pages()[0] == page && receiver.pages()[0] == replacement && p.refs(page) == 1 &&
              p.refs(replacement) == 1 && p.available() == 0, "commit consumes the pin without affecting admission");
        check(!p.unpin_page(replacement) && p.resize(receiver, 0) && p.resize(donor, 0),
              "detached pins cannot release committed pages");
    }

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

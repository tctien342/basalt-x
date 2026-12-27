#include "basalt/models/qwen4exp/decode/shared_kv_host.hpp"
#include "basalt/models/qwen4exp/decode/shared_kv_pages.hpp"

#include <array>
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
    for (auto expect : {SharedKvPublish::Ready, SharedKvPublish::RolledBack, SharedKvPublish::Uncertain}) {
        SharedKvPages p(5);
        SharedKvPages::Lease donor(p), dest(p), waiter(p);
        if (!p.resize(donor, 2) || !p.resize(dest, 3)) return 1;
        const int32_t old[] = {dest.pages()[0], dest.pages()[1], dest.pages()[2]};
        const int32_t newer[] = {donor.pages()[0], donor.pages()[1]};
        int32_t copies[2][3]{{old[0], old[1], old[2]}, {old[0], old[1], old[2]}};
        int hits[2]{};
        const auto update = [&](size_t k, size_t offset, std::span<const int32_t> ids) {
            ++hits[k];
            if (offset != 1 || ids.size() != 2 || dest.pages()[1] != old[1] || p.refs(old[1]) != 1 ||
                p.refs(newer[0]) != 2) return false;
            if (k == 1 && hits[k] == 1 && expect != SharedKvPublish::Ready) {
                copies[k][offset] = ids.front();  // device changed before returning an error
                return false;
            }
            for (size_t i = 0; i < ids.size(); ++i) copies[k][offset + i] = ids[i];
            return k != 1 || hits[k] == 1 || expect != SharedKvPublish::Uncertain;
        };
        if (!p.pin_page(newer[0]) || !p.pin_page(newer[1])) return 1;
        const int32_t repeated[] = {newer[0], newer[0]};
        check(p.publish_remap(dest, 2, newer, 2, update) == SharedKvPublish::Invalid &&
              p.publish_remap(dest, 1, repeated, 2, update) == SharedKvPublish::Invalid &&
              hits[0] == 0 && hits[1] == 0 && p.refs(newer[0]) == 2,
              "invalid extent or pin set leaves every device untouched and pins with the caller");
        const auto out = p.publish_remap(dest, 1, newer, 2, update);
        check(out == expect && p.available() == 0 && !p.resize(waiter, 1), "remap never changes admission charges");
        if (expect == SharedKvPublish::Ready) {
            check(hits[0] == 1 && hits[1] == 1 && dest.pages()[0] == old[0] &&
                  dest.pages()[1] == newer[0] && dest.pages()[2] == newer[1] &&
                  copies[0][1] == newer[0] && copies[1][1] == newer[0] &&
                  copies[0][2] == newer[1] && copies[1][2] == newer[1] &&
                  p.refs(newer[0]) == 2 && p.refs(old[1]) == 0 && p.physical_available() == 2,
                  "publish all stages before replacing the old lease refs");
        } else if (expect == SharedKvPublish::RolledBack) {
            check(hits[0] == 2 && hits[1] == 2 && std::equal(dest.pages().begin(), dest.pages().end(), old) &&
                  std::equal(copies[0], copies[0] + 3, old) && std::equal(copies[1], copies[1] + 3, old) &&
                  p.refs(old[1]) == 1 && p.refs(newer[0]) == 1 && p.resize(dest, 0) && p.resize(waiter, 3),
                  "rollback restores both stage tables before unpin and re-admission");
        } else {
            check(hits[0] == 2 && hits[1] == 2 && std::equal(dest.pages().begin(), dest.pages().end(), old) &&
                  p.refs(old[1]) == 1 && p.refs(old[2]) == 1 && p.refs(newer[0]) == 2 && p.refs(newer[1]) == 2 &&
                  p.physical_available() == 0 && !p.resize(donor, 0) && !p.resize(dest, 0),
                  "uncertain rollback retains both old refs and staged pins, caller must stop");
        }
    }

    {
        SharedKvPages p(4);
        SharedKvPages::Lease donor(p), peer(p);
        if (!p.resize(donor, 2) || !p.resize(peer, 2)) return 1;
        const int32_t shared = donor.pages()[1];
        if (!p.pin_page(shared) || !p.remap_page(peer, 1, shared)) return 1;
        using Page = std::array<int, 4>;
        std::array<std::array<Page, 4>, 2> backing{};
        const std::array<Page, 2> original{{{11, 12, 13, 14}, {21, 22, 23, 24}}};
        int32_t writer_table[2] = {shared, shared};
        const int32_t peer_table[2] = {shared, shared};
        for (size_t k = 0; k < 2; ++k) backing[k][shared] = original[k];
        check(p.available() == 0 && donor.pages()[1] == shared && peer.pages()[1] == shared && p.refs(shared) == 2,
              "rewind starts inside a full page shared by both stages and at full logical admission");
        int drains = 0, copies = 0;
        const auto run = [&](uint32_t first, uint32_t end) {
            return basalt::core::prepare_shared_kv_write(donor, first, end,
                [&] { ++drains; return true; },
                [&](int32_t from, int32_t to, int kept) {
                    ++copies;
                    if (from != shared || to == shared || kept != 2 || drains != 1) return false;
                    for (auto& stage : backing) std::copy_n(stage[from].begin(), kept, stage[to].begin());
                    return true;
                },
                [&](size_t first_page, std::span<const int32_t> replacement) {
                    return p.publish_remap(donor, first_page, replacement, 2,
                        [&](size_t k, size_t at, std::span<const int32_t> ids) {
                            if (at != 1 || ids.size() != 1 || copies != 1) return false;
                            writer_table[k] = ids[0];
                            return true;
                        }) == SharedKvPublish::Ready;
                });
        };
        const auto cow = run(6, 8);  // rewind into page 1 and write a two-row speculative window
        if (!cow || *cow != 1 || writer_table[0] == shared || writer_table[1] != writer_table[0]) return 1;
        for (size_t k = 0; k < 2; ++k) {
            auto& page = backing[k][writer_table[k]];
            page[2] = 90 + (int) k;
            page[3] = 98;  // rejected
            check(backing[k][peer_table[k]] == original[k], "speculative writes leave the peer's full page untouched");
        }
        const auto retry = run(7, 8);
        check(retry && *retry == 0 && drains == 1 && copies == 1, "replacing rejected suffix requires no second COW");
        for (size_t k = 0; k < 2; ++k) {
            auto& page = backing[k][writer_table[k]];
            page[3] = 99;
            check(page == Page{original[k][0], original[k][1], 90 + (int) k, 99} &&
                  backing[k][peer_table[k]] == original[k], "retained prefix and peer bytes survive rewind and replacement");
        }
        check(p.refs(shared) == 1 && p.available() == 0 && p.physical_available() == 0,
              "one private page consumed without changing logical admission");
        check(p.resize(donor, 0) && p.resize(peer, 0) && p.physical_available() == 4, "rewind pages release exactly once");
        std::printf("shared-page rewind: COW=%zu, retry COW=%zu (native CPU transaction)\n", *cow, retry.value_or(99));
    }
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
    {
        using basalt::core::SharedHostRequest;
        using basalt::core::shared_host_kv;
        SharedHostRequest q;   // FP16, resident 20480 of 131072, two slots
        q.kv_pool = q.serve = q.shape_ok = true;
        q.batch = 2; q.kv_resident = 20480; q.resident_min = 20480; q.max_context = 131072; q.kv = "fp16"; q.n_qsa_layers = 10;
        check(shared_host_kv(q), "streamed FP16 slots share a pool");
        auto s = q; s.multi_gpu = true;
        check(shared_host_kv(s), "FP16 splits keep the pool");
        for (auto off : {&SharedHostRequest::kv_pool, &SharedHostRequest::serve, &SharedHostRequest::shape_ok,
                         &SharedHostRequest::split_same}) {
            auto r = q; r.*off = !(r.*off);
            check(!shared_host_kv(r), "a gate that is off turns the pool off");
        }
        auto q1 = q; q1.batch = 1;
        check(!shared_host_kv(q1), "one slot has no pool");
        auto qr = q; qr.kv_resident = 0;
        check(!shared_host_kv(qr), "no streaming, no pool");
        auto qc = q; qc.max_context = 16384;
        check(!shared_host_kv(qc), "a context inside the resident window has nothing to share");
        auto qb = q; qb.max_context = SharedKvPages::max_slot_cells + 1;
        check(!shared_host_kv(qb), "a slot context past the page table limit");
        auto qn = q; qn.n_qsa_layers = 0;
        check(!shared_host_kv(qn), "no QSA layer, no KV");
        auto f = q; f.n_qsa_layers = 12; f.max_context = 524288; f.batch = 4;
        check(shared_host_kv(f), "the layer count is the model's");
        auto f8 = q; f8.kv = "int8";
        check(shared_host_kv(f8), "INT8 slots on one stage share a pool");
        f8.multi_gpu = true;
        check(!shared_host_kv(f8), "INT8 has no split pool");
        auto f4 = q; f4.kv = "q4_0";
        check(!shared_host_kv(f4), "other KV formats have no pool");
    }
    {   // a deep sleep: a leased page keeps its bytes in every plane, the free ones give theirs back, and the block is
        // locked again at its address; a lock refused then is an error
        static int locks = 0;
        static bool refuse = false;
        static const basalt::core::HostPin pin{[](void*, size_t) { locks += !refuse; return !refuse; }, [](void*) { --locks; }};
        constexpr uint32_t pages = 4096;
        SharedKvPages kv(pages);
        SharedKvPages::Lease held(kv);
        check(kv.resize(held, 700), "a slot's pages");
        std::string err;
        basalt::core::SharedKvHost host(pin);
        const std::vector<uint64_t> unit = {2048, 2048, 64, 64};
        uint8_t* const at = host.add(pages, unit, err);
        host.start();
        check(at != nullptr && host.finish(err) && locks == 1, "a block locked once");
        const uint64_t bytes = pages * uint64_t{4224};
        for (uint64_t i = 0; i < bytes; ++i) at[i] = (uint8_t) (i % 251 + 1);
        const uint64_t back = host.release(kv);
        check(locks == 0 && back > (pages - 700) * uint64_t{4096} - (1 << 20) && back < (pages - 700) * uint64_t{4224}, "the free pages go back");
        check(at[(pages - 1) * uint64_t{2048}] == 0, "a free page is empty");
        check(host.restore(err) && locks == 1, "locked again");
        bool kept = true;
        uint64_t plane = 0;
        for (const uint64_t u : unit) {
            for (const int32_t p : held.pages())
                for (uint64_t i = plane + (uint64_t) p * u; i < plane + ((uint64_t) p + 1) * u; ++i) kept = kept && at[i] == (uint8_t) (i % 251 + 1);
            plane += pages * u;
        }
        check(kept, "a leased page keeps its bytes");
        (void) host.release(kv);
        refuse = true;
        check(!host.restore(err) && !err.empty(), "a refused lock fails the wake");
        basalt::core::SharedKvHost none(pin);
        const bool added = none.add(pages, unit, err) != nullptr;
        none.start();
        check(added && !none.finish(err), "a refused lock fails the start");
    }
    return fails != 0;
}

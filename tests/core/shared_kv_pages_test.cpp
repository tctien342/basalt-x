#include "basalt/models/qwen4exp/decode/shared_kv_pages.hpp"
#include <cassert>
#include <set>

int main() {
    using Pool = basalt::core::SharedKvPages;
    Pool pool(131072);
    Pool::Lease long_request, next_request;
    assert(pool.reserve(long_request, 100000));
    assert(!pool.reserve(next_request, 31073));
    assert(pool.available() == 31072);
    assert(!pool.materialize(long_request, 100001));
    assert(pool.reserve(next_request, 31072));
    assert(pool.materialize(next_request, 31072));
    assert(pool.materialize(long_request, 100000));
    std::set<uint32_t> owned(long_request.pages().begin(), long_request.pages().end());
    for (auto page : next_request.pages()) assert(owned.insert(page).second);
    assert(owned.size() == pool.capacity());
    pool.release(long_request);
    pool.release(long_request);
    assert(pool.available() == 100000);
    assert(pool.reserve(long_request, 100000));
    assert(pool.materialize(long_request, 100000));
    for (auto page : next_request.pages()) assert(!std::ranges::binary_search(long_request.pages(), page));
    pool.release(long_request);
    pool.release(next_request);
    assert(pool.available() == pool.capacity());
    assert(pool.reserve(long_request, pool.capacity()));
    pool.release(long_request);
    assert(pool.available() == pool.capacity());

    assert(pool.reserve(long_request, 100000));
    assert(pool.materialize(long_request, 64));
    const auto* address = long_request.pages().data();
    const auto first = long_request.pages().front();
    assert(!pool.resize_reservation(long_request, 63));
    assert(pool.resize_reservation(long_request, 64));
    assert(pool.available() == pool.capacity() - 64);
    assert(long_request.pages().data() == address);
    assert(pool.reserve(next_request, pool.available()));
    assert(!pool.resize_reservation(long_request, 65));
    assert(pool.available() == 0 && long_request.pages().front() == first);
    pool.release(next_request);
    assert(pool.resize_reservation(long_request, 100000));
    assert(pool.materialize(long_request, 65));
    assert(long_request.pages().front() == first);
    const auto discarded = long_request.pages().back();
    assert(!pool.trim(long_request, 66));
    assert(pool.trim(long_request, 64));
    assert(pool.available() == pool.capacity() - 64);
    assert(pool.reserve(next_request, 1) && pool.materialize(next_request, 1));
    assert(next_request.pages().front() == discarded);
    pool.release(next_request);
    pool.release(long_request);
    assert(pool.available() == pool.capacity());

    // All logical capacity is charged. The physical alias still leaves space
    // for an independent page, and dropping either owner keeps the other alive.
    for (const bool donor_first : {false, true}) {
        Pool small(6);
        Pool::Lease a, b, c, replacement;
        for (auto* lease : {&a, &b, &c}) {
            assert(small.reserve(*lease, 2));
            assert(small.materialize(*lease, 2));
        }
        const auto shared = a.pages()[0];
        small.pin_page(shared);
        small.remap_page(b, 0, shared);
        small.pin_page(b.pages()[0]);
        small.remap_page(c, 0, b.pages()[0]);
        assert(small.refs(shared) == 3 && small.available() == 0);

        const auto private_page = small.take_page();
        assert(private_page != shared);
        small.remap_page(c, 0, private_page);
        assert(small.refs(shared) == 2 && small.refs(private_page) == 1);
        assert(small.available() == 0);
        small.release(donor_first ? a : b);
        auto& survivor = donor_first ? b : a;
        assert(survivor.pages()[0] == shared && small.refs(shared) == 1);
        assert(small.reserve(replacement, 2) && small.materialize(replacement, 2));
        for (const auto id : replacement.pages()) assert(id != shared && id != private_page);
        assert(small.trim(c, 1));
        small.release(survivor);
        assert(small.refs(shared) == 0);
        small.release(c);
        small.release(replacement);
        assert(small.reserve(a, 6) && small.materialize(a, 6));
        assert(std::set<uint32_t>(a.pages().begin(), a.pages().end()).size() == 6);
        small.release(a);
    }
}

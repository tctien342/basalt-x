#include "basalt/models/qwen4exp/decode/shared_kv_table.hpp"

#include <cassert>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
int current_device = 0;
bool fail_peer_sync = true, fail_peer_copy = false;
bool fail_peer_upload_sync = false, peer_upload_pending = false;
int invalidations[2] = {};
std::vector<int32_t> invalidated;
}

extern "C" cudaError_t cudaMalloc(void** ptr, size_t bytes) {
    *ptr = std::malloc(bytes);
    return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t cudaFree(void* ptr) {
    std::free(ptr);
    return cudaSuccess;
}
extern "C" cudaError_t cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind) {
    if (current_device == 1 && fail_peer_copy) return cudaErrorUnknown;
    std::memcpy(dst, src, bytes);
    if (current_device == 1 && fail_peer_upload_sync) peer_upload_pending = true;
    return cudaSuccess;
}
extern "C" cudaError_t cudaGetDevice(int* device) {
    *device = current_device;
    return cudaSuccess;
}
extern "C" cudaError_t cudaSetDevice(int device) {
    current_device = device;
    return cudaSuccess;
}
extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t) {
    if (current_device != 1) return cudaSuccess;
    const bool upload_failed = fail_peer_upload_sync && peer_upload_pending;
    peer_upload_pending = false;
    return fail_peer_sync || upload_failed ? cudaErrorUnknown : cudaSuccess;
}
namespace basalt::kernels {
void kv_stream_invalidate(const KvStreamMap&, const int32_t* pages, int64_t count, void*) {
    invalidated.insert(invalidated.end(), pages, pages + count);
    ++invalidations[current_device];
}
}

int main() {
    using namespace basalt::core;
    SharedKvPages pool(8);
    SharedKvPages::Lease lease, other;
    assert(pool.reserve(lease, 6) && pool.materialize(lease, 2));
    SharedKvTable tables[2];
    SessionState sessions[2]{};
    QsaState states[2]{};
    for (int i = 0; i < 2; ++i) {
        assert(tables[i].allocate(8) == cudaSuccess);
        sessions[i].qsa_states = &states[i];
        sessions[i].qsa_alloc = 1;
        states[i].shared_residency = true;
        states[i].n_pages = 8;
        states[i].host.fp16_host_pages = tables[i].device_pages();
    }
    const SharedKvTable::Stage stages[] = {{0, tables[0], sessions[0], nullptr},
                                           {1, tables[1], sessions[1], nullptr}};
    assert(SharedKvTable::publish_extent(pool, lease, 2, stages) == cudaSuccess);
    assert(SharedKvTable::covers_prefix(lease, stages, 2));
    assert(!SharedKvTable::covers_prefix(lease, stages, 3));
    fail_peer_copy = true;
    assert(SharedKvTable::publish_extent(pool, lease, 3, stages) == cudaErrorUnknown);
    assert(current_device == 0 && pool.available() == 2);
    assert(tables[0].published() == 3 && tables[1].published() == 2);
    assert(!SharedKvTable::covers_prefix(lease, stages, 3));
    fail_peer_copy = false;
    assert(SharedKvTable::publish_extent(pool, lease, 3, stages) == cudaSuccess);
    for (const auto& state : states)
        assert(state.host_page_count == 3 && state.host_page_ids == lease.pages().data());
    assert(SharedKvTable::retire(pool, lease, stages) == cudaErrorUnknown);
    assert(current_device == 0 && pool.available() == 2 && !pool.reserve(other, 3));
    assert(tables[0].published() == 0 && tables[1].published() == 3);
    assert(!SharedKvTable::covers_prefix(lease, stages, 1));
    fail_peer_sync = false;
    assert(SharedKvTable::retire(pool, lease, stages) == cudaSuccess);
    assert(pool.available() == 8 && current_device == 0);
    assert(!states[0].host_page_ids && !states[1].host_page_ids);
    assert(invalidations[0] == 1 && invalidations[1] == 2);
    assert(pool.reserve(lease, 6));
    assert(SharedKvTable::publish_extent(pool, lease, 3, stages) == cudaSuccess);
    fail_peer_sync = true;
    assert(SharedKvTable::park_prefix(pool, lease, 2, stages) == cudaErrorUnknown);
    assert(pool.available() == 2 && lease.pages().size() == 3);
    assert(tables[0].published() == 3 && tables[1].published() == 3);
    fail_peer_sync = false;
    assert(SharedKvTable::park_prefix(pool, lease, 2, stages) == cudaSuccess);
    assert(SharedKvTable::covers_prefix(lease, stages, 2));
    assert(!SharedKvTable::covers_prefix(lease, stages, 3));
    states[0].host_page_ids = nullptr;
    assert(!SharedKvTable::covers_prefix(lease, stages, 2));
    states[0].host_page_ids = lease.pages().data();
    assert(pool.available() == 6 && states[0].host_page_count == 2 && states[1].host_page_count == 2);
    assert(pool.reserve(other, 1) && pool.materialize(other, 1) && other.pages()[0] == 2);
    pool.release(other);
    assert(SharedKvTable::retire(pool, lease, stages) == cudaSuccess && pool.available() == 8);

    SharedKvPages::Lease donor;
    assert(pool.reserve(donor, 2) && pool.materialize(donor, 2));
    assert(pool.reserve(lease, 2) && SharedKvTable::publish_extent(pool, lease, 2, stages) == cudaSuccess);
    const auto shared = donor.pages()[0];
    const auto discarded = lease.pages()[0];
    pool.pin_page(shared);
    invalidated.clear();
    assert(SharedKvTable::remap(pool, lease, 0, donor.pages().first(1), stages) == cudaSuccess);
    assert(lease.pages()[0] == shared && pool.refs(shared) == 2 && pool.refs(discarded) == 0);
    for (int i = 0; i < 2; ++i) assert(tables[i].device_pages()[0] == static_cast<int32_t>(shared));
    assert(invalidated == std::vector<int32_t>(2, discarded));
    invalidated.clear();
    assert(SharedKvTable::retire(pool, lease, stages) == cudaSuccess);
    assert(pool.refs(shared) == 1 && invalidated.size() == 2);
    for (const auto id : invalidated) assert(id != static_cast<int32_t>(shared));

    // Publish the replacements on both stages, then fail the post-copy
    // fence on stage 1 before it can confirm that the new mapping is safe.
    // Neither namespace may recycle a page that either table could read.
    assert(pool.reserve(lease, 2) && SharedKvTable::publish_extent(pool, lease, 2, stages) == cudaSuccess);
    const auto before = lease.pages()[0];
    fail_peer_upload_sync = true;
    pool.pin_page(shared);
    assert(SharedKvTable::remap(pool, lease, 0, donor.pages().first(1), stages) == cudaErrorUnknown);
    assert(lease.pages()[0] == before && pool.refs(before) == 1 && pool.refs(shared) == 2);
    assert(tables[1].device_pages()[0] == static_cast<int32_t>(shared));
    assert(!SharedKvTable::covers_prefix(lease, stages, 2));
    assert(SharedKvTable::publish_extent(pool, lease, 2, stages) == cudaErrorInvalidValue);
    assert(SharedKvTable::retire(pool, lease, stages) == cudaErrorInvalidValue);
}

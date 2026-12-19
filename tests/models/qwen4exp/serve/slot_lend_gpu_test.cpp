// Slot lending on a GPU (QfnEngine::slot_lend / slot_wake, qfn_slots.cpp): a streamed slot state of Flash-Next's geometry carved over one lazy
// KvArena range, lent (shelf of its authoritative regions and pooled rows, range unmapped) and woken (mapped, maps reset, shelf back) 20
// times with a changed state each cycle.  The authoritative regions come back bitwise, the residency maps come back empty, the lent range's
// addresses never overlap a mapping of the expert cache's kind, and writes there leave the shelf alone.  Needs a CUDA device with virtual memory
// management (exits 77 without one).
#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/checkpoint_transfer.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "models/qwen4exp/serve/slot_lend.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace basalt::core;

namespace {
int fail(const char* what, const std::string& err = "") {
    std::fprintf(stderr, "FAIL %s %s\n", what, err.c_str());
    return 1;
}

// the pattern byte of region `r` at offset `i` in cycle `c`
uint8_t pat(size_t r, size_t i, int c) { return (uint8_t) ((r * 131 + i * 31 + (size_t) c * 7 + (i >> 9)) & 0xff); }

struct Region {
    void* dev;
    size_t bytes;
};

// the slot's running-state regions, as QfnEngine::running_regions lists them
std::vector<Region> regions_of(const ModelGeometry& g, const SessionState& u, const ConversationStateSizes& z) {
    std::vector<Region> r;
    r.push_back({u.gdn_state, z.gdn});
    r.push_back({u.ple_hist, z.ple});
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        const auto& st = u.qsa_states[u.qsa_ord0 + j];
        r.push_back({st.idx_tail, z.tail});
        r.push_back({st.idx_dead, z.dead});
        r.push_back({st.idx_block_pos, z.block_pos});
    }
    (void) g;
    return r;
}

// --exp slot_sparse=1 (load/sessions.cpp): the same slot with its pooled keys in the session's group range (QsaKvGroup), every layer's
// rows interleaved; the state's range leaves them out, the conversation maps them by cells (session_kv_map), and they shelve and come
// back bitwise through the stride as before.  qsa_state_zero clears only what is mapped.
int sparse_cycles(const ModelGeometry& g, const SessionState& rope) {
    constexpr int64_t kCells = 32768;
    const uint64_t full = slot_state_bytes(g, kCells, 0, -1);
    qsa_set_kv_slot_pooled(true);
    const uint64_t bytes = slot_state_bytes(g, kCells, 0, -1);
    qsa_set_kv_slot_pooled(false);
    const uint64_t pooled_all = (uint64_t) (kCells / g.idx_block) * (uint64_t) g.idx_key_dim * 2 * (uint64_t) g.n_qsa_layers();
    if (full <= bytes || full - bytes < pooled_all) return fail("sparse: the state's range leaves the pooled keys out");
    KvArena lazy;
    std::string err;
    if (!lazy.open({bytes}, 1, kCells, err)) return fail("sparse: open", err);
    if (!lazy.map(1, err)) return fail("sparse: map for the init", err);
    SessionState u;
    qsa_set_kv_lazy(true);
    qsa_set_kv_slot_pooled(true);
    const uint64_t used = slot_state_init(g, kCells, 10, lazy.array(0), u, rope, 0, -1);
    qsa_set_kv_slot_pooled(false);
    qsa_set_kv_lazy(false);
    if (used == 0 || used > bytes) return fail("sparse: slot_state_init");
    u.kv_extra.insert(u.kv_extra.begin(), &lazy);
    if (u.kv_group == nullptr || u.kv_extra.size() != 2 || u.kv_extra[1] != u.kv_group) return fail("sparse: the group range");
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        const auto& st = u.qsa_states[u.qsa_ord0 + j];
        if (st.pooled_arena != u.kv_group || st.idx_pooled_stride != g.idx_key_dim * u.qsa_alloc) return fail("sparse: a state's pooled keys");
    }
    if (session_kv_cells(u) != 0 || u.kv_group->mapped_bytes() != 0) return fail("sparse: the pooled keys start unbacked");
    const int64_t pos = 12345, cells = pos + 64;
    if (!session_kv_map(u, cells, err)) return fail("sparse: map by cells", err);
    const int64_t held = session_kv_cells(u);
    if (held < cells || held >= kCells || held != u.kv_group->cells() || lazy.cells() != kCells) return fail("sparse: cells backed");
    if (u.kv_group->mapped_bytes() >= u.kv_group->bytes_for(kCells)) return fail("sparse: fewer bytes than the whole context");
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, u, z, err)) return fail("sparse: sizes", err);
    const std::vector<Region> regs = regions_of(g, u, z);
    const int64_t max_rows = u.qsa_states[u.qsa_ord0].idx_pooled_rows;
    const int64_t rows = basalt::models::qwen4exp::serve::shelf_pooled_rows(pos, g.idx_block, max_rows);
    for (int cycle = 0; cycle < 8; ++cycle) {
        std::vector<std::vector<uint8_t>> want(regs.size()), want_rows((size_t) u.qsa_alloc);
        for (size_t r = 0; r < regs.size(); ++r) {
            want[r].resize(regs[r].bytes);
            for (size_t i = 0; i < want[r].size(); ++i) want[r][i] = pat(r, i, cycle + 50);
            if (cudaMemcpy(regs[r].dev, want[r].data(), want[r].size(), cudaMemcpyHostToDevice) != cudaSuccess) return fail("sparse: fill");
        }
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            auto& w = want_rows[(size_t) j];
            w.resize((size_t) rows * z.dead);
            for (size_t i = 0; i < w.size(); ++i) w[i] = pat(2000 + (size_t) j, i, cycle);
            const auto& st = u.qsa_states[u.qsa_ord0 + j];
            if (cudaMemcpy2D(st.idx_pooled, (size_t) st.idx_pooled_stride * 2, w.data(), z.dead, z.dead, (size_t) rows,
                             cudaMemcpyHostToDevice) != cudaSuccess) return fail("sparse: fill rows");
        }
        RunningState rs;
        rs.head.assign(64, 0);
        for (const Region& r : regs) rs.regions.push_back({r.dev, r.bytes});
        CheckpointBytes shelf;
        shelf.resize(basalt::models::qwen4exp::serve::shelf_bytes(rs.bytes(), u.qsa_alloc, z.dead, pos, g.idx_block, max_rows));
        if (!running_copy_out(rs, shelf.data(), err)) return fail("sparse: copy out", err);
        uint8_t* at = shelf.data() + rs.bytes();
        for (int64_t j = 0; j < u.qsa_alloc; ++j, at += (size_t) rows * z.dead) {
            const auto& st = u.qsa_states[u.qsa_ord0 + j];
            if (cudaMemcpy2D(at, z.dead, st.idx_pooled, (size_t) st.idx_pooled_stride * 2, z.dead, (size_t) rows,
                             cudaMemcpyDeviceToHost) != cudaSuccess) return fail("sparse: rows out");
        }
        if (!session_kv_unmap(u, 0, err)) return fail("sparse: unmap", err);
        if (session_kv_cells(u) != 0 || lazy.mapped_bytes() != 0 || u.kv_group->mapped_bytes() != 0) return fail("sparse: lent");
        if (!session_kv_map(u, cells, err)) return fail("sparse: wake map", err);
        if (session_kv_cells(u) != held) return fail("sparse: woken cells");
        for (int64_t j = 0; j < u.qsa_alloc; ++j) basalt::kernels::kv_stream_reset(u.qsa_states[u.qsa_ord0 + j].map, nullptr);
        if (!running_copy_in(rs, shelf.data(), err)) return fail("sparse: copy in", err);
        at = shelf.data() + rs.bytes();
        for (int64_t j = 0; j < u.qsa_alloc; ++j, at += (size_t) rows * z.dead) {
            const auto& st = u.qsa_states[u.qsa_ord0 + j];
            if (cudaMemcpy2D(st.idx_pooled, (size_t) st.idx_pooled_stride * 2, at, z.dead, z.dead, (size_t) rows,
                             cudaMemcpyHostToDevice) != cudaSuccess) return fail("sparse: rows in");
        }
        if (cudaDeviceSynchronize() != cudaSuccess) return fail("sparse: sync after the wake");
        for (size_t r = 0; r < regs.size(); ++r) {
            std::vector<uint8_t> got(regs[r].bytes);
            if (cudaMemcpy(got.data(), regs[r].dev, got.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("sparse: read back");
            if (got != want[r]) return fail("sparse: a region differs after the wake", std::to_string(r));
        }
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            const auto& st = u.qsa_states[u.qsa_ord0 + j];
            std::vector<uint8_t> got((size_t) rows * z.dead);
            if (cudaMemcpy2D(got.data(), z.dead, st.idx_pooled, (size_t) st.idx_pooled_stride * 2, z.dead, (size_t) rows,
                             cudaMemcpyDeviceToHost) != cudaSuccess) return fail("sparse: read back rows");
            if (got != want_rows[(size_t) j]) return fail("sparse: a pooled row differs after the wake", std::to_string(j));
        }
    }
    // a state cleared while its conversation maps part of the pooled keys: only the mapped rows (a fault would fail the sync)
    for (int64_t j = 0; j < u.qsa_alloc; ++j) qsa_state_zero(u.qsa_states[u.qsa_ord0 + j], g, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) return fail("sparse: qsa_state_zero past the mapped rows");
    std::printf("slot_lend_gpu_test: sparse: state %.1f MiB (whole %.1f), pooled keys %.1f of %.1f MiB mapped at %lld cells, 8 cycles ok\n",
                (double) bytes / 1048576.0, (double) full / 1048576.0, (double) u.kv_group->mapped_bytes() / 1048576.0,
                (double) u.kv_group->bytes_for(kCells) / 1048576.0, (long long) held);
    return 0;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::puts("no CUDA device: skipped");
        return 77;
    }
    if (!vmm::supported() || vmm::granularity() == 0) {
        std::puts("no virtual memory management: skipped");
        return 77;
    }
    // Flash-Next's geometry (the defaults), INT8 K/V streamed: 20,480 resident cells of 32,768 (small, but the same layout as the live slots)
    const ModelGeometry g;
    constexpr int64_t kCells = 32768;
    qsa_set_kv_int8(true);
    qsa_set_kv_resident(20480);
    qsa_set_kv_elastic(0);
    // the rope tables are the stage's own session's: a borrowed pair of the right size stands for them
    SessionState rope;
    rope.qsa_states = new QsaState[(size_t) g.n_qsa_layers()]();
    float* tabs = nullptr;
    if (cudaMalloc((void**) &tabs, 2 * 4096) != cudaSuccess) return fail("rope stand-in");
    rope.qsa_states[0].cos_tab = tabs;
    rope.qsa_states[0].sin_tab = tabs + 1024;

    const uint64_t bytes = slot_state_bytes(g, kCells, 0, -1);
    KvArena lazy;
    std::string err;
    if (!lazy.open({bytes}, 1, kCells, err)) return fail("open", err);
    if (!lazy.map(1, err)) return fail("map for the init", err);   // (the streamed maps initialize in place)
    SessionState u;
    qsa_set_kv_lazy(true);
    if (slot_state_init(g, kCells, 10, lazy.array(0), u, rope, 0, -1) == 0) return fail("slot_state_init");
    qsa_set_kv_lazy(false);
    u.kv_extra.push_back(&lazy);
    if (session_kv_cells(u) != lazy.cells() || lazy.cells() != kCells) return fail("the range is backed after the init");
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, u, z, err)) return fail("sizes", err);
    const std::vector<Region> regs = regions_of(g, u, z);
    const int64_t pos = 12345;   // the conversation's position
    const int64_t max_rows = u.qsa_states[u.qsa_ord0].idx_pooled_rows;
    const int64_t rows = basalt::models::qwen4exp::serve::shelf_pooled_rows(pos, g.idx_block, max_rows);
    if (rows != pos / g.idx_block + 1) return fail("pooled rows");

    // an address range of the cache's kind (its segments are separate mappings in their own reserved range): it must not overlap the slot's
    const uint64_t gran = vmm::granularity();
    const uint64_t cache_bytes = (lazy.bytes_for(1) + gran - 1) / gran * gran;
    uint8_t* const cache_va = vmm::reserve(cache_bytes);
    if (cache_va == nullptr) return fail("reserve the cache range");
    const uint8_t* slot_lo = lazy.array(0);
    const uint8_t* slot_hi = slot_lo + lazy.bytes_for(1);
    if (!(cache_va + cache_bytes <= slot_lo || cache_va >= slot_hi)) return fail("the cache range overlaps the slot's range");
    unsigned long long cache_h = 0;

    for (int cycle = 0; cycle < 20; ++cycle) {
        // fill the authoritative regions and the pooled rows with this cycle's pattern
        std::vector<std::vector<uint8_t>> want(regs.size());
        for (size_t r = 0; r < regs.size(); ++r) {
            want[r].resize(regs[r].bytes);
            for (size_t i = 0; i < want[r].size(); ++i) want[r][i] = pat(r, i, cycle);
            if (cudaMemcpy(regs[r].dev, want[r].data(), want[r].size(), cudaMemcpyHostToDevice) != cudaSuccess) return fail("fill");
        }
        std::vector<std::vector<uint8_t>> want_rows((size_t) u.qsa_alloc);
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            auto& w = want_rows[(size_t) j];
            w.resize((size_t) rows * z.dead);
            for (size_t i = 0; i < w.size(); ++i) w[i] = pat(1000 + (size_t) j, i, cycle);
            const auto& st = u.qsa_states[u.qsa_ord0 + j];
            if (cudaMemcpy2D(st.idx_pooled, (size_t) st.idx_pooled_stride * 2, w.data(), z.dead, z.dead, (size_t) rows,
                             cudaMemcpyHostToDevice) != cudaSuccess) return fail("fill rows");
            // a resident page the cache held: it is not shelved and may be anything after the wake
            if (st.map.page_table != nullptr && cudaMemset(st.map.page_table, 0, 64) != cudaSuccess) return fail("scribble the map");
        }
        if (cudaDeviceSynchronize() != cudaSuccess) return fail("sync");

        // lend: the shelf (running regions, then the pooled rows), then the range goes
        RunningState rs;
        rs.head.assign(64, 0);
        for (const Region& r : regs) rs.regions.push_back({r.dev, r.bytes});
        CheckpointBytes shelf;
        shelf.resize(basalt::models::qwen4exp::serve::shelf_bytes(rs.bytes(), u.qsa_alloc, z.dead, pos, g.idx_block, max_rows));
        if (!running_copy_out(rs, shelf.data(), err)) return fail("copy out", err);
        uint8_t* at = shelf.data() + rs.bytes();
        for (int64_t j = 0; j < u.qsa_alloc; ++j, at += (size_t) rows * z.dead) {
            const auto& st = u.qsa_states[u.qsa_ord0 + j];
            if (cudaMemcpy2D(at, z.dead, st.idx_pooled, (size_t) st.idx_pooled_stride * 2, z.dead, (size_t) rows,
                             cudaMemcpyDeviceToHost) != cudaSuccess) return fail("rows out");
        }
        if (!lazy.unmap(0, err)) return fail("unmap", err);
        if (lazy.cells() != 0 || lazy.mapped_bytes() != 0 || session_kv_cells(u) != 0) return fail("lent: nothing is mapped");

        // the cache takes VRAM at the cache's own range and writes it: the shelf (host RAM) must not change
        std::vector<uint8_t> before(shelf.begin(), shelf.end());
        cache_h = vmm::map(cache_va, cache_bytes);
        if (cache_h == 0) return fail("map the cache range");
        if (cudaMemset(cache_va, 0xA5, cache_bytes) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return fail("write the cache");
        if (!std::equal(before.begin(), before.end(), shelf.begin())) return fail("a cache write changed the shelf");
        // (the cache gives the range back to the wake)
        if (!vmm::unmap(cache_va, cache_bytes, cache_h)) return fail("unmap the cache range");

        // wake: map (zeroed), the residency maps empty, the shelf back, the spare row
        if (!lazy.map(1, err)) return fail("wake map", err);
        if (session_kv_cells(u) != kCells) return fail("woken: backed");
        for (int64_t j = 0; j < u.qsa_alloc; ++j) basalt::kernels::kv_stream_reset(u.qsa_states[u.qsa_ord0 + j].map, nullptr);
        if (!running_copy_in(rs, shelf.data(), err)) return fail("copy in", err);
        at = shelf.data() + rs.bytes();
        for (int64_t j = 0; j < u.qsa_alloc; ++j, at += (size_t) rows * z.dead) {
            const auto& st = u.qsa_states[u.qsa_ord0 + j];
            if (cudaMemcpy2D(st.idx_pooled, (size_t) st.idx_pooled_stride * 2, at, z.dead, z.dead, (size_t) rows,
                             cudaMemcpyHostToDevice) != cudaSuccess) return fail("rows in");
        }
        if (cudaDeviceSynchronize() != cudaSuccess) return fail("sync after the wake");

        // bitwise: every authoritative region and pooled row, and the maps empty
        for (size_t r = 0; r < regs.size(); ++r) {
            std::vector<uint8_t> got(regs[r].bytes);
            if (cudaMemcpy(got.data(), regs[r].dev, got.size(), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read back");
            if (got != want[r]) return fail("a region differs after the wake", std::to_string(r) + " cycle " + std::to_string(cycle));
        }
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            const auto& st = u.qsa_states[u.qsa_ord0 + j];
            std::vector<uint8_t> got((size_t) rows * z.dead);
            if (cudaMemcpy2D(got.data(), z.dead, st.idx_pooled, (size_t) st.idx_pooled_stride * 2, z.dead, (size_t) rows,
                             cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read back rows");
            if (got != want_rows[(size_t) j]) return fail("a pooled row differs after the wake", std::to_string(j));
            std::vector<int32_t> pt((size_t) st.map.n_blocks);
            if (cudaMemcpy(pt.data(), st.map.page_table, pt.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) return fail("read the map");
            for (const int32_t x : pt)
                if (x != -1) return fail("the residency map is not reset", std::to_string(j));
        }
        // lend again from here (the next cycle fills a new pattern first)
    }
    vmm::release_range(cache_va, cache_bytes);
    std::puts("slot_lend_gpu_test: 20 cycles ok");
    if (sparse_cycles(g, rope) != 0) return 1;
    return 0;
}

// src/models/qwen4exp/serve/qfn_probe_state.cpp - PROBE state <slot> <positions>: fingerprints of what a slot holds after a read.
//
// A check aid (a window's byte-compare of two binaries): FNV-1a 64 over the slot's K/V cells and indexer pools for the first `positions`
// positions (the bytes a conversation checkpoint saves: slot_save_cells), over the GDN rows, and over the rest of the running state (the
// PLE history, the indexer tails, dead keys and block positions, the head).  It reads the slot, changes nothing, and prints one line:
//   PROBE state <slot> <positions> kv=<hex> gdn=<hex> rest=<hex> kv_bytes=<n> run_bytes=<n>
#include "qfn_engine.hpp"

#include "basalt/core/checkpoint_transfer.hpp"

#include <cstdio>
#include <cstring>

namespace basalt::models::qwen4exp::serve {

namespace {
constexpr uint64_t kFnvBasis = 1469598103934665603ull;
uint64_t fnv(const uint8_t* p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}
}  // namespace

bool QfnEngine::probe_state(int b, int64_t positions, std::string& line, std::string& e) {
    if (bslot_ss.empty() || b < 0 || (size_t) b >= bslot_ss[0].size() || positions < 1) { e = "PROBE state: a slot and a positive position count"; return false; }
    std::vector<basalt::core::ConversationKv> kv;
    if (!slot_save_cells(b, kv, positions, e)) return false;
    uint64_t hk = kFnvBasis;
    size_t kv_bytes = 0;
    for (const basalt::core::ConversationKv& image : kv) {
        for (const basalt::core::ConversationBuffer* buf : {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled}) {
            const uint64_t sz = buf->size();
            hk = fnv(reinterpret_cast<const uint8_t*>(&sz), sizeof sz, hk);
            buf->visit(0, buf->size(), [&](const uint8_t* p, size_t n, size_t) {
                hk = fnv(p, n, hk);
                return true;
            });
            kv_bytes += buf->size();
        }
    }
    basalt::core::RunningState rs;
    if (!slot_running_state(b, positions, true, rs, e)) return false;
    std::vector<uint8_t> blob(rs.bytes());
    std::memcpy(blob.data(), rs.head.data(), rs.head.size());
    if (!basalt::core::running_copy_out(rs, blob.data(), e)) return false;   // (running_copy_out puts the regions after the head itself)
    // the GDN rows of every stage, then everything else in the order the bytes lie
    uint64_t hg = kFnvBasis, hr = fnv(blob.data(), rs.head.size(), kFnvBasis);
    size_t at = rs.head.size();
    for (size_t k = 0; k < snapshot_stages(); ++k) {
        const basalt::core::SessionState& shard = stage_slot_state(k, b);
        basalt::core::ConversationStateSizes z;
        if (!basalt::core::conversation_session_sizes(g, shard, z, e)) return false;
        hg = fnv(blob.data() + at, z.gdn, hg);
        at += z.gdn;
        const size_t rest = (shard.ple_hist ? z.ple : 0) + (size_t) shard.qsa_alloc * (z.tail + z.dead + z.block_pos);
        hr = fnv(blob.data() + at, rest, hr);
        at += rest;
    }
    if (at != blob.size()) { e = "PROBE state: the running state's bytes do not add up"; return false; }
    char buf[256];
    std::snprintf(buf, sizeof buf, "PROBE state %d %lld kv=%016llx gdn=%016llx rest=%016llx kv_bytes=%zu run_bytes=%zu", b, (long long) positions,
                  (unsigned long long) hk, (unsigned long long) hg, (unsigned long long) hr, kv_bytes, blob.size());
    line = buf;
    return true;
}

}  // namespace basalt::models::qwen4exp::serve

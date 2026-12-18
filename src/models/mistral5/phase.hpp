// src/models/mistral5/phase.hpp - the Mistral 5 phase recorder (telemetry): named GPU/host spans and counters per decode window or
// prompt chunk, one `M5PH {json}` line on stderr when the window ends.
//
// Off unless `--exp phase_log=1` or MISTRAL5_PHASE=1 (read once): then every macro below is one predicted host branch and does
// nothing else (no events, no kernels touched). On, a GPU span is a pair of cudaEvents recorded on the caller's stream; a span
// recorded while the stream is being captured becomes two event nodes of the graph (cudaEventRecordExternal), kept under the
// graph's tag (M5_GRAPH_TAG) and read each time a window launches that graph. Turning it on changes timing (the event nodes
// break programmatic launch edges, the window end waits for its last event): never A/B a speed with it on against it off.
//
// The ids are a fixed list owned by scope D (telemetry); owners ask for new ids and never remove one. NVTX ranges (BASALT_NVTX,
// on by default in the build) carry the same names on the host when the recorder or MISTRAL5_PHASE_NVTX=1 is on.
//
//   M5_PHASE(dw_router, stream)        a GPU span on `stream` over the rest of the C++ scope (nullptr stream: a host span)
//   M5_PHASE_HOST(kv_ensure)           a host span (steady clock)
//   M5_PHASE_ID(id_expr, stream)       the same with a computed id (phase::Id::none records nothing)
//   M5_COUNT(pf_stage_h2d, n)          adds n to the window's counter
//   M5_GAUGE(ex_copies_card0, v)       sets the window's gauge
//   M5_WINDOW_BEGIN(dw, stream, slot, pos)   opens a window (records its start on `stream`)
//   M5_WINDOW_END(stream, rows, segs)        ends it: waits for its events, writes the line
//   M5_GRAPH_TAG(tag)                  the graph a capture on this thread builds / a launch runs next (any non-zero hash)
//
// Spans recorded outside an open window (a settle before the batch window's stage) belong to the next window that ends.
#pragma once

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>

namespace basalt::models::mistral5::phase {

// X(enum, "name"): the fixed list. Groups: pf (prompt chunk), dw (decode window), kv (host KV tier), ex (experts tier).
#define M5_PHASE_IDS(X)                                                                                                            \
    X(pf_begin, "pf.begin") X(pf_lend, "pf.lend") X(pf_stage_h2d, "pf.stage_h2d") X(pf_peer_launch, "pf.peer_launch")              \
    X(pf_peer_join, "pf.peer_join") X(pf_p2p_rows, "pf.p2p_rows") X(pf_router, "pf.router") X(pf_expert_gemm, "pf.expert_gemm")    \
    X(pf_gdp, "pf.gdp") X(pf_sdsa, "pf.sdsa") X(pf_dense, "pf.dense") X(pf_kv_write, "pf.kv_write")                                 \
    X(pf_end_reclaim, "pf.end_reclaim") X(pf_chunk, "pf.chunk") X(pf_cpu_rows, "pf.cpu_rows") X(pf_shared, "pf.shared")             \
    X(pf_mtp, "pf.mtp") X(pf_head, "pf.head")                                                                                       \
    X(dw_stage, "dw.stage") X(dw_embed, "dw.embed") X(dw_gdp, "dw.gdp") X(dw_sdsa_idx, "dw.sdsa_idx")                               \
    X(dw_kvt_select, "dw.kvt_select") X(dw_kvt_fetch, "dw.kvt_fetch") X(dw_sdsa_attend, "dw.sdsa_attend")                           \
    X(dw_router, "dw.router") X(dw_experts_gpu0, "dw.experts_gpu0") X(dw_experts_peer, "dw.experts_peer")                           \
    X(dw_experts_cpu, "dw.experts_cpu") X(dw_shared, "dw.shared") X(dw_dense, "dw.dense") X(dw_head, "dw.head")                     \
    X(dw_sample, "dw.sample") X(dw_settle, "dw.settle") X(dw_mtp_draft, "dw.mtp_draft") X(dw_verify_accept, "dw.verify_accept")      \
    X(dw_graph_launch, "dw.graph_launch") X(dw_graph_capture, "dw.graph_capture") X(dw_host_gap, "dw.host_gap")                     \
    X(dw_rows, "dw.rows")                                                                                                           \
    X(kv_ensure, "kv.ensure") X(kv_trim, "kv.trim") X(kv_lend, "kv.lend") X(kv_reclaim, "kv.reclaim")                               \
    X(kv_hits_sink, "kv.hits_sink") X(kv_hits_ring, "kv.hits_ring") X(kv_hits_lru, "kv.hits_lru") X(kv_miss, "kv.miss")             \
    X(kv_bytes_pcie, "kv.bytes_pcie") X(kv_calls, "kv.calls") X(kv_errors, "kv.errors")                                             \
    X(ex_promote, "ex.promote") X(ex_copies_card0, "ex.copies_card0") X(ex_copies_card1, "ex.copies_card1")                         \
    X(ph_dropped, "ph.dropped")

enum class Id : uint16_t {
#define M5_PHASE_ENUM(e, s) e,
    M5_PHASE_IDS(M5_PHASE_ENUM)
#undef M5_PHASE_ENUM
    kCount,
    none = 0xffff
};
constexpr int kIds = (int) Id::kCount;

/// A window's kind on its line: a decode window (solo or batch), a prompt chunk (or a prompt's tail window), the MTP chain.
enum class Kind : uint8_t { dw, pf, mtp };

const char* name(Id id);
const char* kind_name(Kind k);

namespace detail {
int read_mode();
void begin(Id id, cudaStream_t st, int& slot, std::chrono::steady_clock::time_point& t0);
void end(Id id, cudaStream_t st, int slot, std::chrono::steady_clock::time_point t0);
}  // namespace detail

/// Bit 0: the recorder is on (--exp phase_log=1 or MISTRAL5_PHASE=1); bit 1: NVTX ranges (with the recorder, or
/// MISTRAL5_PHASE_NVTX=1 alone for an nsys arm without the events). Decided at the first call: the engine parses its flags
/// before a model loads.
inline int mode() {
    static const int v = detail::read_mode();
    return v;
}
inline bool on() { return (mode() & 1) != 0; }

/// A span over a C++ scope: GPU (event pair on `st`) or host (`st` null).
class Scope {
public:
    Scope(Id id, cudaStream_t st) : id_(id), st_(st) {
        if (id != Id::none && mode() != 0) detail::begin(id, st, slot_, t0_);
    }
    ~Scope() {
        if (slot_ != kOff) detail::end(id_, st_, slot_, t0_);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
    static constexpr int kOff = -2;   ///< not recording
    static constexpr int kHost = -1;  ///< a host span
    static constexpr int kNvtx = -3;  ///< an NVTX range only

private:
    Id id_;
    cudaStream_t st_;
    int slot_ = kOff;   // the begin event's pool index (kHost: host clock)
    std::chrono::steady_clock::time_point t0_{};
};

/// The window's counters and gauges (any thread).
void count(Id id, int64_t n);
void gauge(Id id, int64_t v);
/// A host span measured by the caller (ms).
void host_ms(Id id, double ms);

/// The graph that the stream capture this thread runs next builds, or the cached graph the window launches: its spans are kept
/// under `tag` and read when a window that ran it ends (a span not recorded since the window began is skipped).
void graph_tag(uint64_t tag);
/// A tag from parts (FNV-1a), for M5_GRAPH_TAG.
inline uint64_t tag_of(uint64_t a, uint64_t b = 0, uint64_t c = 0, uint64_t d = 0) {
    uint64_t h = 1469598103934665603ull;
    for (uint64_t x : {a, b, c, d}) h = (h ^ x) * 1099511628211ull;
    return h | 1;
}

void window_begin(Kind k, cudaStream_t st, int slot, int64_t pos);
void window_end(cudaStream_t st, int rows, int segs);
/// The host KV tier's device counters (kvtier_kernels.hpp TierStats at `stats_dev`), read after a window's sync: their growth since
/// the last read goes to kv.* and dw.kvt_fetch (`row_bytes` a fetched row's bytes, for kv.bytes_pcie). The caller has synced.
void tier_counters(const void* stats_dev, uint64_t row_bytes);

/// Tests: the line goes to `sink` instead of stderr; `force` overrides the flags (for a CPU test).
void set_sink(void (*sink)(const char* line));
void force_on_for_test();
bool forced();

}  // namespace basalt::models::mistral5::phase

#define M5_PH_CAT2(a, b) a##b
#define M5_PH_CAT(a, b) M5_PH_CAT2(a, b)
#define M5_PHASE(id, st) ::basalt::models::mistral5::phase::Scope M5_PH_CAT(m5ph_, __LINE__)(::basalt::models::mistral5::phase::Id::id, (st))
#define M5_PHASE_ID(idx, st) ::basalt::models::mistral5::phase::Scope M5_PH_CAT(m5ph_, __LINE__)((idx), (st))
#define M5_PHASE_HOST(id) M5_PHASE(id, nullptr)
#define M5_COUNT(id, n)                                                                                                            \
    do {                                                                                                                           \
        if (::basalt::models::mistral5::phase::on()) ::basalt::models::mistral5::phase::count(::basalt::models::mistral5::phase::Id::id, (int64_t) (n)); \
    } while (0)
#define M5_GAUGE(id, v)                                                                                                            \
    do {                                                                                                                           \
        if (::basalt::models::mistral5::phase::on()) ::basalt::models::mistral5::phase::gauge(::basalt::models::mistral5::phase::Id::id, (int64_t) (v)); \
    } while (0)
#define M5_GRAPH_TAG(tag)                                                                                                          \
    do {                                                                                                                           \
        if (::basalt::models::mistral5::phase::on()) ::basalt::models::mistral5::phase::graph_tag(tag);                           \
    } while (0)
#define M5_WINDOW_BEGIN(kind, st, slot, pos)                                                                                       \
    do {                                                                                                                           \
        if (::basalt::models::mistral5::phase::on())                                                                              \
            ::basalt::models::mistral5::phase::window_begin(::basalt::models::mistral5::phase::Kind::kind, (st), (slot), (pos));  \
    } while (0)
#define M5_WINDOW_END(st, rows, segs)                                                                                              \
    do {                                                                                                                           \
        if (::basalt::models::mistral5::phase::on()) ::basalt::models::mistral5::phase::window_end((st), (rows), (segs));         \
    } while (0)

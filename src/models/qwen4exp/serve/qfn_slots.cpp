// src/models/qwen4exp/serve/qfn_slots.cpp - what a slot's session asks of the engine: its state, cells, running state, prompt
// reads and the facts the shared server reports.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_read.hpp"
#include "qfn_session.hpp"
#include "slot_read.hpp"

#include <cstdlib>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

// the slot's state; a start without slots (a KV format whose windows cannot batch) has one conversation: the solo session
basalt::core::SessionState& QfnEngine::slot_state(int b) { return stage_slot_state(0, b); }

basalt::core::SessionState& QfnEngine::stage_slot_state(size_t k, int b) {
    return bslot_ss.empty() ? (k == 0 ? ss : stages[k - 1]->ss) : *bslot_ss[k][(size_t) b];
}

int QfnEngine::stage_device(size_t k) const { return k == 0 ? 0 : stages[k - 1]->dev; }

// ---- Looped-Qwen4 seats.  The loop sessions (depth - 1 per seat, per stage) follow the real slots in the stage lists: engine index
// o.batch + seat * (depth - 1) + (pass - 1).  A slot holds at most one seat; every per-slot operation below that moves the slot's
// state or cells (zero, K/V backing and trim, copy-on-write, prefix fork, running state, saved cells) covers its loop sessions too, at
// the same positions.  What stays the real slot's alone: the draft layer's K/V, the pictures, the PLE history, the slot's cap.
// Split max (--max-loop) holds a seat for one request only, in split mode: until split_sync the slot is a plain one (no loop session is
// in play: reads, cells, forks and saved state ignore the seat); synced, only pass 1's session counts, for the cells (backing, trim,
// copy-on-write) and nothing that is saved or forked - the slot's conversation is the base profile's.
int QfnEngine::loop_index(int b, int p) const {
    if (b < 0 || b >= (int) seat_of_.size() || seat_of_[(size_t) b] < 0 || p < 1 || p >= loop_depth) return -1;
    if (split_of_[(size_t) b] == 1) return -1;   // FIT BUILD: a synced split slot has both loop sessions (3 passes)
    return o.batch + seat_of_[(size_t) b] * (loop_depth - 1) + (p - 1);
}

bool QfnEngine::slot_looped(int b) const {
    return b >= 0 && b < (int) seat_of_.size() && seat_of_[(size_t) b] >= 0 && split_of_[(size_t) b] == 0;
}

bool QfnEngine::slot_split(int b) const { return b >= 0 && b < (int) split_of_.size() && split_of_[(size_t) b] == 2; }

QfnEngine::LoopSet QfnEngine::loop_of(int b) const {
    LoopSet s;
    for (int p = 1; p < loop_depth && s.n < 2; ++p)
        if (const int i = loop_index(b, p); i >= 0) s.v[s.n++] = i;
    return s;
}

QfnEngine::LoopSet QfnEngine::looped_of(int b) const { return slot_looped(b) ? loop_of(b) : LoopSet{}; }

// the slot's sessions on every stage: its own, then each loop session's (the order its saved state is in)
std::vector<QfnEngine::Shard> QfnEngine::slot_shards(int b) {
    std::vector<Shard> v;
    const LoopSet ls = looped_of(b);
    for (int i = -1; i < ls.n; ++i)
        for (size_t k = 0; k < snapshot_stages(); ++k)
            v.push_back({k, &stage_slot_state(k, i < 0 ? b : ls.v[i]), i < 0});
    return v;
}

// the loop sessions carry the slot's per-row flags (the verifier reads them from the real slot, the prompt path's views from these)
void QfnEngine::loop_flags(int b) {
    const LoopSet ls = loop_of(b);
    for (int i = 0; i < ls.n; ++i)
        for (size_t k = 0; k <= stages.size(); ++k) {
            const basalt::core::SessionState& r = stage_slot_state(k, b);
            basalt::core::SessionState& l = stage_slot_state(k, ls.v[i]);
            l.ucen = r.ucen;
            l.lora = r.lora;
            l.wide = r.wide;
        }
}

// on: slot b holds a seat (its own, else a free one: the program layer freed one beforehand), looped or `split` (split max); off: it
// gives its seat back.  A seat held in the other mode goes back first: its state is not this mode's.
bool QfnEngine::loop_bind(int b, bool on, bool split) {
    if (!on) {
        loop_unbind(b);
        return true;
    }
    if (loop_depth < 2 || b < 0 || b >= (int) seat_of_.size() || (split && !o.max_loop)) return false;
    if (seat_of_[(size_t) b] >= 0 && (split_of_[(size_t) b] != 0) != split) loop_unbind(b);
    if (seat_of_[(size_t) b] < 0) {
        const auto free_seat = std::find(seat_holder_.begin(), seat_holder_.end(), -1);
        if (free_seat == seat_holder_.end()) {
            basalt::log::error("basalt serve", "loop: slot %d finds no free loop seat", b);
            return false;
        }
        seat_of_[(size_t) b] = (int) (free_seat - seat_holder_.begin());
        *free_seat = b;
    }
    split_of_[(size_t) b] = split ? 1 : 0;
    loop_flags(b);
    return true;
}

// the seat goes back; the cells of its loop sessions go back to the pool with it (their state is garbage for the next holder)
void QfnEngine::loop_unbind(int b) {
    if (b < 0 || b >= (int) seat_of_.size() || seat_of_[(size_t) b] < 0) return;
    const LoopSet ls = loop_of(b);
    for (int i = 0; i < ls.n; ++i) slot_kv_trim_one(ls.v[i], 0);
    seat_holder_[(size_t) seat_of_[(size_t) b]] = -1;
    seat_of_[(size_t) b] = -1;
    split_of_[(size_t) b] = 0;
}

// a view of the stage's solo session (its scratch) carrying slot b's sequence state on that stage: what the prompt path
// works on for a prompt read into that slot
void QfnEngine::make_view(basalt::core::SessionState& v, int b, size_t stage) {
    // A start without slots has one conversation, and its state on each card is that card's own session (what
    // `zero_slot` zeroes): a stage's `qsa_ord0` names ordinals of the STAGE's state array, so taking the main card's
    // here hands the stage value-initialised states (no cells, no pools) for every layer it owns.
    const basalt::core::SessionState& t = stage_slot_state(stage, b);
    v = stage == 0 ? ss : stages[stage - 1]->ss;
    v.ucen = t.ucen;
    v.lora = t.lora;
    v.wide = t.wide;
    v.gdn_state = t.gdn_state;
    v.qsa_states = t.qsa_states;
    if (stage > 0) return;   // the PLE block runs on the stage that holds layer 1
    v.ple_hist = t.ple_hist;
    v.ple.hist = t.ple_hist;
    v.ple_prev[0] = t.ple_prev[0];
    v.ple_prev[1] = t.ple_prev[1];
    v.ple_token = t.ple_token;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

// a request that starts at position 0 finds the slot's state as a new sequence's: zeroed, on every stage
bool QfnEngine::zero_slot(int b, std::string& e) {
    if (solo_b_ == b && !ver.wait_commit(e)) return false;
    if (!mrope_host.empty() && !vis_set(b, {}, false, e)) return false;
    const size_t n_stage = bslot_ss.empty() ? stages.size() + 1 : bslot_ss.size();
    for (size_t k = 0; k < n_stage; ++k) {
        basalt::core::SessionState& u = bslot_ss.empty() ? (k == 0 ? ss : stages[k - 1]->ss) : *bslot_ss[k][(size_t) b];
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (bslot_ss.empty() || (&u == &ss && stages.empty())) basalt::core::session_zero(u, g, nullptr, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        else basalt::core::slot_state_zero(u, g, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        const LoopSet ls = loop_of(b);   // a looped slot's extra passes start from nothing with it
        for (int i = 0; i < ls.n; ++i) basalt::core::slot_state_zero(*bslot_ss[k][(size_t) ls.v[i]], g, k == 0 ? main_cs : (void*) stages[k - 1]->stream);
        if (cudaStreamSynchronize(k == 0 ? main_stream : stages[k - 1]->stream) != cudaSuccess) {
            e = std::string("zeroing slot ") + std::to_string(b) + "'s state: " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    // A subsequent solo_leave() writes solo_bound_'s PLE window back to slot_state(solo_b_); clear it here so a
    // previous conversation's last tokens do not leak into the new conversation's prefill.
    if (solo_bound_ != nullptr && solo_bound_ != &ss && solo_b_ == b) {
        solo_bound_->ple_prev[0] = -1;
        solo_bound_->ple_prev[1] = -1;
        solo_bound_->ple_token = -1;
    }
    return true;
}

// ---- the elastic KV

// The cells slot state `u` needs for `positions`: the positions and the next window.
static int64_t cells_needed(const basalt::core::SessionState& u, int64_t positions) {
    constexpr int MR = basalt::kernels::kVerifySegMaxT;   // a slot's window
    return std::min<int64_t>(positions + 2 * MR + 64, u.max_cells);
}

// The cells a slot backs for `positions`. A pool slot backs what it needs and as many again as it holds, at least a quarter
// of kKvGrowCells and at most kKvGrowCells more, so a conversation that grows maps its cells a few times (each map waits for
// the work in flight and moves experts) while a short one holds little of the expert cache; the solo session takes
// kKvGrowCells at a time.
int64_t QfnEngine::slot_cells(const basalt::core::SessionState& u, int64_t positions) const {
    if (o.batch <= 0) return std::min<int64_t>(positions + kKvGrowCells, u.max_cells);
    const int64_t held = basalt::core::session_kv_cells(u);
    const int64_t grown = std::min<int64_t>(std::max<int64_t>(2 * held, kKvGrowCells / 4), positions + kKvGrowCells);
    return std::min<int64_t>(std::max<int64_t>(cells_needed(u, positions), grown), u.max_cells);
}

static bool shared_device_current(int expected) {
    int current = -1;
    return cudaGetDevice(&current) == cudaSuccess && current == expected;
}

bool QfnEngine::update_shared_table(size_t k, int b, size_t offset, size_t count, const int32_t* ids,
                                    bool invalidate) {
    const int dev = stage_device(k);
    const basalt::core::OnDevice on(dev);
    if (!shared_device_current(dev)) return false;
    auto& shard = stage_slot_state(k, b);
    if (!shard.host_pages) return false;
    // These residency maps are logical and private to the recipient. The donor
    // may still own the old physical host page, which is not a residency key here.
    if (invalidate)
        for (int64_t j = 0; j < shard.qsa_alloc; ++j)
            basalt::kernels::kv_stream_reset(shard.qsa_states[shard.qsa_ord0 + j].map, nullptr);
    auto* dest = shard.host_pages + offset;
    const size_t bytes = count * sizeof(int32_t);
    const auto status = ids ? cudaMemcpy(dest, ids, bytes, cudaMemcpyHostToDevice)
                            : cudaMemsetAsync(dest, 0xff, bytes, nullptr);
    const auto fence = cudaStreamSynchronize(nullptr);
    return status == cudaSuccess && fence == cudaSuccess;
}

bool QfnEngine::fence_slot_devices(std::string& e) {
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int dev = stage_device(k);
        const basalt::core::OnDevice on(dev);
        if (!shared_device_current(dev) || cudaDeviceSynchronize() != cudaSuccess) {
            e = "could not drain slot state on CUDA" + std::to_string(dev);
            return false;
        }
    }
    return true;
}

Result QfnEngine::remap_shared_slot(int b, size_t first, std::span<const int32_t> replacement) {
    using basalt::core::SharedKvPublish;
    auto* lease = slot_state(b).host_lease;
    std::string err;
    if (lease && commit_settle(err) && ver.wait_commit(err) && fence_slot_devices(err)) {
        const auto result = lease->pool.publish_remap(*lease, first, replacement, stages.size() + 1,
            [&](size_t k, size_t offset, std::span<const int32_t> ids) {
                return update_shared_table(k, b, offset, ids.size(), ids.data(), true);
            });
        if (result == SharedKvPublish::Ready) return {};
        if (result == SharedKvPublish::RolledBack) return {Status::Error, "shared host KV: remap rolled back"};
    }
    basalt::log::error("basalt serve", "shared host KV: failed closed remapping slot %d: %s", b, err.c_str());
    std::exit(1);
}

// The host planes are authoritative; resident copies are private accelerators.
bool QfnEngine::copy_shared_edge(int b, int32_t from, int32_t to, int cells, std::string& e) {
    using basalt::core::SharedKvPages;
    if (cells == 0 || from == to) return true;
    const size_t head_values = SharedKvPages::cells_per_page * g.head_dim;
    const size_t page_values = g.n_head_kv * head_values;
    const size_t bytes = (size_t) cells * g.head_dim * sizeof(uint16_t);
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int dev = stage_device(k);
        const basalt::core::OnDevice on(dev);
        if (!shared_device_current(dev)) { e = "shared host KV: wrong edge-copy device"; return false; }
        auto& shard = stage_slot_state(k, b);
        bool ok = true;
        for (int64_t j = 0; ok && j < shard.qsa_alloc; ++j) {
            const auto& h = shard.qsa_states[shard.qsa_ord0 + j].host;
            for (auto* plane : {h.k_pool, h.v_pool}) {
                if (!plane) { ok = false; break; }
                for (int64_t head = 0; head < g.n_head_kv && ok; ++head) {
                    const size_t off = head * head_values;
                    ok = cudaMemcpy(plane + (size_t) to * page_values + off,
                                    plane + (size_t) from * page_values + off, bytes, cudaMemcpyDefault) == cudaSuccess;
                }
            }
        }
        const auto fence = cudaStreamSynchronize(nullptr);
        if (fence != cudaSuccess) {
            basalt::log::error("basalt serve", "shared host KV: uncertain edge copy for slot %d", b);
            std::exit(1);
        }
        if (!ok) { e = "shared host KV: copying a private edge failed"; return false; }
    }
    return true;
}

bool QfnEngine::shared_write(int b, int64_t first, int64_t end, std::string& e) {
    if (!shared_write_one(b, first, end, e)) return false;
    const LoopSet ls = loop_of(b);
    for (int i = 0; i < ls.n; ++i)
        if (!shared_write_one(ls.v[i], first, end, e)) return false;
    return true;
}

bool QfnEngine::shared_write_one(int b, int64_t first, int64_t end, std::string& e) {
    auto* lease = slot_state(b).host_lease;
    if (!lease || first >= end) return true;
    const auto cow = basalt::core::prepare_shared_kv_write(*lease, (uint32_t) first, (uint32_t) end,
        [&] { return commit_settle(e) && ver.wait_commit(e) && fence_slot_devices(e); },
        [&](int32_t from, int32_t to, int cells) { return copy_shared_edge(b, from, to, cells, e); },
        [&](size_t offset, std::span<const int32_t> ids) {
            const auto remap = remap_shared_slot(b, offset, ids);
            if (!remap.ok()) { e = remap.message; return false; }
            return true;
        });
    if (!cow && e.empty()) e = "shared host KV: no COW spare";
    return cow.has_value();
}

// the donor's loop sessions fork into the recipient's (a looped conversation is reused only by a looped request, so both hold seats)
Result QfnEngine::fork_shared_prefix(int b, int donor, int64_t cells, int64_t committed, bool ucen) {
    if (slot_looped(b) != slot_looped(donor)) return {Status::Refused, "shared host KV: donor and recipient differ in the loop"};
    Result r = fork_shared_core(b, donor, cells, committed, ucen, true);
    const LoopSet to = looped_of(b), from = looped_of(donor);
    for (int i = 0; r.ok() && i < to.n; ++i) r = fork_shared_core(to.v[i], from.v[i], cells, committed, ucen, false);
    return r;
}

// `real`: the slot's own session (its draft store forks with it); else one of its loop sessions
Result QfnEngine::fork_shared_core(int b, int donor, int64_t cells, int64_t committed, bool ucen, bool real) {
    using basalt::core::SharedKvPages;
    constexpr auto ps = SharedKvPages::cells_per_page;
    auto& source = slot_state(donor);
    auto* from = source.host_lease;
    auto* to = slot_state(b).host_lease;
    if (b == donor || !from || !to || &from->pool != &to->pool || source.ucen != ucen ||
        cells < ps || cells > committed || committed > source.max_cells ||
        from->pages().size() < SharedKvPages::pages_for((uint32_t) committed))
        return {Status::Refused, "shared host KV: donor does not hold a compatible committed prefix"};
    size_t pages = 0;
    if (const Result r = alias_shared_prefix(b, donor, cells, committed, real, pages); !r.ok()) return r;
    auto& pool = to->pool;
    basalt::log::info("basalt serve", "SHARE slot=%d donor=%d pages=%zu logical=%zu physical=%zu", b, donor, pages,
                     pool.capacity() - pool.available(), pool.capacity() - pool.physical_available());
    return {};
}

// the guard is the callers': the donor holds the committed prefix, in the same pool; `b` may hold other layers than the donor
// (a loop session: its core), its ordinals are the ones copied
Result QfnEngine::alias_shared_prefix(int b, int donor, int64_t cells, int64_t committed, bool real, size_t& pages_out) {
    using basalt::core::SharedKvPages;
    constexpr auto ps = SharedKvPages::cells_per_page;
    auto* from = slot_state(donor).host_lease;
    auto* to = slot_state(b).host_lease;
    const auto backed = slot_kv_back(b, cells);
    if (!backed.ok()) return backed;
    std::string e;
    if (!commit_settle(e) || !ver.wait_commit(e) || !fence_slot_devices(e)) return {Status::Error, e};
    if (real && mtp_on && (!batch_spec || !mtp.fork_store(donor, b, cells, committed, e)))
        return {Status::Refused, e.empty() ? "shared host KV: private draft store unavailable" : e};
    // Restore only the retained edge and pooled indexer. GDN/PLE/tail were restored privately by the caller.
    const size_t pages = (size_t) cells / ps;
    pages_out = pages;
    if (cells % ps && (!shared_write(b, cells, cells + 1, e) ||
        !copy_shared_edge(b, from->pages()[pages], to->pages()[pages], (int) (cells % ps), e)))
        return {Status::Error, e};
    const size_t pooled_bytes = (size_t) (cells / g.idx_block) * g.idx_key_dim * sizeof(uint16_t);   // f16 bits
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int dev = stage_device(k);
        const basalt::core::OnDevice on(dev);
        if (!shared_device_current(dev)) return {Status::Error, "shared host KV: wrong indexer device"};
        const auto& src = stage_slot_state(k, donor);
        const auto& dst = stage_slot_state(k, b);
        bool ok = dst.qsa_ord0 >= src.qsa_ord0 && dst.qsa_ord0 + dst.qsa_alloc <= src.qsa_ord0 + src.qsa_alloc;
        for (int64_t j = 0; ok && j < dst.qsa_alloc; ++j) {
            const auto& v = src.qsa_states[dst.qsa_ord0 + j];   // (by ordinal)
            const auto& u = dst.qsa_states[dst.qsa_ord0 + j];
            ok = cudaMemcpy(u.idx_pooled, v.idx_pooled, pooled_bytes, cudaMemcpyDeviceToDevice) == cudaSuccess;
        }
        if (cudaStreamSynchronize(nullptr) != cudaSuccess || !ok)
            return {Status::Error, "shared host KV: copying the private indexer failed"};
    }
    auto& pool = to->pool;
    const auto prefix = from->pages().first(pages);
    for (const auto id : prefix) if (!pool.pin_page(id)) std::abort();
    return remap_shared_slot(b, 0, prefix);
}

// Split max: the request's decode start.  Pass 1's session takes slot b's core-layer state at position n, so pass 1 of the reply's
// tokens attends to the prompt's pass-0 K/V (the slot's full committed pages, aliased; the partial edge page, copied) and goes on
// from the slot's pass-0 recurrences: the GDN rows with their conv history, and each QSA layer's indexer (pooled keys, the open
// block's raw tail, the spare key, the block count).  Nothing else is per layer: the PLE history, the draft store, the pictures
// and the cap stay the real slot's.
Result QfnEngine::split_sync(int b, int64_t n) {
    if (b < 0 || b >= (int) split_of_.size() || split_of_[(size_t) b] != 1) return {};
    using basalt::core::SharedKvPages;
    const auto t0 = Clock::now();
    std::string e;
    solo_leave(e);
    const auto* from = slot_state(b).host_lease;
    size_t pages = 0;
    for (int p = 1; p < loop_depth; ++p) {   // FIT BUILD: every pass's session takes the slot's state
    const int ls = o.batch + seat_of_[(size_t) b] * (loop_depth - 1) + (p - 1);
    if (from == nullptr || slot_state(ls).host_lease == nullptr || &from->pool != &slot_state(ls).host_lease->pool || n < 0 ||
        n > slot_state(b).max_cells || from->pages().size() < SharedKvPages::pages_for((uint32_t) n))
        return {Status::Error, "split max: the slot does not hold " + std::to_string(n) + " positions of the shared host KV"};
    slot_kv_trim_one(ls, 0);   // (it holds nothing: the last request's release emptied it)
    if (const Result r = alias_shared_prefix(ls, b, n, n, false, pages); !r.ok()) return r;
    const size_t row = (size_t) n / (size_t) g.idx_block;   // the open block's pooled row
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::OnDevice on(stage_device(k));
        if (!shared_device_current(stage_device(k))) return {Status::Error, "split max: wrong stage device"};
        const basalt::core::SessionState& src = stage_slot_state(k, b);
        const basalt::core::SessionState& dst = stage_slot_state(k, ls);
        basalt::core::ConversationStateSizes z;
        if (!basalt::core::conversation_session_sizes(g, dst, z, e)) return {Status::Error, e};
        const int64_t g0 = dst.gdn_ord0 - src.gdn_ord0;   // the loop session's GDN rows are some of the stage's
        bool ok = g0 >= 0 && dst.gdn_alloc <= src.gdn_alloc - g0 && dst.qsa_ord0 >= src.qsa_ord0 &&
                  dst.qsa_ord0 + dst.qsa_alloc <= src.qsa_ord0 + src.qsa_alloc;
        if (ok && dst.gdn_alloc > 0)
            ok = cudaMemcpy(dst.gdn_state, src.gdn_state + (size_t) g0 * (z.gdn / (size_t) dst.gdn_alloc / sizeof(float)), z.gdn,
                            cudaMemcpyDeviceToDevice) == cudaSuccess;
        for (int64_t j = 0; ok && j < dst.qsa_alloc; ++j) {
            const auto& v = src.qsa_states[dst.qsa_ord0 + j];
            const auto& u = dst.qsa_states[dst.qsa_ord0 + j];
            ok = cudaMemcpy(u.idx_tail, v.idx_tail, z.tail, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                 cudaMemcpy(u.idx_dead, v.idx_dead, z.dead, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                 cudaMemcpy(u.idx_block_pos, v.idx_block_pos, z.block_pos, cudaMemcpyDeviceToDevice) == cudaSuccess &&
                 cudaMemcpy(u.idx_pooled + row * (size_t) g.idx_key_dim, v.idx_pooled + row * (size_t) g.idx_key_dim, z.dead,
                            cudaMemcpyDeviceToDevice) == cudaSuccess;
        }
        if (!ok || cudaStreamSynchronize(nullptr) != cudaSuccess)
            return {Status::Error, "split max: copying the slot's core-layer state to the pass-1 session failed on stage " + std::to_string(k)};
    }
    }
    split_of_[(size_t) b] = 2;
    loop_flags(b);
    basalt::log::info("basalt serve", "split max: slot %d synced at %lld positions on seat %d: %zu pages aliased, %lld edge cells, %.1f ms", b,
                      (long long) n, seat_of_[(size_t) b], pages, (long long) (n % SharedKvPages::cells_per_page),
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    return {};
}

Result QfnEngine::slot_kv_back(int b, int64_t positions) {
    Result r = slot_kv_back_one(b, positions);
    const LoopSet ls = loop_of(b);
    for (int i = 0; r.ok() && i < ls.n; ++i) r = slot_kv_back_one(ls.v[i], positions);
    return r;
}

Result QfnEngine::slot_kv_back_one(int b, int64_t positions) {
    basalt::core::SessionState& u = slot_state(b);
    if (u.host_lease) {
        using basalt::core::SharedKvPages;
        if (positions < 0 || positions > u.max_cells) return {Status::Error, "shared host KV: invalid extent"};
        auto& lease = *u.host_lease;
        using basalt::core::SharedKvPublish;
        const size_t want = SharedKvPages::pages_for((uint32_t) positions);
        const auto result = basalt::core::publish_shared_kv_suffix(lease, want, stages.size() + 1,
            [&](size_t k, size_t offset, std::span<const int32_t> ids) {
                return update_shared_table(k, b, offset, ids.size(), ids.data(), false);
            },
            [&](size_t k, size_t offset, size_t count) {
                return update_shared_table(k, b, offset, count, nullptr, false);
            });
        if (result == SharedKvPublish::Ready) return {};
        if (result == SharedKvPublish::Full) return {Status::Refused, "shared host KV pool is full"};
        if (result == SharedKvPublish::RolledBack) return {Status::Error, "shared host KV: publication rolled back"};
        basalt::log::error("basalt serve", "shared host KV: uncertain publication for slot %d", b);
        std::exit(1);
    }
    if (kv_floor <= 0) return {};
    const int64_t need = cells_needed(u, positions);
    if (need <= basalt::core::session_kv_cells(u)) return {};
    const bool fresh = !u.kv_extra.empty() && basalt::core::session_kv_cells(u) == 0;   // a slot's state backed from nothing
    std::string ke;
    if (kv_fit(u, slot_cells(u, positions), ke, true, need)) {
        if (fresh) basalt::core::slot_state_remap(u);
        return {};
    }
    return {kv_short ? Status::Refused : Status::Error, ke};
}

void QfnEngine::slot_kv_trim(int b, int64_t positions) {
    std::string e;
    if (positions <= 0 && !mrope_host.empty()) vis_set(b, {}, false, e);
    slot_kv_trim_one(b, positions);
    const LoopSet ls = loop_of(b);
    for (int i = 0; i < ls.n; ++i) slot_kv_trim_one(ls.v[i], positions);
    if (positions <= 0 && slot_split(b)) split_of_[(size_t) b] = 1;   // pass 1's cells went back: the slot syncs again before its next row
}

void QfnEngine::slot_kv_trim_one(int b, int64_t positions) {
    std::string e;
    basalt::core::SessionState& u = slot_state(b);
    if (u.host_lease) {
        using basalt::core::SharedKvPages;
        auto& lease = *u.host_lease;
        const size_t old = lease.pages().size();
        const size_t keep = SharedKvPages::pages_for((uint32_t) std::clamp<int64_t>(positions, 0, u.max_cells));
        if (keep >= old) return;
        // Complete deferred commits before the fence, which drains GPU users before retiring IDs.
        std::string err;
        if (!commit_settle(err)) {
            basalt::log::error("basalt serve", "shared host KV: settling slot %d: %s", b, err.c_str());
            std::exit(1);
        }
        const auto fence_started = Clock::now();
        if (!fence_slot_devices(err)) {
            basalt::log::error("basalt serve", "shared host KV: retiring slot %d: %s", b, err.c_str());
            std::exit(1);
        }
        const double fence_ms = std::chrono::duration<double, std::milli>(Clock::now() - fence_started).count();
        for (size_t k = 0; k <= stages.size(); ++k) {
            if (!update_shared_table(k, b, keep, old - keep, nullptr, true)) {
                basalt::log::error("basalt serve", "shared host KV: retiring slot %d, stage %zu", b, k);
                std::exit(1);
            }
        }
        if (!lease.pool.resize(lease, keep)) std::abort();
        if (keep == 0)
            basalt::log::info("basalt serve", "shared host KV: released slot %d, %zu cells free of %u; trim GPU fence %.3f ms",
                              b, lease.pool.available() * SharedKvPages::cells_per_page,
                              lease.pool.capacity() * SharedKvPages::cells_per_page, fence_ms);
        return;
    }
    if (kv_floor <= 0) return;
    const int64_t keep = positions <= 0 ? 0 : o.batch > 0 ? cells_needed(u, positions) : positions + kKvGrowCells;
    if (!kv_release(u, keep, e, false, positions <= 0 && b > 0))
        basalt::log::warn("basalt serve", "elastic KV: %s", e.c_str());
    regrow_due_ = true;
}

// the cache maps its tail again where the cells left room
void QfnEngine::room_take() {
    std::string e;
    if (regrow_due_ && !cache_regrow(e)) basalt::log::warn("basalt serve", "%s", e.c_str());
    regrow_due_ = false;
}

uint64_t QfnEngine::slot_room_wanted(int b, int64_t positions) {
    if (kv_floor <= 0) return 0;
    int64_t add = 0;   // the slot's grow and its loop sessions'
    const LoopSet ls = loop_of(b);
    for (int i = -1; i < ls.n; ++i) {
        basalt::core::SessionState& u = slot_state(i < 0 ? b : ls.v[i]);
        if (o.batch > 0 && cells_needed(u, positions) <= basalt::core::session_kv_cells(u)) continue;   // no grow is due (slot_kv_back)
        const int64_t cells = o.batch > 0 ? slot_cells(u, positions) : std::min<int64_t>(std::max<int64_t>(positions + kKvGrowCells, kv_floor), u.max_cells);
        add += std::max<int64_t>(0, (int64_t) basalt::core::session_kv_grow_bytes(u, cells));
    }
    if (add <= 0) return 0;
    const int64_t room = room_above_reserve();
    return add > room ? (uint64_t) (add - room) : 0;
}

int64_t QfnEngine::room_above_reserve() const {
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    return std::max<int64_t>(0, (int64_t) free_b - ((int64_t) o.vram_reserve_mib << 20) - pool_headroom());
}

int64_t QfnEngine::slot_kv_bytes(int b) {
    int64_t n = 0;
    const LoopSet ls = loop_of(b);
    for (int i = -1; i < ls.n; ++i) {
        basalt::core::SessionState& u = slot_state(i < 0 ? b : ls.v[i]);
        n += (int64_t) (basalt::core::session_kv_mapped_bytes(u) + basalt::core::session_kv_bytes_for(u, 0));
    }
    return n;
}

std::string QfnEngine::kv_line(int b) {
    if (const auto* lease = slot_state(b).host_lease) {
        using basalt::core::SharedKvPages;
        return "shared host KV: slot " + std::to_string(b) + " holds " +
               std::to_string(lease->pages().size() * SharedKvPages::cells_per_page) + " cells; " +
               std::to_string(lease->pool.available() * SharedKvPages::cells_per_page) + " free of " +
               std::to_string(lease->pool.capacity() * SharedKvPages::cells_per_page);
    }
    if (kv_floor <= 0) return "KV: whole";
    char line[200];
    std::snprintf(line, sizeof line, "elastic KV: slot %d backs %lld cells, the expert cache %lld of %lld slots", b,
                  (long long) basalt::core::session_kv_cells(slot_state(b)), (long long) xcache.slots(),
                  (long long) xcache.full_slots());
    return line;
}

// ---- the running state and the cells

size_t QfnEngine::running_bytes(int b) {
    size_t bytes = kHeadBytes;
    for (const Shard& sh : slot_shards(b)) {   // (a loop session keeps no PLE history)
        const auto& u = *sh.s;
        basalt::core::ConversationStateSizes z;
        std::string err;
        if (!basalt::core::conversation_session_sizes(g, u, z, err)) return 0;
        bytes += z.gdn + (sh.real && u.ple_hist ? z.ple : 0) + (size_t) u.qsa_alloc * (z.tail + z.dead + z.block_pos);
    }
    return bytes;
}

// the head holds the PLE hash's last two tokens; the regions: the GDN rows, the PLE's history, each layer's indexer tail
bool QfnEngine::slot_running_state(int b, int64_t pos, bool save, basalt::core::RunningState& s, std::string& e) {
    solo_leave(e);
    basalt::core::SessionState& u = slot_state(b);
    if (save && (!commit_settle(e) || !ver.wait_commit(e) || !fence_slot_devices(e))) return false;
    // the head: the PLE hash's last two tokens, the pictures' count and their rows and grids (the slot's table rows follow
    // from them)
    s.head.assign(kHeadBytes, 0);
    if (save) {
        std::memcpy(s.head.data(), u.ple_prev, 2 * sizeof(int32_t));
        const std::vector<VisImg> imgs = vis_head_imgs(b, pos);
        const int32_t n = (int32_t) imgs.size();
        std::memcpy(s.head.data() + 2 * sizeof(int32_t), &n, sizeof n);
        if (n > 0) std::memcpy(s.head.data() + 3 * sizeof(int32_t), imgs.data(), (size_t) n * sizeof(VisImg));
    }
    s.regions.clear();
    s.stream = nullptr;
    s.peer_regions.clear();
    s.peer_device = -1;
    s.peer_stream = nullptr;
    s.further.clear();
    if (snapshot_stages() > 1) s.peer_device = stage_device(1);
    for (size_t k = 2; k < snapshot_stages(); ++k) s.further.push_back({{}, nullptr, stage_device(k)});
    for (const Shard& sh : slot_shards(b)) {   // the slot's regions on each stage, then each loop session's after them
        const size_t k = sh.k;
        const auto& shard = *sh.s;
        basalt::core::ConversationStateSizes z;
        if (!basalt::core::conversation_session_sizes(g, shard, z, e)) return false;
        auto* regions = k == 0 ? &s.regions : k == 1 ? &s.peer_regions : &s.further[k - 2].regions;
        regions->push_back({shard.gdn_state, z.gdn});
        if (sh.real && shard.ple_hist) regions->push_back({shard.ple_hist, z.ple});
        for (int64_t j = 0; j < shard.qsa_alloc; ++j) {
            const auto& st = shard.qsa_states[shard.qsa_ord0 + j];
            regions->push_back({st.idx_tail, z.tail});
            regions->push_back({st.idx_dead, z.dead});
            regions->push_back({st.idx_block_pos, z.block_pos});
        }
    }
    return true;
}

bool QfnEngine::slot_running_restored(int b, int64_t pos, const uint8_t* head, std::string& e) {
    solo_leave(e);
    basalt::core::SessionState& u = slot_state(b);
    std::memcpy(u.ple_prev, head, 2 * sizeof(int32_t));
    if (!mrope_host.empty()) {   // the slot's pictures as the checkpoint held them
        int32_t n = 0;
        std::memcpy(&n, head + 2 * sizeof(int32_t), sizeof n);
        std::vector<VisImg> imgs((size_t) std::clamp<int32_t>(n, 0, kVisMaxImages));
        if (!imgs.empty()) std::memcpy(imgs.data(), head + 3 * sizeof(int32_t), imgs.size() * sizeof(VisImg));
        // a picture's rows past `pos` are still to be read: the rows of the table; else the shift
        const bool rows = std::any_of(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start + im.n > pos; });
        if (!vis_set(b, std::move(imgs), rows, e)) return false;
    }
    // The indexer's spare pooled row is a copy of the partial block's dead keys.
    const size_t row = (size_t) pos / (size_t) basalt::kernels::qsa_real_shapes().idx_block;
    for (const Shard& sh : slot_shards(b)) {   // (a looped slot's loop sessions too)
        const size_t k = sh.k;
        const basalt::core::OnDevice on(stage_device(k));
        const auto& shard = *sh.s;
        basalt::core::ConversationStateSizes z;
        if (!shared_device_current(stage_device(k)) || !basalt::core::conversation_session_sizes(g, shard, z, e)) return false;
        for (int64_t j = 0; z.dead > 0 && j < shard.qsa_alloc; ++j) {
            const auto& st = shard.qsa_states[shard.qsa_ord0 + j];
            if (cudaMemcpyAsync(st.idx_pooled + row * (size_t) g.idx_key_dim, st.idx_dead, z.dead,
                                cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess) {
                e = "running state: copying the partial pooled row failed";
                return false;
            }
        }
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) { e = "running state: synchronizing the restored shard failed"; return false; }
    }
    return true;
}

size_t QfnEngine::slot_cells_bytes(int b, int64_t positions) {
    size_t n = 0;
    for (const Shard& sh : slot_shards(b)) {
        const auto& u = *sh.s;
        for (int64_t j = 0; j < u.qsa_alloc; ++j)
            n += basalt::core::conversation_kv_bytes(u.qsa_states[u.qsa_ord0 + j], g, positions, true);
    }
    if (draft_cells()) n += basalt::core::conversation_kv_bytes(mtp.kv_state(), g, positions, false);
    return n;
}

bool QfnEngine::slot_save_cells(int b, std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    if (!commit_settle(e) || !ver.wait_commit(e) || !fence_slot_devices(e)) return false;
    kv.clear();
    for (const Shard& sh : slot_shards(b)) {
        const size_t k = sh.k;
        const basalt::core::OnDevice on(stage_device(k));
        if (!shared_device_current(stage_device(k))) { e = "saving cells: wrong stage device"; return false; }
        const auto& u = *sh.s;
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            kv.emplace_back();
            if (!basalt::core::conversation_kv_save(kv.back(), u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
        }
    }
    if (draft_cells()) {
        kv.emplace_back();
        if (batch_spec ? !mtp.save_store(b, positions, kv.back(), e)
                       : !mtp.snapshot_main(e) || !basalt::core::conversation_kv_save(kv.back(), mtp.kv_state(), g, positions, false, e))
            return false;
    }
    return true;
}

bool QfnEngine::slot_restore_cells(int b, const std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    size_t count = draft_cells() ? 1 : 0;
    const std::vector<Shard> shards = slot_shards(b);   // the slot's layers, then each loop session's
    for (const Shard& sh : shards) count += (size_t) sh.s->qsa_alloc;
    if (kv.size() != count) { e = "cells of another layout"; return false; }
    if (!commit_settle(e) || !ver.wait_commit(e) || !fence_slot_devices(e)) return false;
    if (slot_state(b).host_lease) {
        size_t i = 0;
        for (const Shard& sh : shards) {
            const auto& u = *sh.s;
            for (int64_t j = 0; j < u.qsa_alloc; ++j)
                if (!basalt::core::conversation_kv_validate(kv[i++], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e))
                    return false;
        }
        if (draft_cells() && !basalt::core::conversation_kv_validate(kv.back(), mtp.kv_state(), g, positions, false, e))
            return false;
    }
    if (const Result r = slot_kv_back(b, positions); !r.ok()) {
        e = r.message;
        return false;
    }
    if (!shared_write(b, 0, positions, e)) return false;
    size_t i = 0;
    for (const Shard& sh : shards) {
        const size_t k = sh.k;
        const basalt::core::OnDevice on(stage_device(k));
        if (!shared_device_current(stage_device(k))) { e = "restoring cells: wrong stage device"; return false; }
        const auto& u = *sh.s;
        for (int64_t j = 0; j < u.qsa_alloc; ++j)
            if (!basalt::core::conversation_kv_restore(kv[i++], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) { e = "restoring cells: synchronizing the shard failed"; return false; }
    }
    if (draft_cells()) {   // the draft layer's cells come in through the main sequence, then into the slot's store
        if (!mtp.use_main(e) || !basalt::core::conversation_kv_restore(kv.back(), mtp.kv_state(), g, positions, false, e) ||
            cudaDeviceSynchronize() != cudaSuccess || (batch_spec && !mtp.copy_store(mtp.main_store(), b, positions, e)))
            return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

void QfnEngine::slot_set_history(int b, const int32_t* tokens, int64_t n) {
    { std::string e; solo_leave(e); }
    basalt::core::SessionState& u = slot_state(b);
    u.ple_prev[0] = n >= 2 ? tokens[n - 2] : -1;
    u.ple_prev[1] = n >= 1 ? tokens[n - 1] : -1;
}

// ---- the prompt

// Positions [r.pos, r.pos + r.n_tokens) of the slot's prompt.  `r.tokens - r.pos` is the prompt from its first token (the
// engine reads parts of one vector).  0: read; else an error in `e` (or a stop the caller found).
int64_t QfnEngine::slot_read(int b, const basalt::model::PrefillRequest& r, std::string& e, QfnSession* self) {
    solo_leave(e);
    if (const cudaError_t pending = cudaGetLastError(); pending != cudaSuccess)
        basalt::log::warn("basalt serve", "a CUDA error was pending before slot %d's read: %s", b, cudaGetErrorString(pending));
    if (!shared_write(b, r.pos, r.pos + r.n_tokens, e)) return 1;
    basalt::core::SessionState& slot = slot_state(b);
    basalt::core::SessionState& view = rviews[(size_t) b];
    (void) cudaGetLastError();   // a non-sticky error an earlier call left (the encoder's) is its own, not this read's
    const int32_t* ids32 = r.tokens - r.pos;
    const int64_t last = r.pos + r.total_tokens;   // the prompt's last token: its first window feeds it
    apply_pending(true);
    if (!xq_drain()) { e = "an adaptive refill failed"; return 1; }
    if (!mrope_host.empty()) {   // a read from an earlier position drops the pictures at or past it
        std::vector<VisImg> imgs = vis_slot[(size_t) b].imgs;
        const size_t had = imgs.size();
        imgs.erase(std::remove_if(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start >= r.pos && !(embedding_read_ && im.start == r.pos); }), imgs.end());
        if (imgs.size() != had && !vis_set(b, std::move(imgs), vis_slot[(size_t) b].range != 0, e)) return 1;
    }
    const bool own_table = vis_rope_offset(b) != 0;
    if (mtp_on) mtp.set_rope_offset(mtp.main_store(), vis_rope_offset(b));   // the read's draft rows: the main sequence
    read_no_split_ = own_table || sp.embd_rows != nullptr;
    make_view(view, b);
    sp.set_session(view);   // (it waits for the last read's warm-up of the PLE rows: the tokens below may go)
    sp.set_ucen(slot.ucen);
    sp.set_lora(slot.lora);
    // A layer split's later stages read into the slot's own state on their cards too, not their solo session. The
    // binding ends with this part (on every exit, cancellation included): the stages' Prefill holds its solo session
    // between parts, as the verifier resumes the slot.
    struct RestoreStageSessions {
        decltype(stages)& chain;
        size_t bound = 0;
        ~RestoreStageSessions() {
            while (bound > 0) {
                auto& st = *chain[--bound];
                st.sp.set_session(st.ss);
                st.sp.set_ucen(st.ss.ucen);
                st.sp.set_lora(st.ss.lora);
            }
        }
    } restore{stages};
    for (size_t k = 0; k < stages.size() && !bslot_ss.empty(); ++k) {
        make_view(sviews[k][(size_t) b], b, k + 1);
        ++restore.bound;
        stages[k]->sp.set_session(sviews[k][(size_t) b]);
        stages[k]->sp.set_ucen(sviews[k][(size_t) b].ucen);
        stages[k]->sp.set_lora(sviews[k][(size_t) b].lora);
    }
    read_ids_.resize((size_t) last + 1);
    for (size_t i = 0; i < read_ids_.size(); ++i) read_ids_[i] = ids32[i];
    const int64_t* ids = read_ids_.data();
    if (mtp_on) {
        mtp.set_ple_session(&view);
        if (batch_spec && !mtp.use_store(b, e)) return 1;
        if (!reading_.count(b)) {   // the request's first part: the drafter's row subset learns the prompt
            mtp.set_prompt_len(last + 1);
            mtp.begin_request(ids, last + 1);
        }
    }
    if (df_on && !reading_.count(b)) dflash2.note_prompt(ids32, last + 1);   // its words the draft list lacks
    df_read_sess = b;
    reading_.insert(b);
    sp.should_stop = [&] { return r.stop && r.stop(); };
    sp.set_ple_warm(ids, r.pos, r.pos + r.n_tokens, last);
    struct Others {
        bool& f;
        ~Others() { f = false; }
    } others{read_others_};
    read_others_ = r.others;
    // a short part (the new message of a chat that continues from a checkpoint, the assistant header) goes through the verify
    // windows, S tokens at a time: the batched path has a high fixed cost per run however few tokens it has, and lends slots it must
    // refill after. A part with picture rows needs the batched path, and so does one read while other slots decode in batch windows.
    const bool window = self != nullptr && r.n_tokens <= o.short_read && read_windows_ok(r.pos, r.pos + r.n_tokens);
    const auto read_window = [&] {
        // the windows read with the whole expert cache: an earlier part's loan (it stays out between the batched parts)
        // goes back first, as at the prompt's end - the solo windows' room is drained from a cache with no loan out
        QfnRead back(*this, nullptr, nullptr, 0);
        return back.finish(e) && read_windows(*self, ids, r.pos, r.pos + r.n_tokens, r, e);
    };
    const auto read_prompt = [&] {
        QfnRead rd(*this, &view, ids, last, !stages.empty() && batch_spec ? b : -1, slot_looped(b) ? b : -1);
        const bool ok = rd.read(r.pos, r.pos + r.n_tokens, [&](int64_t done) { if (r.progress) r.progress((int) (done - r.pos)); }, e);
        // the read advanced the PLE hash's token window on the view: it is the slot's
        slot.ple_prev[0] = view.ple_prev[0];
        slot.ple_prev[1] = view.ple_prev[1];
        slot.ple_token = view.ple_token;
        return ok;
    };
    const bool ok = slot_read_with_mrope(window, own_table, [&](bool select) {
        if (select) vis_select(b); else vis_unselect();
    }, read_window, read_prompt);
    sp.should_stop = nullptr;
    read_no_split_ = false;
    return ok ? 0 : 1;
}

bool QfnEngine::read_windows_ok(int64_t a, int64_t b) const {
    if (sp.embd_rows != nullptr)
        for (int64_t i = a; i < b; ++i)
            if (sp.embd_rows[i] != nullptr) return false;
    return true;
}

// tokens [a, b) of the slot through its session's windows (solo when it runs alone, else one-segment batch windows: no loan
// of the cache and no stall of a window's worth of other slots): every token is committed and the picks are discarded, then the
// draft layer takes the windows' residuals
bool QfnEngine::read_windows(QfnSession& self, const int64_t* ids, int64_t a, int64_t b, const basalt::model::PrefillRequest& r, std::string& e) {
    basalt::model::ModelSession* ms = &self;
    std::vector<int32_t> win((size_t) S), nxt((size_t) S);
    for (int64_t q = a; q < b;) {
        if (r.stop && r.stop()) { e = "cancelled"; return false; }
        const int T = (int) std::min<int64_t>(S, b - q);
        for (int t = 0; t < T; ++t) {
            win[(size_t) t] = (int32_t) ids[q + t];
            nxt[(size_t) t] = (int32_t) ids[q + t + 1];
        }
        int32_t pick = 0;
        basalt::model::DecodeRequest d;
        d.tokens = win.data();
        d.n_tokens = T;
        d.pos = q;
        d.next_token = &pick;
        int keep = T;
        basalt::model::Result res = self.decode_window(d);
        if (res.ok()) res = self.decode_kept(&ms, &keep, 1);
        if (!res.ok()) { e = res.message; return false; }
        if (!commit_settle(e)) return false;
        if (mtp_on) {
            // the draft layer's PLE rows follow the slot's own state when the window ran in a batch
            if (!self.solo_now()) mtp.set_ple_session(bslot_ss[0][(size_t) self.slot()].get());
            const bool ok = !stages.empty() && batch_spec
                ? mtp.catch_up(self.slot(), ver.final_R_all(), nxt.data(), T, q, e)
                : mtp.prefill(ver.final_R_all(), nxt.data(), T, q, e);
            if (!self.solo_now()) mtp.set_ple_session(&rviews[(size_t) self.slot()]);
            if (!ok) return false;
        }
        q += T;
        if (r.progress) r.progress((int) (q - a));
    }
    return ver.wait_commit(e);
}

bool QfnEngine::read_finish(int b, std::string& e) {
    reading_.erase(b);
    sp.set_ple_warm(nullptr, 0, 0, 0);
    QfnRead rd(*this, nullptr, nullptr, 0);
    const bool ok = rd.finish(e);
    sp.set_session(ss);
    for (auto& st : stages) st->sp.set_session(st->ss);
    if (mtp_on) mtp.set_ple_session(&ss);
    return ok;
}

}  // namespace basalt::models::qwen4exp::serve

// src/models/qwen4exp/serve/slots.cpp - what a slot's session asks of the engine: its state, cells, running state
// and the facts the shared server reports.
#include "admission.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/models/qwen4exp/serve/kv_line.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "basalt/program/image_loan.hpp"
#include "pool_floor_room.hpp"
#include "regrow_refill.hpp"
#include "session.hpp"
#include "slot_lend.hpp"
#include "basalt/core/checkpoint_transfer.hpp"

#include <array>
#include <cstdlib>

#include <vector>

namespace basalt::models::qwen4exp::serve {

using basalt::model::Result;
using basalt::model::Status;

// the slot's state; a start without slots (a KV format whose windows cannot batch) has one conversation: the solo session
basalt::core::SessionState& Engine::slot_state(int b) { return stage_state(0, b); }

basalt::core::SessionState& Engine::stage_state(size_t k, int b) {
    return bslot_ss.empty() ? (k == 0 ? ss : stages[k - 1]->ss) : *bslot_ss[k][(size_t) b];
}

int Engine::stage_device(size_t k) const { return k == 0 ? 0 : stages[k - 1]->dev; }

// ---- Looped-Qwen4 seats.  The loop sessions (depth - 1 per seat, per stage) follow the real slots in the stage lists: engine index
// o.batch + seat * (depth - 1) + (pass - 1).  A slot holds at most one seat; every per-slot operation below that moves the slot's
// state or cells (zero, K/V backing and trim, copy-on-write, prefix fork, running state, saved cells) covers its loop sessions too, at
// the same positions.  What stays the real slot's alone: the draft layer's K/V, the pictures, the PLE history, the slot's cap.
int Engine::loop_index(int b, int p) const {
    if (loop_p1_ || b < 0 || b >= (int) seat_of_.size() || seat_of_[(size_t) b] < 0 || p < 1 || p >= loop_depth) return -1;
    return o.batch + seat_of_[(size_t) b] * (loop_depth - 1) + (p - 1);
}

bool Engine::slot_looped(int b) const { return b >= 0 && b < (int) seat_of_.size() && seat_of_[(size_t) b] >= 0; }

Engine::LoopSet Engine::loop_of(int b) const {
    LoopSet s;
    for (int p = 1; p < loop_depth && s.n < 2; ++p)
        if (const int i = loop_index(b, p); i >= 0) s.v[s.n++] = i;
    return s;
}

// the slot's sessions on every stage: its own, then each loop session's (the order its saved state is in)
std::vector<Engine::Shard> Engine::slot_shards(int b) {
    std::vector<Shard> v;
    const LoopSet ls = loop_of(b);
    for (int i = -1; i < ls.n; ++i)
        for (size_t k = 0; k < snapshot_stages(); ++k)
            v.push_back({k, &stage_state(k, i < 0 ? b : ls.v[i]), i < 0});
    return v;
}

// the loop sessions carry the slot's per-row flags (the verifier reads them from the real slot, the prompt path's views from these)
void Engine::loop_flags(int b) {
    const LoopSet ls = loop_of(b);
    for (int i = 0; i < ls.n; ++i)
        for (size_t k = 0; k <= stages.size(); ++k) {
            const basalt::core::SessionState& r = stage_state(k, b);
            basalt::core::SessionState& l = stage_state(k, ls.v[i]);
            l.ucen = r.ucen;
            l.lora = r.lora;
            l.lora_w = r.lora_w;
            l.wide = r.wide;
            l.quality = r.quality;
            l.adapt = r.adapt;
            l.q2miss = r.q2miss;
            l.experts = r.experts;
            l.rope_prof = r.rope_prof;
            l.ple.packs = r.ple.packs;
        }
}

// on: slot b holds a seat (its own, else a free one: the program layer freed one beforehand); off: it gives its seat back
bool Engine::loop_bind(int b, bool on) {
    if (!on) {
        loop_unbind(b);
        return true;
    }
    if (loop_depth < 2 || b < 0 || b >= (int) seat_of_.size()) return false;
    if (loop_p1_) {   // commit_p1: no seat to take, the mark is all a looped slot has (and the loop's memory, loaded now if it is not)
        std::string e;
        if (!loop_wake(e)) return false;
        seat_of_[(size_t) b] = 0;
        return true;
    }
    if (seat_of_[(size_t) b] < 0) {
        const auto free_seat = std::find(seat_holder_.begin(), seat_holder_.end(), -1);
        if (free_seat == seat_holder_.end()) {
            basalt::log::error("basalt serve", "loop: slot %d finds no free loop seat", b);
            return false;
        }
        seat_of_[(size_t) b] = (int) (free_seat - seat_holder_.begin());
        *free_seat = b;
    }
    loop_flags(b);
    return true;
}

// the seat goes back; the cells of its loop sessions go back to the pool with it (their state is garbage for the next holder)
void Engine::loop_unbind(int b) {
    if (!slot_looped(b)) return;
    if (loop_p1_) {
        seat_of_[(size_t) b] = -1;
        return;
    }
    const LoopSet ls = loop_of(b);
    for (int i = 0; i < ls.n; ++i) slot_kv_trim_one(ls.v[i], 0);
    seat_holder_[(size_t) seat_of_[(size_t) b]] = -1;
    seat_of_[(size_t) b] = -1;
}

basalt::core::SessionState& Engine::tp_slot_state(int b) {
    if (tp.bslot_ss.empty()) return tp.ss;
    return *tp.bslot_ss[(size_t) b];
}

void Engine::make_tp_view(basalt::core::SessionState& v, int b) {
    const basalt::core::SessionState& t = tp_slot_state(b);
    v = tp.ss;
    v.gdn_state = t.gdn_state;
    v.qsa_states = t.qsa_states;
    v.ple_hist = t.ple_hist;
    v.ple.hist = t.ple_hist;
    v.ple_prev[0] = t.ple_prev[0];
    v.ple_prev[1] = t.ple_prev[1];
    v.ple_token = t.ple_token;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

bool Engine::tp_regions(int b, std::vector<basalt::core::DeviceRegion>& out, std::string& e) {
    basalt::core::SessionState& u = tp_slot_state(b);
    basalt::core::ConversationStateSizes z;
    if (!basalt::core::conversation_session_sizes(g, u, z, e)) return false;
    out.clear();
    out.push_back({u.gdn_state, z.gdn});
    if (u.ple_hist) out.push_back({u.ple_hist, z.ple});
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        basalt::core::QsaState& st = u.qsa_states[u.qsa_ord0 + j];
        out.push_back({st.idx_tail, z.tail});
        out.push_back({st.idx_dead, z.dead});
        out.push_back({st.idx_block_pos, z.block_pos});
    }
    return true;
}

// a view of the stage's solo session (its scratch) carrying slot b's sequence state on that stage: what the prompt path
// works on for a prompt read into that slot
void Engine::make_view(basalt::core::SessionState& v, int b, size_t stage) {
    // A start without slots has one conversation, and its state on each card is that card's own session (what
    // `zero_slot` zeroes): a stage's `qsa_ord0` names ordinals of the STAGE's state array, so taking the main card's
    // here hands the stage value-initialised states (no cells, no pools) for every layer it owns.
    const basalt::core::SessionState& t = stage_state(stage, b);
    v = stage == 0 ? ss : stages[stage - 1]->ss;
    v.ucen = t.ucen;
    v.lora = t.lora;
    v.lora_w = t.lora_w;
    v.wide = t.wide;
    v.quality = t.quality;
    v.experts = t.experts;
    v.rope_prof = t.rope_prof;
    v.ple.packs = t.ple.packs;
    if (stage == 0) v.host_lease = t.host_lease;   // the slot's own pages (`ss`'s are the solo session's)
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
bool Engine::zero_slot(int b, std::string& e) {
    shared_counts_ &= ~(uint64_t{1} << b);
    if (!slot_wake(b, e)) return false;
    // the windows' deferred commit lands before the slot is zeroed: a bound slot's, or the main session's without slot sessions
    if ((solo_b_ == b || solo()) && !ver.wait_commit(e)) return false;
    if (!mrope_host.empty() && !vis_set(b, {}, false, e)) return false;
    for (size_t k = 0; k <= stages.size(); ++k) {
        basalt::core::SessionState& u = stage_state(k, b);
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
    if (tp.active) {
        basalt::core::SessionState& u = tp_slot_state(b);
        const basalt::core::OnDevice on1(tp.dev);
        if (&u == &tp.ss || tp.bslot_ss.empty()) basalt::core::session_zero(u, g, nullptr, (void*) tp.stream);
        else basalt::core::slot_state_zero(u, g, (void*) tp.stream);
        if (cudaStreamSynchronize(tp.stream) != cudaSuccess) {
            e = std::string("zeroing slot ") + std::to_string(b) + "'s TP rank 1 state: " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    // A subsequent solo_leave() writes solo_bound_'s PLE window back to slot_state(solo_b_); clear it here so a
    // previous conversation's last tokens do not leak into the new conversation's prefill.
    if (solo_bound_ != nullptr && solo_bound_ != &ss && solo_b_ == b) {
        solo_bound_->ple_prev[0] = -1;
        solo_bound_->ple_prev[1] = -1;
        solo_bound_->ple_token = -1;
        if (tp_solo_bound_ != nullptr && tp_solo_bound_ != &tp.ss) {
            tp_solo_bound_->ple_prev[0] = -1;
            tp_solo_bound_->ple_prev[1] = -1;
            tp_solo_bound_->ple_token = -1;
        }
    }
    if (solo_rule_slot_ == b || solo()) reset_solo_rule(-1);
    if (df_on) dflash2.forget_before(b, 0);
    return true;
}

// ---- the elastic KV

int64_t Engine::cells_needed(const basalt::core::SessionState& u, int64_t positions) {
    return cells_for_positions(positions, u.max_cells, basalt::kernels::kVerifySegMaxT);   // a slot's window
}

// The cells a slot backs for `positions`. A pool slot backs what it needs and as many again as it holds, at least a quarter
// of kKvGrowCells and at most kKvGrowCells more, so a conversation that grows maps its cells a few times (each map waits for
// the work in flight and moves experts) while a short one holds little of the expert cache; the solo session takes
// kKvGrowCells at a time.
int64_t Engine::slot_cells(const basalt::core::SessionState& u, int64_t positions) const {
    if (o.batch <= 0) return std::min<int64_t>(positions + kKvGrowCells, u.max_cells);
    const int64_t held = basalt::core::session_kv_cells(u);
    const int64_t grown = std::min<int64_t>(std::max<int64_t>(2 * held, kKvGrowCells / 4), positions + kKvGrowCells);
    return std::min<int64_t>(std::max<int64_t>(cells_needed(u, positions), grown), u.max_cells);
}

static bool shared_device_current(int expected) {
    int current = -1;
    return cudaGetDevice(&current) == cudaSuccess && current == expected;
}

bool Engine::update_shared_table(size_t k, int b, size_t offset, size_t count, const int32_t* ids,
                                    bool invalidate) {
    const int dev = stage_device(k);
    const basalt::core::OnDevice on(dev);
    if (!shared_device_current(dev)) return false;
    auto& shard = stage_state(k, b);
    if (!shard.host_pages) return false;
    // These residency maps are logical and private to the recipient. The donor
    // may still own the old physical host page, which is not a residency key here.
    // (A lent slot's maps are in its unmapped range: slot_wake resets them.)
    if (invalidate && !slot_lent(b))
        for (int64_t j = 0; j < shard.qsa_alloc; ++j)
            basalt::kernels::kv_stream_reset(shard.qsa_states[shard.qsa_ord0 + j].map, nullptr);
    auto* dest = shard.host_pages + offset;
    const size_t bytes = count * sizeof(int32_t);
    const auto status = ids ? cudaMemcpy(dest, ids, bytes, cudaMemcpyHostToDevice)
                            : cudaMemsetAsync(dest, 0xff, bytes, nullptr);
    const auto fence = cudaStreamSynchronize(nullptr);
    return status == cudaSuccess && fence == cudaSuccess;
}

// every card idle: the windows' commit has landed on the main card, and a later stage's work on its own
bool Engine::cards_idle(const char* what, std::string& e) {
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string(what) + ": " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (tp.active) {
        const basalt::core::OnDevice on1(tp.dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = std::string(what) + " (TP rank 1): " + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}

bool Engine::fence_slot_devices(std::string& e) {
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int dev = stage_device(k);
        const basalt::core::OnDevice on(dev);
        if (!shared_device_current(dev) || cudaDeviceSynchronize() != cudaSuccess) {
            e = "could not drain slot state on CUDA" + std::to_string(dev);
            return false;
        }
    }
    if (tp.active) {
        const basalt::core::OnDevice on1(tp.dev);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            e = "could not drain slot state on CUDA" + std::to_string(tp.dev);
            return false;
        }
    }
    return true;
}

Result Engine::remap_shared_slot(int b, size_t first, std::span<const int32_t> replacement) {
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
bool Engine::copy_shared_edge(int b, int32_t from, int32_t to, int cells, std::string& e) {
    using basalt::core::SharedKvPages;
    if (cells == 0 || from == to) return true;
    const size_t groups = (size_t) g.head_dim / basalt::kernels::KV_Q8_GROUP;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int dev = stage_device(k);
        const basalt::core::OnDevice on(dev);
        if (!shared_device_current(dev)) { e = "shared host KV: wrong edge-copy device"; return false; }
        auto& shard = stage_state(k, b);
        bool ok = true;
        for (int64_t j = 0; ok && j < shard.qsa_alloc; ++j) {
            const auto& h = shard.qsa_states[shard.qsa_ord0 + j].host;
            // the layer's pool arrays and the bytes of one cell of one head in each: FP16 K and V, or INT8 codes and their scales
            struct Plane { uint8_t* base; size_t cell; };
            const std::array<Plane, 4> planes = h.k_q
                ? std::array<Plane, 4>{{{(uint8_t*) h.k_q, (size_t) g.head_dim}, {(uint8_t*) h.v_q, (size_t) g.head_dim},
                                        {(uint8_t*) h.k_scale, groups * 2}, {(uint8_t*) h.v_scale, groups * 2}}}
                : std::array<Plane, 4>{{{(uint8_t*) h.k_pool, (size_t) g.head_dim * 2}, {(uint8_t*) h.v_pool, (size_t) g.head_dim * 2},
                                        {nullptr, 0}, {nullptr, 0}}};
            for (const Plane& plane : planes) {
                if (plane.cell == 0) continue;
                if (!plane.base) { ok = false; break; }
                const size_t head_bytes = SharedKvPages::cells_per_page * plane.cell;
                const size_t page_bytes = g.n_head_kv * head_bytes;
                for (int64_t head = 0; head < g.n_head_kv && ok; ++head) {
                    const size_t off = head * head_bytes;
                    ok = cudaMemcpy(plane.base + (size_t) to * page_bytes + off,
                                    plane.base + (size_t) from * page_bytes + off, (size_t) cells * plane.cell,
                                    cudaMemcpyDefault) == cudaSuccess;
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

bool Engine::shared_write(int b, int64_t first, int64_t end, std::string& e) {
    if (!shared_write_one(b, first, end, e)) return false;
    const LoopSet ls = loop_of(b);
    for (int i = 0; i < ls.n; ++i)
        if (!shared_write_one(ls.v[i], first, end, e)) return false;
    return true;
}

bool Engine::shared_write_one(int b, int64_t first, int64_t end, std::string& e) {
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
Result Engine::fork_shared_prefix(int b, int donor, int64_t cells, int64_t committed, bool ucen) {
    if (slot_looped(b) != slot_looped(donor)) return {Status::Refused, "shared host KV: donor and recipient differ in the loop"};
    // the donor may decode: its open windows land, and the solo windows' state goes back to its slot
    std::string le;
    solo_leave(le);
    if (!pipe_land(le)) return {Status::Error, le};
    Result r = fork_shared_core(b, donor, cells, committed, ucen, true);
    const LoopSet to = loop_of(b), from = loop_of(donor);
    for (int i = 0; r.ok() && i < to.n; ++i) r = fork_shared_core(to.v[i], from.v[i], cells, committed, ucen, false);
    return r;
}

// `real`: the slot's own session (its draft store forks with it); else one of its loop sessions
Result Engine::fork_shared_core(int b, int donor, int64_t cells, int64_t committed, bool ucen, bool real) {
    using basalt::core::SharedKvPages;
    constexpr auto ps = SharedKvPages::cells_per_page;
    auto& source = slot_state(donor);
    auto* from = source.host_lease;
    auto* to = slot_state(b).host_lease;
    if (b == donor || !from || !to || &from->pool != &to->pool || source.ucen != ucen ||
        cells < ps || cells > committed || committed > source.max_cells ||
        from->pages().size() < SharedKvPages::pages_for((uint32_t) committed))
        return {Status::Refused, "shared host KV: donor does not hold a compatible committed prefix"};
    const auto backed = slot_kv_back(b, cells);
    if (!backed.ok()) return backed;
    std::string e;
    if (!slot_wake(donor, e)) return {kv_short ? Status::Refused : Status::Error, e};   // (its pooled keys are read below)
    if (!commit_settle(e) || !ver.wait_commit(e) || !fence_slot_devices(e)) return {Status::Error, e};
    if (real && mtp_on && (!batch_spec || !mtp.fork_store(donor, b, cells, committed, e)))
        return {Status::Refused, e.empty() ? "shared host KV: private draft store unavailable" : e};
    // Restore only the retained edge and pooled indexer. GDN/PLE/tail were restored privately by the caller.
    const size_t pages = (size_t) cells / ps;
    if (cells % ps && (!shared_write(b, cells, cells + 1, e) ||
        !copy_shared_edge(b, from->pages()[pages], to->pages()[pages], (int) (cells % ps), e)))
        return {Status::Error, e};
    const size_t pooled_rows = (size_t) (cells / g.idx_block), key_row = (size_t) g.idx_key_dim * sizeof(uint16_t);   // f16 bits
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int dev = stage_device(k);
        const basalt::core::OnDevice on(dev);
        if (!shared_device_current(dev)) return {Status::Error, "shared host KV: wrong indexer device"};
        const auto& src = stage_state(k, donor);
        const auto& dst = stage_state(k, b);
        bool ok = src.qsa_alloc == dst.qsa_alloc;
        for (int64_t j = 0; ok && j < src.qsa_alloc; ++j) {
            const auto& v = src.qsa_states[src.qsa_ord0 + j];
            const auto& u = dst.qsa_states[dst.qsa_ord0 + j];
            ok = pooled_rows == 0 ||   // (a row each idx_pooled_stride apart: a session's interleaved layers)
                 cudaMemcpy2D(u.idx_pooled, (size_t) u.idx_pooled_stride * sizeof(uint16_t), v.idx_pooled,
                              (size_t) v.idx_pooled_stride * sizeof(uint16_t), key_row, pooled_rows, cudaMemcpyDeviceToDevice) == cudaSuccess;
        }
        if (cudaStreamSynchronize(nullptr) != cudaSuccess || !ok)
            return {Status::Error, "shared host KV: copying the private indexer failed"};
    }
    auto& pool = to->pool;
    const auto prefix = from->pages().first(pages);
    for (const auto id : prefix) if (!pool.pin_page(id)) std::abort();
    const auto result = remap_shared_slot(b, 0, prefix);
    if (!result.ok()) return result;
    if (real) {
        int pictures = 0;
        if (!mrope_host.empty())
            for (const VisImg& im : vis_slot[(size_t) donor].imgs) pictures += im.start < cells;
        basalt::log::info("basalt serve", "SHARE slot=%d donor=%d pages=%zu shared=%zu copied=%lld pictures=%d logical=%zu physical=%zu",
                          b, donor, pages, pages * ps, (long long) (cells % ps), pictures, pool.capacity() - pool.available(),
                          pool.capacity() - pool.physical_available());
    }
    return {};
}

Result Engine::slot_kv_back(int b, int64_t positions) {
    // the slot backs cells again: a trim still held back for it would take them; the others' free room first
    if ((size_t) b < trim_due_.size()) trim_due_[(size_t) b] = -1;
    trims_due_apply();
    // a slot's first request brings its drafter ring set at admission: short of room it waits or is refused like its KV
    if (std::string re; !df_rings(b, re)) return {kv_short ? Status::Refused : Status::Error, re};
    Result r = slot_kv_back_one(b, positions);
    const LoopSet ls = loop_of(b);
    for (int i = 0; r.ok() && i < ls.n; ++i) r = slot_kv_back_one(ls.v[i], positions);
    return r;
}

Result Engine::slot_kv_back_one(int b, int64_t positions) {
    basalt::core::SessionState& u = slot_state(b);
    if (u.host_lease) {
        using basalt::core::SharedKvPages;
        // a lent slot (slot lending) is backed again when its conversation continues, before its first window
        if (std::string we; !slot_wake(b, we)) return {kv_short ? Status::Refused : Status::Error, we};
        if (positions < 0 || positions > u.max_cells) return {Status::Error, "shared host KV: invalid extent"};
        // --exp slot_sparse=1: the slot's pooled keys are mapped by cells; this extent's (and its window's) come in first
        if (u.kv_group != nullptr && slot_lend_on && cells_needed(u, positions) > basalt::core::session_kv_cells(u)) {
            std::string ke;
            if (!kv_fit(u, slot_cells(u, positions), ke, true, cells_needed(u, positions)))
                return {kv_short ? Status::Refused : Status::Error, ke};
        }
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
    const int n_sides = (int) stages.size() + 1;   // side 0 is CUDA0, k >= 1 the stages
    if (stages.empty()) {   // one card: no side to agree with, so no vectors unless a grow is due
        basalt::core::SessionState& u = stage_state((size_t) 0, b);
        if (cells_needed(u, positions) <= basalt::core::session_kv_cells(u)) return {};
    }
    std::vector<int64_t> before((size_t) n_sides, -1);   // cells each side's slot held before its fit; -1: no grow due there
    std::vector<bool> fresh((size_t) n_sides, false);
    for (int k = 0; k < n_sides; ++k) {
        basalt::core::SessionState& u = stage_state((size_t) k, b);
        const int64_t need = cells_needed(u, positions);
        if (need <= basalt::core::session_kv_cells(u)) continue;
        fresh[(size_t) k] = !u.kv_extra.empty() && basalt::core::session_kv_cells(u) == 0;   // a slot's state backed from nothing
        before[(size_t) k] = basalt::core::session_kv_cells(u);
        std::string ke;
        if (!kv_fit_side(kv_side(k), u, slot_cells(u, positions), ke, true, need)) {
            const bool short_now = kv_short;
            // all-or-rollback: the sides before k give back the cells they took
            for (int j = 0; j < k; ++j) {
                if (before[(size_t) j] < 0) continue;
                std::string re;
                if (!kv_release_side(kv_side(j), stage_state((size_t) j, b), before[(size_t) j], re, false))
                    basalt::log::warn("basalt serve", "elastic KV: %s", re.c_str());
            }
            if (!stages.empty()) regrow_due_ = true;   // a split side that fell short is mapped again later
            kv_short = short_now;
            return {short_now ? Status::Refused : Status::Error, ke};
        }
    }
    // kv_fit_side may trim a side to min_cells, so the sides can hold different cells: give the extra back on the larger
    // ones so every side holds the least one granted (no regrow here: room_take maps the freed room later)
    int64_t agreed = -1;
    for (int k = 0; k < n_sides; ++k) {
        const int64_t c = basalt::core::session_kv_cells(stage_state((size_t) k, b));
        if (agreed < 0 || c < agreed) agreed = c;
    }
    for (int k = 0; k < n_sides; ++k) {
        basalt::core::SessionState& u = stage_state((size_t) k, b);
        if (basalt::core::session_kv_cells(u) <= agreed) continue;
        std::string re;
        const uint64_t was = basalt::core::session_kv_mapped_bytes(u);
        // a failed give-back only leaves that side more cells than it needs: said, not refused
        if (!kv_release_side(kv_side(k), u, agreed, re, false))
            basalt::log::warn("basalt serve", "slot %d, KV side %d keeps its extra cells: %s", b, k, re.c_str());
        if (basalt::core::session_kv_mapped_bytes(u) != was) regrow_due_ = true;
    }
    for (int k = 0; k < n_sides; ++k)
        if (fresh[(size_t) k]) basalt::core::slot_state_remap(stage_state((size_t) k, b));
    return {};
}

void Engine::slot_kv_trim(int b, int64_t positions) {
    std::string e;
    if (positions <= 0 && !mrope_host.empty()) vis_set(b, {}, false, e);
    slot_kv_trim_one(b, positions);
    const LoopSet ls = loop_of(b);
    for (int i = 0; i < ls.n; ++i) slot_kv_trim_one(ls.v[i], positions);
}

void Engine::slot_kv_trim_one(int b, int64_t positions) {
    std::string e;
    basalt::core::SessionState& u = slot_state(b);
    if (u.host_lease) {
        using basalt::core::SharedKvPages;
        auto& lease = *u.host_lease;
        const size_t old = lease.pages().size();
        const size_t keep = SharedKvPages::pages_for((uint32_t) std::clamp<int64_t>(positions, 0, u.max_cells));
        if (keep >= old) { slot_trimmed(b, positions); return; }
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
        slot_trimmed(b, positions);
        return;
    }
    if (kv_floor <= 0) return;
    // A prompt's loan is out (a read between its batched part and its window part, which parks idle conversations for
    // it): the KV cannot move until the loan is back. The trim waits for it (trims_due_apply), so a parked conversation's
    // cells go back to the expert cache then instead of staying backed for a conversation the slot no longer holds.
    bool lent = false;
    for (const PfPart& p : pf_parts) lent = lent || !p.lent.empty();
    if (b >= 0 && lent) {
        if (trim_due_.size() <= (size_t) b) trim_due_.resize((size_t) b + 1, -1);
        trim_due_[(size_t) b] = positions;
        return;
    }
    if ((size_t) b < trim_due_.size()) trim_due_[(size_t) b] = -1;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        e.clear();
        basalt::core::SessionState& u = stage_state((size_t) k, b);
        const int64_t keep = positions <= 0 ? 0 : o.batch > 0 ? cells_needed(u, positions) : positions + kKvGrowCells;
        if (!kv_release_side(kv_side(k), u, keep, e, false, positions <= 0 && b > 0)) {
            // the string carries its own "elastic KV: " prefix when it has one; errors that never had it - an
            // "expert loan residency:" refusal, say - keep the wrapper's context
            if (e.rfind("elastic KV:", 0) != 0) e.insert(0, "elastic KV: ");
            basalt::log::warn("basalt serve", "%s", e.c_str());
        }
    }
    regrow_due_ = true;
}

// ---- slot lending (--exp slot_lend, load/sessions.cpp).  With KV streaming over the shared host pool a batch slot past the first is one lazy range
// of VRAM (its state: the GDN rows, the PLE history, each QSA layer's indexer, the pools' VRAM pages and residency maps).  An idle slot gives
// the range back to the expert cache (slot_lend) and takes it again when its conversation continues (slot_wake).  What is authoritative waits
// in a shelf of page-locked RAM: the running state's regions (the set a checkpoint saves) and each layer's pooled indexer rows up to the
// conversation's position.  The K/V is in the host pool and the slot keeps its lease, so nothing else moves; the VRAM pages and the maps are
// caches (reset, refilled by the first windows).  The range's addresses never move (KvArena), so no graph is captured again.

// a lent slot's ranges: its state's, and with --exp slot_sparse=1 its pooled keys' (the session's kv_group) after it
static bool slot_ranges(const basalt::core::SessionState& u) {
    return u.kv_extra.size() == 1 || (u.kv_extra.size() == 2 && u.kv_group != nullptr && u.kv_extra[1] == u.kv_group);
}

// slot b is one lazy range with nothing mapped: it is lent (or never used)
bool Engine::slot_lent(int b) {
    if (!slot_lend_on || b < 1 || b >= o.batch) return false;
    const basalt::core::SessionState& u = slot_state(b);
    return slot_ranges(u) && basalt::core::session_kv_cells(u) == 0;
}

bool Engine::slot_lendable(int b) {
    if (!slot_lend_on || b < 1 || b >= o.batch || slot_looped(b)) return false;
    const basalt::core::SessionState& u = slot_state(b);
    return slot_ranges(u) && basalt::core::session_kv_cells(u) > 0;
}

// The shelf of slot b for a conversation of `pos` positions.  False (nothing kept) when the RAM or the copy fails.
bool Engine::slot_shelve(int b, int64_t pos, std::string& e) {
    if (!commit_settle(e) || !ver.wait_commit(e) || !fence_slot_devices(e)) return false;
    basalt::core::RunningState rs;
    rs.head.assign(kHeadBytes, 0);   // (the head's words are the slot's host fields: they stay)
    if (!running_regions(b, rs, e)) return false;
    const basalt::core::SessionState& u = slot_state(b);
    basalt::core::ConversationStateSizes z;
    if (!basalt::core::conversation_session_sizes(g, u, z, e)) return false;
    const int64_t max_rows = u.qsa_states[u.qsa_ord0].idx_pooled_rows;
    const int64_t rows = shelf_pooled_rows(pos, g.idx_block, max_rows);
    Shelf& sh = shelves_[(size_t) b];
    try {
        sh.bytes.resize(shelf_bytes(rs.bytes(), u.qsa_alloc, z.dead, pos, g.idx_block, max_rows));
    } catch (const std::bad_alloc&) {
        e = "slot lend: no RAM for the shelf";
        sh.release();
        return false;
    }
    sh.running = rs.bytes();
    sh.pos = pos;
    sh.pinned = cudaHostRegister(sh.bytes.data(), sh.bytes.size(), cudaHostRegisterPortable) == cudaSuccess;
    if (!sh.pinned) (void) cudaGetLastError();
    uint8_t* at = sh.bytes.data() + sh.running;
    bool ok = basalt::core::running_copy_out(rs, sh.bytes.data(), e);
    for (int64_t j = 0; ok && j < u.qsa_alloc; ++j, at += (size_t) rows * z.dead) {
        const auto& st = u.qsa_states[u.qsa_ord0 + j];
        ok = cudaMemcpy2D(at, z.dead, st.idx_pooled, (size_t) st.idx_pooled_stride * sizeof(uint16_t), z.dead, (size_t) rows,
                          cudaMemcpyDeviceToHost) == cudaSuccess;
        if (!ok) e = "slot lend: copying the pooled keys to the shelf failed";
    }
    if (!ok) sh.release();
    return ok;
}

// The shelf back into the mapped range, then the spare pooled row; the shelf goes.
bool Engine::slot_unshelve(int b, std::string& e) {
    Shelf& sh = shelves_[(size_t) b];
    basalt::core::RunningState rs;
    rs.head.assign(kHeadBytes, 0);
    if (!running_regions(b, rs, e) || rs.bytes() != sh.running) { if (e.empty()) e = "slot wake: the shelf is of another layout"; return false; }
    if (!basalt::core::running_copy_in(rs, sh.bytes.data(), e)) return false;
    const basalt::core::SessionState& u = slot_state(b);
    basalt::core::ConversationStateSizes z;
    if (!basalt::core::conversation_session_sizes(g, u, z, e)) return false;
    const int64_t rows = shelf_pooled_rows(sh.pos, g.idx_block, u.qsa_states[u.qsa_ord0].idx_pooled_rows);
    const uint8_t* at = sh.bytes.data() + sh.running;
    for (int64_t j = 0; j < u.qsa_alloc; ++j, at += (size_t) rows * z.dead) {
        const auto& st = u.qsa_states[u.qsa_ord0 + j];
        if (cudaMemcpy2D(st.idx_pooled, (size_t) st.idx_pooled_stride * sizeof(uint16_t), at, z.dead, z.dead, (size_t) rows,
                         cudaMemcpyHostToDevice) != cudaSuccess) {
            e = "slot wake: copying the pooled keys back failed";
            return false;
        }
    }
    if (!restore_spare_row(b, sh.pos, e)) return false;
    sh.release();
    return true;
}

// Slot b gives its range back to the expert cache.  `positions`: the tokens of the conversation it keeps (0: none, no shelf).  False, nothing
// changed, when it cannot now (a prompt read or a loan is out, the shelf has no RAM): it stays backed.
bool Engine::slot_lend(int b, int64_t positions, std::string& e) {
    if (!slot_lendable(b) || reading_claims.holds(b) || solo_b_ == b) return false;
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) return false;   // (kv_drain would refuse)
    if (!shelves_) shelves_ = std::make_unique<Shelf[]>(bslot_ss[0].size());
    const auto t0 = Clock::now();
    basalt::core::SessionState& u = slot_state(b);
    const int64_t before = xcache.slots();
    const double mib = (double) basalt::core::session_kv_mapped_bytes(u) / 1048576.0;
    if (positions > 0 && !slot_shelve(b, positions, e)) return false;
    const size_t shelf = shelves_[(size_t) b].bytes.size();
    if (!kv_release(u, 0, e, false, true)) {
        shelves_[(size_t) b].release();
        return false;
    }
    regrow_due_ = true;   // the cache maps the range's VRAM again, a bounded step a round (room_take)
    res_audit("slot-lend");
    basalt::log::info("basalt serve", "slot lend: slot %d lent %.0f MiB (shelf %.0f MiB, %lld tokens) in %.1f ms, the expert cache %lld -> %lld slots",
                      b, mib, (double) shelf / 1048576.0, (long long) positions,
                      std::chrono::duration<double, std::milli>(Clock::now() - t0).count(), (long long) before, (long long) xcache.slots());
    return true;
}

// Slot b's range is mapped again (kv_fit: the cache's tail shrinks, the experts there move or go back to RAM) and its state restored: from the
// shelf, or as a new sequence's.  A no-op unless lent.  kv_short is set when there is no room for it.
bool Engine::slot_wake(int b, std::string& e) {
    if (!slot_lent(b)) return true;
    const auto t0 = Clock::now();
    basalt::core::SessionState& u = slot_state(b);
    const int64_t before = xcache.slots();
    // --exp slot_sparse=1: the pooled keys are mapped for the conversation the shelf keeps (else a first step); slot_kv_back
    // maps more before a window needs them
    int64_t cells = u.max_cells, need = 0;
    if (u.kv_group != nullptr) {
        const bool held = shelves_ && shelves_[(size_t) b].held();
        need = held ? cells_needed(u, shelves_[(size_t) b].pos) : 0;
        cells = held ? slot_cells(u, shelves_[(size_t) b].pos) : std::min<int64_t>(std::max<int64_t>(kKvGrowCells / 4, 1), u.max_cells);
    }
    if (!kv_fit(u, cells, e, true, need)) return false;
    const double mib = (double) basalt::core::session_kv_mapped_bytes(u) / 1048576.0;
    // the range is back, zeroed: the residency maps start empty and the pages refill from the host pool, as after any resume
    for (int64_t j = 0; j < u.qsa_alloc; ++j) basalt::kernels::kv_stream_reset(u.qsa_states[u.qsa_ord0 + j].map, nullptr);
    const bool kept = shelves_ && shelves_[(size_t) b].held();
    const size_t shelf = kept ? shelves_[(size_t) b].bytes.size() : 0;
    if (kept) {
        if (!slot_unshelve(b, e)) return false;
    } else {
        basalt::core::slot_state_remap(u);
    }
    if (cudaStreamSynchronize(nullptr) != cudaSuccess) { e = "slot wake: the restore failed"; return false; }
    res_audit("slot-wake");
    basalt::log::info("basalt serve", "slot lend: slot %d woke %.0f MiB (shelf %.0f MiB) in %.1f ms, the expert cache %lld -> %lld slots",
                      b, mib, (double) shelf / 1048576.0, std::chrono::duration<double, std::milli>(Clock::now() - t0).count(),
                      (long long) before, (long long) xcache.slots());
    return true;
}

// A conversation left slot b (its cells trimmed to 0): a backed slot is lent at once with nothing to keep; a lent one drops its shelf.
void Engine::slot_trimmed(int b, int64_t positions) {
    if (positions > 0 || !slot_lend_on || b < 1 || b >= o.batch) return;
    if (shelves_) shelves_[(size_t) b].release();
    if (std::string e; !slot_lend(b, 0, e) && !e.empty()) basalt::log::warn("basalt serve", "%s", e.c_str());
}

// whether a trim waits for a loan to come back
bool Engine::trims_due() const {
    for (const int64_t keep : trim_due_)
        if (keep >= 0) return true;
    return false;
}

// the cache maps its tail again where the cells left room, on every side (best effort: a side that fails is logged, the others still map)
// the trims a loan held back, once it is back (between rounds and before a slot backs cells)
void Engine::trims_due_apply() {
    for (const PfPart& p : pf_parts)
        if (!p.lent.empty()) return;
    for (size_t b = 0; b < trim_due_.size(); ++b) {
        if (trim_due_[b] < 0) continue;
        const int64_t keep = trim_due_[b];
        trim_due_[b] = -1;
        slot_kv_trim((int) b, keep);
    }
}

// --exp slot_sparse=1: a slot that writes beside a read maps its pooled keys as it grows, out of the cache's tail, which the
// read borrows. A few MiB up front let it write on; a slot that passes them all the same waits for the loan (kv_loan_refuses).
void Engine::sparse_cells_ahead() {
    static const int64_t ahead = basalt::core::exp_flag("slot_ahead", 4096);
    if (ahead <= 0 || !slot_lend_on || bslot_ss.empty()) return;
    for (int b = 1; b < (int) bslot_ss[0].size(); ++b) {
        basalt::core::SessionState& u = slot_state(b);
        if (u.kv_group == nullptr || !u.host_lease || slot_lent(b)) continue;
        const int64_t written = (int64_t) u.host_lease->pages().size() * basalt::core::SharedKvPages::cells_per_page;
        const int64_t held = basalt::core::session_kv_cells(u);
        const int64_t want = cells_needed(u, std::min<int64_t>(written + ahead, u.max_cells));
        if (written == 0 || held == 0 || want <= held) continue;
        if (std::string e; !kv_fit(u, want, e, true, held) && !kv_short) basalt::log::warn("basalt serve", "%s", e.c_str());
    }
}

void Engine::room_take_before_read() {
    sparse_cells_ahead();
    static const bool defer = basalt::core::exp_flag("defer_room", 0) != 0;
    // the read lends the cache's top slots: a regrow now would refill exactly those slots and the loan would take them
    // again; regrow_due_ stays as the trim left it, and the serving rounds regrow (stepped while a slot decodes)
    if (defer && !pf_parts.empty() && pf_parts[0].first >= 0 && stages.empty()) return;
    room_take();
}

// `step` >= 0 (between two windows): at most that many bytes on CUDA0's side, the rest at the next round
void Engine::room_take(int64_t step) {
    if (loan_return_.state.active()) return;   // keep the return's slot addresses fixed until it lands
    if (!stages.empty() && !pending.empty()) return;   // a swap in flight owns its slot: regrow after it lands (regrow_due_ stays set)
    if (!regrow_due_) {
        // one card: an earlier regrow fell short of the evicted experts (no room then). Try again now and then, and only
        // with no read open and no loan out, so the retry never moves the cache under a prompt's layout.
        if (!regrow_short_ || --regrow_wait_ > 0) return;
        regrow_wait_ = kRegrowRetryRounds;
        if (!reading_claims.empty()) return;
        for (const PfPart& p : pf_parts)
            if (!p.lent.empty()) return;
    }
    // a prompt's loan is out between its parts: its experts are not home yet, so regrow waits (regrow_due_ stays set)
    for (const PfPart& p : pf_parts)
        if (!stages.empty() && !p.lent.empty()) return;
    const int64_t before = xcache.mapped_bytes();
    bool all = true;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        std::string e;
        if (!cache_regrow_side(kv_side(k), e, k == 0 ? step : -1)) {
            all = false;
            basalt::log::warn("basalt serve", "%s", e.c_str());
        }
    }
    // a split side that failed stays due, so the next room_take retries it; a stepped regrow stays due until the tail is whole
    regrow_due_ = (!stages.empty() && !all) ||
                  (step >= 0 && xcache.mapped_bytes() > before && xcache.segmented() && xcache.mapped_bytes() < xcache.full_bytes());
    // A single card retries while its slots still need their experts, including failed refills after a successful map.
    const bool was_short = regrow_short_;
    regrow_short_ = stages.empty() && xcache.segmented() && !vram_evicted.empty() &&
                    (xcache.mapped_bytes() < xcache.full_bytes() || regrow_refill_due(vram_evicted, xcache.slots()));
    if (regrow_short_ && (!was_short || regrow_wait_ <= 0)) regrow_wait_ = kRegrowRetryRounds;
    if (was_short && !regrow_short_)
        basalt::log::info("basalt serve", "elastic KV: the expert cache is whole again after a deferred regrow (%lld slots)",
                          (long long) xcache.slots());
}

// the most VRAM any one side's device is short of for slot b's grow and any evicted expert-cache tail
// (each device has its own room, so the sides do not add up)
uint64_t Engine::slot_room_wanted(int b, int64_t positions) {
    if (kv_floor <= 0) return 0;
    uint64_t want = 0;
    const LoopSet ls = loop_of(b);   // the slot's grow and its loop sessions' (each on every side)
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        const int64_t unmapped =
            sd.cache->segmented() && sd.cache->mapped_bytes() < sd.cache->full_bytes() && !sd.evicted->empty()
                ? (int64_t) (sd.cache->full_bytes() - sd.cache->mapped_bytes())
                : 0;
        for (int i = -1; i < ls.n; ++i) {
            basalt::core::SessionState& u = stage_state((size_t) k, i < 0 ? b : ls.v[i]);
            int64_t add = 0;
            if (o.batch <= 0 || cells_needed(u, positions) > basalt::core::session_kv_cells(u)) {
                const int64_t cells = o.batch > 0 ? slot_cells(u, positions) : std::min<int64_t>(std::max<int64_t>(positions + kKvGrowCells, kv_floor), u.max_cells);
                add = std::max<int64_t>(0, kv_fresh_bytes(sd, u, cells));   // (a held floor's free pages need no room)
            }
            const int64_t need = add + unmapped;
            if (need <= 0) continue;
            const basalt::core::OnDevice on(sd.dev);
            const int64_t room = room_above_reserve(k);
            if (need > room) want = std::max<uint64_t>(want, (uint64_t) (need - room));
        }
    }
    return want;
}

int64_t Engine::room_above_reserve(int side) const {
    return std::max<int64_t>(0, read_kv_vram_room(side, free_kept(side)));
}

std::vector<basalt::model::ModelSession::CardKv> Engine::slot_kv_by_card(int b) {
    // each side's share on its own card: CUDA0's and a layer split's later stages' (a loop seat's sessions count with the slot)
    std::vector<basalt::model::ModelSession::CardKv> out;
    const LoopSet ls = loop_of(b);
    for (size_t k = 0; k <= stages.size(); ++k) {
        uint64_t n = 0;
        for (int i = -1; i < ls.n; ++i) {
            basalt::core::SessionState& u = stage_state(k, i < 0 ? b : ls.v[i]);
            n += basalt::core::session_kv_mapped_bytes(u) + basalt::core::session_kv_bytes_for(u, 0);
        }
        out.push_back({k == 0 ? home_dev() : stages[k - 1]->dev, n});
    }
    return out;
}

std::string Engine::kv_line(int b) {
    if (const auto* lease = slot_state(b).host_lease) {
        using basalt::core::SharedKvPages;
        return "shared host KV: slot " + std::to_string(b) + " holds " +
               std::to_string(lease->pages().size() * SharedKvPages::cells_per_page) + " cells; " +
               std::to_string(lease->pool.available() * SharedKvPages::cells_per_page) + " free of " +
               std::to_string(lease->pool.capacity() * SharedKvPages::cells_per_page);
    }
    if (kv_floor <= 0) return "KV: whole";
    // the cells the slot backs on every side: the least over the sides
    int64_t cells = -1;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const int64_t c = basalt::core::session_kv_cells(stage_state(k, b));
        cells = cells < 0 ? c : std::min(cells, c);
    }
    std::vector<KvLineStage> later;
    for (const auto& st : stages) later.push_back({st->dev, st->cache.slots(), st->cache.full_slots()});
    return kv_line_text(cells, b, xcache.slots(), xcache.full_slots(), later);
}

int Engine::slot_kv_fits_after(int b, int64_t positions, int freed_b) {
    if (kv_floor <= 0) return -1;
    std::vector<basalt::core::KvCardNeed> cards;
    cards.reserve(stages.size() + 2);
    const uint64_t gran = std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
    const uint64_t ring_need = df_on && !dflash2.has_rings(b) ? (dflash2.ring_set_bytes() + gran - 1) / gran * gran : 0;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        const basalt::core::SessionState& u = stage_state((size_t) k, b);
        const basalt::core::SessionState& u_freed = stage_state((size_t) k, freed_b);
        const int64_t had = basalt::core::session_kv_cells(u);
        const int64_t need_cells = cells_needed(u, positions);
        const uint64_t kv_need = need_cells > had ? basalt::core::session_kv_grow_bytes(u, need_cells) : 0;
        const uint64_t kv_freed = basalt::core::session_kv_unmap_bytes(u_freed, 0);
        const int64_t read_new = std::max<int64_t>(0, need_cells - had);
        const int64_t base_floor = cache_floor_slots_side(sd);
        const int64_t split_floor = k == 0 && o.batch > 1 ? split_floor_slots() : 0;
        const int peers_now = k == 0 && o.batch > 1 ? peers_with_cells(sd, u) : 0;
        const int freed_peer = &u_freed != &u && basalt::core::session_kv_cells(u_freed) > 0 ? 1 : 0;
        const int peers_after = std::max(0, peers_now - freed_peer);
        const int64_t floor_now = admission_floor_slots(base_floor, split_floor, read_new, kReadCells, peers_now);
        const int64_t floor_after = admission_floor_slots(base_floor, split_floor, read_new, kReadCells, peers_after);
        const uint64_t spare_now = (uint64_t) kv_spare_bytes(sd, floor_now);
        const uint64_t spare_after = (uint64_t) kv_spare_bytes(sd, floor_after);
        const uint64_t extra_floor = spare_after > spare_now ? spare_after - spare_now : 0;
        if (k == 0 && ring_need > 0) {
            if (sd.cache->segmented()) {
                // Drafter rings allocate via graph_room_side: driver VRAM only (never KV floor pages) and no cache
                // eviction while resident peers remain.
                const int64_t base_vram = read_kv_vram_room(0, (int64_t) o.vram_reserve_mib << 20);
                const int64_t cache_spare = (int64_t) gran * basalt::program::kv_cache_spare_granules(
                    sd.cache->mapped_bytes(), (int64_t) gran, std::min<int64_t>(base_floor, sd.cache->full_slots()),
                    [&](int64_t keep) { return sd.cache->slots_after_shrink(keep); });
                const int res_now = resident_peers_side(sd, u);
                const int res_after = res_now > 0 ? std::max(0, res_now - freed_peer) : 0;
                const uint64_t ring_now = (uint64_t) std::max<int64_t>(0, base_vram + (res_now == 0 ? cache_spare : 0));
                const uint64_t ring_after_cache = (uint64_t) std::max<int64_t>(0, base_vram + (res_after == 0 ? cache_spare : 0));
                uint64_t freed_vram = kv_freed;
                if (!kv_pools.empty() && kv_pools[0]->reservoir.active() && kv_pools[0]->reservoir.floor_bytes() > 0) {
                    const uint64_t owned_b = kv_pools[0]->reservoir.owned_bytes(), floor_b = kv_pools[0]->reservoir.floor_bytes();
                    freed_vram = std::min(kv_freed, owned_b > floor_b ? owned_b - floor_b : 0);
                }
                cards.push_back({ring_need, ring_now,
                                 (ring_after_cache > ring_now ? ring_after_cache - ring_now : 0) + freed_vram});
            }
            if (kv_need > 0) cards.push_back({kv_need + ring_need, spare_now, extra_floor + kv_freed});
        } else {
            cards.push_back({kv_need, spare_now, extra_floor + kv_freed});
        }
    }
    return basalt::core::kv_pool_fits_after(cards.data(), cards.size());
}

// ---- the running state and the cells
//
// A layer split's later stages hold their layers' part of a slot's conversation on their own cards: their GDN rows,
// indexer tails and cells are saved and restored with the main card's, or a restore leaves them holding the conversation
// the slot served last.

// The most a slot's saved state holds: the checkpoint blocks are sized from it at start (session_engine.cpp), and a slot that is not
// looped now may take a seat later, so it counts the state of seat 0's loop sessions too (a loop session's GDN rows of the core and
// the indexer tails of its QSA layers: on FN ~37 MiB + 4 tails over the real slot's ~113 MiB).
size_t Engine::running_bytes(int b) {
    size_t bytes = kHeadBytes;
    std::vector<Shard> shards = slot_shards(b);
    if (o.loop_depth > 1 && !loop_p1_ && !slot_looped(b))
        for (int p = 1; p < o.loop_depth; ++p)
            for (size_t k = 0; k < snapshot_stages(); ++k)
                shards.push_back({k, &stage_state(k, o.batch + (p - 1)), false});
    for (const Shard& sh : shards) {   // (a loop session keeps no PLE history)
        const auto& u = *sh.s;
        basalt::core::ConversationStateSizes z;
        std::string err;
        if (!basalt::core::conversation_session_sizes(g, u, z, err)) return 0;
        bytes += z.gdn + (sh.real && u.ple_hist ? z.ple : 0) + (size_t) u.qsa_alloc * (z.tail + z.dead + z.block_pos);
    }
    if (tp.active) {
        std::vector<basalt::core::DeviceRegion> r;
        std::string err;
        if (!tp_regions(b, r, err)) return 0;
        bytes += basalt::core::RunningState::sum(r);
    }
    return bytes;
}

// the head holds the PLE hash's last two tokens; the regions: the GDN rows, the PLE's history, each layer's indexer tail
bool Engine::slot_running_state(int b, int64_t pos, bool save, basalt::core::RunningState& s, std::string& e) {
    if (!slot_wake(b, e)) return false;
    solo_leave(e);
    // the last window's commit lands before a restore too, not only before a save: with a drafter decode_kept leaves it open,
    // and on a layer split the later stages commit at the settle.  Left to the next read, the old window's last rows went
    // into the state the checkpoint had just put back on those cards
    if (!pipe_land(e) || !commit_settle(e)) return false;
    basalt::core::SessionState& u = slot_state(b);
    if (save && (!ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)) || !fence_slot_devices(e)))
        return false;   // every stream is idle
    // the head: the PLE hash's last two tokens, the pictures' count and their rows and grids (the slot's table rows follow
    // from them)
    s.head.assign(kHeadBytes, 0);
    if (save) running_head(b, pos, u.ple_prev, s.head.data());
    return running_regions(b, s, e);
}

void Engine::running_head(int b, int64_t pos, const int32_t prev[2], uint8_t* head) const {
    std::memset(head, 0, kHeadBytes);
    std::memcpy(head, prev, 2 * sizeof(int32_t));
    const std::vector<VisImg> imgs = vis_head_imgs(b, pos);
    const int32_t n = (int32_t) imgs.size();
    std::memcpy(head + 2 * sizeof(int32_t), &n, sizeof n);
    if (n > 0) std::memcpy(head + 3 * sizeof(int32_t), imgs.data(), (size_t) n * sizeof(VisImg));
}

bool Engine::set_read_taps(int b, const basalt::model::PrefillRequest& r, std::string& e) {
    const basalt::core::SessionState& u = slot_state(b);
    basalt::core::ConversationStateSizes z;
    if (!basalt::core::conversation_session_sizes(g, u, z, e)) return false;
    const size_t ple = u.ple_hist ? z.ple : 0;
    std::vector<basalt::prefill::Prefill::StateTap> v;
    for (const basalt::model::PrefillTap& t : r.taps) {
        if (t.out == nullptr || t.pos < 2 || t.pos <= (v.empty() ? r.pos : v.back().pos) || t.pos > r.pos + r.n_tokens ||
            snapshot_stages() != 1 || slot_looped(b)) {
            e = "a checkpoint inside the read is outside it, or the slot's state is not whole on one card";
            return false;
        }
        uint8_t* const at = t.out + kHeadBytes;
        v.push_back({t.pos, at, at + z.gdn, at + z.gdn + ple, ple, z.tail, z.dead, z.block_pos});
    }
    sp.set_state_taps(v);
    for (auto& st : pstages) st->sp.set_state_taps(v);   // (a prompt split's cards read their layers' part)
    return true;
}

// the regions of the slot's running state on each stage (the slot's, then each loop session's)
bool Engine::running_regions(int b, basalt::core::RunningState& s, std::string& e) {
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
    if (tp.active) {
        if (!tp_regions(b, s.peer_regions, e)) return false;
        s.peer_stream = tp.stream;
        s.peer_device = tp.dev;
    }
    return true;
}

bool Engine::slot_running_restored(int b, int64_t pos, const uint8_t* head, std::string& e) {
    if (!slot_wake(b, e)) return false;
    solo_leave(e);
    basalt::core::SessionState& u = slot_state(b);
    std::memcpy(u.ple_prev, head, 2 * sizeof(int32_t));
    if (tp.active) std::memcpy(tp_slot_state(b).ple_prev, head, 2 * sizeof(int32_t));
    if (!mrope_host.empty()) {   // the slot's pictures as the checkpoint held them
        int32_t n = 0;
        std::memcpy(&n, head + 2 * sizeof(int32_t), sizeof n);
        std::vector<VisImg> imgs((size_t) std::clamp<int32_t>(n, 0, kVisMaxImages));
        if (!imgs.empty()) std::memcpy(imgs.data(), head + 3 * sizeof(int32_t), imgs.size() * sizeof(VisImg));
        // a picture's rows past `pos` are still to be read: the rows of the table; else the shift
        const bool rows = std::any_of(imgs.begin(), imgs.end(), [&](const VisImg& im) { return im.start + im.n > pos; });
        if (!vis_set(b, std::move(imgs), rows, e)) return false;
    }
    return restore_spare_row(b, pos, e);
}

// The indexer's spare pooled row is a copy of the partial block's dead keys.
bool Engine::restore_spare_row(int b, int64_t pos, std::string& e) {
    const size_t row = (size_t) pos / (size_t) basalt::kernels::qsa_real_shapes().idx_block;
    for (const Shard& sh : slot_shards(b)) {   // (a looped slot's loop sessions too)
        const size_t k = sh.k;
        const basalt::core::OnDevice on(stage_device(k));
        const auto& shard = *sh.s;
        basalt::core::ConversationStateSizes z;
        if (!shared_device_current(stage_device(k)) || !basalt::core::conversation_session_sizes(g, shard, z, e)) return false;
        for (int64_t j = 0; z.dead > 0 && j < shard.qsa_alloc; ++j) {
            const auto& st = shard.qsa_states[shard.qsa_ord0 + j];
            if (cudaMemcpyAsync(st.idx_pooled + row * (size_t) st.idx_pooled_stride, st.idx_dead, z.dead,
                                cudaMemcpyDeviceToDevice, nullptr) != cudaSuccess) {
                e = "running state: copying the partial pooled row failed";
                return false;
            }
        }
        if (cudaStreamSynchronize(nullptr) != cudaSuccess) { e = "running state: synchronizing the restored shard failed"; return false; }
    }
    if (tp.active) {
        const basalt::core::SessionState& t = tp_slot_state(b);
        basalt::core::ConversationStateSizes z;
        if (!basalt::core::conversation_session_sizes(g, t, z, e)) return false;
        const basalt::core::OnDevice on1(tp.dev);
        for (int64_t j = 0; z.dead > 0 && j < t.qsa_alloc; ++j) {
            const basalt::core::QsaState& st = t.qsa_states[t.qsa_ord0 + j];
            if (cudaMemcpyAsync(st.idx_pooled + row * (size_t) st.idx_pooled_stride, st.idx_dead, z.dead, cudaMemcpyDeviceToDevice,
                                tp.stream) != cudaSuccess) {
                e = std::string("running state (TP rank 1): ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        if (!cards_idle("running state", e)) return false;
    }
    return true;
}

// the cells: each stage's layers in turn, the main card's first, then the draft layer's
size_t Engine::slot_cells_bytes(int b, int64_t positions, size_t* full_segments, std::vector<size_t>* segments) {
    size_t n = 0;
    for (const Shard& sh : slot_shards(b)) {
        const auto& u = *sh.s;
        for (int64_t j = 0; j < u.qsa_alloc; ++j)
            n += basalt::core::conversation_kv_bytes(u.qsa_states[u.qsa_ord0 + j], g, positions, true, full_segments, segments);
    }
    if (tp.active) {
        const basalt::core::SessionState& u = tp_slot_state(b);
        for (int64_t j = 0; j < u.qsa_alloc; ++j)
            n += basalt::core::conversation_kv_bytes(u.qsa_states[u.qsa_ord0 + j], g, positions, true, full_segments, segments);
    }
    // The draft snapshot is saved afresh without the warm pool: count its bytes, never credit warm segments.
    const basalt::core::ModelGeometry& mg = mtp.geometry() != nullptr ? *mtp.geometry() : g;
    if (draft_cells()) n += basalt::core::conversation_kv_bytes(mtp.kv_state(), mg, positions, false);
    return n;
}

bool Engine::slot_save_cells(int b, std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e,
                               basalt::core::ConversationSegmentPool* pool,
                               basalt::core::ConversationKvReuse* reuse, size_t* reused_bytes) {
    // --exp park_timing=1: where a large save's time goes (diagnostic, off by default)
    static const bool timing = basalt::core::exp_flag("park_timing", 0) != 0;
    const auto tp0 = Clock::now();
    auto ms = [&]() { return std::chrono::duration<double, std::milli>(Clock::now() - tp0).count(); };
    if (!slot_wake(b, e)) return false;   // (the pooled keys are in the slot's range)
    const double t_wake = ms();
    solo_leave(e);
    const double t_solo = ms();
    if (!pipe_land(e) || !commit_settle(e) || !ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)) || !fence_slot_devices(e))
        return false;
    const double t_fence = ms();
    if (reused_bytes) *reused_bytes = 0;
    const std::vector<Shard> shards = slot_shards(b);   // the slot's layers, then each loop session's
    size_t layers = 0;
    for (const Shard& sh : shards) layers += size_t(sh.s->qsa_alloc);
    if (tp.active) layers += (size_t) tp_slot_state(b).qsa_alloc;
    // Validate geometry before moving storage. The draft window is always saved afresh.
    bool keep = reuse && reuse->kv.size() == layers + (draft_cells() ? 1 : 0) &&
                reuse->unchanged_tokens > 0 && reuse->unchanged_tokens <= reuse->captured_tokens &&
                reuse->unchanged_tokens <= positions;
    size_t i = 0;
    if (keep) {
        for (const Shard& sh : shards) {
            const auto& u = *sh.s;
            for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i) {
                std::string why;
                if (!basalt::core::conversation_kv_validate(reuse->kv[i], u.qsa_states[u.qsa_ord0 + j], g,
                                                           reuse->captured_tokens, true, why)) keep = false;
            }
        }
        if (tp.active) {
            const auto& u = tp_slot_state(b);
            for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i) {
                std::string why;
                if (!basalt::core::conversation_kv_validate(reuse->kv[i], u.qsa_states[u.qsa_ord0 + j], g,
                                                           reuse->captured_tokens, true, why)) keep = false;
            }
        }
    }
    kv.clear();
    if (keep) kv = std::move(reuse->kv);
    kv.resize(layers);
    i = 0;
    for (const Shard& sh : shards) {
        const size_t k = sh.k;
        const basalt::core::OnDevice on(stage_device(k));
        if (!shared_device_current(stage_device(k))) { e = "saving cells: wrong stage device"; return false; }
        const auto& u = *sh.s;
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            if (!basalt::core::conversation_kv_save(kv[i++], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e,
                                                   keep ? reuse->unchanged_tokens : 0, reused_bytes, pool, keep)) return false;
        }
    }
    if (tp.active) {
        basalt::core::SessionState& u = tp_slot_state(b);
        const basalt::core::OnDevice on1(tp.dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j) {
            if (!basalt::core::conversation_kv_save(kv[i++], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e,
                                                   keep ? reuse->unchanged_tokens : 0, reused_bytes, pool, keep)) return false;
        }
    }
    const double t_cells = ms();
    if (draft_cells()) {
        const basalt::core::ModelGeometry& mg = mtp.geometry() != nullptr ? *mtp.geometry() : g;
        kv.emplace_back();
        if (batch_spec ? !mtp.save_store(b, positions, kv.back(), e)
                       : !mtp.snapshot_main(e) || !basalt::core::conversation_kv_save(kv.back(), mtp.kv_state(), mg, positions, false, e))
            return false;
    }
    if (timing && positions >= 8192)
        basalt::log::info("basalt batch", "park timing: slot %d, %lld positions: wake %.1f solo %.1f fence %.1f cells %.1f draft %.1f ms (%s)",
                          b, (long long) positions, t_wake, t_solo, t_fence, t_cells, ms(), pool ? "pool" : keep ? "reuse" : "fresh");
    return true;
}

bool Engine::slot_restore_cells(int b, const std::vector<basalt::core::ConversationKv>& kv, int64_t positions, std::string& e) {
    if (!slot_wake(b, e)) return false;
    solo_leave(e);
    if (!pipe_land(e) || !commit_settle(e)) return false;   // as slot_running_state: an open commit writes the indexer's rows
    size_t count = draft_cells() ? 1 : 0;
    const std::vector<Shard> shards = slot_shards(b);   // the slot's layers, then each loop session's
    for (const Shard& sh : shards) count += (size_t) sh.s->qsa_alloc;
    if (tp.active) count += (size_t) tp_slot_state(b).qsa_alloc;
    if (kv.size() != count) { e = "cells of another layout"; return false; }
    if (!ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)) || !fence_slot_devices(e)) return false;
    if (slot_state(b).host_lease) {
        size_t i = 0;
        for (const Shard& sh : shards) {
            const auto& u = *sh.s;
            for (int64_t j = 0; j < u.qsa_alloc; ++j)
                if (!basalt::core::conversation_kv_validate(kv[i++], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e))
                    return false;
        }
        if (draft_cells() && !basalt::core::conversation_kv_validate(kv.back(), mtp.kv_state(), mtp.geometry() != nullptr ? *mtp.geometry() : g, positions, false, e))
            return false;
    }
    if (const Result r = slot_kv_back(b, positions); !r.ok()) {   // the cells come in where the slot backs them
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
    if (tp.active) {
        basalt::core::SessionState& u = tp_slot_state(b);
        const basalt::core::OnDevice on1(tp.dev);
        for (int64_t j = 0; j < u.qsa_alloc; ++j, ++i)
            if (!basalt::core::conversation_kv_restore(kv[i], u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
    }
    if (draft_cells()) {   // the draft layer's cells come in through the main sequence, then into the slot's store
        const basalt::core::ModelGeometry& mg = mtp.geometry() != nullptr ? *mtp.geometry() : g;
        if (!mtp.use_main(e) || !basalt::core::conversation_kv_restore(kv.back(), mtp.kv_state(), mg, positions, false, e) ||
            cudaDeviceSynchronize() != cudaSuccess)
            return false;
        mtp.restored_main(positions, kv.back().held_from);
        if (batch_spec && !mtp.copy_store(mtp.main_store(), b, positions, e)) return false;
    }
    if (!cards_idle("restoring cells", e)) return false;
    if (solo_rule_slot_ == b || solo()) reset_solo_rule(-1);
    if (df_on) dflash2.forget_before(b, 0);
    return true;
}

// slot `from`'s cells below `positions` into slot `to`, device to device: the target K/V below a position the slot has
// passed never changes, so the source may be decoding on.  The pages past `positions` and the indexer's spare row come
// along with later contents; the checkpoint's running state, mounted after, rewrites the spare row.  The draft layer's
// store keeps only its last pages: its copy is refused once the source has run past the window (copy_store `held`).
bool Engine::slot_copy_cells(int from, int to, int64_t positions, std::string& e) {
    if (from == to) { e = "a slot copies no cells into itself"; return false; }
    if (draft_cells() && !batch_spec) { e = "the draft layer's cells have no slot stores"; return false; }
    if (draft_cells() && !mtp.can_copy_store(from, positions)) {
        e = "mtp: the source sequence's draft window has left its store";
        return false;
    }
    solo_leave(e);
    if (!pipe_land(e) || !commit_settle(e) || !ver.wait_commit(e) || (pipe_batch_on && !ver_b.wait_commit(e)) || !cards_idle("copying cells", e))
        return false;
    if (const Result r = slot_kv_back(to, positions); !r.ok()) {   // the cells come in where the slot backs them
        e = r.message;
        return false;
    }
    if (draft_cells() && !mtp.copy_store(from, to, positions, e, true)) return false;
    for (size_t k = 0; k <= stages.size(); ++k) {
        const basalt::core::SessionState& s = stage_state(k, from);
        const basalt::core::SessionState& t = stage_state(k, to);
        if (s.qsa_alloc != t.qsa_alloc) { e = "cells of another layout"; return false; }
        const basalt::core::OnDevice on(k == 0 ? 0 : stages[k - 1]->dev);
        for (int64_t j = 0; j < t.qsa_alloc; ++j)
            if (!basalt::core::conversation_kv_copy(s.qsa_states[s.qsa_ord0 + j], t.qsa_states[t.qsa_ord0 + j], g, positions, true, e))
                return false;
    }
    if (tp.active) {
        const basalt::core::SessionState& s = tp_slot_state(from);
        const basalt::core::SessionState& t = tp_slot_state(to);
        if (s.qsa_alloc != t.qsa_alloc) { e = "cells of another layout"; return false; }
        const basalt::core::OnDevice on1(tp.dev);
        for (int64_t j = 0; j < t.qsa_alloc; ++j)
            if (!basalt::core::conversation_kv_copy(s.qsa_states[s.qsa_ord0 + j], t.qsa_states[t.qsa_ord0 + j], g, positions, true, e))
                return false;
    }
    if (!cards_idle("copying cells", e)) return false;
    if (df_on) dflash2.forget_before(to, positions);
    return true;
}

// As slot_save_cells, with readers of the slot's buffers in place of copies.
bool Engine::slot_cells_source(int b, std::vector<basalt::core::ConversationKvSource>& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    basalt::core::SessionState& u = slot_state(b);
    if (!ver.wait_commit(e) || cudaDeviceSynchronize() != cudaSuccess) {
        if (e.empty()) e = std::string("reading cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    kv.clear();
    for (int64_t j = 0; j < u.qsa_alloc; ++j) {
        kv.emplace_back();
        if (!basalt::core::conversation_kv_source(kv.back(), u.qsa_states[u.qsa_ord0 + j], g, positions, true, e)) return false;
    }
    if (draft_cells()) {
        const basalt::core::ModelGeometry& mg = mtp.geometry() != nullptr ? *mtp.geometry() : g;
        kv.emplace_back();
        if (batch_spec ? !mtp.store_source(b, positions, kv.back(), e)
                       : !mtp.snapshot_main(e) || !basalt::core::conversation_kv_source(kv.back(), mtp.kv_state(), mg, positions, false, e))
            return false;
        kv.back().shared = kv.back().shared || !batch_spec;   // the main sequence's working state, which any session drafts in
    }
    return fence_slot_devices(e);   // every card idle
}

// As slot_restore_cells, each layer's bytes copied in as the read delivers them.
bool Engine::slot_restore_cells_read(int b, const std::vector<basalt::core::ConversationKv>& shapes,
                                        basalt::core::ConversationKvRead& kv, int64_t positions, std::string& e) {
    solo_leave(e);
    if (!pipe_land(e) || !commit_settle(e)) return false;   // as slot_restore_cells
    basalt::core::SessionState& u = slot_state(b);
    const size_t layers = (size_t) u.qsa_alloc + (draft_cells() ? 1 : 0);
    if (shapes.size() != layers || kv.layers() != layers) { e = "cells of another layout"; return false; }
    if (const Result r = slot_kv_back(b, positions); !r.ok()) {
        e = r.message;
        return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    std::vector<basalt::core::ConversationKvTarget> to;
    for (int64_t j = 0; j < u.qsa_alloc; ++j) to.push_back({&u.qsa_states[u.qsa_ord0 + j], true});
    // the draft layer's cells come in through the main sequence, then into the slot's store
    if (draft_cells()) {
        if (!mtp.use_main(e)) return false;
        to.push_back({&mtp.kv_state(), false});
    }
    for (size_t j = 0; j < layers; ++j) {
        std::array<uint64_t, 5> payload{};
        for (int p = 0; p < 5; ++p) payload[(size_t) p] = kv.bytes(j, p);
        if (!basalt::core::conversation_kv_validate(shapes[j], payload, *to[j].state, g, positions, to[j].include_index, e))
            return false;
    }
    if (!basalt::core::conversation_kv_restore(kv, to, g, positions, e)) return false;
    if (draft_cells()) {   // as slot_restore_cells: the main sequence holds the image's cells from its held_from
        mtp.restored_main(positions, shapes.back().held_from);
        if (batch_spec && !mtp.copy_store(mtp.main_store(), b, positions, e)) return false;
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        e = std::string("restoring cells: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (solo_rule_slot_ == b || solo()) reset_solo_rule(-1);
    if (df_on) dflash2.forget_before(b, 0);
    return true;
}

void Engine::slot_set_history(int b, const int32_t* tokens, int64_t n) {
    { std::string e; solo_leave(e); }
    basalt::core::SessionState& u = slot_state(b);
    u.ple_prev[0] = n >= 2 ? tokens[n - 2] : -1;
    u.ple_prev[1] = n >= 1 ? tokens[n - 1] : -1;
    if (tp.active) {
        basalt::core::SessionState& u1 = tp_slot_state(b);
        u1.ple_prev[0] = u.ple_prev[0];
        u1.ple_prev[1] = u.ple_prev[1];
    }
}

}  // namespace basalt::models::qwen4exp::serve

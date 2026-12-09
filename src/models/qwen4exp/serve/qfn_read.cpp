// src/models/qwen4exp/serve/qfn_read.cpp - how Flash-Next lends the prompt path its buffers: slots of the expert cache, or
// memory of its own, and gives them back.
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <future>
#include <mutex>

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "qfn_read.hpp"

namespace basalt::models::qwen4exp::serve {

namespace {
// The ring depth of a read laid out for an idle card: deeper than any chunk needs, so the layout takes its own.
constexpr int kFullRing = 1 << 20;

// Looped Qwen4 / FN (see README): the most rows a looped read's chunk may have (the host buffers below hold that many).  The looped
// core is the loop file's (Options::loop_core_lb / loop_core_hi; Verifier::set_loop gets the same).
constexpr int64_t kLoopRows = 4096;   // Looped Qwen4 (loop file v1); Looped FN takes the prompt path's own chunk (loop_chunk)
// The chunks of a looped read whose pieces are in flight at once on a layer split (one host set each).
constexpr int kLoopInFlight = 2;

// The host rows one chunk's pieces pass on, each [rows][hc * n_embd] floats of mapped portable pinned memory (the
// loop ops and the pieces' copies address them directly from every card): X carries a piece's output to the next piece,
// A the anchor (the state before the core), SP the previous pass's output, S0 pass 0's (LoopCD's reference: Looped Qwen4 only).  Chunk c of a read uses set
// c % kLoopInFlight (set 0 alone on one card); a set is allocated by the first looped read that uses it, freed at exit.
struct LoopHost {
    float* x = nullptr;
    float* a = nullptr;
    float* sp = nullptr;
    float* s0 = nullptr;
    int64_t rows = 0;   // the rows each buffer holds
    ~LoopHost() {
        for (float* p : {x, a, sp, s0})
            if (p != nullptr) (void) cudaFreeHost(p);
    }
    // `n` rows per buffer; a set that holds fewer is freed and allocated again (no read is in flight: the caller is between reads)
    bool ensure(int64_t row_floats, int64_t n, bool with_s0, std::string& e) {
        if (x != nullptr && rows >= n && (s0 != nullptr || !with_s0)) return true;
        if (rows < n)
            for (float** p : {&x, &a, &sp, &s0})
                if (*p != nullptr) { (void) cudaFreeHost(*p); *p = nullptr; }
        for (float** p : {&x, &a, &sp, &s0})
            if ((*p == nullptr && (p != &s0 || with_s0)) && basalt::core::host_alloc((void**) p, (size_t) (n * row_floats) * sizeof(float),
                                         cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
                (void) cudaGetLastError();
                e = "looped read: the host rows' buffers (" + std::string(with_s0 ? "4" : "3") + " x " + std::to_string(n * row_floats * 4 >> 20) + " MiB of pinned memory)";
                for (float* q : {x, a, sp, s0})
                    if (q != nullptr) (void) cudaFreeHost(q);
                x = a = sp = s0 = nullptr;
                rows = 0;
                return false;
            }
        rows = std::max(rows, n);
        return true;
    }
};

LoopHost& loop_host(int set) {
    static LoopHost h[kLoopInFlight];
    return h[set];
}
}  // namespace

// the batched path's slots are lent just before its first run and given back (refilled) before a window
// reads - so the windows always see the whole expert cache - or once the prompt is read
// Every participant gives its loan back here: the rows it lent are refilled into the same slots from the
// arena, the residency table is restored, and one upload puts it on every device.  A stage refills through
// its own cache and its own device - a slot refilled into the wrong cache would leave that stage's cache
// holding an expert it does not own, which is silent and produces plausible tokens.
// (split in two halves so a layer split can queue every stage's copies before it waits for any)
bool QfnRead::refill_issue(PfPart& p, std::string& e, bool assign) {
    const basalt::core::OnDevice on(p.dev);
    for (const auto& [i, slot] : p.lent) {   // queued, one wait
        const uint8_t* b = rt_.srcp->blob(i / rt_.g.n_expert, i % rt_.g.n_expert);
        const int64_t nb = (int64_t) basalt::kernels::cpu::expert_layout().blob_bytes(i / rt_.g.n_expert);
        if (b == nullptr || !(p.cache->fill_slot_queued(slot, b, e, nb)))
            return false;
        if (assign) rt_.host_res[(size_t) i] = slot;
    }
    return true;
}

bool QfnRead::refill_wait(PfPart& p, std::string& e) {
    const basalt::core::OnDevice on(p.dev);
    if (!p.cache->sync_queued(e)) return false;
    p.lent.clear();
    p.lent_chunk = 0;
    return true;
}

bool QfnRead::refill_one(PfPart& p, std::string& e) {
    if (p.lent.empty()) return true;
    if (ov_copied) {
        for (const auto& [i, slot] : p.lent) rt_.host_res[(size_t) i] = slot;
        p.lent.clear();
        p.lent_chunk = 0;
        ov_copied = false;
        return true;
    }
    return refill_issue(p, e) && refill_wait(p, e);
}

// the memory a read beside the decoding slots holds its buffers in, given back: Prefill exposes no wait for the
// prompt path's streams of its own, and another stream (a draft layer's K/V work during the read) may still read
// rows from the region
void QfnRead::free_own(PfPart& p) {
    if (p.own == nullptr) return;
    const basalt::core::OnDevice on(p.dev);
    (void) cudaDeviceSynchronize();
    (void) cudaFree(p.own);
    p.own = nullptr;
    p.own_bytes = 0;
    p.own_now = false;
    p.first_now = -1;   // laid out again at the next loan
}

// with several stages every stage's copies go out first (each card on its own link), then each is waited
// for - the same copies into the same slots, so the same cache; one stage: refill_one exactly.
bool QfnRead::refill(std::string& e) {
    int64_t n_lent = 0, n_parts = 0;
    for (PfPart& p : rt_.pf_parts)
        if (!p.lent.empty()) { n_lent += (int64_t) p.lent.size(); ++n_parts; }
    if (n_parts > 1) {
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_issue(p, e)) return false;
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_wait(p, e)) return false;
    } else {
        for (PfPart& p : rt_.pf_parts)
            if (!p.lent.empty() && !refill_one(p, e)) return false;
    }
    if (n_parts > 0) rt_.res_upload();
    ov_copied = false;
    return true;
}

// What a read of `tokens` tokens on an idle card lacks for buffers of its own (lend's own-memory test, its chunk at the
// full ring depth): the free memory it wants beyond what the card has.  0 where lend would not take memory of its own.
uint64_t QfnEngine::read_room_wanted(int64_t tokens) {
    if (tokens <= 0 || pf_parts.size() != 1 || !stages.empty() || pf_parts[0].first < 0) return 0;
    static const bool keep_loan = basalt::core::exp_flag("beside_loan", 0) == 1;
    if (keep_loan) return 0;
    PfPart& p = pf_parts[0];
    const basalt::core::OnDevice on(p.dev);
    const int64_t want = serve_loans::one_card_chunks(tokens, read_cap(), true, o.prefill_auto_fit).first;
    const uint64_t need = want > 0 ? basalt::prefill::Prefill::bytes_needed(g, *p.ses, want) : 0;
    if (need == 0 || p.own_bytes >= need) return 0;
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    // the held region goes back before a bigger one is taken (lend), so its bytes count as free
    const uint64_t free_now = (uint64_t) free_b + (p.own != nullptr ? p.own_bytes : 0);
    const uint64_t floor = ((uint64_t) std::max<int64_t>(0, o.vram_reserve_mib) << 20) + kOwnHeadroom;
    return own_buffers_fit(free_now, floor, need) ? 0 : floor + need - std::min<uint64_t>(free_now, floor + need);
}

// lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
// rounded up to 256), laid out in the last of the slots it may borrow - per participant, out of that
// participant's own cache, and marking only that participant's own layers
// `chunk` > 0: that chunk (a split read's), its first one `head` tokens (0: none)
bool QfnRead::lend(int64_t tokens, std::string& e, int64_t chunk, int64_t head) {
    // whether the slots decode while this part is read: it decides the layout, and read_part() reads the part alone
    // when it is false.  On a layer split the read is always exclusive so the windows wait and the loan sizes as on
    // an idle engine.
    beside_ = false;   // a read owns the card: the slots wait for it (the shared engine reads one prompt at a time)
    if (rt_.pf_parts.empty()) return true;                     // its own buffers: nothing to lend
    // the ring depth this read's layout uses; every size computed below (and the layout) follows it, and
    // the full depth is restored on the way out for the sizing done elsewhere
    basalt::prefill::Prefill::set_ring_depth(beside_ ? rt_.kRingDecoding : kFullRing);
    struct RingReset { ~RingReset() { basalt::prefill::Prefill::set_ring_depth(kFullRing); } } ring_reset;
    // what this segment needs, capped by the configured chunk: a request lends only what its own
    // prompt needs, so a large chunk costs a short prompt nothing
    // A bare `auto` reads a prompt in equal chunks of at most this many tokens: past a few thousand tokens
    // a chunk's cost per token stops falling (its experts stream once whatever its size) and then rises
    // with the chunk, so the rule is the fewest equal parts of at most this size, never a small tail.
    // `auto:N` and a fixed N keep the operator's number.  (Chunking changes the GEMM tiles and so the rounding of
    // a prompt's K/V; the answers can differ from another chunking by greedy near-ties.)
    int64_t cap = rt_.read_cap();
    // Loan limits beside decoding slots: the loan stays within kLendCapDecoding slots (they keep their experts in
    // the cache) and takes only slots whose expert has a RAM copy (a lent slot is refilled from RAM, never read
    // from the file, while the slots decode).  A read that runs alone, on an idle engine or while the slots wait
    // for it, lends as an idle engine does and may refill lent slots from the file: a chunk cut to the RAM copies
    // (few when RAM is short or the KV has taken the cache's tail) would stream the experts again every few
    // hundred tokens, and the waiting slots would wait for all of it.  A loan under kBesideChunkFloor is not worth
    // sharing the card for: the part reads alone, below.
    int64_t loan_lim = std::numeric_limits<int64_t>::max();
    if (beside_) {
        loan_lim = rt_.kLendCapDecoding;
        // the RAM-backed slots are the cache's last ones: those still live after the KV took its share
        if (rt_.src.complement_ready())
            loan_lim = std::min<int64_t>(loan_lim, std::max<int64_t>(0, rt_.src.resident_lent_slots() -
                                                                         (rt_.xcache.full_slots() - rt_.xcache.slots())));
    }
    if (loan_lim != std::numeric_limits<int64_t>::max() && !rt_.pf_parts.empty() && rt_.pf_parts[0].first >= 0) {
        // the loan must hold a chunk worth sharing the card: one under the floor streams a chunk's experts again for
        // fewer tokens than the slots' windows cost, so the part reads alone then, in the full ring, and they wait
        beside_ = rt_.part_slots(rt_.pf_parts[0], rt_.kBesideChunkFloor) <= loan_lim;
        if (beside_) {
            const int64_t lc = std::max<int64_t>(256, engine_local::biggest_chunk(cap, [&](int64_t t) {
                return rt_.part_slots(rt_.pf_parts[0], t) <= loan_lim;
            }));
            cap = std::min(cap, lc);
        } else {
            basalt::prefill::Prefill::set_ring_depth(kFullRing);
        }
    }
    auto [want_full, head_tok] = serve_loans::one_card_chunks(tokens, cap, !beside_ && rt_.stages.empty(),
                                                           rt_.o.prefill_auto_fit);
    // a chunk the read must have: a split read's, or the one the read this continues had (if it fits)
    const int64_t fixed_chunk = chunk > 0 ? chunk : (resumed_chunk > 0 && resumed_chunk <= cap) ? resumed_chunk : 0;
    if (fixed_chunk > 0) {
        want_full = fixed_chunk;
        head_tok = chunk > 0 ? head : 0;
    }
    rt_.sp.set_head_chunk(head_tok);
    const int64_t want = want_full;
    if (want <= 0) {
        e = "prefill: cannot lend buffers for an empty request segment";
        return false;
    }
    bool any = false;
    const int ring_now = (int) basalt::prefill::Prefill::ring_slots_for(want);
    // `--exp beside_loan=1`: a read beside the decoding slots lends cache slots even when the card has room for its
    // buffers of its own, so the two ways are measured on one binary
    static const bool keep_loan = basalt::core::exp_flag("beside_loan", 0) == 1;
    for (PfPart& p : rt_.pf_parts) {
        if (p.first < 0) continue;
        const int32_t first = std::max<int32_t>(p.first, (int32_t) (p.cache->slots() - rt_.part_slots(p, want)));
        // A read lends nothing when the card has room for its buffers of its own: its layout then sits outside the
        // cache, so no expert leaves its slot, nothing is refilled after the prompt and every window computes it
        // where it lies.  (The loan's guard, `move_routed_below`, needs the adaptive tier's usage table, which does not exist
        // when every expert is resident - the same case in which the card has room.)  One prompt path only: with
        // stages the read is exclusive and lends as idle.
        if (!keep_loan && (beside_ || rt_.stages.empty()) && rt_.pf_parts.size() == 1) {
            const basalt::core::OnDevice on_own(p.dev);
            // the exact bytes of this chunk's layout at the ring depth set above (`part_slots` rounds them to slots)
            const uint64_t need = basalt::prefill::Prefill::bytes_needed(rt_.g, *p.ses, want);
            size_t free_b = 0, total_b = 0;        // the free memory the fit test read; 0 when it did not read it
            bool mem_read = false;
            const uint64_t reserve = (uint64_t) std::max<int64_t>(0, rt_.o.vram_reserve_mib) << 20;
            // the headroom the slots' cells and any other allocation need while the read runs
            const uint64_t own_floor = reserve + rt_.kOwnHeadroom;
            // a bigger region than the part holds: the held one goes back first, so its bytes count as free below
            // (the prompt path is idle inside `lend`, and `relayout` needs nothing of an earlier layout)
            if (p.own != nullptr && p.own_bytes < need) free_own(p);
            if (p.own_bytes < need) {
                void* ptr = nullptr;
                mem_read = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
                if (!mem_read) (void) cudaGetLastError();   // a refused read of the free memory: this code's own error
                const bool room = mem_read && own_buffers_fit((uint64_t) free_b, own_floor, need);
                bool kept = false;
                if (room) {
                    kept = cudaMalloc(&ptr, (size_t) need) == cudaSuccess;
                    if (!kept) (void) cudaGetLastError();   // a refused malloc: this code's own error
                }
                if (kept) {
                    p.own = ptr;
                    p.own_bytes = need;
                    basalt::log::info("basalt batch", "a read keeps its buffers in %.2f "
                                         "GiB of memory of its own and lends no cache slot",
                                      (double) need / 1073741824.0);
                }
            }
            if (p.own != nullptr) {   // the region holds this chunk: the layout sits on it
                // the adaptive tier's copies in flight land before the read starts, as on the loan path
                rt_.ba_join();
                if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
                // an earlier part of this prompt was read alone with a loan out: it goes back, table and all
                if (!p.lent.empty()) {
                    if (!refill_one(p, e)) return false;
                    rt_.res_upload();
                }
                if (!p.own_now || want != p.sp->chunk() || p.sp->ring_depth() != ring_now) {
                    if (!p.sp->relayout(want, p.own, need, e)) {
                        // the layout did not bind on the region: the read lends cache slots below
                        basalt::log::warn("basalt batch", "a read cannot lay its buffers "
                                             "out in memory of its own (%s): lending cache slots", e.c_str());
                        free_own(p);
                        e.clear();
                    } else {
                        p.own_now = true;
                        p.first_now = -1;   // no cache layout: the next loan from the cache always relayouts
                    }
                }
                if (p.own_now) {
                    p.lent_chunk = 0;
                    continue;   // nothing is lent: no table entry moves, nothing to upload, no slot to move out
                }
            }
            // the card has no room for the buffers, or their layout did not bind: the read lends cache slots below
            // the line below carries the sizes: a refused read of the free memory shows 0.00 and must leave no error
            if (!mem_read && basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) (void) cudaGetLastError();
            basalt::log::info("basalt batch", "a read lends cache slots for a part of "
                                 "%lld tokens (chunk %lld): its buffers need %.2f GiB, %.2f GiB is free and %.2f GiB "
                                 "of it stays free",
                              (long long) tokens, (long long) want, (double) need / 1073741824.0,
                              (double) free_b / 1073741824.0, (double) own_floor / 1073741824.0);
        }
        std::vector<serve_loans::LentEntry> again;   // taken again: their slots hold no expert
        if (!p.lent.empty()) {
            if (want <= p.lent_chunk && p.sp->ring_depth() == ring_now && !ov_copied &&
                (fixed_chunk <= 0 || want == p.sp->chunk()))
                continue;   // its loan covers this (a fixed chunk must be the layout's)
            // the slots the new loan takes again are not refilled first (their experts would be
            // overwritten by the new layout): only their table entries go back, and the loop that follows
            // lends them again; the new loan's refill brings their experts back after the prompt
            if (!ov_copied) {
                serve_loans::LoanSplit split = serve_loans::split_loan(p.lent, first);
                for (const auto& [i, slot] : split.again) rt_.host_res[(size_t) i] = slot;
                again = std::move(split.again);
                p.lent = std::move(split.back);
            }
            // only this participant's loan goes back: `refill` would return the other participants'
            // loans too, and their buffers are still laid out in their caches - marking those slots
            // resident again would hand the next window a prompt buffer in place of an expert
            if (!refill_one(p, e)) return false;
        }
        const basalt::core::OnDevice on(p.dev);
        if (beside_ && &p == &rt_.pf_parts[0] && p.lent.empty()) {
            rt_.ba_join();   // no adaptive copy lands in a slot it moves
            if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
            if (!rt_.move_routed_below(first, "prompt loan", e, &again)) return false;
            any = true;
        }
        if (want != p.sp->chunk() || first != p.first_now || p.sp->ring_depth() != ring_now) {
            if (!p.sp->relayout(want, p.cache->device_slot(first), rt_.part_bytes(p, first), e)) return false;
            free_own(p);   // the layout has left its own memory
            p.first_now = first;
        }
        for (int64_t l = p.lb; l < p.le; ++l)              // this participant's layers only
            for (int64_t ex = 0; ex < rt_.g.n_expert; ++ex) {
                const size_t i = (size_t) (l * rt_.g.n_expert + ex);
                if (rt_.host_res[i] >= first) {
                    p.lent.emplace_back((int32_t) i, rt_.host_res[i]);
                    rt_.host_res[i] = basalt::core::kNotResident;
                    any = true;
                }
            }
        p.lent_chunk = want;
    }
    if (any) rt_.res_upload();
    return true;
}


bool QfnRead::draft_prefill(const float* rows, const int32_t* next, int64_t n, int64_t pos, std::string& e) {
    return draft_slot_ >= 0 ? rt_.mtp.catch_up(draft_slot_, rows, next, n, pos, e)
                            : rt_.mtp.prefill(rows, next, n, pos, e);
}

bool QfnRead::read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e) {
    progress_ = progress;
    const auto started = std::chrono::steady_clock::now();
    const bool stage_probe = rt_.ss.host_lease && rt_.multi_gpu && b0 - a0 >= 65536;
    // the drafter's K/V of each chunk's rows, which the prompt path hands over after the chunk
    const auto on_chunk = [this, started, stage_probe](const float* R_rows, int64_t T, int64_t p0, std::string& ce) -> bool {
        std::vector<int32_t> nxt((size_t) T);
        for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = ids[(size_t) (p0 + t + 1)];
        // batched through the prompt path when it can (one GPU: a layer split's drafter is on the last stage)
        const bool batched = rt_.mtp_on && !rt_.multi_gpu && rt_.sp.draft_kv(rt_.mtp, R_rows, nxt.data(), T, p0, ce);
        if (!ce.empty() || (rt_.mtp_on && !batched && !draft_prefill(R_rows, nxt.data(), T, p0, ce))) return false;
        if (rt_.df_on) {   // the block drafter's context: the chunk's last rows, the ones its window can still reach
            const int64_t nt = rt_.sp.dflash2_tap_rows(T);
            if (!rt_.dflash2.commit(1, rt_.df_read_sess, 0, (int) nt, p0 + T - nt, nullptr, ce)) return false;
        }
        if (stage_probe)
            basalt::log::info("basalt prefill", "shared split probe chunk [%lld,%lld) elapsed %.3f ms",
                (long long) p0, (long long) (p0 + T),
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count());
        if (progress_) progress_(p0 + T);
        basalt::core::progress_at("reading the prompt (batched), done up to token", p0 + T);
        basalt::core::progress_beat();
        return true;
    };
    basalt::prefill::Prefill& head = rt_.multi_gpu ? rt_.stages.back()->sp : rt_.sp;
    head.on_chunk = on_chunk;
    // a looped slot's part is read chunk by chunk through the looped sequence (read_looped), never across the tier cards
    const int64_t lchunk = loop_slot_ >= 0 ? loop_chunk(b0 - a0) : 0;
    const SplitPlan split = lchunk > 0 ? SplitPlan{} :
        split_plan(a0, b0, rt_.read_no_split_ ? "the read has pictures or the slot's own position table" : nullptr);
    // Looped Qwen4 lends its fixed chunk; Looped FN lends what the part needs, as a plain read does (a layout that covers the part is kept: a fixed
    // chunk would lend and refill the cache's slots again whenever the part's size changes), and read_looped takes the layout's chunk if smaller
    const bool fixed_loan = lchunk > 0 && rt_.o.loop_version != 2;
    bool ok = lend(b0 - a0, e, fixed_loan ? lchunk : lchunk > 0 ? 0 : split.chunk, lchunk > 0 ? 0 : split.head);
    bool ran = true;
    if (ok) {
        if (lchunk > 0) ok = read_looped(a0, b0, lchunk, e);
        else if (split.chunk > 0) ok = read_split(a0, b0, split, ran, e);
        else ok = read_part(a0, b0, e);
        if (!ok && !ran) {   // the split could not start: the main card reads the part
            basalt::log::warn("basalt serve", "%s; read on CUDA0", e.c_str());
            e.clear();
            ok = read_part(a0, b0, e);
        }
    }
    head.on_chunk = nullptr;
    return ok;
}

bool QfnRead::read_many(const int64_t* tokens, int64_t total, int64_t pos0, std::string& e,
                        const decltype(basalt::prefill::Prefill::on_chunk)& on_rows) {
    basalt::prefill::Prefill& head = rt_.multi_gpu ? rt_.stages.back()->sp : rt_.sp;
    head.on_chunk = on_rows;   // a decision draws no draft: no drafter rows from this read (the hook is the decisions' head)
    if (!lend(total, e, 0, 0)) { head.on_chunk = nullptr; return false; }
    const bool lend_pool = !rt_.multi_gpu && !rt_.o.no_pool;
    if (lend_pool) { rt_.sp.set_cpu_pool(&rt_.pool); rt_.sp.set_cpu_share(rt_.o.prefill_cpu_share); }
    const bool ok = rt_.sp.run(tokens, total, pos0, e);
    if (lend_pool) rt_.sp.set_cpu_pool(nullptr);
    head.on_chunk = nullptr;
    return ok;
}

// the whole part on the main card, in the prompt path's own chunks
bool QfnRead::read_part(int64_t a0, int64_t b0, std::string& e) {
    // no window runs meanwhile, so the CPU pool is free: it takes its share of the streamed experts
    const bool lend_pool = !rt_.multi_gpu && !rt_.o.no_pool;
    if (lend_pool) { rt_.sp.set_cpu_pool(&rt_.pool); rt_.sp.set_cpu_share(rt_.o.prefill_cpu_share); }
    const bool ok = rt_.sp.run(ids + a0, b0 - a0, a0, e);
    if (lend_pool) rt_.sp.set_cpu_pool(nullptr);
    return ok;
}

// ---- the looped read (Looped-Qwen4)
//
// The looped sequence runs per chunk as Prefill pieces (prefill.hpp LoopPiece) whose host rows travel in LoopHost:
//   pass 0   the slot's session, layers [0, 28) split by stage: the anchor (before layer 12) goes to A, the state after layer 27
//            to SP and S0 (the pass's last piece);
//   pass p   the slot's loop session p, layers [12, 28) split by stage: the first piece starts from SP and runs the entry on A,
//            the mixers read SP; the last writes SP (p < P-1) or runs LoopCD against S0;
//   tail     the slot's session, layers [28, n_layers): the plain end of a chunk (K/V, logits, draft rows).
// Each piece's output rows are the next piece's input (X), unless the next piece starts from SP.
// A chunk's pieces run strictly in order, but the cards work on different chunks at once, up to kLoopInFlight (one worker per
// card, each taking the oldest chunk whose next piece is its own).  Piece i of chunk c starts after piece i of chunk c - 1,
// so every session and layer sees its runs in chunk order; a chunk starts when the chunk kLoopInFlight before it is done,
// which frees its host set.  On one card this is the serial order.
// Looped Qwen4: a fixed chunk of at most kLoopRows.  Looped FN (one card, every layer's experts stream again for every chunk and every piece, so a
// chunk's cost per row falls with its size): the plain read's chunking of the part (equal chunks on the 256 grid, at most the prompt path's
// chunk cap), so a prompt below the cap is one chunk and a long one has the fewest.  `--exp loop_chunk=N` caps it (4096 = the first port's).
int64_t QfnRead::loop_chunk(int64_t tokens) const {
    if (rt_.o.loop_version != 2) {
        int64_t c = std::min<int64_t>({kLoopRows, rt_.o.prefill_chunk, rt_.read_cap()});
        if (c >= 256) c = c / 256 * 256;
        return std::max<int64_t>(c, 1);
    }
    int64_t cap = std::min<int64_t>(rt_.o.prefill_chunk, rt_.read_cap());
    if (const int64_t x = (int64_t) basalt::core::exp_flag("loop_chunk", 0); x > 0) cap = std::min(cap, x);
    return std::max<int64_t>(serve_loans::one_card_chunks(tokens, cap, false, false).first, 1);
}

// a view of the solo session of `stage` carrying the slot's loop session of `pass` there: what a loop piece's prompt path
// works on.  Like `make_view`, plus the carve of the loop session (it holds the stage's core layers only, so its ordinals
// start past the first), with the slot's own flags (the loop session has none of its own).
void QfnRead::make_loop_view(basalt::core::SessionState& v, size_t stage, int pass) const {
    const basalt::core::SessionState& t = rt_.stage_slot_state(stage, rt_.loop_index(loop_slot_, pass));
    const basalt::core::SessionState& real = stage == 0 ? *view : rt_.sviews[stage - 1][(size_t) loop_slot_];
    v = stage == 0 ? rt_.ss : rt_.stages[stage - 1]->ss;
    v.ucen = real.ucen;
    v.lora = real.lora;
    // Looped FN: the pass's rows carry the loop adapter of the pass (hidden: never in a request's mask, and so never in the conversation's key)
    if (rt_.o.loop_version == 2)
        if (const int bit = lora_bit_of(loop_lora_name(pass)); bit >= 0) v.lora |= 1u << bit;
    v.wide = real.wide;
    v.gdn_state = t.gdn_state;
    v.qsa_states = t.qsa_states;
    v.gdn_ord0 = t.gdn_ord0;
    v.gdn_alloc = t.gdn_alloc;
    v.qsa_ord0 = t.qsa_ord0;
    v.qsa_alloc = t.qsa_alloc;
}

bool QfnRead::read_looped(int64_t a0, int64_t b0, int64_t chunk, std::string& e) {
    using basalt::prefill::LoopPiece;
    const auto t0 = std::chrono::steady_clock::now();
    const int P = rt_.loop_depth;
    const int64_t n_layers = rt_.g.n_layers;
    const int64_t row_floats = rt_.g.hc * rt_.g.n_embd;
    const int64_t core_lb = rt_.o.loop_core_lb, core_le = rt_.o.loop_core_hi;
    const bool fn = rt_.o.loop_version == 2;   // Looped FN: no LoopCD (no s0 rows), the hidden adapters of the passes and the coda
    int coda_bit = -1;
    if (fn && (coda_bit = lora_bit_of(loop_lora_name(0))) < 0) {
        e = "looped read: the hidden loop adapters are not loaded";
        return false;
    }
    if (loop_slot_ < 0 || P < 2 || !rt_.slot_looped(loop_slot_) || view == nullptr) {
        e = "looped read: the slot holds no loop seat";
        return false;
    }
    // the stages of the read, in layer order: the prompt path of each card with the slot's view on it
    struct Stg {
        basalt::prefill::Prefill* sp;
        basalt::core::SessionState* slot_view;
        int64_t lo, hi;
        int dev;
    };
    std::vector<Stg> stg;
    stg.push_back({&rt_.sp, view, 0, rt_.multi_gpu ? rt_.split_at[0] : n_layers, rt_.stage_device(0)});
    for (size_t k = 1; k <= rt_.stages.size(); ++k)
        stg.push_back({&rt_.stages[k - 1]->sp, &rt_.sviews[k - 1][(size_t) loop_slot_], rt_.stages[k - 1]->lb,
                       rt_.stages[k - 1]->le, rt_.stage_device(k)});
    if (rt_.loop_dev.size() < stg.size() || std::any_of(rt_.loop_dev.begin(), rt_.loop_dev.end(), [](auto* d) { return d == nullptr; })) {
        e = "looped read: the loop weights are not on every stage's card";
        return false;
    }
    for (const Stg& s : stg) chunk = std::min(chunk, s.sp->chunk());
    const size_t F = stg.size() > 1 ? kLoopInFlight : 1;   // the chunks in flight, one host set each
    if (chunk < 1) return false;
    for (size_t f = 0; f < F; ++f)
        if (!loop_host((int) f).ensure(row_floats, fn ? chunk : kLoopRows, !fn, e)) return false;

    // the pieces of one chunk, in order
    struct Piece {
        size_t k;
        int64_t lb, le;
        int pass;       // 0: the slot's session (pass 0 and the tail), p: the loop session of pass p
        bool tail;
        enum { Embed, FromSP, FromX } in;
    };
    std::vector<Piece> plan;
    const auto add = [&](int pass, bool tail, int64_t from, int64_t to) {
        for (size_t k = 0; k < stg.size(); ++k) {
            const int64_t lb = std::max(stg[k].lo, from), le = std::min(stg[k].hi, to);
            if (lb >= le) continue;
            Piece pc{k, lb, le, pass, tail, Piece::FromX};
            if (pass == 0 && !tail && lb == 0) pc.in = Piece::Embed;
            else if (pass >= 1 && lb == core_lb) pc.in = Piece::FromSP;
            plan.push_back(pc);
        }
    };
    add(0, false, 0, core_le);
    for (int p = 1; p < P; ++p) add(p, false, core_lb, core_le);
    add(0, true, core_le, n_layers);
    if (plan.empty() || plan.front().in != Piece::Embed || plan.back().le != n_layers) {
        e = "looped read: the stages' layers do not make a looped sequence";
        return false;
    }

    // the passes' sessions: one view per (pass, stage), built once for the read
    std::vector<basalt::core::SessionState> loop_views((size_t) (P - 1) * stg.size());
    for (int p = 1; p < P; ++p)
        for (size_t k = 0; k < stg.size(); ++k) make_loop_view(loop_views[(size_t) (p - 1) * stg.size() + k], k, p);

    // every prompt path goes back to the slot's own view when the read ends, whatever way it ends
    std::vector<const basalt::core::SessionState*> bound;   // the session each prompt path holds now: the slot's, set by slot_read
    for (const Stg& s : stg) bound.push_back(s.slot_view);
    std::vector<uint32_t> bound_lora;   // the adapters mask each prompt path holds now
    for (const Stg& s : stg) bound_lora.push_back(s.slot_view->lora);
    struct Rebind {
        std::vector<Stg>& stg;
        ~Rebind() {
            for (Stg& s : stg) {
                s.sp->set_session(*s.slot_view);
                s.sp->set_ucen(s.slot_view->ucen);
                s.sp->set_lora(s.slot_view->lora);
            }
        }
    } rebind{stg};
    const bool lend_pool = !rt_.multi_gpu && !rt_.o.no_pool;
    if (lend_pool) { rt_.sp.set_cpu_pool(&rt_.pool); rt_.sp.set_cpu_share(rt_.o.prefill_cpu_share); }
    struct PoolBack {
        QfnEngine& rt;
        bool on;
        ~PoolBack() { if (on) rt.sp.set_cpu_pool(nullptr); }
    } pool_back{rt_, lend_pool};

    // one piece of chunk c: piece i of the plan on its card
    const auto run_piece = [&](size_t c, size_t i, std::string& pe) {
        const int64_t c0 = a0 + (int64_t) c * chunk, n = std::min(chunk, b0 - c0);
        LoopHost& h = loop_host((int) (c % F));
        const Piece& pc = plan[i];
        Stg& s = stg[pc.k];
        LoopPiece lp;
        lp.lb = pc.lb;
        lp.le = pc.le;
        lp.pass = pc.tail ? 0 : pc.pass;
        lp.core_lb = core_lb;
        lp.core_le = core_le;
        lp.dev = pc.pass >= 1 ? rt_.loop_dev[pc.k] : nullptr;
        lp.in = pc.in == Piece::Embed ? nullptr : pc.in == Piece::FromSP ? h.sp : h.x;
        // the rows go on in X unless the next piece starts from SP (or none follows)
        lp.out = i + 1 < plan.size() && plan[i + 1].in == Piece::FromX ? h.x : nullptr;
        const bool core_end = !pc.tail && pc.le == core_le;
        if (pc.pass == 0 && !pc.tail && pc.lb <= core_lb && core_lb < pc.le) lp.anchor = h.a;
        if (pc.pass >= 1 && pc.lb == core_lb) lp.anchor = h.a;
        if (pc.pass >= 1 || (pc.pass == 0 && core_end)) lp.s_prev = h.sp;
        if (core_end) {
            lp.write_sprev = pc.pass < P - 1;     // the last pass has no later reader of the state before LoopCD (and FN has none)
            lp.loop_cd = !fn && pc.pass == P - 1;
            lp.s0 = fn ? nullptr : h.s0;
        }
        lp.last = pc.le == n_layers;
        const basalt::core::SessionState& v = pc.pass == 0 ? *s.slot_view : loop_views[(size_t) (pc.pass - 1) * stg.size() + pc.k];
        const basalt::core::OnDevice on(s.dev);
        if (bound[pc.k] != &v) {
            s.sp->set_session(const_cast<basalt::core::SessionState&>(v));
            s.sp->set_ucen(s.slot_view->ucen);
            bound[pc.k] = &v;
        }
        // the rows' adapters: the slot's own (a pass's view adds its pass's hidden one; the coda's belongs to the tail piece's rows)
        const uint32_t want_lora = pc.pass >= 1 ? v.lora : s.slot_view->lora | (pc.tail && fn ? 1u << coda_bit : 0u);
        if (bound_lora[pc.k] != want_lora) {
            s.sp->set_lora(want_lora);
            bound_lora[pc.k] = want_lora;
        }
        // (a run advances its session's PLE token window: the slot's own window is advanced by its first piece only)
        const int32_t keep0 = s.slot_view->ple_prev[0], keep1 = s.slot_view->ple_prev[1];
        s.sp->set_loop_piece(lp);
        const bool ok = s.sp->run(ids + c0, n, c0, pe);
        if (&v == s.slot_view && !(pc.pass == 0 && !pc.tail && pc.lb == 0)) {
            s.slot_view->ple_prev[0] = keep0;
            s.slot_view->ple_prev[1] = keep1;
        }
        return ok;
    };

    // the schedule: `done[c]` pieces of chunk c are finished, `busy[c]` its next piece is running, `lo` is the oldest chunk not
    // done (the chunks lo .. lo + F - 1 are in flight, so a chunk's host set is free when it starts)
    const size_t nc = b0 > a0 ? (size_t) ((b0 - a0 + chunk - 1) / chunk) : 0;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<size_t> done(nc, 0);
    std::vector<char> busy(nc, 0);
    std::vector<double> card_ms(stg.size(), 0.0);
    std::string first_err;
    size_t lo = 0;
    bool failed = false;
    // the oldest in-flight chunk whose next piece is card k's and may start (the piece before it is done, and so is the same piece
    // of the chunk before it); nc when there is none
    const auto pick = [&](size_t k) {
        for (size_t c = lo; c < std::min(nc, lo + F); ++c) {
            const size_t i = done[c];
            if (i < plan.size() && !busy[c] && plan[i].k == k && (c == 0 || done[c - 1] > i)) return c;
        }
        return nc;
    };
    // card k's worker: runs the pieces it can take until the read is done or has failed
    const auto work = [&](size_t k) {
        std::unique_lock<std::mutex> lk(mu);
        for (;;) {
            size_t c = nc;
            cv.wait(lk, [&] { return failed || lo >= nc || (c = pick(k)) < nc; });
            if (failed || lo >= nc) return;
            const size_t i = done[c];
            if (i == 0 && rt_.sp.should_stop && rt_.sp.should_stop()) {
                failed = true;
                first_err = "cancelled";
                cv.notify_all();
                return;
            }
            busy[c] = 1;
            lk.unlock();
            std::string pe;
            bool ok = false;
            const auto p0 = std::chrono::steady_clock::now();
            try {
                ok = run_piece(c, i, pe);
            } catch (const std::exception& x) {
                pe = x.what();
            }
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - p0).count();
            lk.lock();
            busy[c] = 0;
            ++done[c];
            card_ms[k] += ms;
            while (lo < nc && done[lo] == plan.size()) ++lo;
            if (!ok && !failed) {
                failed = true;
                first_err = pe;
            }
            cv.notify_all();
        }
    };
    // (declared after Rebind and PoolBack: every worker is joined before they run)
    std::vector<std::future<void>> others;
    for (size_t k = 1; k < stg.size(); ++k) others.push_back(std::async(std::launch::async, work, k));
    try {
        work(0);
    } catch (...) {
        { std::lock_guard<std::mutex> lk(mu); failed = true; }
        cv.notify_all();
        for (auto& f : others) f.wait();
        throw;
    }
    for (auto& f : others) f.get();
    if (failed) {
        e = first_err;
        return false;
    }
    std::string busy_ms;
    for (size_t k = 0; k < card_ms.size(); ++k) busy_ms += (k ? ", " : "") + std::to_string((long long) std::lround(card_ms[k]));
    basalt::log::info("basalt serve", "looped read: %lld tokens, %d passes, %zu chunks of at most %lld, %zu pieces each, "
                         "%zu in flight, cards busy %s ms, %.0f ms", (long long) (b0 - a0), P, nc, (long long) chunk, plan.size(),
                      F, busy_ms.c_str(),
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

void QfnEngine::release_kept_own() {
    QfnRead rd(*this, nullptr, nullptr, 0);
    for (PfPart& p : pf_parts) rd.free_own(p);
}

bool QfnRead::finish(std::string& e) {
    if (!refill(e)) return false;
    // a read's own memory goes back: the elastic KV prices its ceiling on the free VRAM, so between requests it must not hold any
    if (!rt_.keep_own_)
        for (PfPart& p : rt_.pf_parts) free_own(p);
    return true;
}

}  // namespace basalt::models::qwen4exp::serve

// src/models/qwen4exp/serve/prompt_read.cpp - how Flash-Next lends the prompt path its buffers: slots of the expert cache, or
// memory of its own, and gives them back.
#include "basalt/core/diag.hpp"
#include "basalt/models/qwen4exp/arena.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/core/device_copy.hpp"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <future>
#include <mutex>
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/host_plan.hpp"
#include "basalt/models/qwen4exp/kernels/loop.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "loop_refusal.hpp"
#include "admission.hpp"
#include "prompt_read.hpp"
#include "session.hpp"
#include "slot_read.hpp"
#include "tp_prompt_coord.hpp"

#include <system_error>
#include <unordered_set>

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

// --exp loop_p1=1: the one device buffer the looped reads snapshot the core's pre-chunk state in (one read runs at a time)
struct LoopP1Scratch {
    void* ptr = nullptr;
    int dev = -1;
    size_t bytes = 0;
    bool arena = false;   // from the LoRA arena (else cudaMalloc: no arena on the card)
} g_p1_scratch;
}  // namespace

void* loop_p1_scratch(int dev, size_t bytes, std::string& e) {
    if (g_p1_scratch.ptr != nullptr && g_p1_scratch.dev == dev && g_p1_scratch.bytes >= bytes) return g_p1_scratch.ptr;
    loop_p1_release();
    const basalt::core::OnDevice on(dev);
    std::string ae;
    g_p1_scratch.arena = basalt::kernels::lora_arena_state(dev).on;
    if (g_p1_scratch.arena) g_p1_scratch.ptr = basalt::kernels::lora_arena_alloc(dev, bytes, "looped-read", &ae);
    else if (cudaMalloc(&g_p1_scratch.ptr, bytes) != cudaSuccess) { g_p1_scratch.ptr = nullptr; ae = "no device memory"; }
    if (g_p1_scratch.ptr == nullptr) {
        (void) cudaGetLastError();
        // (the arena's reason is kept: a refusal of this request only, the engine serves on)
        e = loop_busy_refusal("the snapshot scratch (" + std::to_string(bytes >> 10) + " KiB of device memory) on CUDA" + std::to_string(dev), ae);
        return nullptr;
    }
    g_p1_scratch.dev = dev;
    g_p1_scratch.bytes = bytes;
    return g_p1_scratch.ptr;
}

void loop_p1_release() {
    if (g_p1_scratch.ptr == nullptr) return;
    const basalt::core::OnDevice on(g_p1_scratch.dev);
    if (g_p1_scratch.arena) basalt::kernels::lora_arena_free(g_p1_scratch.dev, g_p1_scratch.ptr);
    else (void) cudaFree(g_p1_scratch.ptr);
    g_p1_scratch = {};
}

struct Engine::LoanEvents {
    LoanReturn& job;
    std::string error;
    bool copy_failed;

    // Snapshot the worker's error after acquiring done; reading its tail requires joining.
    explicit LoanEvents(LoanReturn& job)
        : job(job), copy_failed(job.done.load(std::memory_order_acquire) && !job.copy_error.empty()) {}

    bool failed() const { return copy_failed || !error.empty(); }
    void remember(cudaError_t status) {
        if (status == cudaSuccess) return;
        if (error.empty()) error = cudaGetErrorString(status);
        (void) cudaGetLastError();
    }

    serve_loans::LoanEvent query(size_t batch) {
        using serve_loans::LoanEvent;
        if (batch >= job.recorded.load(std::memory_order_acquire)) return LoanEvent::Pending;
        const cudaError_t status = cudaEventQuery(job.events[batch]);
        if (status == cudaSuccess) {
            // Retire the worker before the final batch can clear its entries.
            const size_t count = job.state.entries.size();
            if (loan_return_batch_end(batch * kLoanReturnBatch, count) == count) join();
            return LoanEvent::Landed;
        }
        if (status == cudaErrorNotReady) return LoanEvent::Pending;
        remember(status);
        return LoanEvent::Failed;
    }

    void join() {
        if (!job.worker.joinable()) return;
        job.worker.join();
        copy_failed = !job.copy_error.empty();
        if (!copy_failed || job.tail != nullptr) {
            const size_t recorded = job.recorded.load(std::memory_order_relaxed);
            cudaEvent_t last = job.tail;
            if (last == nullptr && recorded != 0) last = job.events[recorded - 1];
            if (last == nullptr) return;
            const cudaError_t status = cudaEventSynchronize(last);
            if (status == cudaSuccess) return;
            remember(status);
        }
        // A failed fence must not leave copies running against slots the next read can reuse.
        remember(cudaStreamSynchronize(job.stream));
    }
};

// The slots are lent just before the batched read. The synchronous return covers the paths that require the
// whole cache before their next window.
// Every participant gives its loan back here: the rows it lent are refilled into the same slots from the
// arena, the residency table is restored, and one upload puts it on every device.  A stage refills through
// its own cache and its own device - a slot refilled into the wrong cache would leave that stage's cache
// holding an expert it does not own, which is silent and produces plausible tokens.
// (split in two halves so a layer split can queue every stage's copies before it waits for any)
bool PromptRead::refill_issue(PfPart& p, std::string& e, bool assign) {
    const basalt::core::OnDevice on(p.dev);
    if (!p.cache->refill_queued(*rt_.srcp, p.lent, e)) return false;
    if (assign)
        for (const auto& [i, slot] : p.lent) rt_.host_res[(size_t) i] = slot;
    return true;
}

bool PromptRead::refill_wait(PfPart& p, std::string& e) {
    const basalt::core::OnDevice on(p.dev);
    if (!p.cache->sync_queued(e)) return false;
    p.lent.clear();
    p.lent_chunk = 0;
    return true;
}

bool PromptRead::refill_one(PfPart& p, std::string& e) {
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
void PromptRead::free_own(PfPart& p) {
    if (p.own == nullptr) return;
    const basalt::core::OnDevice on(p.dev);
    (void) cudaDeviceSynchronize();
    (void) cudaFree(p.own);
    rt_.repro_prompt_note(p.cache, 0);
    p.own = nullptr;
    p.own_bytes = 0;
    p.own_now = false;
    p.first_now = -1;   // laid out again at the next loan
}

// with several stages every stage's copies go out first (each card on its own link), then each is waited
// for - the same copies into the same slots, so the same cache; one stage: refill_one exactly.
bool PromptRead::refill(std::string& e) {
    int64_t n_parts = 0;
    for (PfPart& p : rt_.pf_parts)
        if (!p.lent.empty()) ++n_parts;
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

bool Engine::begin_loan_return(PfPart& p, const std::vector<uint32_t>& hist) {
    // Only the doorbell path is known to send a temporarily missing expert to the CPU. A multi-slot server
    // takes the async return too, but every window then waits for the return's full publication before it
    // routes (batch.cpp, solo.cpp), so no window sees a temporarily missing expert.
    LoanReturn& job = loan_return_;
    // `--exp loan_async_any=1`: also with several slots and with a peer tier (a window that cannot take a missing
    // expert waits for the return first: finish_loan_return in the batch and solo windows)
    static const bool any = basalt::core::exp_flag("loan_async_any", 0) != 0;
    if (!loan_return_ready_ || !loan_part_complete_ || o.reproducible || o.adapt_swaps == 0 ||
        o.no_pool || o.diag_fixed_experts ||
        turns || !stages.empty() || (!any && peer.valid()) || !xpeers.empty() || !ver.loan_cpu_misses() ||
        d_res == nullptr || p.cache != &xcache || p.own != nullptr || p.lent.empty() ||
        srcp != &src || ba_job || xq_stage != 0 || !pending.empty() || job.state.active() || job.residency_pending)
        return false;

    auto entries = p.lent;
    order_loan_return(entries, hist, prof_rank);
    // The order of unclaimed entries can change between batches. Keep each source keyed by expert.
    std::vector<const uint8_t*> blobs(host_res.size());
    for (const auto& [expert, slot] : entries) {
        const int64_t layer = expert / g.n_expert, id = expert % g.n_expert;
        const uint8_t* blob = src.resident_blob(layer, id);
        if (blob == nullptr || !src.pinned(layer, id) || xcache.device_slot(slot) == nullptr ||
            host_res[(size_t) expert] != basalt::core::kNotResident)
            return false;   // pageable or file-backed copies keep the synchronous path
        blobs[(size_t) expert] = blob;
    }

    const basalt::core::OnDevice on(0);
    if (job.stream == nullptr) {
        if (cudaStreamCreateWithFlags(&job.stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const size_t batches = (entries.size() + kLoanReturnBatch - 1) / kLoanReturnBatch;
    job.events.reserve(batches);
    while (job.events.size() < batches) {
        cudaEvent_t event = nullptr;
        if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        job.events.push_back(event);
    }
    job.state.begin(std::move(entries), host_res.size());
    job.recorded.store(0, std::memory_order_relaxed);
    job.done.store(false, std::memory_order_relaxed);
    job.windows = 0;
    try {
        job.worker = std::thread([this, blobs = std::move(blobs)] {
            copy_loan_batches(blobs);
            loan_return_.done.store(true, std::memory_order_release);
        });
    } catch (const std::system_error&) {
        job.state.clear();
        return false;
    }
    p.lent.clear();
    p.lent_chunk = 0;
    basalt::log::info("basalt batch", "async loan return: %zu slots, batch %zu", job.state.entries.size(), kLoanReturnBatch);
    return true;
}

void Engine::copy_loan_batches(const std::vector<const uint8_t*>& blobs) {
    LoanReturn& job = loan_return_;
    if (const cudaError_t device = cudaSetDevice(0); device != cudaSuccess) {
        job.copy_error = cudaGetErrorString(device);
        return;
    }
    const auto& layout = basalt::kernels::cpu::expert_layout();
#ifdef BASALT_TEST_INJECTION
    // Test-only failure injection (BASALT_TEST_INJECTION builds only): BASALT_TEST_LOAN_FAIL_BATCH=N
    // fails the copies of batch N (0-based) as if a fill had errored there, for the multi-slot
    // loan-return regression test. Malformed values parse as unset, never as batch 0.
    static const long fail_batch = [] {
        const char* v = std::getenv("BASALT_TEST_LOAN_FAIL_BATCH");
        if (v == nullptr || *v == '\0') return -1L;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        return (end != v && *end == '\0') ? parsed : -1L;
    }();
#endif
    auto fill = [&](int32_t expert, int32_t slot, const uint8_t* blob) {
        return xcache.fill_slot(slot, blob, job.stream, job.copy_error,
                                (int64_t) layout.blob_size(expert / g.n_expert, expert % g.n_expert));
    };
    size_t batch = 0;
    while (batch * kLoanReturnBatch < job.state.entries.size()) {
        if (job.cancel.load(std::memory_order_acquire)) break;   // take_over_loan_return: the rest goes to the next loan
#ifdef BASALT_TEST_INJECTION
        if (static_cast<long>(batch) == fail_batch) {
            job.copy_error = "injected loan copy failure (BASALT_TEST_LOAN_FAIL_BATCH)";
            break;
        }
#endif
        if (!job.state.copy_batch(blobs, fill)) break;
        const cudaEvent_t event = job.events[batch];
        if (const cudaError_t record = cudaEventRecord(event, job.stream); record != cudaSuccess) {
            job.copy_error = cudaGetErrorString(record);
            break;
        }
        ++batch;
        job.recorded.store(batch, std::memory_order_release);
        if (const cudaError_t landed = cudaEventSynchronize(event); landed != cudaSuccess) {
            job.copy_error = cudaGetErrorString(landed);
            return;
        }
    }
    if (!job.copy_error.empty()) {
        // Fence the partial batch for draining, not for publication.
        (void) cudaGetLastError();
        const cudaEvent_t event = job.events[batch];
        if (cudaEventRecord(event, job.stream) == cudaSuccess) job.tail = event;
        else (void) cudaGetLastError();
    }
}

bool Engine::finish_loan_return(bool wait, std::string& e) {
    LoanReturn& job = loan_return_;
    if (auto latched = latched_loan_return_error(wait, o.batch > 1, job.failed)) {
        e = *latched;
        return false;
    }
    if (!job.state.active() && !job.residency_pending) return true;
    const basalt::core::OnDevice on(0);
    cudaError_t upload_error = cudaSuccess;
    auto upload = [&] {
        const cudaError_t status = res_put(d_res);
        job.residency_pending = status != cudaSuccess;
        if (job.residency_pending) {
            if (upload_error == cudaSuccess) upload_error = status;
            (void) cudaGetLastError();
        }
        return !job.residency_pending;
    };
    bool copy_failed = false;
    std::string copy_error_text;
    if (!job.state.active()) {
        if (upload()) return true;
    } else {
        LoanEvents events(job);
        const size_t total = job.state.entries.size();
        if (const auto restored = job.state.finish(wait, events, host_res, upload)) {
            const std::string& copy_error = job.copy_error.empty() ? events.error : job.copy_error;
            copy_failed = !copy_error.empty();
            copy_error_text = copy_error;
            if (copy_failed) job.failed = copy_error;
            if (!copy_error.empty() || upload_error != cudaSuccess) {
                basalt::log::warn("basalt batch", "async loan return: %zu/%zu slots landed; copies: %s; residency: %s",
                                  *restored, total, copy_error.empty() ? "ok" : copy_error.c_str(),
                                  upload_error == cudaSuccess ? "ok" : cudaGetErrorString(upload_error));
            } else {
                basalt::log::info("basalt batch", "async loan return: restored %zu slots, %zu windows before full publication",
                                  *restored, job.windows);
            }
            job.recorded.store(0, std::memory_order_relaxed);
            job.windows = 0;
            job.tail = nullptr;
            job.copy_error.clear();
        }
    }
    // A multi-slot window was promised the whole publication; a failed copy leaves experts missing, so the
    // turn fails instead of routing around them (the single-slot partial path still warns and continues).
    if (copy_failed) {
        if (auto latched = latched_loan_return_error(wait, o.batch > 1, copy_error_text)) {
            e = *latched;
            return false;
        }
    }
    if (!job.residency_pending) return true;
    e = std::string("expert loan residency: ") + cudaGetErrorString(upload_error);
    return false;
}

PromptHead Engine::prompt_head(bool beside) const {
    if (beside || !stages.empty() || !o.prefill_auto_fit) return PromptHead::None;
    const bool overlap_ple = !o.reproducible && shape_index() == kA3bShape &&
        ss.ple.ready() && ss.ple.table && ss.ple.table->mode() == basalt::kernels::PleIo::Direct &&
        xcache.slots() < g.n_layers * g.n_expert && src.complement_ready() && !pf_parts.empty() &&
        can_overlap_ple(o.gpus.mode, src.resident_bytes(), src.pinned_bytes(), src.resident_backed_top(),
                        xcache.full_slots() - pf_parts.front().first) && sp.uses_fused_fp4(kHeadChunk / 2);
    return overlap_ple ? PromptHead::OverlapPle : PromptHead::LongOnly;
}

bool Engine::take_over_loan_return(PfPart& p, std::string& e) {
    LoanReturn& job = loan_return_;
    static const bool on = basalt::core::exp_flag("loan_takeover", 0) != 0;
    // (a return of another cache, a failed one or a pending residency upload: the plain wait)
    if (!on || !job.state.active() || job.residency_pending || p.cache != &xcache || !p.lent.empty())
        return finish_loan_return(true, e);
    const basalt::core::OnDevice on0(0);
    job.cancel.store(true, std::memory_order_release);
    if (job.worker.joinable()) job.worker.join();
    job.cancel.store(false, std::memory_order_relaxed);
    if (!job.copy_error.empty() || job.tail != nullptr) return finish_loan_return(true, e);   // a failed copy: drained and published there
    // every recorded batch was waited for by the worker; the stream holds nothing else
    if (const cudaError_t s = cudaStreamSynchronize(job.stream); s != cudaSuccess) {
        e = std::string("async loan return: ") + cudaGetErrorString(s);
        return false;
    }
    const size_t total = job.state.entries.size();
    size_t landed = 0;
    for (size_t b = 0, n = job.recorded.load(std::memory_order_acquire); b < n && landed < total; ++b)
        landed = loan_return_batch_end(landed, total);
    landed = std::max(landed, job.state.published);
    serve_loans::publish_loan_return(job.state.entries, job.state.published, landed, host_res);
    for (size_t i = landed; i < total; ++i) p.lent.push_back(job.state.entries[i]);   // kNotResident on host and device
    p.lent_chunk = 0;   // no layout covers them: lend splits them against its own first
    basalt::log::info("basalt batch", "async loan return: %zu/%zu slots landed, %zu taken over by the next read (%zu windows)",
                      landed, total, total - landed, job.windows);
    job.state.clear();
    job.recorded.store(0, std::memory_order_relaxed);
    job.windows = 0;
    job.tail = nullptr;
    // the landed entries go on the device with the loan's own upload (lend: `any`); until then the device says missing
    const cudaError_t u = res_put(d_res);
    if (u != cudaSuccess) {
        job.residency_pending = true;
        e = std::string("expert loan residency: ") + cudaGetErrorString(u);
        return false;
    }
    return true;
}

// What a read of `tokens` tokens on an idle card lacks for buffers of its own (lend's own-memory test, its chunk at the
// full ring depth): the free memory it wants beyond what the card has.  0 where lend would not take memory of its own.
uint64_t Engine::read_room_wanted(int64_t tokens) {
    if (tokens <= 0 || pf_parts.size() != 1 || !stages.empty() || pf_parts[0].first < 0) return 0;
    // A part the verify windows read lays out no prompt buffers.
    if (tokens <= o.short_read) return 0;
    // A parked conversation only releases room for the prompt above the held KV floor.
    if (!park_frees_vram(0)) return 0;
    return own_chunk_shortfall(admission_chunk(tokens, read_cap(), prompt_head(false))).value_or(0);
}

// What a cold prompt of `prompt_tokens` tokens (backing up to `positions` positions; 0 before a read) needs from
// unripe idle slots (`idle[0..n_idle)`) so backing and lending do not shrink the prompt chunk, hit the cache floor,
// or collapse the live expert cache by more than half. 0 when the read runs cleanly beside those idle slots.
uint64_t Engine::slot_preempt_room_wanted(int b, int64_t positions, int64_t prompt_tokens,
                                          const basalt::model::ModelSession* const* idle, int n_idle) {
    if (kv_floor <= 0 || prompt_tokens <= 0) return 0;
    const int64_t gran = (int64_t) std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
    uint64_t want = 0;
    for (int k = 0; k <= (int) stages.size(); ++k) {
        const KvSide sd = kv_side(k);
        if (!sd.cache->segmented()) continue;
        const basalt::core::SessionState& u = stage_state((size_t) k, b);
        int64_t add = 0;
        int64_t read_new = 0;
        if (positions > 0 && (o.batch <= 0 || cells_needed(u, positions) > basalt::core::session_kv_cells(u))) {
            const int64_t had = basalt::core::session_kv_cells(u);
            const int64_t need_cells = cells_needed(u, positions);
            const int64_t cells = o.batch > 0
                ? slot_cells(u, positions)
                : std::min<int64_t>(std::max<int64_t>(positions + kKvGrowCells, kv_floor), u.max_cells);
            add = std::max<int64_t>(0, kv_fresh_bytes(sd, u, cells));
            read_new = std::max<int64_t>(0, need_cells - had);
        }
        if (add == 0 && !park_frees_vram(k)) continue;
        // Reclaimable physical VRAM held by unripe idle slots on this side (deduplicated against `u` and each other).
        std::unordered_set<unsigned long long> seen;
        (void) basalt::core::session_kv_unique_mapped_bytes(u, seen);
        uint64_t other_kv = 0;
        if (idle != nullptr && n_idle > 0) {
            for (int i = 0; i < n_idle; ++i) {
                const auto* s_idle = dynamic_cast<const Session*>(idle[i]);
                if (s_idle == nullptr || &s_idle->e_ != this) continue;
                const basalt::core::SessionState& other = stage_state((size_t) k, s_idle->slot());
                if (&other != &u) other_kv += basalt::core::session_kv_unique_mapped_bytes(other, seen);
            }
        } else if (o.batch > 1 && (size_t) k < bslot_ss.size()) {
            for (const auto& sp_slot : bslot_ss[(size_t) k])
                if (sp_slot.get() != &u) other_kv += basalt::core::session_kv_unique_mapped_bytes(*sp_slot, seen);
        }
        if (other_kv == 0) continue;
        // Pages returned into a held KV floor offset `add` directly; only pages above the floor return to driver VRAM.
        uint64_t gain = other_kv;
        if ((size_t) k < kv_pools.size() && kv_pools[(size_t) k]->reservoir.active() &&
            kv_pools[(size_t) k]->reservoir.floor_bytes() > 0) {
            const uint64_t owned_b = kv_pools[(size_t) k]->reservoir.owned_bytes();
            const uint64_t floor_b = kv_pools[(size_t) k]->reservoir.floor_bytes();
            const uint64_t above_floor = owned_b > floor_b ? owned_b - floor_b : 0;
            const uint64_t to_vram = std::min(other_kv, above_floor);
            const uint64_t to_floor = other_kv - to_vram;
            gain = to_vram + std::min<uint64_t>(to_floor, (uint64_t) add);
        }
        if (gain == 0) continue;
        const basalt::core::OnDevice on(sd.dev);
        const int64_t room = read_kv_vram_room(k, ((int64_t) o.vram_reserve_mib << 20) + pool_headroom());
        const int64_t mapped = sd.cache->mapped_bytes();
        const int64_t full_b = sd.cache->full_bytes();
        const auto project_slots = [&](int64_t delta) -> int64_t {
            if (delta < 0) {
                const int64_t keep = std::max<int64_t>(0, (mapped + delta) / gran * gran);
                return sd.cache->slots_after_shrink(keep);
            }
            return sd.cache->slots_within(mapped + delta);
        };
        const int64_t gain_i = (int64_t) std::min<uint64_t>(gain, (uint64_t) (std::numeric_limits<int64_t>::max() / 4));
        const int64_t slots_after = project_slots(room - add);
        const int64_t slots_best = project_slots(room + gain_i - add);
        int64_t want_chunk = 0, chunk_after = 0;
        if (prompt_tokens > o.short_read) {
            const PfPart* part = nullptr;
            for (const PfPart& p : pf_parts)
                if (p.cache == sd.cache) part = &p;
            if (part != nullptr && part->first >= 0) {
                int64_t c_best = 0;
                (void) loan_plan(*part, slots_best, c_best);
                (void) loan_plan(*part, slots_after, chunk_after);
                want_chunk = admission_chunk(prompt_tokens, c_best, prompt_head(false));
            }
        }
        const int64_t base_floor = cache_floor_slots_side(sd);
        const int64_t split_floor = k == 0 && o.batch > 1 ? split_floor_slots() : 0;
        const int peers = k == 0 && o.batch > 1 ? peers_with_cells(sd, u) : 0;
        const int64_t floor_slots = admission_floor_slots(base_floor, split_floor, read_new, kReadCells, peers);
        if (prompt_preempt_needed(prompt_tokens, o.short_read, kReadCells, add, room, sd.cache->slots(),
                                  slots_after, slots_best, floor_slots, want_chunk, chunk_after)) {
            const int64_t free_room = std::max<int64_t>(0, room);
            const uint64_t shortfall = add > free_room
                ? (uint64_t) (add - free_room)
                : (uint64_t) std::max<int64_t>(1, full_b - mapped);
            want = std::max(want, shortfall);
        }
    }
    return want;
}

std::optional<uint64_t> Engine::own_chunk_shortfall(int64_t chunk) {
    if (pf_parts.empty()) return 0;
    if (pf_parts.size() != 1 || !stages.empty()) return std::nullopt;
    if (pf_parts[0].first < 0) return 0;
    static const bool keep_loan = basalt::core::exp_flag("beside_loan", 0) == 1;
    if (keep_loan) return std::nullopt;
    PfPart& p = pf_parts[0];
    const basalt::core::OnDevice on(p.dev);
    const uint64_t need = chunk > 0 ? basalt::prefill::Prefill::bytes_needed(g, *p.ses, chunk) : 0;
    if (need == 0) return std::nullopt;
    if (p.own_bytes >= need) return 0;
    size_t free_b = 0, total_b = 0;
    if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return std::nullopt;
    }
    // the held region goes back before a bigger one is taken (lend), so its bytes count as free
    const uint64_t free_now = (uint64_t) free_b + (p.own != nullptr ? p.own_bytes : 0);
    const uint64_t floor = ((uint64_t) std::max<int64_t>(0, o.vram_reserve_mib) << 20) + own_headroom(false);   // (an idle card)
    return own_buffers_fit(free_now, floor, need) ? 0 : floor + need - std::min<uint64_t>(free_now, floor + need);
}

// lend the slots `tokens` batched prompt tokens need: the prompt path's buffers for min(chunk, tokens
// rounded up to 256), laid out in the last of the slots it may borrow - per participant, out of that
// participant's own cache, and marking only that participant's own layers
// `chunk` > 0: that chunk (a split read's), its first one `head` tokens (0: none)
int64_t PromptRead::routed_chunk_max() const {
    if (loop_slot_ >= 0 || !rt_.stages.empty() || basalt::model::beside_worker() || rt_.peer.asleep()) return 0;
    const int64_t most = rt_.sp.peer_chunk_max();
    return most >= basalt::prefill::Prefill::stream_all_from() ? most : 0;
}

bool PromptRead::lend(int64_t tokens, std::string& e, int64_t chunk, int64_t head, int64_t end) {
    // As at the chunk boundaries: the latch is drained so an error is named where it was first seen, and the
    // read fails on it.
    if (!basalt::core::cuda_drain_error("an error was first seen at the prompt read's lend")) {
        e = "a CUDA error was pending at the prompt read's lend";
        return false;
    }
    // whether the slots decode while this part is read: it decides the layout, and read_part() reads the part alone
    // when it is false.  On a layer split the read is always exclusive so the windows wait and the loan sizes as on
    // an idle engine.
    beside_ = basalt::model::beside_worker() && basalt::core::exp_flag("ovl_beside", 0) >= 2;   // (q4n-overlap test copy of t1bq's line)
    if (rt_.pf_parts.empty()) return true;                     // its own buffers: nothing to lend
    // Idle conversations parked for this read still back their cells, because a loan was out. A part longer than the loan's
    // chunk gives the loan back and takes that room before it plans its own.
    if (rt_.stages.empty() && tokens > rt_.o.prefill_chunk && rt_.trims_due()) {
        if (!refill(e)) return false;
        rt_.trims_due_apply();
        rt_.room_take();
    }
    // the ring depth this read's layout uses; every size computed below (and the layout) follows it, and
    // the full depth is restored on the way out for the sizing done elsewhere
    basalt::prefill::Prefill::set_ring_depth(beside_ ? rt_.kRingDecoding : kFullRing);
    struct RingReset { ~RingReset() { basalt::prefill::Prefill::set_ring_depth(kFullRing); } } ring_reset;
    // so does the chunk size from which every expert streams: a read that is not split may be laid out routed-only (below)
    struct StreamReset {
        int64_t from = basalt::prefill::Prefill::stream_all_from();
        ~StreamReset() { basalt::prefill::Prefill::set_stream_all_min(from); }
    } stream_reset;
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
        // `--exp beside_cap=N` (q4n-tune) lends up to N slots beside decoding slots instead of kLendCapDecoding (a
        // bigger chunk beside the windows; the decoding slots keep fewer experts)
        loan_lim = (int64_t) basalt::core::exp_flag("beside_cap", (double) rt_.kLendCapDecoding);
        // the RAM-backed slots are the cache's last ones: those still live after the KV took its share
        if (rt_.src.complement_ready())
            loan_lim = std::min<int64_t>(loan_lim, std::max<int64_t>(0, rt_.src.resident_backed_top() -
                                                                         (rt_.xcache.full_slots() - rt_.xcache.slots())));
    }
    // --exp stage_cells=N (default 0: off): the layout stages the pages of the read's end rounded up to N cells, so a short
    // context's loan (or own buffers) is smaller; a read past what the layout stages lays it out again
    static const int64_t stage_round = (int64_t) basalt::core::exp_flag("stage_cells", 0);
    const int64_t stage_end = stage_round > 0 && end > 0 ? ((end + stage_round - 1) / stage_round) * stage_round : 0;
    // the chunk beside decoding slots is planned for the whole context up to kPlanCells, over it for the read's own end
    constexpr int64_t kPlanCells = basalt::prefill::Prefill::kPlanCells;
    const int64_t plan_cells = stage_end > 0 && rt_.o.max_context > kPlanCells ? std::max(stage_end, kPlanCells) : 0;
    if (loan_lim != std::numeric_limits<int64_t>::max() && !rt_.pf_parts.empty() && rt_.pf_parts[0].first >= 0) {
        // the loan must hold a chunk worth sharing the card: one under the floor streams a chunk's experts again for
        // fewer tokens than the slots' windows cost, so the part reads alone then, in the full ring, and they wait
        beside_ = rt_.part_slots(rt_.pf_parts[0], rt_.kBesideChunkFloor, plan_cells) <= loan_lim;
        if (beside_) {
            const int64_t lc = std::max<int64_t>(256, engine_local::biggest_chunk(cap, [&](int64_t t) {
                return rt_.part_slots(rt_.pf_parts[0], t, plan_cells) <= loan_lim;
            }));
            cap = std::min(cap, lc);
        } else {
            basalt::prefill::Prefill::set_ring_depth(kFullRing);
        }
    }
    auto [want_full, head_tok] = serve_loans::one_card_chunks(tokens, cap, rt_.prompt_head(beside_));
    // a chunk the read must have: a split read's, or the one the read this continues had (if it fits)
    const int64_t fixed_chunk = chunk > 0 ? chunk : (resumed_chunk > 0 && resumed_chunk <= cap) ? resumed_chunk : 0;
    if (fixed_chunk > 0) {
        want_full = fixed_chunk;
        head_tok = chunk > 0 ? head : 0;
    }
    rt_.sp.set_head_chunk(head_tok);
    // the loans lie in every loaned part's cache for the shared chunk relend() chose (the least over the parts): a read
    // never asks for a bigger one
    bool loaned = false;
    for (const PfPart& p : rt_.pf_parts) loaned = loaned || p.first >= 0;
    const int64_t want = loaned && rt_.o.prefill_chunk > 0 ? std::min<int64_t>(want_full, rt_.o.prefill_chunk) : want_full;
    if (want <= 0) {
        e = "prefill: cannot lend buffers for an empty request segment";
        return false;
    }
    bool any = false;
    // an async loan return still copying lands before anything is lent or laid out again: its slots may sit in the new
    // layout, and its entries (kNotResident until published) are in no loan list - publishing them after this read's
    // buffers overwrote the slots would advertise prompt-buffer bytes as expert weights
    if (!(rt_.pf_parts.size() == 1 ? rt_.take_over_loan_return(rt_.pf_parts[0], e) : rt_.finish_loan_return(true, e))) return false;
    if (const int64_t routed = chunk > 0 ? 0 : routed_chunk_max(); routed >= want) {
        basalt::prefill::Prefill::set_stream_all_min(routed + 1);
        const PfPart& p0 = rt_.pf_parts[0];   // (its buffers must fit the slots the prompt path may take)
        if (p0.first >= 0 && rt_.part_slots(p0, want) > p0.cache->slots() - p0.first)
            basalt::prefill::Prefill::set_stream_all_min(stream_reset.from);
    }
    const int64_t streams_now = basalt::prefill::Prefill::stream_all_from();
    const int ring_now = (int) basalt::prefill::Prefill::ring_slots_for(want);
    for (PfPart& p : rt_.pf_parts) p.stage_end = stage_end;
    // `--exp beside_loan=1`: a read beside the decoding slots lends cache slots even when the card has room for its
    // buffers of its own, so the two ways are measured on one binary
    static const bool keep_loan = basalt::core::exp_flag("beside_loan", 0) == 1;
    for (PfPart& p : rt_.pf_parts) {
        if (p.first < 0) continue;
        const int32_t first = std::max<int32_t>(p.first, (int32_t) (p.cache->slots() - rt_.part_slots(p, want, p.stage_end)));
        // A read lends nothing when the card has room for its buffers of its own: its layout then sits outside the
        // cache, so no expert leaves its slot, nothing is refilled after the prompt and every window computes it
        // where it lies.  (The loan's guard, `move_routed_below`, needs the adaptive tier's usage table, which does not exist
        // when every expert is resident - the same case in which the card has room.)  One prompt path only: with
        // stages the read is exclusive and lends as idle.
        if (!keep_loan && (beside_ || rt_.stages.empty()) && rt_.pf_parts.size() == 1) {
            const basalt::core::OnDevice on_own(p.dev);
            // the exact bytes of this chunk's layout at the ring depth set above (`part_slots` rounds them to slots)
            const uint64_t need = basalt::prefill::Prefill::bytes_needed(rt_.g, *p.ses, want, p.stage_end);
            size_t free_b = 0, total_b = 0;        // the free memory the fit test read; 0 when it did not read it
            bool mem_read = false;
            const uint64_t reserve = (uint64_t) std::max<int64_t>(0, rt_.o.vram_reserve_mib) << 20;
            // the headroom the slots' cells and any other allocation need while the read runs
            const uint64_t own_floor = reserve + rt_.own_headroom(beside_);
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
                    rt_.repro_prompt_note(p.cache, (uint64_t) need);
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
                if (!p.own_now || want != p.sp->chunk() || p.sp->ring_depth() != ring_now || p.sp->streams_from() != streams_now || !p.stage_covers()) {
                    p.stage_now = p.stage_end;   // (a failed relayout frees the region: the loan path below lays out again)
                    if (!p.sp->relayout(want, p.own, need, e, p.stage_end)) {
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
            // a re-plan (relend: the cache shrank or grew) leaves first_now at -1: the old layout may sit in unmapped slots
            if (want <= p.lent_chunk && p.sp->ring_depth() == ring_now && p.sp->streams_from() == streams_now && !ov_copied && p.first_now == first && p.stage_covers() &&
                (fixed_chunk <= 0 || want == p.sp->chunk()))
                continue;   // its loan covers this (a fixed chunk must be the layout's)
            // the slots the new loan takes again are not refilled first (their experts would be
            // overwritten by the new layout): they join the new loan's list after the refill, and
            // their table entries stay kNotResident the whole time - an upload between here and the
            // marking loop (xq_drain's) would advertise prompt-buffer bytes as expert weights
            if (!ov_copied) {
                serve_loans::LoanSplit split = serve_loans::split_loan(p.lent, first);
                again = std::move(split.again);
                p.lent = std::move(split.back);
            }
            // only this participant's loan goes back: `refill` would return the other participants'
            // loans too, and their buffers are still laid out in their caches - marking those slots
            // resident again would hand the next window a prompt buffer in place of an expert
            const bool back = !p.lent.empty();
            if (!refill_one(p, e)) return false;
            // the slots that went back are resident again: the device table must say so too (the upload below, after the
            // marking loop) - a re-plan that marks nothing new (a smaller chunk: first moves up) would leave them out
            if (back) any = true;
            for (const auto& t : again) p.lent.emplace_back(t);
        }
        const basalt::core::OnDevice on(p.dev);
        if (beside_ && &p == &rt_.pf_parts[0] && p.lent.empty()) {
            rt_.ba_join();   // no adaptive copy lands in a slot it moves
            if (!rt_.xq_drain()) { e = "an adaptive refill failed"; return false; }
            if (!rt_.move_routed_below(first, "prompt loan", e, &again)) return false;
            any = true;
        }
        if (want != p.sp->chunk() || first != p.first_now || p.sp->ring_depth() != ring_now || p.sp->streams_from() != streams_now || !p.stage_covers()) {
            // the layout straddles [device_slot(first), +part_bytes): the cache's mapped extent must
            // cover the whole span - a shrunk tail's slots keep their addresses but hold no segments
            const uint64_t off = (uint64_t) p.cache->bytes_of(first);
            const uint64_t span = rt_.part_bytes(p, first);
            if (off + span > (uint64_t) p.cache->mapped_bytes()) {
                e = "the prompt buffers do not fit the cache's mapped extent: slot " + std::to_string(first) +
                    " starts at " + std::to_string(off) + " bytes, the span is " + std::to_string(span) +
                    " bytes and " + std::to_string(p.cache->mapped_bytes()) + " are mapped";
                return false;
            }
            p.stage_now = p.stage_end;
            if (!p.sp->relayout(want, p.cache->device_slot(first), span, e, p.stage_end)) return false;
            free_own(p);   // the layout has left its own memory
            p.first_now = first;
            if (basalt::core::exp_flag("res_audit", 0) != 0 && p.cache == &rt_.xcache) {
                rt_.audit_lay_.push_back({(int64_t) first, (int64_t) p.cache->slots(), want, ++rt_.audit_seq_});
                if (rt_.audit_lay_.size() > 8) rt_.audit_lay_.erase(rt_.audit_lay_.begin());
                basalt::log::info("basalt audit", "layout #%lld: slots [%d, %lld) of %lld mapped, chunk %lld, span %llu bytes",
                                  (long long) rt_.audit_seq_, (int) first, (long long) p.cache->slots(), (long long) p.cache->slots(),
                                  (long long) want, (unsigned long long) span);
            }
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


bool PromptRead::read(int64_t a0, int64_t b0, const std::function<void(int64_t)>& progress, std::string& e) {
    progress_ = progress;
    const auto started = std::chrono::steady_clock::now();
    const bool stage_probe = rt_.ss.host_lease && rt_.multi_gpu && b0 - a0 >= 65536;
    basalt::prefill::Prefill& head = rt_.multi_gpu ? rt_.stages.back()->sp : rt_.sp;
    // the drafter's K/V of each chunk's rows, which the prompt path hands over after the chunk
    const auto on_chunk = [this, &head, started, stage_probe](const float* R_rows_in, int64_t T, int64_t p0, std::string& ce) -> bool {
        const float* R_rows = R_rows_in;
        std::vector<int32_t> nxt((size_t) T);
        for (int64_t t = 0; t < T; ++t) nxt[(size_t) t] = ids[(size_t) (p0 + t + 1)];
        // a layer split's rows sit on the last stage's card, maybe in its cache's elastic tail: VMM memory only that
        // card may read, and these cards have no peer access, so the drafter on CUDA0 gets them through pinned host
        // memory (the prompt path synchronised the stage's stream before this call).  The drafter reads only the rows
        // from its window on: the rows before it (cut to whole prefill groups) are never read, so they are not copied;
        // the rest go over in blocks through one pinned buffer, cut at the same group boundaries as one call would use.
        bool bounced = false;
        const int owner = rt_.mtp_store_for_slot(slot_);
        const int64_t first_needed = rt_.mtp.prompt_first_needed(last + 1);
        if (rt_.multi_gpu && rt_.mtp_on && !rt_.stages.empty()) {
            static constexpr int64_t kBounceRows = 2048;   // a multiple of the prefill group (kVerifySegMaxT at most)
            static_assert(kBounceRows % basalt::kernels::kVerifySegMaxT == 0, "a block holds whole prefill groups");
            // the bounced prefill runs the drafter's prefill graphs too: the base table, as below
            const bool ok = drafter_prefill_at_base(rt_.vis_sel_off_,
                [&](int32_t off) { rt_.vis_table_shift(off); },
                [&] {
                    const int64_t HCN = (int64_t) rt_.g.hc * rt_.g.n_embd;
                    const int64_t G = rt_.mtp.prefill_group();
                    const int64_t r0 = basalt::core::split_bounce_first_row(first_needed, p0, T, G);
                    if (r0 > 0 && !rt_.mtp.prefill_store(owner, R_rows_in, nxt.data(), r0, p0, ce, first_needed))
                        return false;   // skipped rows are never dereferenced
                    const int64_t blk = kBounceRows / G * G;
                    const size_t cap = (size_t) (kBounceRows * HCN) * sizeof(float);
                    if (cap > rt_.rows_host_bytes_) {
                        if (rt_.rows_host_ != nullptr) cudaFreeHost(rt_.rows_host_);
                        rt_.rows_host_ = nullptr;
                        rt_.rows_host_bytes_ = 0;
                        if (cudaHostAlloc(&rt_.rows_host_, cap, cudaHostAllocPortable) != cudaSuccess) {
                            (void) cudaGetLastError();
                            ce = "mtp prefill: pinned memory for the relayed rows refused";
                            return false;
                        }
                        rt_.rows_host_bytes_ = cap;
                    }
                    // one bounce buffer serves every block: reusing rows_host_ relies on prefill_cur's cudaStreamSynchronize(cs_),
                    // which ends each block's prefill before the next block's copy writes the buffer
                    for (int64_t off = r0; off < T; off += blk) {
                        const int64_t n = std::min<int64_t>(blk, T - off);
                        const size_t nbytes = (size_t) (n * HCN) * sizeof(float);
                        {
                            const basalt::core::OnDevice on(rt_.stages.back()->dev);
                            if (cudaMemcpy(rt_.rows_host_, R_rows_in + (size_t) (off * HCN), nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
                                (void) cudaGetLastError();
                                ce = "mtp prefill: copying the rows off the last stage failed";
                                return false;
                            }
                        }
                        if (!rt_.mtp.prefill_store(owner, static_cast<const float*>(rt_.rows_host_), nxt.data() + off,
                                                   n, p0 + off, ce, first_needed)) return false;
                    }
                    return true;
                });
            if (!ok) return false;
            bounced = true;
        }
        if (!ce.empty()) return false;
        if (rt_.mtp_on && !bounced) {
            const auto set_table = [&](int32_t off) { rt_.vis_table_shift(off); };
            if (!rt_.multi_gpu) {
                if (!prompt_draft_kv_write(rt_.sp, rt_.mtp, owner, first_needed, R_rows, nxt.data(), T, p0, ce,
                                           rt_.vis_sel_off_, set_table)) return false;
            } else if (!drafter_prefill_at_base(rt_.vis_sel_off_, set_table,
                           [&] { return rt_.mtp.prefill_store(owner, R_rows, nxt.data(), T, p0, ce, first_needed); })) return false;
        }
        if (rt_.df_on) {   // the block drafter's context: the chunk's last rows, the ones its window can still reach
            const int64_t nt = head.dflash2_tap_rows(T);
            const int64_t tail = p0 + T - nt;
            if (nt < T) rt_.dflash2.skip_prompt_gap(rt_.df_read_sess, tail);
            const basalt::core::OnDevice on_df(0);
            if (!rt_.dflash2.commit(1, rt_.df_read_sess, 0, (int) nt, tail, nullptr, ce,
                                    rt_.multi_gpu ? head.last_dflash2_taps() : nullptr))
                return false;
        }
        if (rt_.dm_on) {   // the DMTP drafter's context: the same chunk rows
            const int64_t nt = rt_.sp.dflash2_tap_rows(T);
            if (!rt_.dmtp.commit(1, rt_.df_read_sess, 0, (int) nt, p0 + T - nt, nullptr, ce)) return false;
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
    head.on_chunk = on_chunk;
    // a looped slot's part is read chunk by chunk through the looped sequence (read_looped), never across the tier cards
    const int64_t lchunk = loop_slot_ >= 0 ? loop_chunk(b0 - a0) : 0;
    const SplitPlan split = lchunk > 0 ? SplitPlan{} :
        split_plan(a0, b0, picture_split_refusal(rt_.sp.embd_rows));
    // Looped Qwen4 lends its fixed chunk; Looped FN lends what the part needs, as a plain read does (a layout that covers the part is kept: a fixed
    // chunk would lend and refill the cache's slots again whenever the part's size changes), and read_looped takes the layout's chunk if smaller
    const bool fixed_loan = lchunk > 0 && rt_.o.loop_version != 2;
    // --exp loan_timing=1 (diagnostic): the device is drained after the loan and after the read, so the line splits a part's time
    // into its loan (moves out of the lent slots) and its read
    static const bool loan_timing = basalt::core::exp_flag("loan_timing", 0) != 0;
    const auto lt0 = std::chrono::steady_clock::now();
    bool ok = lend(b0 - a0, e, fixed_loan ? lchunk : lchunk > 0 ? 0 : split.chunk, lchunk > 0 ? 0 : split.head, b0);
    if (ok) rt_.res_audit("post-lend");
    if (loan_timing) (void) cudaDeviceSynchronize();
    const auto lt1 = std::chrono::steady_clock::now();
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
    if (loan_timing) {
        (void) cudaDeviceSynchronize();
        size_t lent_n = 0;
        for (const PfPart& p : rt_.pf_parts) lent_n += p.lent.size();
        const auto lt2 = std::chrono::steady_clock::now();
        basalt::log::info("basalt batch", "loan timing: part of %lld tokens (split chunk %lld): loan %.1f ms (%zu slots lent), read %.1f ms",
                          (long long) (b0 - a0), (long long) split.chunk,
                          std::chrono::duration<double, std::milli>(lt1 - lt0).count(), lent_n,
                          std::chrono::duration<double, std::milli>(lt2 - lt1).count());
    }
    head.on_chunk = nullptr;
    return ok;
}

bool PromptRead::read_many(const int64_t* tokens, int64_t total, int64_t pos0, int64_t end, std::string& e,
                        const decltype(basalt::prefill::Prefill::on_chunk)& on_rows) {
    basalt::prefill::Prefill& head = rt_.multi_gpu ? rt_.stages.back()->sp : rt_.sp;
    head.on_chunk = on_rows;
    if (!lend(total, e, 0, 0, end)) { head.on_chunk = nullptr; return false; }
    const bool lend_pool = !rt_.multi_gpu && !rt_.o.no_pool;
    if (lend_pool) { rt_.sp.set_cpu_pool(&rt_.pool); rt_.sp.set_cpu_share(rt_.o.prefill_cpu_share, rt_.o.prefill_link_cost); }
    const bool ok = rt_.sp.run(tokens, total, pos0, e);
    if (lend_pool) rt_.sp.set_cpu_pool(nullptr);
    head.on_chunk = nullptr;
    return ok;
}

// the whole part on the main card, in the prompt path's own chunks
bool PromptRead::read_part(int64_t a0, int64_t b0, std::string& e) {
    if (rt_.tp.active) {
        rt_.tp_recover(true);
        // Run Rank 0 and Rank 1 concurrently over the FULL prompt [a0, b0) so async next-chunk PLE prefetching
        // overlaps GPU compute, while synchronizing cancellation at every chunk/layer boundary via `TpChunkBarrier`
        // and sharing Rank 0's gathered PLE rows with Rank 1 via `TpPleShare` (zero duplicate SSD reads).
        basalt::prefill::TpPleShare ple_share;
        const auto stop_fn = rt_.sp.should_stop;
        rt_.sp.set_tp_ple_share(&ple_share);
        rt_.tp.sp.set_tp_ple_share(&ple_share);
        rt_.tp.sp.embd_rows = rt_.sp.embd_rows;
        rt_.tp.sp.set_head_chunk(0);
        rt_.sp.set_head_chunk(0);
        struct Restore {
            basalt::prefill::Prefill& sp0;
            basalt::prefill::Prefill& sp1;
            std::function<bool()> fn;
            ~Restore() {
                sp0.set_tp_ple_share(nullptr);
                sp1.set_tp_ple_share(nullptr);
                sp0.should_stop = std::move(fn);
                sp1.should_stop = nullptr;
                sp1.embd_rows = nullptr;
            }
        } restore{rt_.sp, rt_.tp.sp, stop_fn};

        const int64_t total = b0 - a0;
        return run_tp_prompt_pair(
            stop_fn,
            [this](auto&& fn) { rt_.tp.pf_runner.run(std::forward<decltype(fn)>(fn)); },
            [this] { rt_.tp.pf_runner.join(); },
            [this, a0, total](const std::function<bool()>& sync_stop, std::string& e0) {
                rt_.sp.should_stop = sync_stop;
                return rt_.sp.run(ids + a0, total, a0, e0);
            },
            [this, a0, total](const std::function<bool()>& sync_stop, std::string& e1) {
                const basalt::core::OnDevice on1(rt_.tp.dev);
                rt_.tp.sp.should_stop = sync_stop;
                return rt_.tp.sp.run(ids + a0, total, a0, e1);
            },
            [&ple_share] { ple_share.abort(); },
            [this](int rank) { basalt::kernels::tp_sync_abort(rt_.tp.pf_sync[rank]); },
            [this](std::string& drain_err) {
                const cudaError_t s0 = cudaDeviceSynchronize();
                cudaError_t s1 = cudaSuccess;
                {
                    const basalt::core::OnDevice on1(rt_.tp.dev);
                    s1 = cudaDeviceSynchronize();
                }
                if (s0 != cudaSuccess || s1 != cudaSuccess) {
                    drain_err = std::string("TP=2 prefill cancel drain: ") +
                                cudaGetErrorString(s0 != cudaSuccess ? s0 : s1);
                    return false;
                }
                return true;
            },
            e);
    }
    // no window runs meanwhile, so the CPU pool is free: it takes its share of the streamed experts
    const bool lend_pool = !rt_.multi_gpu && !rt_.o.no_pool;
    if (lend_pool) { rt_.sp.set_cpu_pool(&rt_.pool); rt_.sp.set_cpu_share(rt_.o.prefill_cpu_share, rt_.o.prefill_link_cost); }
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
int64_t PromptRead::loop_chunk(int64_t tokens) const {
    if (rt_.o.loop_version != 2) {
        int64_t c = std::min<int64_t>({kLoopRows, rt_.o.prefill_chunk, rt_.read_cap()});
        if (c >= 256) c = c / 256 * 256;
        return std::max<int64_t>(c, 1);
    }
    int64_t cap = std::min<int64_t>(rt_.o.prefill_chunk, rt_.read_cap());
    if (const int64_t x = (int64_t) basalt::core::exp_flag("loop_chunk", 0); x > 0) cap = std::min(cap, x);
    return std::max<int64_t>(serve_loans::one_card_chunks(tokens, cap, PromptHead::None).first, 1);
}

// a view of the solo session of `stage` carrying the slot's loop session of `pass` there: what a loop piece's prompt path
// works on.  Like `make_view`, plus the carve of the loop session (it holds the stage's core layers only, so its ordinals
// start past the first), with the slot's own flags (the loop session has none of its own).
void PromptRead::make_loop_view(basalt::core::SessionState& v, size_t stage, int pass) const {
    const basalt::core::SessionState& t = rt_.stage_state(stage, rt_.loop_index(loop_slot_, pass));
    const basalt::core::SessionState& real = stage == 0 ? *view : rt_.sviews[stage - 1][(size_t) loop_slot_];
    v = stage == 0 ? rt_.ss : rt_.stages[stage - 1]->ss;
    v.take_request(real);
    // Looped FN: the pass's rows carry the loop adapter of the pass (hidden: never in a request's mask, and so never in the conversation's key)
    if (rt_.o.loop_version == 2)
        v.lora |= 1u << rt_.o.loop_lora_bit(rt_.slot_passes(loop_slot_), pass);
    v.gdn_state = t.gdn_state;
    v.qsa_states = t.qsa_states;
    v.gdn_ord0 = t.gdn_ord0;
    v.gdn_alloc = t.gdn_alloc;
    v.qsa_ord0 = t.qsa_ord0;
    v.qsa_alloc = t.qsa_alloc;
}

// --exp loop_p1=1 (SGLang commit_p1; one stage, loop version 1): no loop sessions, every piece runs on the slot's own view.  Per chunk the
// core layers' pre-chunk GDN rows and indexer tails are copied to a scratch before pass 0; each pass p >= 1 starts from that copy, and
// a plain pass-0 piece of the core (input: the anchor rows, no loop work, no output) runs last from it again, so the slot ends the
// chunk holding what pass 0 wrote there while the passes p >= 1 attended to pass 0's history and their own rows:
//   pass 0 [0, 28) | (restore) pass p [12, 28) for p = 1 .. P - 1 | (restore) pass 0 again [12, 28) | tail [28, 40).
bool PromptRead::read_looped(int64_t a0, int64_t b0, int64_t chunk, std::string& e) {
    using basalt::prefill::LoopPiece;
    const auto t0 = std::chrono::steady_clock::now();
    const int P = rt_.slot_passes(loop_slot_);
    const int64_t n_layers = rt_.g.n_layers;
    const int64_t row_floats = rt_.g.hc * rt_.g.n_embd;
    const int64_t core_lb = rt_.o.loop_core_lb, core_le = rt_.o.loop_core_hi;
    const bool fn = rt_.o.loop_version == 2;   // Looped FN: no LoopCD (no s0 rows), the hidden adapters of the passes and the coda
    const bool p1 = basalt::core::exp_flag("loop_p1", 0) != 0;   // commit_p1: no loop sessions (see above)
    if (p1 && !rt_.loop_wake(e)) return false;   // (lazy: a looped slot whose loop was unloaded while it idled loads it again)
    if (p1 && (fn || rt_.multi_gpu || !rt_.stages.empty())) {
        e = "looped read (loop_p1): one stage and loop version 1 only";
        return false;
    }
    const int coda_bit = rt_.o.loop_lora_bit(P, 0);
    if (fn && coda_bit < 0) {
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
    std::vector<basalt::kernels::LoopDev> devs;   // the loop of this slot's passes on each card
    for (size_t k = 0; k < stg.size(); ++k) devs.push_back(basalt::kernels::loop_at_depth(*rt_.loop_dev[k], P));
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
        enum { Embed, FromSP, FromX, FromA } in;
        bool rerun = false;   // loop_p1: the plain pass-0 piece of the core that ends the chunk (its input is the anchor rows)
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
    if (p1) {
        add(0, false, core_lb, core_le);
        if (plan.back().lb == core_lb && plan.back().le == core_le) {
            plan.back().rerun = true;
            plan.back().in = Piece::FromA;
        }
    }
    add(0, true, core_le, n_layers);
    if (plan.empty() || plan.front().in != Piece::Embed || plan.back().le != n_layers) {
        e = "looped read: the stages' layers do not make a looped sequence";
        return false;
    }

    // the passes' sessions: one view per (pass, stage), built once for the read
    // (loop_p1: none, the passes run on the slot's view)
    std::vector<basalt::core::SessionState> loop_views(p1 ? 0 : (size_t) (P - 1) * stg.size());
    for (int p = 1; p < P && !p1; ++p)
        for (size_t k = 0; k < stg.size(); ++k) make_loop_view(loop_views[(size_t) (p - 1) * stg.size() + k], k, p);

    // loop_p1: what a run of the core layers reads and updates in place in the slot besides the positional writes (K/V cells, pooled
    // indexer keys, the spare key and the block position, which a run rewrites from the chunk's positions): the core's GDN rows
    // (recurrence + conv history, one contiguous range of ordinals) and the core's QSA layers' indexer tails.  `snap` holds them
    // before the chunk: the GDN rows, then one tail per core QSA layer.
    void* snap = nullptr;
    void* ops_scr = nullptr;   // the loop ops' scratch for `chunk` rows, behind the snapshot
    int64_t g0 = 0, q0 = 0, nq = 0;
    size_t gdn_row = 0, gdn_bytes = 0, tail_bytes = 0;
    if (p1) {
        const basalt::core::ModelGeometry& g = rt_.g;
        const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
        g0 = core_lb - core_lb / I;
        const int64_t ng = core_le - core_le / I - g0;
        q0 = core_lb / I;
        nq = core_le / I - q0;
        const basalt::core::SessionState& sv = *view;
        bool fits = g0 >= sv.gdn_ord0 && g0 + ng <= sv.gdn_ord0 + sv.gdn_alloc && sv.gdn_state != nullptr &&
                    q0 >= sv.qsa_ord0 && q0 + nq <= sv.qsa_ord0 + sv.qsa_alloc && sv.qsa_states != nullptr;
        for (int64_t q = 0; fits && q < nq; ++q) fits = sv.qsa_states[q0 + q].idx_tail != nullptr;
        if (!fits) {
            e = "looped read (loop_p1): the slot's session does not hold the core layers' state";
            return false;
        }
        gdn_row = (size_t) basalt::core::gdn_layer_floats(g);
        gdn_bytes = (size_t) ng * gdn_row * sizeof(float);
        tail_bytes = (size_t) (g.idx_block - 1) * (size_t) g.idx_key_dim * sizeof(float);
        // one device buffer: the snapshot, then the loop ops' scratch (the layouts carve none under loop_p1: a read that is not looped
        // never pays for it); kept for the next looped read
        const size_t snap_bytes = (gdn_bytes + (size_t) nq * tail_bytes + 255) / 256 * 256;
        if ((snap = loop_p1_scratch(stg[0].dev, snap_bytes + basalt::kernels::loop_scratch_bytes((int) chunk), e)) == nullptr) {
            rt_.loop_refuse(e);   // (the snapshot scratch: this request is refused, the engine serves on)
            return false;
        }
        ops_scr = (uint8_t*) snap + snap_bytes;
    }
    // the slot's core state to the snapshot (save) or back (restore), on the prompt path's stream (the piece's run follows on it)
    const auto p1_copy = [&](bool save, std::string& pe) {
        const basalt::core::SessionState& sv = *stg[0].slot_view;
        const cudaStream_t cs = (cudaStream_t) rt_.main_cs;
        uint8_t* const b = (uint8_t*) snap;
        cudaError_t r = cudaSuccess;
        const auto cp = [&](void* slot, size_t off, size_t bytes) {
            if (r == cudaSuccess)
                r = save ? cudaMemcpyAsync(b + off, slot, bytes, cudaMemcpyDeviceToDevice, cs)
                         : cudaMemcpyAsync(slot, b + off, bytes, cudaMemcpyDeviceToDevice, cs);
        };
        cp(sv.gdn_state + (size_t) (g0 - sv.gdn_ord0) * gdn_row, 0, gdn_bytes);
        for (int64_t q = 0; q < nq; ++q) cp(sv.qsa_states[q0 + q].idx_tail, gdn_bytes + (size_t) q * tail_bytes, tail_bytes);
        if (r == cudaSuccess) return true;
        pe = std::string("looped read (loop_p1): the core state's ") + (save ? "snapshot" : "restore") + ": " + cudaGetErrorString(r);
        (void) cudaGetLastError();
        return false;
    };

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
                s.sp->set_lora(s.slot_view->lora, s.slot_view->lora_w.w.data());
            }
        }
    } rebind{stg};
    const bool lend_pool = !rt_.multi_gpu && !rt_.o.no_pool;
    if (lend_pool) { rt_.sp.set_cpu_pool(&rt_.pool); rt_.sp.set_cpu_share(rt_.o.prefill_cpu_share, rt_.o.prefill_link_cost); }
    struct PoolBack {
        Engine& rt;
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
        lp.dev = pc.pass >= 1 ? &devs[pc.k] : nullptr;
        lp.in = pc.in == Piece::Embed ? nullptr : pc.in == Piece::FromSP ? h.sp : pc.in == Piece::FromA ? h.a : h.x;
        // the rows go on in X unless the next piece starts from SP (or none follows)
        lp.out = i + 1 < plan.size() && plan[i + 1].in == Piece::FromX ? h.x : nullptr;
        // (loop_p1: the last pass's rows are the tail's; the rerun's are discarded, though the tail follows it)
        if (p1) lp.out = !pc.tail && !pc.rerun && pc.pass == P - 1 ? h.x : nullptr;
        const bool core_end = !pc.tail && !pc.rerun && pc.le == core_le;
        if (pc.pass == 0 && !pc.tail && !pc.rerun && pc.lb <= core_lb && core_lb < pc.le) lp.anchor = h.a;
        if (pc.pass >= 1 && pc.lb == core_lb) lp.anchor = h.a;
        if (pc.pass >= 1 || (pc.pass == 0 && core_end)) lp.s_prev = h.sp;
        if (core_end) {
            lp.write_sprev = pc.pass < P - 1;     // the last pass has no later reader of the state before LoopCD (and FN has none)
            lp.loop_cd = !fn && pc.pass == P - 1;
            lp.s0 = fn ? nullptr : h.s0;
        }
        lp.scratch = ops_scr;
        lp.last = pc.le == n_layers;
        const basalt::core::SessionState& v = pc.pass == 0 || p1 ? *s.slot_view : loop_views[(size_t) (pc.pass - 1) * stg.size() + pc.k];
        const basalt::core::OnDevice on(s.dev);
        if (bound[pc.k] != &v) {
            s.sp->set_session(const_cast<basalt::core::SessionState&>(v));
            s.sp->set_ucen(s.slot_view->ucen);
            bound[pc.k] = &v;
        }
        // the rows' adapters: the slot's own (a pass's view adds its pass's hidden one; the coda's belongs to the tail piece's rows)
        const uint32_t want_lora = pc.pass >= 1 ? v.lora : s.slot_view->lora | (pc.tail && fn ? 1u << coda_bit : 0u);
        if (bound_lora[pc.k] != want_lora) {
            s.sp->set_lora(want_lora, s.slot_view->lora_w.w.data());
            bound_lora[pc.k] = want_lora;
        }
        // (a run advances its session's PLE token window: the slot's own window is advanced by its first piece only)
        const int32_t keep0 = s.slot_view->ple_prev[0], keep1 = s.slot_view->ple_prev[1];
        // loop_p1: the chunk's first piece saves the core's state; every later core piece (the passes, the rerun, not the tail) starts from it
        if (p1 && (i == 0 || (!pc.tail && (pc.pass >= 1 || pc.rerun))) && !p1_copy(i == 0, pe)) return false;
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
    basalt::log::info("basalt serve", "looped read%s: %lld tokens, %d passes, %zu chunks of at most %lld, %zu pieces each, "
                         "%zu in flight, cards busy %s ms, %.0f ms", p1 ? " (commit_p1)" : "", (long long) (b0 - a0), P, nc, (long long) chunk, plan.size(),
                      F, busy_ms.c_str(),
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

void Engine::release_kept_own() {
    // a read claims its slot before it can lend a kept region, so the reclaim is ordered against the claim: swap the
    // regions out under the claim's lock - a read that claims after this finds them gone and lends fresh ones - then
    // give them back off the lock, where the device sync and the free run.
    struct Freed { void* ptr; int dev; const basalt::core::ExpertCache* cache; };
    std::vector<Freed> freed;
    if (!reading_claims.reclaim_if_no_read([&] {
            for (PfPart& p : pf_parts) {
                if (p.own == nullptr) continue;
                freed.push_back({p.own, p.dev, p.cache});
                p.own = nullptr;
                p.own_bytes = 0;
                p.own_now = false;
                p.first_now = -1;   // laid out again at the next loan
            }
        })) return;
    for (const Freed& f : freed) {
        const basalt::core::OnDevice on(f.dev);
        (void) cudaDeviceSynchronize();
        (void) cudaFree(f.ptr);
        repro_prompt_note(f.cache, 0);
    }
}

bool PromptRead::finish(const std::vector<uint32_t>& hist, std::string& e, bool release_own) {
    // A stopped or failed read returns without Run::finish()'s stream syncs, and the loan return overwrites its
    // buffers from the legacy stream, which does not wait for non-blocking streams: drain first.  A completed
    // single-card read has synchronised its streams, so it keeps the async return's overlap.
    const bool complete = rt_.loan_part_complete_;
    if (!rt_.loan_part_complete_ || !rt_.stages.empty() || rt_.pf_parts.size() > 1) {
        for (PfPart& p : rt_.pf_parts) {
            if (p.lent.empty()) continue;
            // a -1 part is CUDA0, whose number startup captured: the thread may sit on a stage's device
            const basalt::core::OnDevice on(p.dev >= 0 ? p.dev : rt_.home_dev());
            // an ordinary split read's drain is steady-state traffic and stays quiet; an unfinished read's is
            // named - the line is the witness that the device was drained before the loan went back
            if (!rt_.loan_part_complete_)
                basalt::log::info("basalt batch", "draining the device before a stopped or failed read's loan goes back");
            const cudaError_t s = cudaDeviceSynchronize();
            if (s != cudaSuccess) {
                e = std::string("the read's own work, before the loan return: ") + cudaGetErrorString(s);
                return false;
            }
        }
    }
    static const bool loan_timing = basalt::core::exp_flag("loan_timing", 0) != 0;
    size_t lent_n = 0;
    for (const PfPart& p : rt_.pf_parts) lent_n += p.lent.size();
    if (lent_n > 0) rt_.res_audit(complete ? "pre-refill" : "pre-refill-stopped");
    const auto rt0 = std::chrono::steady_clock::now();
    if (!(rt_.pf_parts.size() == 1 && rt_.begin_loan_return(rt_.pf_parts[0], hist)) && !refill(e)) return false;
    if (loan_timing && lent_n > 0)
        basalt::log::info("basalt batch", "loan timing: %zu lent slots back in %.1f ms", lent_n,
                          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rt0).count());
    rt_.loan_part_complete_ = false;
    // a read's own memory goes back: the elastic KV prices its ceiling on the free VRAM, so between requests it must not hold any
    if (release_own && !rt_.keep_own_)
        for (PfPart& p : rt_.pf_parts) free_own(p);
    if (lent_n > 0) rt_.res_audit(complete ? "post-read" : "post-stopped-read");
    return true;
}

}  // namespace basalt::models::qwen4exp::serve

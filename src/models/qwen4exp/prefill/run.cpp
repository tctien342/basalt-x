#include "run.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/kernels/cvec.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/model/beside.hpp"
#include "basalt/models/qwen4exp/kernels/tp_allreduce.hpp"
#include <algorithm>
#include <optional>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace basalt::prefill {
using namespace detail;

bool Prefill::run_impl(const int64_t* tokens, int64_t n, int64_t pos0, std::string& err) {
    err.clear();
    Run run(*this, tokens, n, pos0, err);
    bool ok = false;
    // Early return or exception skips Run::finish(); Chunk has already unwound and joined the
    // issuer thread while Run's OnDevice guard is still active. Abort any shared TP PLE wait before
    // Run::~Run() blocks on ple_next, then drain all prefill streams so callers can safely refill
    // borrowed cache slots, preserving the first error.
    struct FailDrain {
        Run& run;
        bool& ok;
        ~FailDrain() noexcept {
            run.beside_release.reset();   // (on a beside worker: the lock again, before anything below)
            if (ok) return;
            if (run.m.tp_ple != nullptr) {
                try {
                    run.m.tp_ple->abort();
                } catch (...) {}
            }
            auto drain = [&](cudaStream_t stream) noexcept {
                const cudaError_t st = cudaStreamSynchronize(stream);
                if (st != cudaSuccess) {
                    try {
                        if (run.err.empty()) run.err = std::string("prefill: ") + cudaGetErrorString(st);
                    } catch (...) {}
                    (void) cudaGetLastError();
                }
            };
            drain(run.m.cs);
            if (run.m.copy != nullptr) drain(run.m.copy);
            if (run.m.history_copy != nullptr) drain(run.m.history_copy);
            run.m.history_busy = false;
            if (run.m.cpu_s != nullptr) drain(run.m.cpu_s);
            if (run.m.dq_s != nullptr) drain(run.m.dq_s);
            if (const cudaError_t last = cudaGetLastError(); last != cudaSuccess) {
                try {
                    if (run.err.empty()) run.err = std::string("prefill: ") + cudaGetErrorString(last);
                } catch (...) {}
            }
        }
    } fail_drain{run, ok};
    ok = run.execute();
    return ok;
}

bool Prefill::Run::execute() {
    // The direct successor's future lives on the Prefill object. Intermediate
    // stages therefore do not drain the complete remaining GPU chain here.
    s.n_head = g.n_head; s.n_head_kv = g.n_head_kv; s.head_dim = g.head_dim; s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    if (looped && !loop_check()) return false;
    if (multi() && !multi_check()) return false;
    if (xl_on && !xl_begin()) return false;
    owner.rows_in_place_ = false;
    if (m.tp_sync != nullptr && basalt::kernels::tp_sync_timed_out(*m.tp_sync)) {
        err = "tensor mode: prefill link is aborted and must be recovered before reuse";
        return false;
    }
    // (a piece counts its tokens once per stage: at its pass-0 read of the stage's first layer)
    if (m.hist_on && !rows_in_place && (!looped || (lp.pass == 0 && lp.lb == owner.stage_lb_))) m.hist_tokens += n;   // a kept chunk's tokens counted in the run that kept it
    // the MMQ row table lives in the borrowed cache slots, which the refill after a prompt overwrites with experts:
    // write it again for every prompt (a layout is reused as long as the chunk and the slots are the same)
    if (m.ids_identity != nullptr) mmq::iota(m.ids_identity, m.T * K, m.cs);
    // The PLE rows of a chunk are read from the model file on the host (an SSD read per missed row): the chunk
    // after this one is read on a thread while the GPU runs this one, into the other of two buffers.  The rows
    // depend only on the tokens (the two before a position name its n-grams), so this is the same data.
    // cuBLAS's PLE products load a kernel on their first launch at a new row count: the sub-batch sizes this prompt reaches
    // that the start did not warm (a chunk's short last sub-batch) are warmed here, on this thread: a warm-up running
    // beside the prompt path's own launches can stall the driver's submission path
    if (ple_batch) {
        const int64_t hd = basalt::kernels::ple_hc_dim();
        const int64_t sb_max = (int64_t) (m.region_bytes / ((uint64_t) (3 * hd + N + 4) * 4 + (uint64_t) N * 2 + 4096));
        for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
            const int64_t cl = chunk_len(c0), sb = std::min(cl, sb_max);
            for (const int64_t rows : {sb, cl % sb})
                if (rows > 0 && rows != 4096 && rows != 16384 && rows != 32768) basalt::prefill::Gemm::warm_ple_products(rows);
        }
    }
    // a chunk read beside the windows (model/beside.hpp) lets them run while its layers do (the drafter rows take the lock
    // again), or keeps the lock and gives way between its layers (Chunk::execute)
    if (basalt::model::beside_turn_ms() <= 0) beside_release.emplace();
    for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
        // The drain names an error at the boundary it was first seen at, and fails the read on it; a clean drain
        // proves nothing on its own - a queued kernel may not have faulted yet.
        if (!core::cuda_drain_error("an error was first seen between the prompt read's chunks")) {
            err = "prefill: a CUDA error was pending between chunks";
            return false;
        }
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        Chunk chunk(*this, c0);
        if (!chunk.execute()) return false;
        const int flow = chunk.finish();
        if (flow < 0) return false;
        if (flow > 0) break;
    }
    return finish();
}

bool Prefill::Run::finish() {
    // Do not drain the successor here. This is the overlap: an intermediate
    // stage can return while later GPUs are still processing the previous chunk.
    if (multi()) {
        finish_multi();   // each sequence's own history
    } else {
        ss.ple_prev[0] = prev[0];
        ss.ple_prev[1] = prev[1];
    }
    if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
        err = std::string("prefill: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (m.tp_sync != nullptr && basalt::kernels::tp_sync_timed_out(*m.tp_sync)) {
        err = "tensor mode: an all-reduce between the cards timed out in this prompt; the link resets before the next one";
        return false;
    }
    // an expert copy that failed on the copy stream surfaces here, not in the next request
    if (const cudaError_t cst = cudaStreamSynchronize(m.copy); cst != cudaSuccess) {
        err = std::string("prefill: expert copy stream: ") + cudaGetErrorString(cst);
        return false;
    }
    if (!m.sync_history_copy(err)) return false;
    // The drains run at the top of a chunk or layer: after the last layer's work, nothing else would.
    if (!core::cuda_drain_error("an error was first seen after the prompt read's last layer")) {
        err = "prefill: a CUDA error was pending after the last layer";
        return false;
    }
    static const bool tp_check = basalt::core::exp_flag("qsa_two_pass_check", 0) != 0 &&
                                 basalt::core::exp_flag("qsa_select_3x", 0) == 0;
    if (tp_check) log_two_pass_counts(m.cs);
    owner.stats_.ms_total += ms_since(t_start);
    return true;
}

// How many repeated runs the read computes (the slot's, SessionState::runs); 0: every layer, where something else reads or changes one
// that would be left out (the gain alone makes it nothing then), or the stage begins in one.  Chats read together run every layer; the
// undrafted sequences of a decision pass all ask for the bound session's count.
int Prefill::Run::runs_computed() const {
    static const bool on = basalt::core::exp_flag("skip_runs", 1) != 0;
    const int runs = m.ss->runs;
    if (!on || runs <= 0 || runs >= g.runs_made || g.run_first < 2 || looped || (multi() && !owner.undrafted_) || m.tp_sync != nullptr || g.left_out(LB, runs) || ss.kv_disk != nullptr || ss.adapter >= 0) return 0;
    for (int64_t l = g.run_first + g.run_len * runs - 1; l < g.run_first + g.run_len * g.runs_made; ++l)
        if (basalt::kernels::cvec().covers(l) || (owner.drafter_taps() != nullptr && std::find(owner.df_layers_.begin(), owner.df_layers_.end(), (int) l) != owner.df_layers_.end())) return 0;
    return runs;
}

bool Prefill::Run::Chunk::execute() {
    core::progress_at("reading the prompt (batched): preparing the chunk from token", p0);
    ++owner.stats_.chunks;
    if (!inputs()) return false;
    if (!start_stream()) return false;
    m.ahead_layer[0] = m.ahead_layer[1] = m.guess_layer = -1;
    auto turn = Clock::now();
    for (int64_t l = LB; l < LE; ++l) {
        if (g.left_out(l, run.kept)) { ++(core::is_qsa_layer(g, l) ? qsa_index : gdn_index); continue; }
        // As at the chunk boundaries, and without it a one-chunk read's layers have no bounded interval - the
        // chunk loop's drain ran before any of them.
        if (!core::cuda_drain_error("an error was first seen between the prompt read's layers")) {
            err = "prefill: a CUDA error was pending between layers";
            return false;
        }
        if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
        if (overlaps && basalt::model::beside_alone().load(std::memory_order_acquire)) {   // the last reply has ended: from here as alone
            run.beside_release.reset();
            overlaps = false;
            ppc = peer_for_rows();
            basalt::log::info("basalt batch", "nothing decodes any more: the read goes on alone from layer %lld of a chunk of %lld tokens", (long long) l, (long long) T);
        }
        if (run.looped && !loop_before(l)) return false;
        if (!layer(l)) return false;
        if (basalt::model::beside_held() && basalt::model::beside_turn_ms() > 0 && l + 1 < LE && ms_since(turn) >= basalt::model::beside_turn_ms()) {
            basalt::model::beside_turn();
            turn = Clock::now();
        }
        if (c0 == 0) {   // this run's first chunk: c0 is the offset within it, pos0 the absolute one
            static const bool per_layer = [] {
                const char* v = std::getenv("BASALT_PREFILL_CHECKPOINT");
                return v != nullptr && std::string(v) == "layers";
            }();
            if ((per_layer || l == LB) && !basalt::model::beside_worker()) {   // (beside the windows a device sync would wait for theirs)
                char what[96];
                if (per_layer)
                    std::snprintf(what, sizeof what, "a prompt layer (layer %lld) of the first chunk", (long long) l);
                else
                    std::snprintf(what, sizeof what, "the first prompt layer's kernels");
                // the checkpoint logs the error under `what`; a sticky failure poisons the context, so end the
                // process - the server restarts it on the next request, as after any error exit
                if (!core::cuda_checkpoint(what)) core::end_engine(1);
            }
        }
    }
    return !run.looped || loop_end();
}

}  // namespace basalt::prefill

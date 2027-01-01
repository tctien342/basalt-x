#include "experts.hpp"
#include "miss_split.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/prefill/moe_fp4.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/q2_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>
#include <future>

namespace basalt::prefill {
using namespace detail;

void Prefill::Run::Chunk::Experts::Group::cpu_select() {
    if ((cpu_maybe || owner.decision_exact()) && m.link_cost > 0) {
        split_misses_by_cost();
    } else if (cpu_maybe) {
        // Experts outside the VRAM cache with a host copy and few rows go to the CPU, fewest rows first, up to the
        // share at which the CPU and the GPU's streaming end together.  "Outside" is the cache's own table, not
        // the residency of this read: the slots a read lends, and which lent experts keep a RAM copy, follow its
        // loan (its chunk, the K/V mode's staging), and the CPU rounds an expert differently from the GPU.
        std::vector<std::pair<int32_t, int32_t>> cand;   // (rows, expert)
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            const int32_t c = m.cnt[(size_t) e];
            if (c == 0 || (m.cache && m.slot_of(l, e) >= 0) || (!on_peer.empty() && on_peer[(size_t) e]) ||
                (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)))
                continue;
            ++n_stream;
            int fd = -1;
            uint64_t fo = 0;
            if (c <= basalt::kernels::cpu::MAXT && (m.src->pinned(l, e) || !m.src->file_extent(l, e, fd, fo)))
                cand.emplace_back(c, e);
        }
        std::sort(cand.begin(), cand.end());
        const size_t take = std::min(cand.size(), (size_t) std::llround(m.cpu_share_now * (double) n_stream));
        if (take > 0) {
            on_cpu.assign((size_t) m.g->n_expert, 0);
            for (size_t i = 0; i < take; ++i) {
                on_cpu[(size_t) cand[i].second] = 1;
                rows_cpu += cand[i].first;
            }
            n_cpu = (int64_t) take;
            rows_local -= rows_cpu;
        }
    }
}

// --prefill-link-cost: the experts no card holds, divided between the CPU, this card's link and the second card's
// (miss_split.hpp).  An expert the next-layer guess already copied is no miss; one in the cache's table whose slot this read
// lent is streamed, never the CPU's, for the reason above.
void Prefill::Run::Chunk::Experts::Group::split_misses_by_cost() {
    const bool peer_link = ppc && ppc->peer && pre_mmq && use_mmq;
    const int32_t E = (int32_t) m.g->n_expert;
    std::vector<MissedExpert> misses;
    for (int32_t e = 0; e < E; ++e) {
        const int32_t c = m.cnt[(size_t) e];
        if (c == 0 || (!on_peer.empty() && on_peer[(size_t) e]) || (m.host_res && m.host_res[m.at(l, e)] >= 0) ||
            (m.ring_peer && m.ring_peer->exclusive() && m.ring_peer->has(l, e)) ||
            copied_ahead(e))
            continue;
        int fd = -1;
        uint64_t fo = 0;
        const bool pinned = m.src->pinned(l, e), lent = m.cache && m.slot_of(l, e) >= 0;
        const uint8_t* const copy = copy_of(e);
        const bool linked = copy != nullptr && chunk.link_takes(l, copy);   // (else the links bring the pack's expert)
        misses.push_back({c, e, cpu_maybe && (copy != nullptr || (!lent && (pinned || !m.src->file_extent(l, e, fd, fo)))), pinned || linked, copy != nullptr,
                          linked ? (double) owner.copies_->fmt(l).bytes / (double) lay.blob_size(l, e) : 1.0});
    }
    n_stream = (int64_t) misses.size();
    const MissSplit s = split_misses(std::move(misses), m.link_cost, peer_link, peer_link ? ppc->cap_rows - rows_peer : 0);
    for (int32_t e : s.peer) {
        on_peer[(size_t) e] = 1;
        rows_peer += m.cnt[(size_t) e];
        rows_local -= m.cnt[(size_t) e];
    }
    if (s.cpu.empty()) return;
    on_cpu.assign((size_t) E, 0);
    for (int32_t e : s.cpu) {
        on_cpu[(size_t) e] = 1;
        rows_cpu += m.cnt[(size_t) e];
    }
    n_cpu = (int64_t) s.cpu.size();
    rows_local -= rows_cpu;
}

bool Prefill::Run::Chunk::Experts::Group::cpu_start() {
    // unweighted rows land in Dm's row order, so the combine weights them like any other row
    if (rows_cpu > 0) {
        if (!m.cpu_s && cudaStreamCreateWithFlags(&m.cpu_s, cudaStreamNonBlocking) != cudaSuccess) {
            err = "prefill: cannot create the CPU experts' stream";
            return false;
        }
        const size_t want = (size_t) rows_cpu * N;
        if (m.cpu_rows_n < want) {
            // The routing sync has already retired the previous layer's upload.
            core::progress_at("reading the prompt (batched): the CPU share's rows, page-locked at layer", l, p0);
            if (m.cpu_rows) cudaFreeHost(m.cpu_rows);
            m.cpu_rows = nullptr;
            m.cpu_rows_n = 0;
            const size_t cap = want * 2;   // headroom: few reallocations
            if (cudaHostAlloc((void**) &m.cpu_rows, cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
                err = "prefill: cannot allocate the CPU experts' rows";
                return false;
            }
            m.cpu_rows_n = cap;
            core::progress_at("reading the prompt (batched): layer", l, p0);
        }
        const int64_t r0c = T * K - rows_cpu;
        m.cpu_inputs.group((size_t) T, src_h + r0c, (size_t) rows_cpu);
        const size_t inputs = m.cpu_inputs.tokens.size();
        const basalt::kernels::cpu::NativeFmt& cf = lay.fmt[(size_t) l];
        namespace kc = basalt::kernels::cpu;
        // the pack's activations, and those of the Q2_0 kernels where a job reads a copy
        const bool q2 = kc::q2_native_kernels(cf.gu_type);
        bool copy = false, own = false;
        for (int32_t e = 0; e < m.g->n_expert; ++e)
            if (on_cpu[(size_t) e]) (copy_of(e) != nullptr ? copy : own) = true;
        const bool act_q2 = copy || q2, act_own = own && !q2;
        if (act_q2 && m.cpu_actq.size() < inputs) m.cpu_actq.resize(inputs);
        const size_t act_stride = kc::native_act_stride();   // an EXL3 layer's activation is its floats
        if (act_own && m.cpu_nact.size() < inputs * act_stride) m.cpu_nact.resize(inputs * act_stride);
        // the jobs are built here: the source's blob() is not for two threads at once
        m.cpu_jobs.clear();
        const bool per_exp = lay.has_per_expert(l);
        auto per_fmts = std::make_shared<std::vector<kc::NativeFmt>>();
        if (per_exp) per_fmts->reserve((size_t) m.g->n_expert);
        for (int32_t e = 0; e < m.g->n_expert; ++e) {
            if (!on_cpu[(size_t) e]) continue;
            kc::ExpertJobMulti j;
            const uint8_t* const cp = copy_of(e);
            j.blob = cp != nullptr ? cp : m.src->blob(l, e);
            if (j.blob == nullptr) { err = "prefill: expert source has no blob"; return false; }
            if (cp != nullptr) {
                j.fmt = &owner.copies_->fmt(l);
            } else if (per_exp) {
                kc::NativeFmt ef;
                std::string ferr;
                if (!kc::native_fmt(lay.gu_type(l, e), lay.d_type(l, e), cf.n_embd, cf.n_ff, ef, ferr,
                                    cf.swiglu_limit, lay.up_type(l, e))) {
                    err = "prefill: " + ferr;
                    return false;
                }
                per_fmts->push_back(ef);
                j.fmt = &per_fmts->back();
            }
            for (int32_t r0 = 0; r0 < m.cnt[(size_t) e]; r0 += kc::MAXT) {   // a job holds at most MAXT rows
                j.nt = std::min(m.cnt[(size_t) e] - r0, kc::MAXT);
                for (int r = 0; r < j.nt; ++r) {
                    const int64_t pr = (int64_t) m.off[(size_t) e] + r0 + r;
                    const size_t slot = (size_t) m.cpu_inputs.slot[(size_t) src_h[(size_t) pr]];
                    if (q2 || cp != nullptr) j.act[r] = &m.cpu_actq[slot];
                    else j.nact[r] = m.cpu_nact.data() + slot * act_stride;
                    j.out[r] = m.cpu_rows + (size_t) (pr - r0c) * N;
                }
                m.cpu_jobs.push_back(j);
            }
        }
        if (copy_cpu_inputs(m.cpu_rows, m.mixed, (size_t) N, m.cpu_inputs.tokens, m.cpu_s) != cudaSuccess) {
            cudaStreamSynchronize(m.cpu_s);
            err = "prefill: cannot submit CPU expert inputs";
            return false;
        }
        cpu_fut = std::async(std::launch::async, [&m = m, &cf, act_q2, act_own, inputs, &owner = owner, act_stride, per_fmts]() -> bool {
            const core::OnDevice od(m.device);
            if (cudaStreamSynchronize(m.cpu_s) != cudaSuccess) return false;
            // Each input may feed several jobs. Finish all quantization before any job writes back to cpu_rows.
            for (size_t i = 0; i < inputs; ++i) {
                const float* x = m.cpu_rows + i * N;
                if (act_q2) kc::act_quant_any(x, (int) N, m.cpu_actq[i]);
                if (act_own) kc::native_quant_act(cf, x, m.cpu_nact.data() + i * act_stride);
            }
            // rows laid out over two nodes (--cpu-node-share) run as a start/finish pair: only that takes each node's rows from
            // a list of their own, so a thread computes the rows its node holds first
            kc::ExpertPool& pool = *owner.cpu_pool_;
            const int n = (int) m.cpu_jobs.size(), most = kc::ExpertPool::kMaxSplitMulti;
            if (pool.groups() <= 0) pool.run_split_multi_native(cf, m.cpu_jobs.data(), n);
            for (int j = 0; pool.groups() > 0 && j < n; j += most)
                if (pool.start_split_multi_native(cf, m.cpu_jobs.data() + j, std::min(most, n - j))) pool.finish_split_multi_native();
            return true;
        });
    }
    return true;
}

}  // namespace basalt::prefill

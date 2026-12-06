#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

void MtpDrafter::kv_restore(int64_t upto) {
    const OnDevice on_device(device_);
    if (st_.kv_mode != 2 || upto <= 0) return;
    // the ring's blocks below `upto`, from the host copy: a checkpoint resume may have left later cells in them
    const basalt::kernels::QsaShapes s = shapes_of(*g_);
    const int64_t b1 = (upto + s.page_size - 1) / s.page_size, b0 = std::max<int64_t>(0, b1 - st_.n_slots);
    auto restore = [&](int64_t r0, int64_t r1) {
        if (r1 > r0) basalt::kernels::kv_ring_restore(qsa_attn_pools(st_), st_.host, qsa_kv_format(st_), r0, r1, st_.n_slots, s, cs_);
    };
    if (n_stores_ > 0) {
        // batch stores: every sequence appends to the one host copy, so it holds the main sequence's cells only where
        // no other sequence wrote since.  The ring keeps the main sequence's blocks it holds (swapped in from its
        // store); only those a later block took the page of, or it never held, come from the host copy
        std::string e;
        if (!use_main(e)) { basalt::log::error("basalt mtp", "%s", e.c_str()); return; }
        const int64_t hi = store_hi_[(size_t) cur_], bh = hi > 0 ? (hi - 1) / s.page_size : -1;   // its last block
        restore(b0, std::min(b1, bh - st_.n_slots + 1));
        restore(std::max(b0, bh + 1), b1);
    } else {
        restore(b0, b1);
    }
    cudaStreamSynchronize(cs_);
}

bool MtpDrafter::prefill(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err) {
    if (!use_main(err)) return false;
    return prefill_cur(R_rows, next_tokens, n, cell0, err);
}

bool MtpDrafter::prefill_cur(const float* R_rows, const int32_t* next_tokens, int64_t n, int64_t cell0, std::string& err) {
    const OnDevice on_device(device_);
    note_cells(cell0, cell0 + n);
    const Clock::time_point t0 = Clock::now();
    const int64_t HCN = g_->hc * g_->n_embd;
    // cells the window can never reach again need no K/V; the prompt is the main sequence's, so a batch slot's
    // catch-up rows (at its own position, which can be far below the prompt's) are never cut
    const int64_t first_needed = cur_ == n_stores_ && window_ > 0 && prompt_len_ > 0 ? prompt_len_ - window_ - 64 : 0;
    // Every group's token / step / position records are uploaded at once; each group is then device copies and a
    // graph on the one stream, with a single sync at the end.
    const int64_t NHp = g_->n_head, per_row = 1 + 4 + NHp;
    if (n > 0) {
        if (pf_cap_ < n * per_row) {
            if (pf_dev_) cudaFree(pf_dev_);
            pf_dev_ = nullptr;
            pf_cap_ = 0;
            if (cudaMalloc((void**) &pf_dev_, (size_t) (n * per_row) * sizeof(int32_t)) != cudaSuccess) {
                err = "mtp prefill: the input records do not fit";
                return false;
            }
            pf_cap_ = n * per_row;
        }
        std::vector<int32_t> rec((size_t) (n * per_row));
        int32_t* tk = rec.data();
        int32_t* stp = tk + n;
        int32_t* ps = stp + 4 * n;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t cell = cell0 + i;
            tk[i] = next_tokens[i];
            stp[i * 4 + 0] = (int32_t) cell;
            stp[i * 4 + 1] = (int32_t) (cell + 1);
            stp[i * 4 + 2] = (int32_t) ((cell + 1) / 4);
            stp[i * 4 + 3] = (int32_t) (cell + 1);
            for (int64_t h = 0; h < NHp; ++h) ps[i * NHp + h] = (int32_t) cell + rope_off();
        }
        if (cudaMemcpyAsync(pf_dev_, rec.data(), rec.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs_) != cudaSuccess) {
            err = "mtp prefill: the input records upload failed";
            return false;
        }
        const int32_t* d_tk = pf_dev_;
        const int32_t* d_stp = d_tk + n;
        const int32_t* d_ps = d_stp + 4 * n;
        if (!prefill_batches(R_rows, n, cell0, first_needed, kMtpCatchRows, d_tk, d_stp, d_ps, err)) return false;
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        // ---- DIAGNOSTIC GATE (throwaway, not shipped): --exp mtp_prefill_check=1.  Once per process, at the first main-sequence
        // prompt of >= 300 rows: the K/V the normal prefill wrote vs the same 300 rows through 8-row batches, and through the
        // 64-row rule from portable pinned host memory.  Compares the device K/V arrays only (not the host mirror).
        static bool checked = false;
        if (!checked && n >= 300 && cur_ == n_stores_ && cell0 + 300 > first_needed &&
            basalt::core::exp_flag("mtp_prefill_check", 0) != 0) {
            checked = true;
            KvArr lay[4];
            const int na = kv_layout(lay);
            const int64_t ps = shapes_of(*g_).page_size;
            const int64_t pg = std::min<int64_t>(st_.kv_mode == 2 ? st_.n_slots : st_.n_pages, (cell0 + 300 + ps - 1) / ps);
            std::vector<uint8_t> s0, s1, s2;
            auto snap = [&](std::vector<uint8_t>& out) {   // the pages [0, pg) of every array
                size_t off = 0;
                for (int i = 0; i < na; ++i) off += (size_t) pg * lay[i].page_bytes;
                out.resize(off);
                off = 0;
                for (int i = 0; i < na; ++i) {
                    if (cudaMemcpyAsync(out.data() + off, lay[i].p, (size_t) pg * lay[i].page_bytes, cudaMemcpyDeviceToHost, cs_) != cudaSuccess) return false;
                    off += (size_t) pg * lay[i].page_bytes;
                }
                return cudaStreamSynchronize(cs_) == cudaSuccess;
            };
            auto diff = [&](const std::vector<uint8_t>& x) {
                for (size_t i = 0; i < x.size(); ++i) if (x[i] != s0[i]) return std::string("DIFFER (first byte ") + std::to_string(i) + ")";
                return std::string("identical");
            };
            std::string e2, r8 = "not run", rh = "not run";
            float* host = nullptr;
            const bool ok0 = na > 0 && (st_.kv_mode == 0 || st_.kv_mode == 2) && snap(s0);
            if (ok0 && prefill_batches(R_rows, 300, cell0, first_needed, basalt::kernels::kVerifySegMaxT, d_tk, d_stp, d_ps, e2) &&
                cudaStreamSynchronize(cs_) == cudaSuccess && snap(s1)) r8 = diff(s1);
            if (ok0 && cudaHostAlloc((void**) &host, (size_t) 300 * HCN * sizeof(float), cudaHostAllocPortable) == cudaSuccess) {
                if (cudaMemcpy(host, R_rows, (size_t) 300 * HCN * sizeof(float), cudaMemcpyDefault) == cudaSuccess &&
                    prefill_batches(host, 300, cell0, first_needed, kMtpCatchRows, d_tk, d_stp, d_ps, e2) &&
                    cudaStreamSynchronize(cs_) == cudaSuccess && snap(s2)) rh = diff(s2);
                cudaFreeHost(host);
            }
            basalt::log::info("basalt mtp", "prefill check: 300 rows, 8-row batches %s, pinned host rows %s (%zu bytes compared)",
                              r8.c_str(), rh.c_str(), s0.size());
        }
        ms_prefill += ms_since(t0);
        return true;
    }
    ms_prefill += ms_since(t0);
    return true;
}

// The batches of rows [0, n) of `R_rows` (cells from cell0): full batches of `big` rows while that many remain, the rest in
// batches of at most kVerifySegMaxT, so only the graph shapes T in 1..8 and `big` are ever captured.  A batch starts on a
// multiple of 8 and (every full one) of `big`, so it never straddles the end of a kRelayRows block.  `d_*`: the rows'
// token / step / position records on the device.  Enqueues on cs_; the caller synchronizes.
bool MtpDrafter::prefill_batches(const float* R_rows, int64_t n, int64_t cell0, int64_t first_needed, int64_t big,
                                 const int32_t* d_tk, const int32_t* d_stp, const int32_t* d_ps, std::string& err) {
    const int64_t HCN = g_->hc * g_->n_embd, NHp = g_->n_head;
    int64_t blk0 = -1;   // the first row of the block in `relay_` (rows on another GPU come over in blocks)
    for (int64_t c = 0, T64; c < n; c += T64) {
        T64 = n - c >= big ? big : std::min<int64_t>(basalt::kernels::kVerifySegMaxT, n - c);
        const int T = (int) T64;
        if (cell0 + c + T <= first_needed) continue;
        const float* rows = R_rows + (size_t) c * HCN;
        if (relay_ != nullptr && R_rows != own_R_ && R_rows != relay_) {
            if (blk0 < 0 || c + T > blk0 + kRelayRows) {
                blk0 = c;
                const int64_t nb = std::min<int64_t>(kRelayRows, n - c);
                if (cudaMemcpyAsync(relay_, R_rows + (size_t) c * HCN, (size_t) nb * HCN * sizeof(float),
                                    cudaMemcpyDefault, cs_) != cudaSuccess) {   // (another GPU's, or pinned host rows)
                    err = "mtp prefill: relaying the rows failed";
                    return false;
                }
            }
            rows = relay_ + (size_t) (c - blk0) * HCN;
        }
        if (!capture_prefill_dev(T, err)) return false;
        if (cudaMemcpyAsync(tok_, d_tk + c, (size_t) T * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
            cudaMemcpyAsync(step_, d_stp + c * 4, (size_t) T * 16, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
            cudaMemcpyAsync(pos_, d_ps + c * NHp, (size_t) (T * NHp) * 4, cudaMemcpyDeviceToDevice, cs_) != cudaSuccess ||
            cudaMemcpyAsync(Rin_, rows, (size_t) T * HCN * sizeof(float), cudaMemcpyDefault, cs_) != cudaSuccess ||
            cudaGraphLaunch(prefill_dev_exec_[T], cs_) != cudaSuccess) {
            err = std::string("mtp prefill: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    return true;
}


}

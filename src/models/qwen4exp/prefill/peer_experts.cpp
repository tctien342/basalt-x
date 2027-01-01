#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/moe_fused.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/core/q2_experts.hpp"
#include "basalt/log.hpp"
#include <algorithm>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::Experts::Group::peer_experts() {
    peer_now = use_mmq && !order_peer.empty();
    if (!peer_now) return true;
    PeerPrefill& P = *ppc;
    std::vector<PeerShare::Expert> ex;
    const size_t n = order_peer.size();
    // groups of up to MMQ_GROUP experts and at most G rows, each one launch
    size_t g0 = 0;
    int64_t gr = 0;
    for (size_t j = 0; j < n; ++j) {
        const int32_t e = order_peer[j];
        const int64_t c = m.cnt[(size_t) e];
        PeerShare::Expert x;
        const uint8_t* const cp = copy_of(e);
        x.second = cp != nullptr;
        x.on_peer = !x.second && P.peer->has(l, e);
        x.blob = x.second ? cp : x.on_peer ? P.peer->slot_ptr(l, e) : m.src->blob(l, e);   // (else pinned RAM: split_misses_by_cost)
        if (x.blob == nullptr) { err = "prefill: expert source has no blob"; return false; }
        x.tok = src_h + m.off[(size_t) e];
        if (peer_reduce) x.pair = m.ids_host.data() + m.off[(size_t) e];
        x.n = (int) c;
        if (!pair_h.empty()) x.pair = pair_h.data() + m.off[(size_t) e];
        x.group = j == 0 || j - g0 == (size_t) MMQ_GROUP || gr + c > P.G || x.second != ex.back().second;
        if (x.group) {
            g0 = j;
            gr = 0;
        }
        gr += c;
        ex.push_back(x);
    }
    // a group's blobs out of the peer's slots, or of pinned RAM over its link, into the MMQ layout of a group buffer (peer_down_at)
    const size_t down_at = peer_down_at(mmq_plan());
    const auto layer = [&](const basalt::kernels::cpu::NativeFmt& f, int gt, int ut, int dt, size_t gub, size_t gb, size_t ub, size_t db) {
        PeerShare::Layer L;
        L.gu_type = gt;
        L.d_type = dt;
        L.up_type = ut;
        L.up_at = gb;
        L.gu_stride = gub;
        L.down_off = down_at;
        L.d_stride = db;
        L.tiling = owner.decision_exact();
        const bool native = lay.native;
        const size_t up_off = f.up_off, down_off = f.down_off, tail = f.tail, bytes = f.bytes;
        L.stage = [=](const std::vector<std::pair<const uint8_t*, bool>>& blobs, uint8_t* grp, void* stream) {
            uint8_t* grp_d = grp + down_at;
            for (size_t q = 0; q < blobs.size(); ++q) {
                const uint8_t* bd = blobs[q].first;
                if (!blobs[q].second) {
                    const auto up = [&](void* dst, const uint8_t* src, size_t n) {
                        (void) cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, (cudaStream_t) stream);   // (the caller reads the last error)
                    };
                    up(grp + q * gub, bd, gb);
                    up(grp + q * gub + gb, bd + up_off, ub);
                    up(grp_d + q * db, bd + down_off, db);
                    if (tail) up(grp_scales(grp_d) + 4 * q, bd + bytes - tail, tail);
                } else if (native)
                    mmq::gather_native(bd, bd + up_off, gb, bd + down_off, db, grp + q * gub, grp_d + q * db, stream,
                                       tail ? bd + bytes - tail : nullptr, grp_scales(grp_d) + 4 * q, ub);
                else
                    mmq::gather_q2(bd, grp + q * gub, grp_d + q * db, stream);
            }
            cudaMemsetAsync(grp + blobs.size() * gub, 0, MMQ_TAIL, (cudaStream_t) stream);
            cudaMemsetAsync(grp_d + blobs.size() * db, 0, MMQ_TAIL, (cudaStream_t) stream);
        };
        L.act = [native, tail, down_at, form = experts.scale_form()](const float* gu, float* h, const PeerShare::Launch& lv, void* stream) {
            const float* sc = native && tail ? grp_scales((uint8_t*) lv.stage + down_at) + 4 * lv.q0 : nullptr;
            mmq::swiglu(gu, h, lv.rows, FF, !native, stream, sc, lv.bounds, lv.n, form);
        };
        return L;
    };
    const PeerShare::Layer L = layer(lay.fmt[(size_t) l], mmq_gt, mmq_ut, mmq_dt, mmq_gub, mmq_gb, mmq_ub, mmq_db);
    PeerShare::Layer copy;   // the experts from Q2_0 copies
    if (ex.back().second) {
        const auto& f = owner.copies_->fmt(l);
        copy = layer(f, f.gu_type, f.up_type, f.d_type, mmq::gu_slot_bytes(f.gu_type, f.up_type, FF, N), mmq::matrix_bytes(f.gu_type, FF, N),
                     mmq::matrix_bytes(f.up_type, FF, N), mmq::matrix_bytes(f.d_type, N, FF));
    }
    // more rows than tokens: they come back as one weighted sum a token, in the first rows of their block (combine.cpp)
    PeerShare::Reduce sums;
    sums.w_main = m.w;
    sums.w_count = T * K;
    sums.acc_dst = m.Dm + (size_t) rows_local * N;
    if (!P.share->run(L, m.mixed32(T, m.cs), (int) T, ex, sums.acc_dst, m.cs, err, peer_reduce || !pair_h.empty() ? &sums : nullptr, ex.back().second ? &copy : nullptr)) return false;
    owner.stats_.expert_rows_peer += rows_peer;
    if (sums.active && !pair_h.empty()) {
        experts.sum0 = rows_local;
        experts.sum1 = rows_local + rows_peer;
    } else if (sums.active) {
        peer_acc = sums.acc_dst;
        peer_lo = (int32_t) rows_local;
        peer_hi = (int32_t) (rows_local + rows_peer);
    }
    return true;
}

}  // namespace basalt::prefill

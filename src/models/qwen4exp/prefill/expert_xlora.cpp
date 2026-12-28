#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/kernels/xlora.hpp"
#include <algorithm>
#include <string>

namespace basalt::prefill {
using namespace detail;

static_assert(xlpf::kGroup == MMQ_GROUP, "xlpf::Slices holds one MMQ group");

// Routed-expert LoRA of a prompt run (xlora_prefill.hpp).  Called when the slot's adapter has expert modules (`xl_on`): the tables of this
// card, the adapter the mask names (one at a time, as the decode windows), the scratch.  The run's chunks are capped (run.hpp), so every
// chunk takes the staged MMQ walk; a stage that cannot is refused here, never run without the adapter.
bool Prefill::Run::xl_begin() {
    if (looped) { err = "prefill: a routed-expert adapter cannot run on a looped piece"; return false; }
    if (owner.next_ != nullptr || owner.hand_in_ != nullptr || owner.rows_in_place_) {
        err = "prefill: a routed-expert adapter cannot run on a layer-split prefill";
        return false;
    }
    if (multi() && n > tcap) { err = "prefill: a routed-expert adapter: the sequences' rows do not fit one chunk"; return false; }
    XlPf& x = m.xl;
    try {
        if (!basalt::kernels::lora_xl_args(m.device, x.t)) { err = "prefill: no expert adapter is registered on CUDA" + std::to_string(m.device); return false; }
    } catch (const std::exception& e) { err = std::string("prefill: expert adapter tables: ") + e.what(); return false; }
    int hits = 0;
    x.tab = -1;
    for (int i = 0; i < x.t.n_tab; ++i)
        if (owner.lora_ & x.t.mask[i]) { x.tab = i; ++hits; }
    if (hits != 1) { err = hits ? "prefill: one routed-expert adapter at a time" : "prefill: the slot's expert adapter has no table on this card"; return false; }
    const auto& t = x.t;
    if (t.H != N || t.I != FF || t.n_expert != g.n_expert || t.rank <= 0 || t.rank % 16 != 0 || t.rank > 256 || t.xtab_host[x.tab] == nullptr) {
        err = "prefill: the expert adapter's geometry (H " + std::to_string(t.H) + ", I " + std::to_string(t.I) + ", E " + std::to_string(t.n_expert) +
              ", rank " + std::to_string(t.rank) + ") does not fit the model's";
        return false;
    }
    const size_t sb = (size_t) xlpf::kGroup * basalt::kernels::xl_slice_bytes(t.rank, (int) N, (int) FF);
    const size_t xqb = (size_t) tcap * (size_t) (N / 32) * 36;
    if (x.slices_cap < sb) {
        if (x.slices) cudaFree(x.slices);
        x.slices = nullptr;
        x.slices_cap = 0;
        if (cudaMalloc((void**) &x.slices, sb) != cudaSuccess) { (void) cudaGetLastError(); err = "prefill: no memory for the expert adapter's slices"; return false; }
        x.slices_cap = sb;
    }
    if (x.xq_cap < xqb) {
        if (x.xq) cudaFree(x.xq);
        x.xq = nullptr;
        x.xq_cap = 0;
        if (cudaMalloc(&x.xq, xqb) != cudaSuccess) { (void) cudaGetLastError(); err = "prefill: no memory for the expert adapter's activations"; return false; }
        x.xq_cap = xqb;
    }
    return true;
}

// this layer: the experts are on the MMQ group path of this card with no CPU / peer share, then the chunk's token rows as q8_1
bool Prefill::Run::Chunk::Experts::Group::xl_layer() {
    if (!use_mmq || fp4_l || mx8_l || !lay.native || stream_all || ppc != nullptr || rows_cpu > 0 || lay.has_per_expert(l)) {
        err = "prefill: layer " + std::to_string(l) + ": its experts cannot take the routed-expert adapter (no MMQ group path on this card)";
        return false;
    }
    XlPf& x = m.xl;
    if (!xlpf::quantize_tokens(m.mixed32(T, m.cs), x.xq, (int) T, (int) N, m.cs)) { err = "prefill: cannot launch the expert adapter's activation quantizer"; return false; }
    return true;
}

// after the group's gate/up products, before the SwiGLU: the group's slices from the host store (one PCIe read per expert and layer), then
// gate/up += delta on the rows of each expert that has a slice
bool Prefill::Run::Chunk::Experts::Group::xl_gu(size_t j0, int ngx, int64_t r0, int64_t nr, const float* scales) {
    XlPf& x = m.xl;
    const uint64_t* host = x.t.xtab_host[x.tab];
    const size_t sb = basalt::kernels::xl_slice_bytes(x.t.rank, (int) N, (int) FF);
    xl_sl = xlpf::Slices{};
    xl_sl.n = ngx;
    xl_sl.scales = scales;
    for (int q = 0; q < ngx; ++q) {
        xl_sl.rel[q] = m.bounds_host[j0 + (size_t) q] - (int32_t) r0;
        const uint64_t h = host[(size_t) l * (size_t) m.g->n_expert + (size_t) order[j0 + (size_t) q]];
        if (h == 0) continue;
        if (cudaMemcpyAsync(x.slices + (size_t) q * sb, (const void*) h, sb, cudaMemcpyHostToDevice, m.cs) != cudaSuccess) {
            err = "prefill: cannot copy the expert adapter's slices";
            return false;
        }
        xl_sl.slice[q] = x.slices + (size_t) q * sb;
    }
    xl_sl.rel[ngx] = (int) nr;
    const int wbit = __builtin_ctz(x.t.mask[x.tab]);
    const float w_gu = owner.lora_w_.w[(size_t) wbit] == 0.0f ? 0.0f : owner.lora_w_.w[(size_t) wbit];
    if (!xlpf::gu(xl_sl, x.xq, m.src_dev + r0, m.GU + r0 * 2 * FF, nr, x.t.s_gu[x.tab] * w_gu, (int) N, (int) FF, x.t.rank, m.cs)) {
        err = "prefill: cannot launch the expert adapter's gate/up";
        return false;
    }
    return true;
}

// after the group's down product: Dm rows += the down delta on the f32 SwiGLU rows (the same slices)
bool Prefill::Run::Chunk::Experts::Group::xl_dn(int64_t r0, int64_t nr) {
    XlPf& x = m.xl;
    const int wbit = __builtin_ctz(x.t.mask[x.tab]);
    const float w_dn = owner.lora_w_.w[(size_t) wbit] == 0.0f ? 0.0f : owner.lora_w_.w[(size_t) wbit];
    if (!xlpf::dn(xl_sl, m.H + r0 * FF, m.Dm + r0 * N, nr, x.t.s_dn[x.tab] * w_dn, (int) N, (int) FF, x.t.rank, m.cs)) {
        err = "prefill: cannot launch the expert adapter's down";
        return false;
    }
    return true;
}

}  // namespace basalt::prefill

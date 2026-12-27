#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"

namespace basalt::prefill {
using namespace detail;

// y (T rows) += the slot's LoRA modules of the current layer (one slot per chunk: its mask for every row); a decision's run takes
// the row kernels at any T (the window kernels of a chunk of 64 rows or fewer sum in another order)
bool Prefill::Run::Chunk::lora(int kind, const void* x, const float* x2, int input, float* y, int ldy) {
    if (owner.lora_ == 0 || m.lora_scr == nullptr) return true;
    try {
        basalt::kernels::lora_apply(kind, cur_layer, x, x2, input, y, (int) T, nullptr, owner.lora_, m.lora_scr, m.cs, owner.decision_moe_, ldy, nullptr, owner.lora_w_.w.data());
    } catch (const std::exception& e) { err = "prefill: " + std::string(e.what()); return false; }
    return true;
}

// the same onto BF16 rows y (the prompt path's projection outputs)
bool Prefill::Run::Chunk::lora16(int kind, const void* x, const float* x2, int input, uint16_t* y) {
    if (owner.lora_ == 0 || m.lora_scr == nullptr) return true;
    try {
        basalt::kernels::lora_apply_bf16(kind, cur_layer, x, x2, input, y, (int) T, nullptr, owner.lora_, m.lora_scr, m.cs, owner.decision_moe_, owner.lora_w_.w.data());
    } catch (const std::exception& e) { err = "prefill: " + std::string(e.what()); return false; }
    return true;
}

// whether the slot has an adapter with a module of `kind` in the current layer: the product's input rows are then kept
bool Prefill::Run::Chunk::lora_on(int kind) const {
    if (owner.lora_ == 0 || m.lora_scr == nullptr) return false;
    return (owner.lora_ & basalt::kernels::lora_kind_mask(&kind, 1, cur_layer, cur_layer + 1)) != 0;
}

// a piece of the session's running state at a tap (Prefill::StateTap)
bool Prefill::Run::Chunk::tap_out(uint8_t* to, const void* from, size_t bytes) {
    if (cudaMemcpyAsync(to, from, bytes, cudaMemcpyDeviceToHost, m.cs) == cudaSuccess) return true;
    err = std::string("prefill: a checkpoint inside the read: ") + cudaGetErrorString(cudaGetLastError());
    return false;
}

bool Prefill::Run::Chunk::gdn(const core::LayerView& v) {
    // ======================= GDN =======================
    const core::WeightRef *wqkv = need(v, "attn_qkv.weight", err), *wg = need(v, "attn_gate.weight", err),
                          *wo = need(v, "ssm_out.weight", err), *wa = need(v, "ssm_alpha.weight", err),
                          *wb = need(v, "ssm_beta.weight", err), *wc = need(v, "ssm_conv1d.weight", err),
                          *wnm = need(v, "ssm_norm.weight", err), *wdt = need(v, "ssm_dt.bias", err),
                          *wsa = need(v, "ssm_a", err);
    if (!wqkv || !wg || !wo || !wa || !wb || !wc || !wnm || !wdt || !wsa) return false;
    float* state = ss.gdn_state + (size_t) (gdn_index - ss.gdn_ord0) * gdn_floats;
    float* conv = state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    // qkv and z leave the product as BF16 rows (the int8 tensor cores' or, for native Q6_K blocks, the FP16 product's)
    if (!dense_proj(m.gemm, g.native_dense, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}},
                    err, i8::Epilogue::StoreBF16))
        return false;
    using basalt::models::qwen4exp::Proj;
    const int64_t l = v.layer();
    if (!lora16(lora::kGdnQkv, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.qkv) ||
        !lora16(lora::kGdnZ, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.z))
        return false;
    adapt(l, {{Proj::Qkv, m.qkv, C}, {Proj::Z, m.z, ZV}}, m.mixed_h);
    if (wa->i8 == nullptr && wb->i8 == nullptr && wa->kind == core::WeightKind::Bf16InF32 &&
        wb->kind == core::WeightKind::Bf16InF32 && wa->data && wb->data) {
        // alpha and beta over the same rows: one launch reads them once
        const Gemm::BF16Seg segs[2] = {{(const uint16_t*) wa->data, m.ab, wa->ne1 > 0 ? wa->ne1 : 1, 2 * HV},
                                       {(const uint16_t*) wb->data, m.ab + HV, wb->ne1 > 0 ? wb->ne1 : 1, 2 * HV}};
        m.gemm.bf16_multi(m.mixed_bf, segs, 2, T, wa->ne0);
    } else {
        if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
        if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    }
    // in_proj_a / in_proj_b adapters: onto the alpha | beta rows before the gates' softplus / sigmoid read them
    if (!lora(lora::kGdnA, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.ab, 2 * (int) HV) ||
        !lora(lora::kGdnB, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.ab + HV, 2 * (int) HV))
        return false;
    adapt(l, {{Proj::Alpha, m.ab, 2 * HV}, {Proj::Beta, m.ab + HV, 2 * HV}}, m.mixed_h, true);
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    // the recurrence over the chunk's rows, its state copied out at each tap
    const auto recur = [&](uint16_t* yh, int8_t* plane, float* scales) {
        return by_taps([&](int64_t r, int64_t k, const Prefill::StateTap* tap) {
            gdn_recurrence_bf16(state, conv, m.qkv + r * C, (const float*) wc->data, m.gate + r * HV, m.beta + r * HV, m.z + r * ZV,
                                (const float*) wnm->data, EPS, m.gdn_work, m.y + r * ZV, k, m.cs, act, nullptr, nullptr,
                                nullptr, nullptr, (int) HV, plane != nullptr ? plane + r * K : nullptr,
                                scales != nullptr ? scales + r : nullptr,
                                yh != nullptr ? yh + r * ZV : nullptr);
            return tap == nullptr || tap_out(tap->gdn + (size_t) gdn_index * gdn_floats * 4, state, (size_t) gdn_floats * 4);
        });
    };
    if (!g.native_dense && !lora_on(lora::kGdnOut)) {
        // the norm writes ssm_out's int8 activations into the bound plane; under TP each token's scale is the full
        // row's (both ranks' heads), and the product's FP32 partial goes to the all-reduce
        void* plane = m.gemm.i8_plane();
        basalt::kernels::GdnRowAmaxHook hook;
        if (m.tp_sync != nullptr) {
            hook.buf = m.tp_amax;
            hook.rank = m.tp_sync->rank;
            hook.user = (void*) m.tp_sync;
            hook.exchange = tp_amax_exchange;
            basalt::kernels::gdn_row_amax_hook(&hook);
        }
        const bool ran = recur(adapted(l, Proj::Out) ? m.yn : nullptr, (int8_t*) plane, i8::plane_scales(plane, T, K));
        if (m.tp_sync != nullptr) basalt::kernels::gdn_row_amax_hook(nullptr);
        if (!ran) return false;
        if (!defer_output(wo) && !dense_proj(m.gemm, false, v, nullptr, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi()))
            return false;
    } else {
        // native GGUF blocks, or an adapter on ssm_out (it reads the rows): the norm writes the FP16 rows of the product
        if (!recur(m.yn, nullptr, nullptr)) return false;
        if (!dense_proj(m.gemm, g.native_dense, v, m.yn, T, {{"ssm_out.weight", wo, out_rows()}}, err, out_epi()))
            return false;
        if (!lora16(lora::kGdnOut, m.yn, nullptr, basalt::kernels::kLoraInF16, m.bo)) return false;
    }
    adapt(l, {{Proj::Out, m.bo, N}}, m.yn);
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill

#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/prefill/i8_gemm.hpp"

namespace basalt::prefill {
using namespace detail;

// y (T rows) += the slot's LoRA modules of the current layer (one slot per chunk: its mask for every row)
bool Prefill::Run::Chunk::lora(int kind, const void* x, const float* x2, int input, float* y) {
    if (owner.lora_ == 0 || m.lora_scr == nullptr) return true;
    try {
        basalt::kernels::lora_apply(kind, cur_layer, x, x2, input, y, (int) T, nullptr, owner.lora_, m.lora_scr, m.cs);
    } catch (const std::exception& e) { err = "prefill: " + std::string(e.what()); return false; }
    return true;
}

// the same onto BF16 rows y (the prompt path's projection outputs)
bool Prefill::Run::Chunk::lora16(int kind, const void* x, const float* x2, int input, uint16_t* y) {
    if (owner.lora_ == 0 || m.lora_scr == nullptr) return true;
    try {
        basalt::kernels::lora_apply_bf16(kind, cur_layer, x, x2, input, y, (int) T, nullptr, owner.lora_, m.lora_scr, m.cs);
    } catch (const std::exception& e) { err = "prefill: " + std::string(e.what()); return false; }
    return true;
}

// whether the slot has an adapter with a module of `kind` in the current layer: the product's input rows are then kept
bool Prefill::Run::Chunk::lora_on(int kind) const {
    if (owner.lora_ == 0 || m.lora_scr == nullptr) return false;
    return (owner.lora_ & basalt::kernels::lora_kind_mask(&kind, 1, cur_layer, cur_layer + 1)) != 0;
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
    // qkv and z leave the product as BF16 rows (the int8 tensor cores' or, for native GGUF blocks, the FP16 product's)
    if (!i8_proj(m.gemm, v, m.mixed_h, T, {{"attn_qkv.weight", wqkv, m.qkv}, {"attn_gate.weight", wg, m.z}}, err,
                 i8::Epilogue::StoreBF16))
        return false;
    if (!lora16(lora::kGdnQkv, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.qkv) ||
        !lora16(lora::kGdnZ, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.z))
        return false;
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
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    const basalt::kernels::GdnGate act = g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid;
    const int64_t K = HV * g.ssm_state_size;
    if (wo->i8 != nullptr && !lora_on(lora::kGdnOut)) {
        // the norm writes ssm_out's int8 activations into the bound plane
        void* plane = m.gemm.i8_plane();
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, nullptr, nullptr, (int) HV, (int8_t*) plane,
                            i8::plane_scales(plane, T, K));
        const Gemm::I8Out o{wo->i8, wo->i8_scales, wo->ne1, m.bo, 0};
        m.gemm.i8_multi(nullptr, 1, T, K, &o, 1, i8::Epilogue::StoreBF16);
    } else if (wo->i8 != nullptr || wo->native_data != nullptr) {
        // native GGUF blocks, or an adapter on ssm_out (it reads the rows): the norm's BF16 rows as the FP16 rows of the product
        gdn_recurrence_bf16(state, conv, m.qkv, (const float*) wc->data, m.gate, m.beta, m.z, (const float*) wnm->data, EPS,
                            m.gdn_work, m.y, T, m.cs, act, nullptr, nullptr, m.yn, nullptr, (int) HV, nullptr, nullptr);
        bf16_to_f16(m.yn, m.yn, T * K, m.cs);
        if (wo->i8 != nullptr) {
            const Gemm::I8Out o{wo->i8, wo->i8_scales, wo->ne1, m.bo, 0};
            m.gemm.i8_multi(m.yn, 1, T, K, &o, 1, i8::Epilogue::StoreBF16);
        } else {
            m.gemm.native_bf16(m.yn, wo->native_type, wo->native_data, m.bo, T, wo->ne1, K);
        }
        if (!lora16(lora::kGdnOut, m.yn, nullptr, basalt::kernels::kLoraInF16, m.bo)) return false;
    } else {
        err = "prefill: " + v.name("ssm_out.weight") + " has neither an int8 copy (the pack's dense_i8 section) nor native GGUF blocks";
        return false;
    }
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill

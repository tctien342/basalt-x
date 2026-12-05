#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"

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
    if (!native_proj(m.gemm, wqkv, m.mixed_h, m.qkv, T, v.name("attn_qkv.weight"), err)) return false;
    if (!native_proj(m.gemm, wg, m.mixed_h, m.z, T, v.name("attn_gate.weight"), err)) return false;
    if (!lora(lora::kGdnQkv, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.qkv) ||
        !lora(lora::kGdnZ, m.mixed_h, nullptr, basalt::kernels::kLoraInF16, m.z))
        return false;
    if (!bf16_proj(m.gemm, wa, m.mixed_bf, m.ab, T, v.name("ssm_alpha.weight"), err, 2 * HV)) return false;
    if (!bf16_proj(m.gemm, wb, m.mixed_bf, m.ab + HV, T, v.name("ssm_beta.weight"), err, 2 * HV)) return false;
    gdn_gates(m.ab, (const float*) wdt->data, (const float*) wsa->data, m.gate, m.beta, T, m.cs, (int) HV);
    gdn_conv(conv, m.qkv, (const float*) wc->data, m.hbuf, T, m.cs, (int) HV);
    // the conv input is dead after the conv: the recurrence's scratch
    gdn_recurrence(state, m.hbuf, m.gate, m.beta, m.z, (const float*) wnm->data, EPS, m.qkv, m.y, m.y_h, T, m.cs,
                   g.gdn_gate_silu ? basalt::kernels::GdnGate::Silu : basalt::kernels::GdnGate::Sigmoid, nullptr, nullptr, nullptr, (int) HV);
    if (!native_proj(m.gemm, wo, m.y_h, m.bo, T, v.name("ssm_out.weight"), err)) return false;
    if (!lora(lora::kGdnOut, m.y_h, nullptr, basalt::kernels::kLoraInF16, m.bo)) return false;
    ++gdn_index;
    return true;
}

}  // namespace basalt::prefill

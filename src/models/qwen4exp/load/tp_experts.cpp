// src/models/qwen4exp/load/tp_experts.cpp - see tp_experts.hpp.
#include "tp_experts.hpp"

#include "basalt/models/qwen4exp/decode/expert_ff_slice.hpp"

#include <cstring>
#include <vector>

namespace basalt::models::qwen4exp {

using basalt::kernels::cpu::ExpertLayout;
using basalt::kernels::cpu::NativeFmt;

namespace {

constexpr int kNvfp4 = 40;   // the ggml type id of NVFP4 blobs

// whether `layer` of `full` is a whole NVFP4 ff-512 layer that cuts into halves
bool halvable(const ExpertLayout& full, int64_t layer, std::string& err) {
    if (!full.native || layer < 0 || (size_t) layer >= full.fmt.size() || (size_t) layer >= full.bytes.size()) {
        err = "tp experts: layer " + std::to_string(layer) + " is not in the layout";
        return false;
    }
    const NativeFmt& f = full.fmt[(size_t) layer];
    if (f.gu_type != kNvfp4 || f.up_type != kNvfp4 || f.d_type != kNvfp4) {
        err = "tp experts: layer " + std::to_string(layer) + " is not NVFP4";
        return false;
    }
    if (f.n_ff != 512 || !core::expert_ff_sliceable((int) f.n_embd, (int) f.n_ff)) {
        err = "tp experts: layer " + std::to_string(layer) + " has ff " + std::to_string(f.n_ff) + " (512 expected)";
        return false;
    }
    if (full.bytes[(size_t) layer] != core::expert_tail_offset((int) f.n_embd, (int) f.n_ff) + 16) {
        err = "tp experts: layer " + std::to_string(layer) + " blob size does not match its NVFP4 geometry";
        return false;
    }
    return true;
}

}  // namespace

ExpertLayout tp_expert_layout(const ExpertLayout& full, int64_t lb, int64_t le, std::string& err) {
    ExpertLayout out;
    if (lb < 0 || le > full.n_layers || lb >= le) {
        err = "tp experts: layers [" + std::to_string(lb) + ", " + std::to_string(le) + ") are not inside the layout's " +
              std::to_string(full.n_layers);
        return out;
    }
    for (int64_t l = lb; l < le; ++l)
        if (!halvable(full, l, err)) return out;
    out = full;
    for (int64_t l = lb; l < le; ++l) {
        const NativeFmt& f = full.fmt[(size_t) l];
        NativeFmt h;
        if (!basalt::kernels::cpu::native_fmt(f.gu_type, f.d_type, f.n_embd, f.n_ff / 2, h, err, f.swiglu_limit, f.up_type)) {
            out = ExpertLayout();
            return out;
        }
        h.gate_softcap = f.gate_softcap;
        h.up_softcap = f.up_softcap;
        h.gelu = f.gelu;
        out.fmt[(size_t) l] = h;
        out.bytes[(size_t) l] = h.bytes;
    }
    uint64_t at = 0;
    out.max_blob = 0;
    for (int64_t l = 0; l < out.n_layers; ++l) {
        out.offset[(size_t) l] = at;
        at += out.bytes[(size_t) l] * (uint64_t) out.n_expert;
        if (out.bytes[(size_t) l] > out.max_blob) out.max_blob = out.bytes[(size_t) l];
    }
    out.total = at;
    return out;
}

bool tp_half_blob(const ExpertLayout& full, int64_t layer, int half, const uint8_t* src, uint8_t* dst, std::string& err) {
    if (!halvable(full, layer, err)) return false;
    if (half != 0 && half != 1) {
        err = "tp experts: half " + std::to_string(half) + " is not 0 or 1";
        return false;
    }
    const NativeFmt& f = full.fmt[(size_t) layer];
    // expert_ff_slice writes the 144-padded blob (128 zero bytes past the tail); the layout's blobs end at the tail
    thread_local std::vector<uint8_t> padded;
    padded.resize(core::expert_ff_slice_bytes((int) f.n_embd, (int) f.n_ff));
    if (!core::expert_ff_slice(src, (int) f.n_embd, (int) f.n_ff, half, padded.data())) {
        err = "tp experts: layer " + std::to_string(layer) + " does not slice";
        return false;
    }
    std::memcpy(dst, padded.data(), (size_t) (core::expert_tail_offset((int) f.n_embd, (int) f.n_ff / 2) + 16));
    return true;
}

bool tp_fill_half_blobs(const ExpertLayout& full, const uint8_t* src_layer, int64_t layer, int half, uint8_t* dst, std::string& err) {
    if (!halvable(full, layer, err)) return false;
    const NativeFmt& f = full.fmt[(size_t) layer];
    const size_t whole = (size_t) full.bytes[(size_t) layer], part = core::expert_tail_offset((int) f.n_embd, (int) f.n_ff / 2) + 16;
    for (int64_t e = 0; e < full.n_expert; ++e)
        if (!tp_half_blob(full, layer, half, src_layer + (size_t) e * whole, dst + (size_t) e * part, err)) return false;
    return true;
}

}  // namespace basalt::models::qwen4exp

// include/basalt/models/qwen4exp/kernels/rope_scaling.hpp - Flash-Next's one rope scaling for the process.
//
// The scaling itself (types, constants, validity) is shared: basalt/kernels/rope_scaling.hpp.  Flash-Next reaches it
// two ways from one config:
//
//   - the TABLE path (the default decode path, the indexer's pooled key) never changes its kernels:
//     scaling is baked into the cos/sin contents by `build_rope_table`, which the parity test checks
//     bit-exactly against a float64 reference;
//   - the ANALYTIC paths (the native rope, the native indexer, prefill) get the resolved constants
//     as kernel arguments.
//
// **PROCESS CONSTANTS, SET ONCE BEFORE CAPTURE.**  A CUDA graph bakes kernel ARGUMENTS at capture
// time, so the scaling must be fixed before `session_init` captures the layers - which is exactly
// the constraint the per-token values already respect by living in device memory (`st.pos_dev`).
// `rope_scaling_set()` is called once from the engine's startup, after CLI and GGUF defaults meet,
// before any graph exists.
#pragma once

#include "basalt/kernels/rope_scaling.hpp"

namespace basalt::kernels {

/// The process's one rope configuration.  Set it ONCE at startup, after the CLI and the model file
/// have agreed on the values and BEFORE `session_init` (which builds the rope table and captures the
/// graphs); read it at table build time and when launching the analytic kernels.  Plain storage, no
/// atomics: one writer on the startup thread, every reader after it.
void rope_scaling_set(const RopeScaling& scaling);
const RopeScaling& rope_scaling();

// ---- ROPE CONTEXT PROFILES (`--exp rope_context_profiles=1|2`): several scalings in one process and one window ----------
//
// Profile 0 is the model's native RoPE. With =1 profile 1 is the run's resolved scaling; with =2 profiles 1 and 2 are YaRN x2
// and x4 over 262144 cells. A row's profile rides in the rotary position word every rope kernel already reads per row (`h_pos_`,
// `pos_k`, `pos_q`, `pos_i`, the indexer's `rope_pos`): bit 30 is profile 1, bit 29 profile 2, none profile 0. So no graph, no
// staging array and no kernel grid changes with it: the graphs bake every set of constants and each row picks its own.
//
// INVARIANT: every position a word carries stays below bit 29 (kRopePositionMask). A position is a cell plus an offset into
// the image position table, at most kMropeSlots + 1 ranges of the context (mrope.hpp) of at most 1,048,576 cells and a few
// spare: under 2^24. The fused kernels take offsets as differences of words, which is right only while no sum carries into
// a profile bit. rope_profiles_test holds the bound.
inline constexpr int32_t kRopeProfile1 = 1 << 30;
inline constexpr int32_t kRopeProfile2 = 1 << 29;
inline constexpr int32_t kRopePositionMask = kRopeProfile2 - 1;
ROPE_SCALING_HD inline int32_t rope_word(int32_t pos, int profile) {
    return pos | (profile == 1 ? kRopeProfile1 : profile == 2 ? kRopeProfile2 : 0);
}
ROPE_SCALING_HD inline int32_t rope_word_pos(int32_t word) { return word & kRopePositionMask; }
ROPE_SCALING_HD inline int rope_word_profile(int32_t word) {
    return (word & kRopeProfile1) ? 1 : (word & kRopeProfile2) ? 2 : 0;
}

/// A bare scaling converts to a one-scaling set (eager prompt path, which already knows its profile).
struct RopeProfiles {
    const RopeScaling* base;
    const RopeScaling* alt = nullptr;
    const RopeScaling* stretch = nullptr;
    RopeProfiles(const RopeScaling& b, const RopeScaling* a = nullptr, const RopeScaling* s = nullptr)
        : base(&b), alt(a), stretch(s) {}
    bool mixed() const { return alt != nullptr; }
};

/// Constants by value (a graph kernel argument). Each row picks its own and decodes its position.
struct RopeKernelPair {
    RopeKernelArgs a0, a1, a2;
    int mixed = 0;   ///< count of alternative scalings
    ROPE_SCALING_HD const RopeKernelArgs& pick(int32_t& word) const {
        if (!mixed) return a0;
        if (mixed == 1) {
            const bool alt = (word & kRopeProfile1) != 0;
            word &= kRopeProfile1 - 1;  // preserve the legacy mode's position range
            return alt ? a1 : a0;
        }
        const int profile = rope_word_profile(word);
        word = rope_word_pos(word);
        return profile == 2 ? a2 : profile == 1 ? a1 : a0;
    }
};
inline RopeKernelPair rope_kernel_pair(const RopeProfiles& p, int n_rot) {
    RopeKernelPair k;
    k.a0 = p.base->kernel_args(n_rot);
    if (p.alt != nullptr) {
        k.a1 = p.alt->kernel_args(n_rot);
        k.mixed = 1;
    }
    if (p.stretch != nullptr) {
        k.a2 = p.stretch->kernel_args(n_rot);
        k.mixed = 2;
    }
    return k;
}
/// Each scaling must be valid and share one frequency base (the kernels share `theta_scale`).
inline const char* rope_scaling_invalid(const RopeProfiles& p) {
    if (const char* why = rope_scaling_invalid(*p.base)) return why;
    if (p.stretch != nullptr && p.alt == nullptr) return "missing rope profile 1";
    const RopeScaling* alternatives[] = {p.alt, p.stretch};
    for (const RopeScaling* sc : alternatives) {
        if (sc == nullptr) continue;
        if (const char* why = rope_scaling_invalid(*sc)) return why;
        if (sc->freq_base != p.base->freq_base) return "rope profiles must share one frequency base";
    }
    return nullptr;
}

inline constexpr int64_t kRopeProfileOrigCells = 262144;
inline RopeScaling rope_profile_yarn(double freq_base, int factor) {
    RopeScaling sc;
    sc.type = RopeScalingType::YaRN;
    sc.freq_base = freq_base;
    sc.orig_ctx = kRopeProfileOrigCells;
    sc.factor = factor;
    sc.ext_factor = 1;
    return sc;
}

/// Startup only, after `rope_scaling_set` and before any graph exists. In mode 1 the run's scaling is profile 1;
/// in mode 2 profile 0 takes all max_context cells, 1 is YaRN x2 and 2 is YaRN x4.
void rope_profiles_enable(int mode, int64_t max_context);
int rope_profile_count();
const RopeProfiles& rope_profiles();
const RopeScaling& rope_scaling(int profile);
/// Zero without profiles (no extra cap), or for an unavailable profile.
int64_t rope_profile_context(int profile);

}  // namespace basalt::kernels

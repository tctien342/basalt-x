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

// ---- ROPE CONTEXT PROFILES (`--exp rope_context_profiles=1`): two scalings in one process and one window --------------
//
// Profile 0 is the model's native RoPE (identity: freq_scale 1, no correction, mscale 1), profile 1 is the run's resolved
// scaling (`--rope-scaling yarn --rope-scale 2 --yarn-orig-ctx 262144`).  A row's profile rides in BIT 30 of the rotary
// position word every rope kernel already reads per row (`h_pos_`, `pos_k`, `pos_q`, `pos_i`, the indexer's `rope_pos`), so
// no graph, no staging array and no kernel grid changes with it: the graphs bake BOTH sets of constants and each row picks
// its own.  Rows of profile 0 carry a word without the bit, which is exactly what they carried before.
inline constexpr int32_t kRopeProfileBit = 1 << 30;
ROPE_SCALING_HD inline int32_t rope_word(int32_t pos, int profile) { return profile != 0 ? (pos | kRopeProfileBit) : pos; }
ROPE_SCALING_HD inline int32_t rope_word_pos(int32_t word) { return word & (kRopeProfileBit - 1); }
ROPE_SCALING_HD inline int rope_word_profile(int32_t word) { return (word & kRopeProfileBit) != 0 ? 1 : 0; }

/// The scalings the analytic kernels of this process take: `base` for every row, `alt` for the rows whose word carries
/// `kRopeProfileBit` (null without profiles: the kernels then run the one-scaling path unchanged).  A bare `RopeScaling`
/// converts to a one-scaling set, so a caller with its own scaling (the prompt path, which knows its sequence's profile)
/// passes it as before.
struct RopeProfiles {
    const RopeScaling* base;
    const RopeScaling* alt = nullptr;
    RopeProfiles(const RopeScaling& b, const RopeScaling* a = nullptr) : base(&b), alt(a) {}
    bool mixed() const { return alt != nullptr; }
};

/// Both sets of kernel constants by value (a kernel argument), and the one rule that picks a row's.
struct RopeKernelPair {
    RopeKernelArgs a0, a1;
    int mixed = 0;
    /// The constants of the row whose rotary word is `word`; with profiles also strips the profile bit from `word`.
    ROPE_SCALING_HD const RopeKernelArgs& pick(int32_t& word) const {
        if (!mixed) return a0;
        const bool alt = (word & kRopeProfileBit) != 0;
        word &= kRopeProfileBit - 1;
        return alt ? a1 : a0;
    }
};
inline RopeKernelPair rope_kernel_pair(const RopeProfiles& p, int n_rot) {
    RopeKernelPair k;
    k.a0 = p.base->kernel_args(n_rot);
    if (p.alt != nullptr) {
        k.a1 = p.alt->kernel_args(n_rot);
        k.mixed = 1;
    }
    return k;
}
/// The validity rule for a set: each scaling valid, and one frequency base (the kernels share `theta_scale`).
inline const char* rope_scaling_invalid(const RopeProfiles& p) {
    if (const char* why = rope_scaling_invalid(*p.base)) return why;
    if (p.alt == nullptr) return nullptr;
    if (const char* why = rope_scaling_invalid(*p.alt)) return why;
    return p.alt->freq_base == p.base->freq_base ? nullptr : "the two rope profiles must share one frequency base";
}

/// Turns profiles on: profile 1 is the scaling given to `rope_scaling_set`, profile 0 its identity at the same base.  Once,
/// at startup, after `rope_scaling_set` and before any graph exists.  Off (the default) `rope_profiles()` is the one
/// scaling and `rope_scaling(p)` ignores p, so the engine is what it was.
void rope_profiles_enable();
bool rope_profiles_on();
/// What the graphs bake (`base`, and `alt` with profiles).
const RopeProfiles& rope_profiles();
/// The scaling of one profile for the eager paths (prefill, the drafter's prompt K/V).
const RopeScaling& rope_scaling(int profile);
/// The positions a profile reaches (cells): profile 0 the trained context (`orig_ctx`), profile 1 that times the scale
/// (the resolved scaling's `orig_ctx * factor`).  0 without profiles: no cap of its own.
int64_t rope_profile_context(int profile);

}  // namespace basalt::kernels

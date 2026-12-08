#pragma once

#include "basalt/models/qwen4exp/kernels/rope_scaling.hpp"

namespace basalt::kernels {

// Pinned CUDA text-only IMRoPE: F32 rows, 64 rotated channels, equal text positions in all four
// IMRoPE sections. Each device position must be nonnegative. The position buffer remains live
// through graph replay. Supports head_dim 128/256 and exact x==out; partial overlap is rejected.
// Explicit stream required. No allocation or synchronization.
//
// The scaling (rope_scaling.hpp) rides in as the resolved process config: none reproduces the
// original contract exactly, linear/YaRN apply ggml's rope_yarn - the interpolation mix, the
// corr_dims ramp along the pairs, and the mscale magnitude correction folded into cos and sin.
// The struct's knobs are process constants, so kernel arguments baked at graph capture stay valid.
//
// With rope context profiles (`scaling.mixed()`, rope_scaling.hpp) a row whose position word carries `kRopeProfileBit`
// rotates by `scaling.alt`, every other row by `scaling.base`; the bit is stripped before the position is used.  A bare
// `RopeScaling` is the one-scaling set: positions are then read as they always were.
void native_rope_apply(const float* x, float* out, int rows, int head_dim,
                       int n_rot, const RopeProfiles& scaling, const int* positions, void* stream);
}

#pragma once
// include/basalt/models/qwen4exp/decode/expert_ff_slice.hpp - a routed expert's blob cut by ff rows: the half a card holds when two
// cards split the experts of a layer (host only).
//
// A blob (kernels/moe_ffn.hpp) is [gate | up | down] of NVFP4 blocks (64 values in 36 bytes), gate and up [ff][hidden] rows of
// hidden / 64 blocks, down [hidden][ff] rows of ff / 64 blocks, then the FP32 tail {s_gate, s_up, s_down, 0}, the whole padded to
// a multiple of 144 bytes.  Half h of the expert keeps ff rows [h * ff / 2, (h + 1) * ff / 2): the same rows of gate and up, and
// the same columns of every down row (whole blocks: ff / 2 is a multiple of 64).  It is a blob of width ff / 2 with the tail
// copied, so the decode tiles run on it unchanged and the two halves' down products add up to the whole expert's.
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace basalt::core {

constexpr size_t kExpertBlockBytes = 36;   // 64 NVFP4 values: four group scales, 32 code bytes

// moe::tail_offset and moe::blob_bytes, for host code that does not link the kernels
inline size_t expert_tail_offset(int hidden, int ff) {
    return (2 * (size_t) ff * (size_t) (hidden / 64) + (size_t) hidden * (size_t) (ff / 64)) * kExpertBlockBytes;
}
inline size_t expert_blob_bytes(int hidden, int ff) { return (expert_tail_offset(hidden, ff) + 16 + 143) / 144 * 144; }

// true when the expert's width cuts into two halves of whole blocks
inline bool expert_ff_sliceable(int hidden, int ff) { return hidden > 0 && hidden % 64 == 0 && ff > 0 && ff % 128 == 0; }

// the bytes of one half's blob
inline size_t expert_ff_slice_bytes(int hidden, int ff) { return expert_blob_bytes(hidden, ff / 2); }

// Half `half` (0 or 1) of the blob `full` of widths (hidden, ff) into dst (expert_ff_slice_bytes); false, nothing written, when the
// widths or the half are not sliceable.
inline bool expert_ff_slice(const uint8_t* full, int hidden, int ff, int half, uint8_t* dst) {
    if (!expert_ff_sliceable(hidden, ff) || (half != 0 && half != 1)) return false;
    const int fh = ff / 2;
    const size_t gu_row = (size_t) hidden / 64 * kExpertBlockBytes;   // a gate or up row
    const size_t d_row = (size_t) ff / 64 * kExpertBlockBytes;        // a down row of the whole expert
    const size_t d_half = (size_t) fh / 64 * kExpertBlockBytes;       // and of one half
    const size_t gu_bytes = (size_t) fh * gu_row;                     // a half's gate (or up) matrix
    std::memset(dst, 0, expert_ff_slice_bytes(hidden, ff));
    const size_t row0 = (size_t) half * (size_t) fh;
    std::memcpy(dst, full + row0 * gu_row, gu_bytes);                                         // gate rows
    std::memcpy(dst + gu_bytes, full + (size_t) ff * gu_row + row0 * gu_row, gu_bytes);       // up rows
    for (int r = 0; r < hidden; ++r)                                                          // down columns
        std::memcpy(dst + 2 * gu_bytes + (size_t) r * d_half, full + 2 * (size_t) ff * gu_row + (size_t) r * d_row + (size_t) half * d_half, d_half);
    std::memcpy(dst + expert_tail_offset(hidden, fh), full + expert_tail_offset(hidden, ff), 16);   // the tail
    return true;
}

}  // namespace basalt::core

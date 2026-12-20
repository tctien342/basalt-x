// include/basalt/models/qwen4exp/kernels/xlora.hpp - routed-expert LoRA (BSLTLORA kinds 14/15, `experts.gate_up_proj` /
// `experts.down_proj`): per-expert SLICES, applied by every tier to the routed entries it computes (REVISED 12-20: no CUDA0-central launch).
//
// A slice is one (adapter, layer, expert): the gate_up record then the down record of the v2 file (lora_file.hpp xrecord_bytes), contiguous
// (104,960 B for r 16, H 2048, I 512; a record the file lacks is zeros = no delta).  Record: A int8 [r][in] | A scales f16 [r][in/32] (Q8_0
// blocks of 32 inputs) | B int8 [out][r] | B scales f32 [out]; gu: in H, out 2I (gate rows then up rows); dn: in I, out H.
// The delta of an entry is  s * Bq Bd (Aq Ad v)  (f32 accumulation, fixed order, see xlora_dev.cuh); gu is applied to g, u BEFORE the SwiGLU
// (v = the tier's q8_1 row of the FFN input), dn to the f32 SwiGLU output h (dy = s_dn * delta, summed into the layer output by the combine as w * dy).
//
// Where the slices are (lora.cu, the pool): all slices of a registered expert adapter live in pinned MAPPED host RAM (portable, so the same
// address is valid on every GPU and the CPU); per computing GPU a device table `xtab[layer * n_expert + e]` of slice addresses (fixed
// address: captured graphs stay valid) points at a VRAM cache slot when the slice is cached, else at the host slice (zero-copy read).
// A table entry of 0 = the adapter has no slice there (no delta).  Tiers count flagged entries into `xhit` (mapped): the pool promotes the
// hottest slices at a round boundary.
#pragma once


#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__)
#define XL_HD __host__ __device__
#else
#define XL_HD
#endif

namespace basalt::kernels {

constexpr int kXloraMaxTables = 4;
/// Bytes of the gate_up record / the down record / a slice, for rank r, hidden H, expert width I (the lora_file.hpp xrecord_bytes formula).
XL_HD constexpr size_t xl_gu_bytes(int r, int H, int I) { return (size_t) r * H + (size_t) r * (H / 32) * 2 + (size_t) 2 * I * r + (size_t) 2 * I * 4; }
XL_HD constexpr size_t xl_dn_bytes(int r, int H, int I) { return (size_t) r * I + (size_t) r * (I / 32) * 2 + (size_t) H * r + (size_t) H * 4; }
XL_HD constexpr size_t xl_slice_bytes(int r, int H, int I) { return xl_gu_bytes(r, H, I) + xl_dn_bytes(r, H, I); }

/// One device's view of the expert adapters loaded in the pool (lora_xl_args): what the window's DmXl is built from.
struct XlTables {
    const uint64_t* xtab[kXloraMaxTables];        ///< device table [n_layers * n_expert] of slice addresses on THIS device (VRAM slot or mapped host; 0: none)
    const uint64_t* xtab_host[kXloraMaxTables];   ///< the same index, host memory: the slices' host addresses (the CPU tier)
    uint32_t mask[kXloraMaxTables];               ///< the adapter's bit (one bit)
    float s_gu[kXloraMaxTables], s_dn[kXloraMaxTables];
    int n_tab = 0;
    int rank = 0, H = 0, I = 0, n_expert = 0, n_layers = 0;
    uint32_t* xhit = nullptr;   ///< mapped [32][n_layers * n_expert]: a tier adds 1 at (ffs(mask) - 1) * n_layers * n_expert + layer * n_expert + e per flagged entry it computes
};

/// CPU twins of xlora_dev.cuh (fp32, same int8 weights): x = the entry's FFN input row (H f32), gate / up (I each) updated in place before the
/// SwiGLU; h = the f32 SwiGLU output (I), dy (H) written.
void xl_gu_entry_cpu(const uint8_t* slice, const float* x, float* gate, float* up, float s_gu, int H, int I, int r);
void xl_dy_entry_cpu(const uint8_t* slice, const float* h, float* dy, float s_dn, int H, int I, int r);

/// Test launchers of the device functions (one block of `threads` per entry; slices: device array of n slice addresses (device or mapped host);
/// xq: n rows of H/32 block_q8_1; z: n * r floats scratch).  For xlora_parity.
void xl_test_gu(const uint64_t* slices, const void* xq, float* gate, float* up, float s_gu, int H, int I, int r, float* z, int n, int threads, void* stream);
void xl_test_dy(const uint64_t* slices, const float* h, float* dy, float s_dn, int H, int I, int r, float* z, int n, int threads, void* stream);

}  // namespace basalt::kernels

// ---- SUPERSEDED (CUDA0-central launches of the first design; removed once the tiers compute their own entries):
namespace basalt::kernels {

struct XloraTable { const uint8_t* gu; const uint8_t* dn; float s_gu, s_dn; uint32_t mask; };   // one adapter's layer (device ptrs)
struct XloraArgs {
    XloraTable tab[kXloraMaxTables]; int n_tab;          // adapters with expert modules on this layer (pool pointers, fixed VA)
    int rank, H, I, n_expert;
    const int32_t* ids; const float* w; int n_tok, K;     // entry = t*K + j; ids -1 = pad (skip)
    const uint32_t* row_mask; const uint32_t* uniform;    // per-row masks (verify window) or one uniform mask (prefill): *uniform
    const float* x;                                       // FFN input rows [n_tok][H] f32
    float* dgu;   uint8_t* flag;                          // out of xlora_gu: [n_tok*K][2I] f32 delta, [n_tok*K] 1 = entry has a delta
    const float* hx;                                      // in to xlora_down: [n_tok*K][I] f32 h' written by the tiers
    float* out;                                           // xlora_down: out[t] += sum_j w[t*K+j] * dW_d h'   ([n_tok][H])
};
/// Both throw std::runtime_error on a launch error or unsupported geometry (H, I not multiples of 32, rank < 1).  `stream`: a cudaStream_t.
void xlora_gu(const XloraArgs&, void* stream);
void xlora_down(const XloraArgs&, void* stream);

}  // namespace basalt::kernels

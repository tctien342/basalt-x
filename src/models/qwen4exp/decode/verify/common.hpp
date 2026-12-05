#pragma once

#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/models/qwen4exp/lora_file.hpp"
#include "basalt/kernels/elementwise.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>

namespace basalt::core::verify_detail {

// The rows a window hands to the next stage (and the loop-back rows), per token [R hc*n][bo n] as fp16, then [inj hc] as fp32.
// Both ends call these, so the layout is one contract; fp16 halves the bytes on the link (inj is 16 bytes a token).
inline void hand_pack(float* out, const float* R, const float* bo, const float* inj, int64_t T, int64_t HC, int64_t N, cudaStream_t cs) {
    uint16_t* h = (uint16_t*) out;
    basalt::kernels::f32_to_f16_bulk(R, h, T * HC * N, cs);
    basalt::kernels::f32_to_f16_bulk(bo, h + (size_t) T * HC * N, T * N, cs);
    basalt::kernels::copy_from_mapped((float*) (h + (size_t) T * (HC + 1) * N), inj, T * HC, cs);
}
inline void hand_unpack(const float* in, float* R, float* bo, float* inj, int64_t T, int64_t HC, int64_t N, cudaStream_t cs) {
    const uint16_t* h = (const uint16_t*) in;
    basalt::kernels::f16_to_f32_bulk(h, R, T * HC * N, cs);
    basalt::kernels::f16_to_f32_bulk(h + (size_t) T * HC * N, bo, T * N, cs);
    basalt::kernels::copy_from_mapped(inj, (const float*) (h + (size_t) T * (HC + 1) * N), T * HC, cs);
}


constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

inline bool mapped(size_t bytes, void** h, void** d) {
    if (cudaHostAlloc(h, bytes, cudaHostAllocMapped | (peer_portable() ? cudaHostAllocPortable : 0)) != cudaSuccess) return false;   // multi-GPU: portable only with a peer - the peer card writes its rows into them
    std::memset(*h, 0, bytes);
    return cudaHostGetDevicePointer(d, *h, 0) == cudaSuccess;
}

inline basalt::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    basalt::kernels::QsaShapes s = basalt::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    s.idx_top_k = g.idx_top_k; s.idx_block = g.idx_block; s.n_rot = g.n_rot;
    return s;
}

inline const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

inline bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively";
        return false;
    }
    return true;
}

// The commit graph is two launches, its GDN part from 32 persistent blocks so it trickles beside the draft instead of
// filling the card
constexpr int kCommitBlocks = 32;
// the segment tables reach the device as int32 words (copy_i32_from_mapped): a row's words follow its struct's size
constexpr int64_t kSegRowWords = (int64_t) (sizeof(basalt::kernels::SegRow) / sizeof(int32_t));
constexpr int64_t kQsaSegWords = (int64_t) (sizeof(basalt::kernels::QsaSeg) / sizeof(int32_t));
static_assert(sizeof(basalt::kernels::SegRow) % sizeof(int32_t) == 0 && sizeof(basalt::kernels::QsaSeg) % sizeof(int32_t) == 0,
              "a segment table row is whole int32 words");
extern bool g_commit_async;
void note_fallback(const char* what, int a, int b);
// a batch window's GDN layers run the segmented split recurrence, where a one-row segment writes its state back in place
// and its commit is the conv history alone; Flash-Next's width keeps its own batch path
inline bool batch_gdn_in_place(int64_t n_embd) { return n_embd == 2048; }
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s);
double card_bandwidth(int dev);

}  // namespace basalt::core::verify_detail

// src/models/qwen4exp/kernels/lora.cu - see include/basalt/models/qwen4exp/kernels/lora.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/models/qwen4exp/arena.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"
#include "basalt/model/lora_weights.hpp"
#include "lora_arena_internal.hpp"
#include "basalt/models/qwen4exp/lora_file.hpp"
#include "xlora_cache.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

namespace basalt::kernels {
namespace {

constexpr int kAdapters = 32;
constexpr int kDevices = 64;
constexpr int THREADS = 256;
constexpr int UP_ROWS = 16;      // rows per up-kernel block (a prefill chunk's rows in tiles)
constexpr int kHeadKind = 0;
constexpr int kGdnAKind = 7, kGdnBKind = 8;   // lora_file.hpp's in_proj_a / in_proj_b
// the window kernels (T <= kWinMaxT): one warp per A row, every row of a tile at once, 16-byte loads
// (the limit is lora.hpp's kLoraWindowMaxT = verify_kernels.hpp's kVerifyMaxT; a longer prefill chunk takes the row kernels)
constexpr int DW = 4;            // warps per down block
constexpr int DROWS = 8;         // rows per down tile
constexpr int kGroupMax = 2;     // modules of one input in one launch pair (qkv + z, k + v, gate + up)

struct ModParams {
    const void* a[kAdapters];   // BF16; a bit of `q8`: int8, its f16 scales (one per 32 inputs) behind all the rows (lora_file.hpp q8_b)
    const void* b[kAdapters];   // BF16; a bit of `q8`: int8, its f32 row scales behind it
    int rank[kAdapters];
    int off[kAdapters];   // the adapter's first entry in a row's packed A x
    float scale[kAdapters];
    uint32_t mask = 0;
    int R = 0;            // the packed width: every adapter's rank
    int N = 0, V = 0;     // in, out
    int ldy = 0;          // y's row stride (0: V); set per call
    // q4n-lorawt: per-slot adapter weights.  `weight` is the card's fixed [kLoraWeightSlots][kAdapters] table; a row
    // with `row_slot` reads weight[row_slot[row]][bit].  Without row slots (a uniform prefill chunk) `uw` is used.
    const float* weight = nullptr;
    const uint32_t* row_slot = nullptr;
    float uw[kAdapters] = {};
    uint32_t q8 = 0;      // the adapters whose tables here are 8-bit
};

// modules that read one input, in one launch pair (lora_apply_pair): their u columns side by side, their outputs
// concatenated
struct GroupParams {
    ModParams m[kGroupMax];
    float* y[kGroupMax];
    int nm = 0;
    int uoff[kGroupMax + 1] = {};   // a module's first u column; uoff[nm]: the row's width
    int voff[kGroupMax + 1] = {};   // a module's first output in the concatenation
};

int key_of(int kind, int64_t layer) { return kind * 4096 + (int) (layer + 1); }

std::vector<std::string> g_names;
uint32_t g_runnable = 0;
std::map<int, std::vector<LoraModuleHost>> g_host;   // per module, its adapters
std::map<int, ModParams> g_layout;                   // per module: the layout (device pointers empty)
int g_head_n = 0, g_head_v = 0;
int g_max_r = 0;
int g_ab_v = 0;                                      // the widest in_proj_a/b module's out (the delta rows' width)
std::mutex g_mu;                                     // replicate runs from each stage's thread
std::map<int, ModParams> g_dev[kDevices];            // process lifetime; never changed after a capture reads it (the pool rebuilds it on an ADD, and the caller drops the graphs)

// ---- per-slot adapter weights: [kLoraWeightSlots][kAdapters], default 1.0, one fixed device allocation per card
std::array<float, kLoraWeightSlots * kAdapters> g_whost = [] {
    std::array<float, kLoraWeightSlots * kAdapters> a{};
    a.fill(1.0f);
    return a;
}();
float* g_wtab[kDevices] = {};

// ---- the pool (--lora-lazy): each adapter's tables in one reserved range per device, backed while the adapter is loaded
struct Piece { uint64_t off = 0, len = 0; unsigned long long handle = 0; bool pooled = false; };   // pooled: one granule of the device's arena
struct DevImg {
    uint8_t* va = nullptr;       // the range (cuMemAddressReserve), for the adapter's lifetime
    uint64_t span = 0;
    std::vector<Piece> pieces;   // the backed parts, sorted by offset
};
struct Img {                     // one adapter's tables: every module's A then B, 256-byte aligned, the head last
    uint64_t bytes = 0;
    std::map<int, uint64_t> off; // module key -> offset of its A
    std::map<int, DevImg> dev;   // per device
};
struct DevRanges {               // what a device runs: the layers the stages registered, and the head
    std::vector<std::pair<int64_t, int64_t>> layers;
    bool head = false;
};
bool g_lazy = false;
int g_rcap = 0;                  // the packed rank the scratch is sized for
uint32_t g_boot = 0;             // the bits mapped as their device's modules arrive (pinned)
bool g_boot_layers = false, g_boot_head = false;   // what the start had: the buffers a later ADD needs exist for these only
Img g_img[kAdapters];
DevRanges g_dr[kDevices];

// ---- the routed experts' slices (kinds 14 / 15; kernels/xlora.hpp): not in the VMM image.  Per adapter bit all slices live in pinned
// mapped host RAM (one chunk per layer); per computing device a table of slice addresses (fixed address) pointing at a VRAM cache slot or
// the host slice, and while loaded a pool of VRAM slots.
constexpr int kXlLayers = 64;      // layers the tables cover
struct XlStore {
    bool on = false;
    int rank = 0, H = 0, I = 0, E = 0;
    size_t sb = 0;                       // a slice's bytes (xl_slice_bytes, a multiple of 256)
    float s_gu = 0.0f, s_dn = 0.0f;
    uint8_t* chunk[kXlLayers] = {};      // per layer: E slices, pinned mapped host; null: none
    std::vector<uint64_t> host;          // [kXlLayers * E] the slices' host addresses (0: none)
};
struct XlDev {                           // one (bit, device)
    uint64_t* tab = nullptr;             // device table [kXlLayers * E]
    std::vector<uint8_t*> chunks;        // the VRAM slots, while loaded: arena chunks (lora_arena_alloc; they grow and shrink at the end), or one plain allocation
    bool plain = false;                  // chunks[0] is a cudaMalloc of the whole cache (a pinned adapter's, before the arena): it neither grows nor shrinks
    uint64_t spc = 0;                    // slots per chunk (a slot never straddles two chunks)
    uint64_t pool_span = 0;              // the chunks' bytes
    XlCache cache;
    std::vector<uint64_t> tabh;          // the device table's contents (one copy puts a whole round's entries)
    std::vector<uint32_t> pend;          // hit counts read since the last apply
};
XlStore g_xs[kAdapters];
XlDev g_xd[kDevices][kAdapters];
bool g_xreg[kDevices];                   // devices that compute experts (lora_xl_args)
uint32_t* g_xhit[kDevices];              // mapped [32][kXlLayers * E] per registered device
cudaStream_t g_xstream[kDevices];
int g_xl_cache_mib = 256;
int g_xl_E = 0;                          // experts per layer of the expert adapters (one value)
ArenaReclaim g_xl_reclaim;               // the engine's: gives chunks back when the arena is short (lora_xl_set_reclaim)
constexpr int kXlMovesPerApply = 256;   // replacements of a cached slice per round (free slots fill without a cap)

int cur_device() {
    int d = -1;
    return cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < kDevices ? d : -1;
}

__device__ __forceinline__ float bf16f(uint16_t x) { return __uint_as_float((uint32_t) x << 16); }

// The effective factor multiplier of adapter `bit` on row `row` (1.0 for every default request): the slot's table row
// when the call carries per-row slot ids, else the uniform weights passed with the mask.
__device__ __forceinline__ float lora_wbit(const ModParams& p, int row, int bit) {
    if (p.row_slot != nullptr && p.weight != nullptr) return p.weight[(size_t) p.row_slot[row] * kAdapters + bit];
    return p.uw[bit];
}

// 8-bit tables: where the scales are (A's rank x N/32 f16 behind its rank x N int8; B's V f32 at the next 16 bytes), a table's row at
// entry `at`, and 8 entries of a row from `k`: BF16, or (`q8`) int8 x their one scale `d`.  A kernel's Q8 instance takes both, the other
// only BF16.
__device__ __forceinline__ const __half* q8_a_scales(const void* a, int rank, int N) {
    return reinterpret_cast<const __half*>((const int8_t*) a + (size_t) rank * N);
}
__device__ __forceinline__ const float* q8_b_scales(const void* b, int rank, int V) {
    return reinterpret_cast<const float*>((const int8_t*) b + (((size_t) V * rank + 15) & ~(size_t) 15));
}
__device__ __forceinline__ void bf16x8(const uint4 v, float* f) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        f[2 * e] = __uint_as_float(w[e] << 16);
        f[2 * e + 1] = __uint_as_float(w[e] & 0xFFFF0000u);
    }
}
__device__ __forceinline__ const void* table_row(const void* table, size_t at, bool q8) {
    return q8 ? (const void*) ((const int8_t*) table + at) : (const void*) ((const uint16_t*) table + at);
}
template <bool Q8>
__device__ __forceinline__ void load_w8(const void* row, int k, bool q8, float d, float* f) {
    if (Q8 && q8) {
        const uint2 v = *reinterpret_cast<const uint2*>((const int8_t*) row + k);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            f[e] = d * (float) (int8_t) (v.x >> (8 * e));
            f[4 + e] = d * (float) (int8_t) (v.y >> (8 * e));
        }
    } else {
        bf16x8(*reinterpret_cast<const uint4*>((const uint16_t*) row + k), f);
    }
}

// one block per row: u[t, off_i + j] = scale_i * A_i[j] . x_t for each adapter i of the row's mask
template <int IN, bool Q8>
__global__ void lora_down(ModParams p, const void* x, const float* x2, const uint32_t* row_masks, uint32_t uniform,
                          float* scratch, int T) {
    extern __shared__ float xs[];
    const int t = blockIdx.x;
    const uint32_t m = (row_masks != nullptr ? row_masks[t] : uniform) & p.mask;
    uint32_t* masks = reinterpret_cast<uint32_t*>(scratch);
    float* u = scratch + T;
    if (threadIdx.x == 0) masks[t] = m;
    if (m == 0) return;   // the whole block: the mask is the row's
    const size_t row = (size_t) t * p.N;
    for (int k = threadIdx.x; k < p.N; k += blockDim.x) {
        float v;
        if (IN == kLoraInF32) v = ((const float*) x)[row + k];
        else if (IN == kLoraInF16) v = __half2float(((const __half*) x)[row + k]);
        else {
            const float gt = ((const float*) x)[row + k];
            v = gt / (1.0f + __expf(-gt)) * x2[row + k];
        }
        xs[k] = v;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (uint32_t mm = m; mm != 0; mm &= mm - 1) {
        const int i = __ffs(mm) - 1;
        const bool q8 = Q8 && ((p.q8 >> i) & 1u);
        for (int j = warp; j < p.rank[i]; j += nw) {
            float s = 0.0f;
            if (q8) {
                const int8_t* a = (const int8_t*) p.a[i] + (size_t) j * p.N;
                const __half* d = q8_a_scales(p.a[i], p.rank[i], p.N) + (size_t) j * (p.N / 32);
                for (int k = lane; k < p.N; k += 32) s += (__half2float(d[k >> 5]) * (float) a[k]) * xs[k];
            } else {
                const uint16_t* a = (const uint16_t*) p.a[i] + (size_t) j * p.N;
                for (int k = lane; k < p.N; k += 32) s += bf16f(a[k]) * xs[k];
            }
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) u[(size_t) t * p.R + p.off[i] + j] = (p.scale[i] * lora_wbit(p, t, i)) * s;
        }
    }
}

// y[at] += acc; Y16: y holds BF16 rows (the prompt path's projection outputs), rounded to nearest even
template <bool Y16>
__device__ __forceinline__ void store_y(float* y, size_t at, float acc) {
    if (Y16) {
        __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(y) + at;
        *yb = __float2bfloat16_rn(__bfloat162float(*yb) + acc);
    } else {
        y[at] += acc;
    }
}

// one thread per output v, UP_ROWS rows per block: y[t, v] += B_i[v] . u[t, off_i ..] over the row's adapters
template <bool Y16, bool Q8>
__global__ void lora_up(ModParams p, float* y, const float* scratch, int T) {
    const int v = blockIdx.x * blockDim.x + threadIdx.x;
    if (v >= p.V) return;
    const uint32_t* masks = reinterpret_cast<const uint32_t*>(scratch);
    const float* u = scratch + T;
    const int t1 = min(T, (int) (blockIdx.y + 1) * UP_ROWS);
    for (int t = blockIdx.y * UP_ROWS; t < t1; ++t) {
        uint32_t m = masks[t];
        if (m == 0) continue;
        float acc = 0.0f;
        for (; m != 0; m &= m - 1) {
            const int i = __ffs(m) - 1;
            const float* ut = u + (size_t) t * p.R + p.off[i];
            if (Q8 && ((p.q8 >> i) & 1u)) {
                const int8_t* b = (const int8_t*) p.b[i] + (size_t) v * p.rank[i];
                float s = 0.0f;
                for (int j = 0; j < p.rank[i]; ++j) s += (float) b[j] * ut[j];
                acc += q8_b_scales(p.b[i], p.rank[i], p.V)[v] * s;
            } else {
                const uint16_t* b = (const uint16_t*) p.b[i] + (size_t) v * p.rank[i];
                for (int j = 0; j < p.rank[i]; ++j) acc += bf16f(b[j]) * ut[j];
            }
        }
        store_y<Y16>(y, (size_t) t * (p.ldy ? p.ldy : p.V) + v, acc);
    }
}

template <int IN>
__device__ __forceinline__ void load_x8(const void* x, const float* x2, size_t at, float* f) {
    if (IN == kLoraInF16) {
        const uint4 h = *reinterpret_cast<const uint4*>((const __half*) x + at);
        const __half2* h2 = reinterpret_cast<const __half2*>(&h);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float2 v = __half22float2(h2[e]);
            f[2 * e] = v.x;
            f[2 * e + 1] = v.y;
        }
    } else {
        const float4 a = *reinterpret_cast<const float4*>((const float*) x + at);
        const float4 b = *reinterpret_cast<const float4*>((const float*) x + at + 4);
        f[0] = a.x; f[1] = a.y; f[2] = a.z; f[3] = a.w; f[4] = b.x; f[5] = b.y; f[6] = b.z; f[7] = b.w;
        if (IN == kLoraInSwiglu) {
            const float4 c = *reinterpret_cast<const float4*>(x2 + at);
            const float4 d = *reinterpret_cast<const float4*>(x2 + at + 4);
            const float g[8] = {c.x, c.y, c.z, c.w, d.x, d.y, d.z, d.w};
#pragma unroll
            for (int e = 0; e < 8; ++e) f[e] = f[e] / (1.0f + __expf(-f[e])) * g[e];
        }
    }
}

// one warp per u column (a module's adapter's A row) over a tile of DROWS rows: A read once per tile, not per row.
// u[t, c] = scale_i * A_i[j] . x_t for the tile's rows whose mask has bit i; masks[t] = the row's mask
template <int IN, bool Q8>
__global__ void __launch_bounds__(DW * 32) lora_down_win(const __grid_constant__ GroupParams p, const void* x,
                                                         const float* x2, const uint32_t* row_masks, uint32_t uniform,
                                                         float* scratch, int T) {
    uint32_t* masks = reinterpret_cast<uint32_t*>(scratch);
    float* u = scratch + T;
    const int t0 = blockIdx.y * DROWS, nt = min(DROWS, T - t0);
    if (blockIdx.x == 0 && (int) threadIdx.x < nt)
        masks[t0 + threadIdx.x] = row_masks != nullptr ? row_masks[t0 + threadIdx.x] : uniform;
    const int c = blockIdx.x * DW + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int R = p.uoff[p.nm];
    if (c >= R) return;
    int mi = 0;
    while (c >= p.uoff[mi + 1]) ++mi;
    const ModParams& P = p.m[mi];
    const int cc = c - p.uoff[mi];
    int i = 0;
    for (uint32_t mm = P.mask; mm != 0; mm &= mm - 1) {
        i = __ffs(mm) - 1;
        if (cc >= P.off[i] && cc < P.off[i] + P.rank[i]) break;
    }
    uint32_t act = 0;
    for (int r = 0; r < nt; ++r)
        if (((row_masks != nullptr ? row_masks[t0 + r] : uniform) >> i) & 1u) act |= 1u << r;
    if (act == 0) return;
    const bool q8 = Q8 && ((P.q8 >> i) & 1u);
    const void* a = table_row(P.a[i], (size_t) (cc - P.off[i]) * P.N, q8);
    const __half* d = q8 ? q8_a_scales(P.a[i], P.rank[i], P.N) + (size_t) (cc - P.off[i]) * (P.N / 32) : nullptr;
    float acc[DROWS];
#pragma unroll
    for (int r = 0; r < DROWS; ++r) acc[r] = 0.0f;
    for (int k = lane * 8; k < P.N; k += 256) {
        float af[8];
        load_w8<Q8>(a, k, q8, q8 ? __half2float(d[k >> 5]) : 0.0f, af);
#pragma unroll
        for (int r = 0; r < DROWS; ++r) {
            if (!((act >> r) & 1u)) continue;
            float xf[8];
            load_x8<IN>(x, x2, (size_t) (t0 + r) * P.N + k, xf);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[r] += af[e] * xf[e];
        }
    }
#pragma unroll
    for (int r = 0; r < DROWS; ++r) {
        if (!((act >> r) & 1u)) continue;
        float s = acc[r];
        for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
        if (lane == 0) u[(size_t) (t0 + r) * R + c] = (P.scale[i] * lora_wbit(P, t0 + r, i)) * s;
    }
}

// one thread per output of the concatenation over a tile of UP_ROWS rows: y[t, v] += B_i[v] . u[t, ..] over the
// row's adapters; a row without one of the module's adapters is not written
template <bool Y16, bool Q8>
__global__ void lora_up_win(const __grid_constant__ GroupParams p, const float* scratch, int T) {
    const int vv = blockIdx.x * blockDim.x + threadIdx.x;
    if (vv >= p.voff[p.nm]) return;
    int mi = 0;
    while (vv >= p.voff[mi + 1]) ++mi;
    const ModParams& P = p.m[mi];
    const int v = vv - p.voff[mi], R = p.uoff[p.nm];
    const uint32_t* masks = reinterpret_cast<const uint32_t*>(scratch);
    const float* u = scratch + T;
    const int t0 = blockIdx.y * UP_ROWS, nt = min(UP_ROWS, T - t0);
    uint32_t mr[UP_ROWS], any = 0;
#pragma unroll
    for (int r = 0; r < UP_ROWS; ++r) {
        mr[r] = r < nt ? masks[t0 + r] & P.mask : 0u;
        any |= mr[r];
    }
    if (any == 0) return;
    float acc[UP_ROWS];
#pragma unroll
    for (int r = 0; r < UP_ROWS; ++r) acc[r] = 0.0f;
    for (uint32_t mm = any; mm != 0; mm &= mm - 1) {
        const int i = __ffs(mm) - 1, rank = P.rank[i];
        const bool q8 = Q8 && ((P.q8 >> i) & 1u);
        const void* b = table_row(P.b[i], (size_t) v * rank, q8);
        const float d = q8 ? q8_b_scales(P.b[i], rank, P.V)[v] : 0.0f;
        const float* ui = u + p.uoff[mi] + P.off[i];
        int j = 0;
        if ((rank & 7) == 0)
            for (; j < rank; j += 8) {
                float bf[8];
                load_w8<Q8>(b, j, q8, d, bf);
#pragma unroll
                for (int r = 0; r < UP_ROWS; ++r) {
                    if (!((mr[r] >> i) & 1u)) continue;
                    const float* ut = ui + (size_t) (t0 + r) * R + j;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[r] += bf[e] * ut[e];
                }
            }
        for (; j < rank; ++j) {
            const float bj = q8 ? d * (float) ((const int8_t*) b)[j] : bf16f(((const uint16_t*) b)[j]);
#pragma unroll
            for (int r = 0; r < UP_ROWS; ++r)
                if ((mr[r] >> i) & 1u) acc[r] += bj * ui[(size_t) (t0 + r) * R + j];
        }
    }
    float* y = p.y[mi];
#pragma unroll
    for (int r = 0; r < UP_ROWS; ++r)
        if (mr[r] != 0) store_y<Y16>(y, (size_t) (t0 + r) * (P.ldy ? P.ldy : P.V) + v, acc[r]);
}

// the routed experts' modules (kinds 14 / 15): their records go into the adapter's slice store, not into the image
bool is_xkind(int kind) { return kind == basalt::models::qwen4exp::lora::kExpGateUp || kind == basalt::models::qwen4exp::lora::kExpDown; }

// a module's tables on a card: A then B (BF16), or its 8-bit blob as it is
bool is_q8(const LoraModuleHost& m) { return !is_xkind(m.kind) && !m.x.empty(); }
uint64_t mod_bytes(const LoraModuleHost& m) { return ((is_q8(m) ? m.x.size() : (m.a.size() + m.b.size()) * 2) + 255) / 256 * 256; }
size_t b_offset(int rank, int in, bool q8) { return q8 ? basalt::models::qwen4exp::lora::q8_b(rank, in) : (size_t) rank * in * 2; }
bool copy_tables(const LoraModuleHost& m, uint8_t* to) {
    if (is_q8(m)) return basalt::core::device_copy(to, m.x.data(), m.x.size(), cudaMemcpyHostToDevice) == cudaSuccess;
    return basalt::core::device_copy(to, m.a.data(), m.a.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess &&
           basalt::core::device_copy(to + m.a.size() * 2, m.b.data(), m.b.size() * 2, cudaMemcpyHostToDevice) == cudaSuccess;
}

// copy a module's records into its slice store (created with the first module of the bit)
bool xl_add(LoraModuleHost& m, std::string& err) {
    namespace lf = basalt::models::qwen4exp::lora;
    const bool gu = m.kind == lf::kExpGateUp;
    const int H = gu ? m.in : m.out, I = gu ? m.out / 2 : m.in, E = (int) m.n_expert;
    XlStore& st = g_xs[m.bit];
    if (m.layer >= kXlLayers || E < 1 || E > 4096 || (gu && m.out % 2 != 0) || xl_slice_bytes(m.rank, H, I) % 256 != 0 ||
        (g_xl_E != 0 && g_xl_E != E)) {
        err = "lora: an expert module the slice store cannot take (layer " + std::to_string(m.layer) + ", " + std::to_string(E) + " experts, slice " +
              std::to_string(xl_slice_bytes(m.rank, H, I)) + " bytes)";
        return false;
    }
    if (!st.on) {
        int stores = 0;
        for (int b = 0; b < kAdapters; ++b) stores += g_xs[b].on ? 1 : 0;
        if (stores >= kXloraMaxTables) { err = "lora: more expert adapters than the " + std::to_string(kXloraMaxTables) + " a window carries"; return false; }
        st.on = true; st.rank = m.rank; st.H = H; st.I = I; st.E = E;
        st.sb = xl_slice_bytes(m.rank, H, I);
        st.host.assign((size_t) kXlLayers * E, 0);
    }
    if (st.rank != m.rank || st.H != H || st.I != I || st.E != E || (gu ? st.s_gu != 0.0f && st.s_gu != m.scale : st.s_dn != 0.0f && st.s_dn != m.scale)) {
        err = "lora: an adapter's expert modules differ in rank, width or scale";
        return false;
    }
    g_xl_E = E;
    (gu ? st.s_gu : st.s_dn) = m.scale;
    if (st.chunk[m.layer] == nullptr) {
        void* p = nullptr;
        if (cudaHostAlloc(&p, st.sb * (size_t) E, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lora: no pinned host memory for the expert slices of layer " + std::to_string(m.layer);
            return false;
        }
        std::memset(p, 0, st.sb * (size_t) E);   // (a record the file lacks stays zero: no delta)
        st.chunk[m.layer] = (uint8_t*) p;
        for (int e = 0; e < E; ++e) st.host[(size_t) m.layer * E + e] = (uint64_t) (uintptr_t) (st.chunk[m.layer] + (size_t) e * st.sb);
    }
    const size_t rb = lf::xrecord_bytes(m.rank, m.in, m.out), at = gu ? 0 : xl_gu_bytes(m.rank, H, I);
    for (int e = 0; e < E; ++e) std::memcpy(st.chunk[m.layer] + (size_t) e * st.sb + at, m.x.data() + (size_t) e * rb, rb);
    m.x.clear();
    m.x.shrink_to_fit();   // (the pinned store is the copy now)
    return true;
}

bool add_module(LoraModuleHost m, std::string& err) {
    const int k = key_of(m.kind, m.layer);
    ModParams& p = g_layout[k];
    for (int i = 0; i < kAdapters; ++i) p.uw[i] = 1.0f;
    const bool xk = is_xkind(m.kind);
    const bool q8 = is_q8(m);
    const bool shape = m.bit >= 0 && m.bit < kAdapters && !((p.mask >> m.bit) & 1u) && m.rank >= 1 && m.in >= 1 && m.out >= 1 && m.in <= 16384 &&
                       (p.mask == 0 || (p.N == m.in && p.V == m.out)) &&
                       (xk ? m.a.empty() && m.b.empty() && m.n_expert > 0 && m.in % 32 == 0 && m.rank % 16 == 0 && m.out % 4 == 0 &&
                                 m.x.size() == (size_t) m.n_expert * basalt::models::qwen4exp::lora::xrecord_bytes(m.rank, m.in, m.out)
                       : q8 ? m.a.empty() && m.b.empty() && m.in % 32 == 0 && m.x.size() == basalt::models::qwen4exp::lora::q8_bytes(m.rank, m.in, m.out)
                            : m.x.empty() && m.a.size() == (size_t) m.rank * m.in && m.b.size() == (size_t) m.out * m.rank);
    if (!shape) {
        err = "lora: a module of the wrong shape (kind " + std::to_string(m.kind) + ", layer " + std::to_string(m.layer) + ")";
        return false;
    }
    if (xk && !xl_add(m, err)) return false;
    p.N = m.in;
    p.V = m.out;
    p.mask |= 1u << m.bit;
    p.q8 |= (q8 ? 1u : 0u) << m.bit;
    p.rank[m.bit] = m.rank;
    p.off[m.bit] = p.R;
    p.scale[m.bit] = m.scale;
    if (!xk) {   // (the experts' slices use no packed-rank scratch)
        p.R += m.rank;
        g_max_r = std::max(g_max_r, p.R);
    }
    if (m.kind == kGdnAKind || m.kind == kGdnBKind) g_ab_v = std::max(g_ab_v, m.out);
    g_host[k].push_back(std::move(m));
    return true;
}

// the modules of `keys` not yet on device d, in one allocation
bool upload(int d, const std::vector<int>& keys, std::string& err, uint64_t* bytes) {
    uint64_t total = 0, resident = 0;
    for (int k : keys)
        for (const LoraModuleHost& m : g_host[k]) {
            const uint64_t b = mod_bytes(m);
            resident += b;
            if (!g_dev[d].count(k)) total += b;
        }
    if (bytes) *bytes = resident;   // (the keys' tables on the device, uploaded now or by an earlier stage's init)
    if (total == 0) return true;
    uint8_t* base = nullptr;
    if (cudaMalloc(&base, total) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "lora: no device memory for " + std::to_string(total >> 20) + " MiB of adapter weights";
        return false;
    }
    uint64_t at = 0;
    for (int k : keys) {
        if (g_dev[d].count(k)) continue;
        ModParams p = g_layout[k];
        for (const LoraModuleHost& m : g_host[k]) {
            uint8_t* a = base + at;
            at += mod_bytes(m);
            if (!copy_tables(m, a)) {
                err = std::string("lora: upload: ") + cudaGetErrorString(cudaGetLastError());
                return false;   // (the allocation stays: process lifetime, as the uploaded ones)
            }
            p.a[m.bit] = a;
            p.b[m.bit] = a + b_offset(m.rank, m.in, is_q8(m));
        }
        g_dev[d][k] = p;
    }
    return true;
}

template <bool Q8>
void launch(const ModParams& p, const void* x, const float* x2, int input, float* y, int T, const uint32_t* row_masks,
            uint32_t uniform, float* scratch, cudaStream_t s, bool y16) {
    const size_t smem = (size_t) p.N * sizeof(float);
    if (input == kLoraInF16)
        lora_down<kLoraInF16, Q8><<<(unsigned) T, THREADS, smem, s>>>(p, x, x2, row_masks, uniform, scratch, T);
    else if (input == kLoraInSwiglu)
        lora_down<kLoraInSwiglu, Q8><<<(unsigned) T, THREADS, smem, s>>>(p, x, x2, row_masks, uniform, scratch, T);
    else
        lora_down<kLoraInF32, Q8><<<(unsigned) T, THREADS, smem, s>>>(p, x, x2, row_masks, uniform, scratch, T);
    const dim3 up_grid((unsigned) ((p.V + THREADS - 1) / THREADS), (unsigned) ((T + UP_ROWS - 1) / UP_ROWS));
    if (y16) lora_up<true, Q8><<<up_grid, THREADS, 0, s>>>(p, y, scratch, T);
    else lora_up<false, Q8><<<up_grid, THREADS, 0, s>>>(p, y, scratch, T);
    const cudaError_t st = cudaPeekAtLastError();
    if (st != cudaSuccess) throw std::runtime_error(std::string("lora: launch: ") + cudaGetErrorString(st));
}

template <bool Q8>
void launch_win(const GroupParams& g, const void* x, const float* x2, int input, int T, const uint32_t* row_masks, uint32_t uniform,
                float* scratch, cudaStream_t s, bool y16) {
    const int nm = g.nm;
    const dim3 gd((unsigned) ((g.uoff[nm] + DW - 1) / DW), (unsigned) ((T + DROWS - 1) / DROWS));
    if (input == kLoraInF16)
        lora_down_win<kLoraInF16, Q8><<<gd, DW * 32, 0, s>>>(g, x, x2, row_masks, uniform, scratch, T);
    else if (input == kLoraInSwiglu)
        lora_down_win<kLoraInSwiglu, Q8><<<gd, DW * 32, 0, s>>>(g, x, x2, row_masks, uniform, scratch, T);
    else
        lora_down_win<kLoraInF32, Q8><<<gd, DW * 32, 0, s>>>(g, x, x2, row_masks, uniform, scratch, T);
    const dim3 up_grid((unsigned) ((g.voff[nm] + THREADS - 1) / THREADS), (unsigned) ((T + UP_ROWS - 1) / UP_ROWS));
    if (y16) lora_up_win<true, Q8><<<up_grid, THREADS, 0, s>>>(g, scratch, T);
    else lora_up_win<false, Q8><<<up_grid, THREADS, 0, s>>>(g, scratch, T);
    const cudaError_t st = cudaPeekAtLastError();
    if (st != cudaSuccess) throw std::runtime_error(std::string("lora: launch: ") + cudaGetErrorString(st));
}

// modules of one input: the window kernels (one launch pair), else each module's row kernels
void launch_group(const ModParams* const* ms, float* const* ys, int nm, const void* x, const float* x2, int input, int T,
                  const uint32_t* row_masks, uint32_t uniform, float* scratch, cudaStream_t s, bool y16 = false, bool rows_only = false) {
    bool win = lora_window_path(T, rows_only) && ((uintptr_t) x & 15) == 0 && ((uintptr_t) x2 & 15) == 0;
    for (int i = 0; i < nm; ++i) win = win && ms[i]->N % 8 == 0 && ms[i]->N == ms[0]->N;
    if (!win) {
        for (int i = 0; i < nm; ++i)
            (ms[i]->q8 != 0 ? launch<true> : launch<false>)(*ms[i], x, x2, input, ys[i], T, row_masks, uniform, scratch, s, y16);
        return;
    }
    GroupParams g;
    g.nm = nm;
    for (int i = 0; i < nm; ++i) {
        g.m[i] = *ms[i];
        g.y[i] = ys[i];
        g.uoff[i + 1] = g.uoff[i] + ms[i]->R;
        g.voff[i + 1] = g.voff[i] + ms[i]->V;
    }
    bool q8 = false;
    for (int i = 0; i < nm; ++i) q8 = q8 || ms[i]->q8 != 0;
    (q8 ? launch_win<true> : launch_win<false>)(g, x, x2, input, T, row_masks, uniform, scratch, s, y16);
}

// kinds sharing an input (lora_apply_pair)
int partner_of(int kind) {
    switch (kind) {
    case 2: return 3; case 3: return 2;      // k, v
    case 5: return 6; case 6: return 5;      // gdn qkv, z
    case 7: return 8; case 8: return 7;      // gdn a, b
    case 10: return 11; case 11: return 10;  // shared gate, up
    default: return -1;
    }
}

// the module's device tables, or null when no adapter of it is on: none has it, or the uniform mask has none of them
const ModParams* module_of(int kind, int64_t layer, const uint32_t* row_masks, uint32_t uniform) {
    const int k = key_of(kind, layer);
    const auto lay = g_layout.find(k);
    if (lay == g_layout.end() || lay->second.mask == 0) return nullptr;
    if (row_masks == nullptr && (uniform & lay->second.mask) == 0) return nullptr;   // (a prefill chunk of another slot)
    const int d = cur_device();
    const auto it = d < 0 ? g_dev[0].end() : g_dev[d].find(k);
    if (d < 0 || it == g_dev[d].end())
        throw std::runtime_error("lora: module tables not on this device (kind " + std::to_string(kind) + ", layer " +
                                 std::to_string(layer) + ")");
    return &it->second;
}

// ---- the pool's tables
struct DevGuard {   // the current device, put back
    int prev = -1;
    explicit DevGuard(int d) {
        if (cudaGetDevice(&prev) != cudaSuccess) prev = -1;
        if (d != prev) (void) cudaSetDevice(d);
    }
    ~DevGuard() {
        if (prev >= 0) (void) cudaSetDevice(prev);
    }
};

// allocate and fill card d's weight table from the host shadow (g_mu held)
bool weight_ensure_locked(int d, std::string& err) {
    if (d < 0 || d >= kDevices) { err = "lora: no such CUDA device for the adapter weights"; return false; }
    if (g_wtab[d] != nullptr) return true;
    const DevGuard on(d);
    void* p = nullptr;
    const size_t bytes = sizeof(float) * (size_t) kLoraWeightSlots * (size_t) kAdapters;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "lora: no device memory for the adapter weight table on CUDA" + std::to_string(d);
        return false;
    }
    if (cudaMemcpy(p, g_whost.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("lora: uploading the adapter weight table on CUDA") + std::to_string(d) + ": " +
              cudaGetErrorString(cudaGetLastError());
        (void) cudaFree(p);
        return false;
    }
    g_wtab[d] = static_cast<float*>(p);
    return true;
}


uint64_t round_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

const LoraModuleHost* host_module(int bit, int key) {
    const auto it = g_host.find(key);
    if (it == g_host.end()) return nullptr;
    for (const LoraModuleHost& m : it->second)
        if (m.bit == bit) return &m;
    return nullptr;
}

// the adapter's image: its modules by layer then kind, the head last; offsets never change while the adapter is registered
void plan_img(int bit) {
    Img& im = g_img[bit];
    im.bytes = 0;
    im.off.clear();
    std::vector<std::pair<std::pair<int64_t, int>, int>> order;   // ((layer, kind), key)
    for (const auto& kv : g_host)
        for (const LoraModuleHost& m : kv.second)
            if (m.bit == bit && !is_xkind(m.kind)) order.push_back({{m.layer < 0 ? INT64_MAX : m.layer, m.kind}, kv.first});
    std::sort(order.begin(), order.end());
    for (const auto& o : order) {
        im.off[o.second] = im.bytes;
        im.bytes += mod_bytes(*host_module(bit, o.second));
    }
}

bool key_on(int d, int key) {
    const int64_t layer = key % 4096 - 1;
    if (layer < 0) return g_dr[d].head;
    for (const auto& r : g_dr[d].layers)
        if (layer >= r.first && layer < r.second) return true;
    return false;
}

// the page-rounded [lo, hi) of the adapter's tables on device d; false when it has none there.  d is the current device.
bool hull(int bit, int d, uint64_t gran, uint64_t& lo, uint64_t& hi) {
    bool any = false;
    uint64_t a = 0, b = 0;
    for (const auto& kv : g_img[bit].off) {
        if (!key_on(d, kv.first)) continue;
        const uint64_t e = kv.second + mod_bytes(*host_module(bit, kv.first));
        a = any ? std::min(a, kv.second) : kv.second;
        b = any ? std::max(b, e) : e;
        any = true;
    }
    lo = a / gran * gran;
    hi = round_up(b, gran);
    return any;
}

uint64_t pieces_bytes(const DevImg& di) {
    uint64_t n = 0;
    for (const Piece& p : di.pieces) n += p.len;
    return n;
}

// the adapter's range on device d (the current device): reserved once, for the adapter's lifetime
bool ensure_va(int bit, int d, std::string& err) {
    DevImg& di = g_img[bit].dev[d];
    if (di.va != nullptr) return true;
    const uint64_t gran = basalt::core::vmm::granularity();
    if (gran == 0 || !basalt::core::vmm::supported()) {
        err = "lora: virtual memory management is not available on CUDA" + std::to_string(d);
        return false;
    }
    di.span = round_up(std::max<uint64_t>(g_img[bit].bytes, 1), gran);
    di.va = basalt::core::vmm::reserve(di.span);
    if (di.va == nullptr) {
        err = "lora: no address space for " + std::to_string(di.span >> 20) + " MiB of adapter weights on CUDA" + std::to_string(d);
        return false;
    }
    return true;
}

// device d's ModParams: the layouts with each adapter's pointers into its range.  d is the current device.
bool rebuild_dev(int d, std::string& err) {
    std::map<int, ModParams> fresh;
    for (const auto& kv : g_layout) {
        if (kv.second.mask == 0 || !key_on(d, kv.first)) continue;
        ModParams p = kv.second;
        for (uint32_t mm = kv.second.mask; mm != 0; mm &= mm - 1) {
            const int bit = __builtin_ctz(mm);
            if (g_img[bit].off.count(kv.first) == 0) continue;   // (a retired adapter's stale bit: never in a row's mask)
            if (!ensure_va(bit, d, err)) return false;
            const uint8_t* base = g_img[bit].dev[d].va + g_img[bit].off.at(kv.first);
            p.a[bit] = base;
            p.b[bit] = base + b_offset(kv.second.rank[bit], kv.second.N, (kv.second.q8 >> bit) & 1u);
        }
        fresh[kv.first] = p;
    }
    g_dev[d] = std::move(fresh);
    return true;
}

// Give a piece back (device d is current): an arena granule returns to the arena's free list; a piece the start mapped before the arena
// existed is freed and its bytes become granules of the arena (it was counted in the arena's total when it was carved).
bool drop_piece(int d, const DevImg& di, const Piece& p) {
    if (!(p.pooled ? basalt::core::vmm::unmap_only(di.va + p.off, p.len) : basalt::core::vmm::unmap(di.va + p.off, p.len, p.handle))) return false;
    if (p.pooled) arena_detail::give(d, p.handle); else arena_detail::regrow(d, p.len);
    return true;
}

// back and fill the adapter's tables on device d (the current device); the parts already backed stay
bool map_img(int bit, int d, std::string& err) {
    const uint64_t gran = basalt::core::vmm::granularity();
    uint64_t lo = 0, hi = 0;
    if (gran == 0 || !hull(bit, d, gran, lo, hi)) return true;   // (no modules of the adapter run here)
    if (!ensure_va(bit, d, err)) return false;
    DevImg& di = g_img[bit].dev[d];
    std::vector<Piece> added;
    bool ok = true;
    const bool pooled = arena_detail::on(d);
    const auto back = [&](uint64_t a, uint64_t b) {
        if (pooled) {   // granules of the arena: nothing is allocated, a short arena is a refusal
            const uint64_t n = (b - a) / gran;
            const uint64_t fb = arena_detail::free_bytes(d);
            if (fb < n * gran) { err = "lora: the arena on CUDA" + std::to_string(d) + " has " + std::to_string(fb >> 20) + " MiB free, " + std::to_string((b - a) >> 20) + " MiB wanted"; return false; }
            const size_t first = added.size();
            for (uint64_t k = 0; k < n; ++k) {
                unsigned long long h = 0;
                if (!arena_detail::take_map(d, di.va + a + k * gran, h)) {
                    for (size_t i = first; i < added.size(); ++i) {
                        (void) basalt::core::vmm::unmap_only(di.va + added[i].off, added[i].len);
                        arena_detail::give(d, added[i].handle);
                    }
                    added.resize(first);
                    err = "lora: mapping the arena's granules on CUDA" + std::to_string(d) + " failed";
                    return false;
                }
                added.push_back({a + k * gran, gran, h, true});
            }
            return true;
        }
        bool oom = false;
        const unsigned long long h = basalt::core::vmm::map(di.va + a, b - a, &oom);
        if (h == 0) {
            err = oom ? "lora: no device memory for " + std::to_string((b - a) >> 20) + " MiB of adapter weights on CUDA" + std::to_string(d)
                      : "lora: mapping the adapter weights on CUDA" + std::to_string(d) + " failed";
            return false;
        }
        added.push_back({a, b - a, h});
        return true;
    };
    uint64_t cur = lo;
    for (const Piece& p : di.pieces) {
        if (p.off + p.len <= cur) continue;
        if (p.off >= hi) break;
        if (p.off > cur) ok = ok && back(cur, p.off);
        cur = std::max(cur, p.off + p.len);
    }
    if (ok && cur < hi) ok = back(cur, hi);
    if (!ok) {
        for (const Piece& p : added) drop_piece(d, di, p);
        return false;
    }
    for (const Piece& p : added) di.pieces.push_back(p);
    std::sort(di.pieces.begin(), di.pieces.end(), [](const Piece& x, const Piece& y) { return x.off < y.off; });
    for (const auto& kv : g_img[bit].off) {
        if (!key_on(d, kv.first)) continue;
        if (!copy_tables(*host_module(bit, kv.first), di.va + kv.second)) {
            err = std::string("lora: upload: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {   // (a pageable copy may still be on its way: no window reads the tables before they are whole)
        err = std::string("lora: upload: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool unmap_img(int bit, int d, std::string& err) {
    DevImg& di = g_img[bit].dev[d];
    bool ok = true;
    for (const Piece& p : di.pieces) ok = drop_piece(d, di, p) && ok;
    di.pieces.clear();
    if (!ok) err = "lora: unmapping the adapter weights on CUDA" + std::to_string(d) + " failed";
    return ok;
}

// ---- the slice store's device side (the pool mutex is held; `d` is the current device where a CUDA call needs it)
size_t xl_slices(int bit) {   // slices the store has
    size_t n = 0;
    for (int l = 0; l < kXlLayers; ++l) n += g_xs[bit].chunk[l] != nullptr ? (size_t) g_xs[bit].E : 0;
    return n;
}
size_t xl_slots(int bit) {   // the VRAM slots of a device's cache
    const XlStore& st = g_xs[bit];
    if (!st.on || st.sb == 0) return 0;
    return std::min<size_t>((size_t) std::max(g_xl_cache_mib, 0) * 1048576u / st.sb, xl_slices(bit));
}
uint64_t xl_pool_bytes(int bit, size_t n) {   // what n slots take on a device: whole granules (the current device's)
    const uint64_t b = (uint64_t) n * g_xs[bit].sb, g = basalt::core::vmm::granularity();
    return g != 0 ? round_up(b, g) : b;
}
constexpr uint64_t kXlChunkBytes = 8ull << 20;   // the arena allocation a pool grows and shrinks by (granule multiple; a slot never straddles two)
struct XlGeom {
    uint64_t cb, spc, max_c, min_c;   // chunk bytes, slots per chunk, chunks of the whole cache, chunks of the minimum pool
};
XlGeom xl_geom(int bit) {   // the chunk geometry of `bit`'s pool (the current device's granularity)
    const XlStore& st = g_xs[bit];
    const uint64_t g = std::max<uint64_t>(basalt::core::vmm::granularity(), 1);
    XlGeom r{};
    r.cb = round_up(std::max<uint64_t>(kXlChunkBytes, st.sb), g);
    r.spc = st.sb != 0 ? r.cb / st.sb : 0;
    r.max_c = r.spc != 0 ? (xl_slots(bit) + r.spc - 1) / r.spc : 0;
    r.min_c = xl_sz_min_granules(r.max_c, r.cb);
    return r;
}
uint64_t xl_min_bytes(int bit) {   // the smallest pool of a loaded adapter on a device (the load bytes): 16 MiB, or the whole cache when it is smaller
    if (xl_slots(bit) == 0) return 0;
    const XlGeom G = xl_geom(bit);
    return G.min_c * G.cb;
}
size_t xl_have_slots(const XlDev& x, int bit) { return (size_t) std::min<uint64_t>(xl_slots(bit), x.chunks.size() * x.spc); }   // the slots the mapped chunks hold
uint8_t* xl_slot(const XlDev& x, size_t sb, int slot) { return x.chunks[(size_t) slot / x.spc] + ((size_t) slot % x.spc) * sb; }
bool xl_tab_reset(int bit, int d, std::string& err) {   // the table back to the host addresses
    XlDev& x = g_xd[d][bit];
    const XlStore& st = g_xs[bit];
    if (x.tab == nullptr) return true;
    if (cudaMemcpy(x.tab, st.host.data(), st.host.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("lora: expert slice table: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    x.tabh = st.host;
    return true;
}
bool xl_tables(int bit, int d, std::string& err) {   // the device table of `bit` on d (the current device), once
    XlDev& x = g_xd[d][bit];
    const XlStore& st = g_xs[bit];
    if (x.tab != nullptr || !st.on) return true;
    if (cudaMalloc((void**) &x.tab, st.host.size() * 8) != cudaSuccess) {
        (void) cudaGetLastError();
        x.tab = nullptr;
        err = "lora: no device memory for the expert slice table on CUDA" + std::to_string(d);
        return false;
    }
    return xl_tab_reset(bit, d, err);
}
// one more chunk of `bit`'s pool on d (the current device) from the arena.  The arena's free granules must already cover it (the load or the grow
// checked): no room is made here, so no hook runs under the pool mutex.
bool xl_add_chunk(int bit, int d, std::string& err) {
    XlDev& x = g_xd[d][bit];
    const XlGeom G = xl_geom(bit);
    const LoraArena a = lora_arena_state(d);
    if (!a.on || a.free < G.cb) {
        err = "lora: the arena on CUDA" + std::to_string(d) + " has " + std::to_string(a.free >> 20) + " MiB free, " + std::to_string(G.cb >> 20) + " MiB wanted for expert slices";
        return false;
    }
    std::string e;
    void* p = lora_arena_alloc(d, G.cb, "xlora", &e, g_xl_reclaim);
    if (p == nullptr) {
        err = "lora: expert slices on CUDA" + std::to_string(d) + ": " + e;
        return false;
    }
    x.chunks.push_back(static_cast<uint8_t*>(p));
    x.pool_span += G.cb;
    return true;
}
void xl_drop_chunks(int d, XlDev& x, size_t keep) {   // the chunks above `keep` go back to the arena (no kernel reads them)
    for (size_t i = keep; i < x.chunks.size(); ++i) lora_arena_free(d, x.chunks[i]);
    x.pool_span = x.chunks.empty() || keep == 0 ? 0 : x.pool_span / x.chunks.size() * keep;
    x.chunks.resize(keep);
}
// back the VRAM slots of `bit` on d (the current device): the minimum pool (the whole cache before the arena), all slots free, the table on the host slices
bool xl_map(int bit, int d, std::string& err) {
    XlDev& x = g_xd[d][bit];
    const XlStore& st = g_xs[bit];
    if (!g_xreg[d] || !st.on || !x.chunks.empty()) return true;
    const size_t n = xl_slots(bit);
    if (n > 0 && lora_arena_state(d).on) {   // chunks of the card's arena: nothing else gives room
        const XlGeom G = xl_geom(bit);
        x.spc = G.spc;
        for (uint64_t k = 0; k < G.min_c; ++k)
            if (!xl_add_chunk(bit, d, err)) {
                xl_drop_chunks(d, x, 0);
                x.spc = 0;
                return false;
            }
    } else if (n > 0) {
        const uint64_t nb = xl_pool_bytes(bit, n);
        void* p = nullptr;
        if (cudaMalloc(&p, nb) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lora: no device memory for " + std::to_string(nb >> 20) + " MiB of expert slices on CUDA" + std::to_string(d);
            return false;
        }
        x.chunks.push_back(static_cast<uint8_t*>(p));
        x.plain = true;
        x.spc = n;
        x.pool_span = nb;
    }
    x.cache.reset(kXlLayers * st.E, (int) xl_have_slots(x, bit));
    x.pend.assign((size_t) kXlLayers * st.E, 0);
    return xl_tab_reset(bit, d, err);
}
bool xl_unmap(int bit, int d, std::string& err) {
    XlDev& x = g_xd[d][bit];
    if (x.chunks.empty()) return true;
    bool ok = cudaDeviceSynchronize() == cudaSuccess && xl_tab_reset(bit, d, err);   // (no kernel reads a slot from here)
    if (x.plain) {
        (void) cudaFree(x.chunks[0]);
        arena_detail::regrow(d, x.pool_span);   // (counted in the arena's total when it was carved: it becomes granules)
        x.chunks.clear();
    } else {
        xl_drop_chunks(d, x, 0);
    }
    x.plain = false;
    x.spc = 0;
    x.pool_span = 0;
    x.cache.unload();   // (the heat stays: a reload starts warm)
    if (!ok && err.empty()) err = std::string("lora: expert slices: ") + cudaGetErrorString(cudaGetLastError());
    return ok;
}
void xl_free(int bit) {   // the bit's store, tables and caches on every device
    std::string ignore;
    for (int d = 0; d < kDevices; ++d) {
        XlDev& x = g_xd[d][bit];
        if (x.tab == nullptr && x.chunks.empty()) { x = XlDev{}; continue; }
        const DevGuard on(d);
        (void) xl_unmap(bit, d, ignore);
        if (x.tab != nullptr) (void) cudaFree(x.tab);
        x = XlDev{};
        if (g_xhit[d] != nullptr) std::memset(g_xhit[d] + (size_t) bit * kXlLayers * g_xl_E, 0, (size_t) kXlLayers * g_xl_E * 4);
    }
    for (uint8_t* c : g_xs[bit].chunk)
        if (c != nullptr) (void) cudaFreeHost(c);
    g_xs[bit] = XlStore{};
    bool any = false;
    for (int b = 0; b < kAdapters; ++b) any = any || g_xs[b].on;
    if (!any) {   // no expert adapter left: the counters (sized by the expert count) and the registrations go too
        for (int d = 0; d < kDevices; ++d) {
            if (g_xhit[d] != nullptr) (void) cudaFreeHost(g_xhit[d]);
            g_xhit[d] = nullptr;
            g_xreg[d] = false;
        }
        g_xl_E = 0;
    }
}
// device d computes experts from now on: the hit counters, the tables and (pinned adapters, or without the pool) the slots of every store
bool xl_register(int d, std::string& err) {
    if (g_xreg[d]) return true;
    if (g_xl_E < 1) return true;
    const DevGuard on(d);
    if (g_xhit[d] == nullptr) {
        void* p = nullptr;
        const size_t n = (size_t) kAdapters * kXlLayers * g_xl_E * 4;
        if (cudaHostAlloc(&p, n, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            err = "lora: no pinned host memory for the expert hit counters";
            return false;
        }
        std::memset(p, 0, n);
        g_xhit[d] = (uint32_t*) p;
    }
    g_xreg[d] = true;
    for (int bit = 0; bit < kAdapters; ++bit) {
        if (!g_xs[bit].on) continue;
        if (!xl_tables(bit, d, err)) return false;
        if ((!g_lazy || ((g_boot >> bit) & 1u)) && !xl_map(bit, d, err)) return false;
    }
    return true;
}

// the layouts again from the host copies (mask, offsets, packed widths): after a retired adapter's modules are gone
void relayout() {
    std::map<int, ModParams> fresh;
    int max_r = 0;
    for (const auto& kv : g_host) {
        ModParams p{};
        for (int i = 0; i < kAdapters; ++i) p.uw[i] = 1.0f;
        for (const LoraModuleHost& m : kv.second) {
            p.N = m.in;
            p.V = m.out;
            p.mask |= 1u << m.bit;
            p.q8 |= (is_q8(m) ? 1u : 0u) << m.bit;
            p.rank[m.bit] = m.rank;
            p.off[m.bit] = p.R;
            p.scale[m.bit] = m.scale;
            p.R += m.rank;
        }
        if (p.mask != 0) {
            max_r = std::max(max_r, p.R);
            fresh[kv.first] = p;
        }
    }
    g_layout = std::move(fresh);
    g_max_r = max_r;
}

// a device's modules arrive (a stage's init): register its layers or its head, build its tables, back the pinned adapters
bool replicate_lazy(int d, int64_t lb, int64_t le, bool head, std::string& err, uint64_t* bytes) {
    if (bytes) *bytes = 0;
    if (head) g_dr[d].head = true;
    else if (std::find(g_dr[d].layers.begin(), g_dr[d].layers.end(), std::make_pair(lb, le)) == g_dr[d].layers.end())
        g_dr[d].layers.emplace_back(lb, le);
    if (!rebuild_dev(d, err)) return false;
    uint64_t resident = 0;
    for (uint32_t mm = g_boot; mm != 0; mm &= mm - 1) {
        const int bit = __builtin_ctz(mm);
        if (!map_img(bit, d, err)) return false;
        resident += pieces_bytes(g_img[bit].dev[d]);
    }
    if (bytes) *bytes = resident;
    return true;
}

}  // namespace

void lora_register(const std::vector<std::string>& names, uint32_t runnable) {
    g_names = names;
    g_runnable = runnable;
}
const std::vector<std::string>& lora_names() { return g_names; }
uint32_t lora_runnable_mask() { return g_runnable; }
std::string lora_info() {
    std::string s;
    for (size_t i = 0; i < g_names.size(); ++i)
        s += (i ? "," : "") + g_names[i] + ((g_runnable >> i) & 1u ? ":r" : ":-");
    return s;
}

bool lora_head_set(std::vector<LoraHeadHost> adapters, int64_t n_embd, int64_t n_vocab, std::string& err) {
    if (n_embd < 1 || n_embd > 16384) { err = "lora: unsupported head width"; return false; }
    for (LoraHeadHost& h : adapters) {
        const int64_t v = n_vocab > 0 ? n_vocab : (h.rank > 0 ? (int64_t) (h.b.size() / (size_t) h.rank) : 0);   // (8-bit: n_vocab)
        LoraModuleHost m;
        m.kind = kHeadKind; m.layer = -1; m.bit = h.bit; m.rank = h.rank; m.scale = h.scale;
        m.in = (int) n_embd; m.out = (int) v;
        m.a = std::move(h.a);
        m.b = std::move(h.b);
        m.x = std::move(h.x);
        if (!add_module(std::move(m), err)) return false;
    }
    g_head_n = (int) n_embd;
    g_head_v = g_layout.count(key_of(kHeadKind, -1)) ? g_layout[key_of(kHeadKind, -1)].V : 0;
    return true;
}

uint32_t lora_head_mask() {
    const auto it = g_layout.find(key_of(kHeadKind, -1));
    return it == g_layout.end() ? 0u : it->second.mask;
}

bool lora_head_replicate(int64_t n_embd, int64_t n_vocab, std::string& err) {
    if (lora_head_mask() == 0) return true;
    if (n_embd != g_head_n || n_vocab != g_head_v) {
        err = "lora: the head adapters are " + std::to_string(g_head_n) + " x " + std::to_string(g_head_v) +
              ", the head is " + std::to_string(n_embd) + " x " + std::to_string(n_vocab);
        return false;
    }
    const int d = cur_device();
    if (d < 0) { err = "lora: unsupported CUDA device"; return false; }
    std::lock_guard<std::mutex> lk(g_mu);
    if (!weight_ensure_locked(d, err)) return false;
    if (g_lazy) return replicate_lazy(d, 0, 0, true, err, nullptr);
    return upload(d, {key_of(kHeadKind, -1)}, err, nullptr);
}

// the widest module's packed rank, or the widest pair's of one input
static int widest_exact() {
    int r = g_max_r;
    for (const auto& kv : g_layout) {
        const int p = partner_of(kv.first / 4096);
        const auto it = p < 0 ? g_layout.end() : g_layout.find(key_of(p, kv.first % 4096 - 1));
        if (it != g_layout.end()) r = std::max(r, kv.second.R + it->second.R);
    }
    return r;
}
// (the pool sizes the scratch once for its cap, so an ADD moves no buffer and no offset inside one)
static int widest_r() { return g_lazy ? std::max(g_rcap, widest_exact()) : widest_exact(); }

int64_t lora_head_scratch_floats(int T) { return (int64_t) T * (widest_r() + 1) + (int64_t) 2 * T * g_ab_v; }

float* lora_ab_delta(float* scratch, int T) { return scratch + (size_t) T * (widest_r() + 1); }

void lora_head_apply(float* logits, const float* h, int T, const uint32_t* row_masks, float* scratch,
                     cudaStream_t stream, const uint32_t* row_slots) {
    lora_apply(kHeadKind, -1, h, nullptr, kLoraInF32, logits, T, row_masks, 0, scratch, stream, false, 0, row_slots, nullptr);
}

bool lora_weight_init(int dev, std::string& err) {
    std::lock_guard<std::mutex> lk(g_mu);
    return weight_ensure_locked(dev, err);
}

bool lora_weight_set(int slot, const float* weights) {
    if (slot < 0 || slot >= kLoraWeightSlots) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    float* row = g_whost.data() + (size_t) slot * kAdapters;
    for (int b = 0; b < kAdapters; ++b) row[b] = weights != nullptr ? weights[b] : 1.0f;
    for (int d = 0; d < kDevices; ++d) {
        if (g_wtab[d] == nullptr) continue;
        const DevGuard on(d);
        if (cudaMemcpy(g_wtab[d] + (size_t) slot * kAdapters, row, sizeof(float) * kAdapters, cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    return true;
}

const float* lora_weight_host() { return g_whost.data(); }

const float* lora_weight_table(int dev) {
    if (dev < 0 || dev >= kDevices) return nullptr;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_wtab[dev] == nullptr) {
        std::string err;
        if (!weight_ensure_locked(dev, err)) return nullptr;
    }
    const DevGuard on(dev);
    return g_wtab[dev];
}

bool lora_layer_set(std::vector<LoraModuleHost> modules, std::string& err) {
    for (LoraModuleHost& m : modules) {
        if (m.layer < 0 || m.kind == kHeadKind) { err = "lora: a layer module without a layer"; return false; }
        if (!add_module(std::move(m), err)) return false;
    }
    return true;
}

uint32_t lora_layer_mask(int64_t lb, int64_t le) {
    uint32_t m = 0;
    for (const auto& kv : g_layout) {
        const int64_t layer = kv.first % 4096 - 1;
        if (layer >= 0 && layer >= lb && layer < le) m |= kv.second.mask;
    }
    return m;
}

uint32_t lora_kv_mask() { return lora_layer_mask(0, 1 << 20); }

bool lora_module_on(int kind, int64_t layer) {
    const auto it = g_layout.find(key_of(kind, layer));
    return it != g_layout.end() && it->second.mask != 0;
}

bool lora_layer_replicate(int64_t lb, int64_t le, std::string& err, uint64_t* bytes) {
    if (bytes) *bytes = 0;
    std::vector<int> keys;
    for (const auto& kv : g_layout) {
        const int64_t layer = kv.first % 4096 - 1;
        if (layer >= 0 && layer >= lb && layer < le && !is_xkind(kv.first / 4096)) keys.push_back(kv.first);
    }
    if (keys.empty()) return true;
    const int d = cur_device();
    if (d < 0) { err = "lora: unsupported CUDA device"; return false; }
    std::lock_guard<std::mutex> lk(g_mu);
    if (!weight_ensure_locked(d, err)) return false;
    if (g_lazy) return replicate_lazy(d, lb, le, false, err, bytes);
    return upload(d, keys, err, bytes);
}

// whether the pool backs `bit`'s module `key` on device d (the pieces are sorted by offset)
static bool module_backed(int bit, int d, int key) {
    const auto off = g_img[bit].off.find(key);
    const auto di = g_img[bit].dev.find(d);
    if (off == g_img[bit].off.end() || di == g_img[bit].dev.end()) return false;
    uint64_t at = off->second;
    const uint64_t end = at + mod_bytes(*host_module(bit, key));
    for (const Piece& p : di->second.pieces)
        if (p.off <= at && at < p.off + p.len) at = p.off + p.len;
    return at >= end;
}

uint32_t lora_missing_on(int dev, uint32_t mask, int64_t lb, int64_t le) {
    if (dev < 0 || dev >= kDevices) return mask & lora_layer_mask(lb, le);
    std::lock_guard<std::mutex> lk(g_mu);
    uint32_t missing = 0;
    for (const auto& kv : g_layout) {
        const int64_t layer = kv.first % 4096 - 1;
        if (layer < 0 || layer < lb || layer >= le || is_xkind(kv.first / 4096)) continue;
        const auto on = g_dev[dev].find(kv.first);
        for (uint32_t mm = kv.second.mask & mask; mm != 0; mm &= mm - 1) {
            const int bit = __builtin_ctz(mm);
            if (on == g_dev[dev].end() || on->second.a[bit] == nullptr || (g_lazy && !module_backed(bit, dev, kv.first)))
                missing |= 1u << bit;
        }
    }
    return missing;
}

int64_t lora_scratch_floats(int T) {
    if (g_lazy) return g_boot_layers ? (int64_t) T * (std::max(g_max_r, g_rcap) + 1) : 0;
    return lora_kv_mask() == 0 ? 0 : (int64_t) T * (g_max_r + 1);
}

void lora_apply(int kind, int64_t layer, const void* x, const float* x2, int input, float* y, int T,
                const uint32_t* row_masks, uint32_t uniform, float* scratch, cudaStream_t stream, bool rows_only, int ldy,
                const uint32_t* row_slots, const float* uniform_w) {
    if (T < 1) return;
    const ModParams* m = module_of(kind, layer, row_masks, uniform);
    if (m == nullptr) return;
    if (ldy != 0 && ldy < m->V) throw std::runtime_error("lora: y's row stride is below the module's width");
    ModParams q = *m;
    q.ldy = ldy;
    q.weight = lora_weight_table(cur_device());
    q.row_slot = row_slots;
    if (uniform_w != nullptr)
        for (int i = 0; i < kAdapters; ++i) q.uw[i] = uniform_w[i];
    const ModParams* qp = &q;
    launch_group(&qp, &y, 1, x, x2, input, T, row_masks, uniform, scratch, stream, false, rows_only);
}

void lora_apply_bf16(int kind, int64_t layer, const void* x, const float* x2, int input, uint16_t* y, int T,
                     const uint32_t* row_masks, uint32_t uniform, float* scratch, cudaStream_t stream, bool rows_only,
                     const float* uniform_w) {
    if (T < 1) return;
    const ModParams* m = module_of(kind, layer, row_masks, uniform);
    if (m == nullptr) return;
    ModParams q = *m;
    q.weight = lora_weight_table(cur_device());
    if (uniform_w != nullptr)
        for (int i = 0; i < kAdapters; ++i) q.uw[i] = uniform_w[i];
    const ModParams* qp = &q;
    float* yf = reinterpret_cast<float*>(y);
    launch_group(&qp, &yf, 1, x, x2, input, T, row_masks, uniform, scratch, stream, true, rows_only);
}

void lora_apply_pair(int kind0, float* y0, int kind1, float* y1, int64_t layer, const float* x, int T,
                     const uint32_t* row_masks, uint32_t uniform, float* scratch, cudaStream_t stream, int ldy,
                     const uint32_t* row_slots, const float* uniform_w) {
    if (T < 1) return;
    const ModParams* ms[2];
    ModParams own[2];   // (the call's row stride, set on a copy: the tables are shared)
    float* ys[2];
    int nm = 0;
    if ((ms[nm] = module_of(kind0, layer, row_masks, uniform)) != nullptr) ys[nm++] = y0;
    if ((ms[nm] = module_of(kind1, layer, row_masks, uniform)) != nullptr) ys[nm++] = y1;
    const float* wt = lora_weight_table(cur_device());
    for (int i = 0; i < nm; ++i) {
        if (ldy != 0 && ldy < ms[i]->V) throw std::runtime_error("lora: y's row stride is below the module's width");
        own[i] = *ms[i];
        own[i].ldy = ldy;
        own[i].weight = wt;
        own[i].row_slot = row_slots;
        if (uniform_w != nullptr)
            for (int b = 0; b < kAdapters; ++b) own[i].uw[b] = uniform_w[b];
        ms[i] = &own[i];
    }
    if (nm > 0) launch_group(ms, ys, nm, x, nullptr, kLoraInF32, T, row_masks, uniform, scratch, stream);
}

// ---- the pool
void lora_pool_enable(int r_cap, int ab_v) {
    g_lazy = true;
    g_rcap = std::max(r_cap, 1);
    g_ab_v = std::max(g_ab_v, ab_v);
}
bool lora_pool_enabled() { return g_lazy; }
void lora_pool_boot(uint32_t mask) { g_boot = mask; }

void lora_pool_seal() {
    std::lock_guard<std::mutex> lk(g_mu);
    for (int bit = 0; bit < kAdapters; ++bit) plan_img(bit);
    g_rcap = std::max(g_rcap, widest_exact());
    g_boot_layers = lora_kv_mask() != 0;
    g_boot_head = lora_head_mask() != 0;
}

std::vector<LoraDevBytes> lora_pool_devices(int bit) {
    std::vector<LoraDevBytes> out;
    if (bit < 0 || bit >= kAdapters) return out;
    std::lock_guard<std::mutex> lk(g_mu);
    for (int d = 0; d < kDevices; ++d) {
        const bool run = g_dr[d].head || !g_dr[d].layers.empty();
        const size_t slots = g_xreg[d] ? xl_slots(bit) : 0;   // (the routed experts' VRAM slice cache)
        if (!run && slots == 0) continue;
        const DevGuard on(d);
        const uint64_t xb = slots != 0 ? xl_min_bytes(bit) : 0;   // (the minimum pool: it grows after the load)
        uint64_t lo = 0, hi = 0;
        const uint64_t gran = basalt::core::vmm::granularity();
        const bool img = run && gran != 0 && hull(bit, d, gran, lo, hi);
        if (!img && slots == 0) continue;
        LoraDevBytes b;
        b.dev = d;
        b.bytes = (img ? hi - lo : 0) + xb;
        b.xl = xb;
        const auto it = g_img[bit].dev.find(d);
        b.mapped = (it == g_img[bit].dev.end() ? 0 : pieces_bytes(it->second)) + (!g_xd[d][bit].chunks.empty() ? std::min(g_xd[d][bit].pool_span, xb) : 0);
        out.push_back(b);
    }
    return out;
}

uint64_t lora_arena_carve(int dev, uint64_t want, std::string& err) {   // (the arena itself: lora_arena.cu)
    if (dev < 0 || dev >= kDevices) { err = "lora: no such device"; return 0; }
    std::lock_guard<std::mutex> lk(g_mu);
    uint64_t held = 0;   // the pinned adapters' tables, mapped at the start, count against the arena
    for (int bit = 0; bit < kAdapters; ++bit) {
        const auto it = g_img[bit].dev.find(dev);
        if (it != g_img[bit].dev.end()) held += pieces_bytes(it->second);
        if (g_xd[dev][bit].plain) held += g_xd[dev][bit].pool_span;   // (a pinned adapter's expert slots)
    }
    return arena_detail::carve(dev, held, want, err);
}

bool lora_pool_map(int bit, int dev, std::string& err, bool tables) {
    if (bit < 0 || bit >= kAdapters || dev < 0 || dev >= kDevices) { err = "lora: no such adapter or device"; return false; }
    std::lock_guard<std::mutex> lk(g_mu);
    const DevGuard on(dev);
    if (tables && !map_img(bit, dev, err)) return false;
    if (xl_map(bit, dev, err)) return true;
    std::string ignore;
    if (tables) (void) unmap_img(bit, dev, ignore);
    return false;
}

bool lora_pool_unmap(int bit, int dev, std::string& err) {
    if (bit < 0 || bit >= kAdapters || dev < 0 || dev >= kDevices) { err = "lora: no such adapter or device"; return false; }
    std::lock_guard<std::mutex> lk(g_mu);
    const DevGuard on(dev);
    const bool xl = xl_unmap(bit, dev, err);
    return unmap_img(bit, dev, err) && xl;
}

int lora_pool_modules(int bit, std::string& kinds) {
    kinds.clear();
    if (bit < 0 || bit >= kAdapters) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    int n = 0;
    std::vector<int> seen;
    for (const auto& kv : g_host)
        for (const LoraModuleHost& m : kv.second)
            if (m.bit == bit) {
                ++n;
                if (std::find(seen.begin(), seen.end(), m.kind) == seen.end()) {
                    seen.push_back(m.kind);
                    kinds += std::string(kinds.empty() ? "" : ",") + basalt::models::qwen4exp::lora::kind_name((uint32_t) m.kind);
                }
            }
    return n;
}

bool lora_pool_serves(int64_t layer) {
    for (int d = 0; d < kDevices; ++d)
        if (key_on(d, key_of(layer < 0 ? 0 : 1, layer))) return true;
    return false;
}

void lora_pool_forget(int bit) {
    if (bit < 0 || bit >= kAdapters) return;
    std::lock_guard<std::mutex> lk(g_mu);
    std::string err;
    for (auto& kv : g_img[bit].dev) {
        const DevGuard on(kv.first);
        (void) unmap_img(bit, kv.first, err);
        if (kv.second.va != nullptr) (void) basalt::core::vmm::release_range(kv.second.va, kv.second.span);
    }
    g_img[bit] = Img{};
    xl_free(bit);
    for (auto it = g_host.begin(); it != g_host.end();) {
        auto& v = it->second;
        v.erase(std::remove_if(v.begin(), v.end(), [&](const LoraModuleHost& m) { return m.bit == bit; }), v.end());
        it = v.empty() ? g_host.erase(it) : std::next(it);
    }
}

bool lora_pool_add(std::vector<LoraModuleHost> modules, int bit, std::string& err, bool& changed) {
    changed = false;
    if (bit < 0 || bit >= kAdapters) { err = "lora: no such bit"; return false; }
    std::lock_guard<std::mutex> lk(g_mu);
    if (!g_lazy) { err = "lora: ADD needs --lora-lazy"; return false; }
    if (modules.empty()) { err = "lora: an adapter without modules"; return false; }
    for (const LoraModuleHost& m : modules) {
        if (m.bit != bit) { err = "lora: a module of another bit"; return false; }
        if (m.layer < 0) {
            if (!g_boot_head) { err = "lora: ADD of a head module: the engine started without a head adapter (no head hook is captured)"; return false; }
            if (m.in != g_head_n || m.out != g_head_v) { err = "lora: the head module's width differs from the head's"; return false; }
        } else {
            if (!g_boot_layers) { err = "lora: ADD of a layer module: the engine started without layer adapters (no scratch or row masks exist)"; return false; }
            bool on = false;
            for (int d = 0; d < kDevices && !on; ++d) on = key_on(d, key_of(m.kind, m.layer));
            if (!on) { err = "lora: layer " + std::to_string(m.layer) + " is run on no device"; return false; }
        }
    }
    // the stale modules of a retired adapter that held this bit (forgotten: its host copy is gone) leave the layouts now; then the new ones join
    changed = true;
    relayout();
    bool ok = true;
    for (LoraModuleHost& m : modules) {
        ok = ok && add_module(std::move(m), err);
        if (!ok) break;
    }
    if (ok && widest_exact() > g_rcap) {
        err = "lora: the packed rank " + std::to_string(widest_exact()) + " is over the scratch's " + std::to_string(g_rcap) + " (--lora-r-cap)";
        ok = false;
    }
    if (ok) plan_img(bit);
    for (int d = 0; ok && d < kDevices; ++d) {
        if (!g_dr[d].head && g_dr[d].layers.empty()) continue;
        const DevGuard on(d);
        ok = rebuild_dev(d, err);
    }
    for (int d = 0; ok && d < kDevices; ++d) {   // the routed experts' tables on the devices that compute them
        if (!g_xreg[d] || !g_xs[bit].on) continue;
        const DevGuard on(d);
        ok = xl_tables(bit, d, err);
    }
    if (ok) return true;
    // back to without the adapter
    for (auto& kv : g_img[bit].dev) {
        const DevGuard on(kv.first);
        std::string ignore;
        (void) unmap_img(bit, kv.first, ignore);
        if (kv.second.va != nullptr) (void) basalt::core::vmm::release_range(kv.second.va, kv.second.span);
    }
    g_img[bit] = Img{};
    xl_free(bit);
    for (auto& kv : g_host) kv.second.erase(std::remove_if(kv.second.begin(), kv.second.end(), [&](const LoraModuleHost& m) { return m.bit == bit; }), kv.second.end());
    for (auto it = g_host.begin(); it != g_host.end();) it = it->second.empty() ? g_host.erase(it) : std::next(it);
    relayout();
    for (int d = 0; d < kDevices; ++d) {
        if (!g_dr[d].head && g_dr[d].layers.empty()) continue;
        const DevGuard on(d);
        std::string ignore;
        (void) rebuild_dev(d, ignore);
    }
    return false;
}

// ---- the routed experts' slices
void lora_xl_set_cache_mib(int mib) { g_xl_cache_mib = std::max(mib, 0); }

bool lora_xl_args(int dev, XlTables& out) {
    out = XlTables{};
    if (dev < 0 || dev >= kDevices) return false;
    std::lock_guard<std::mutex> lk(g_mu);
    std::string err;
    if (!weight_ensure_locked(dev, err)) throw std::runtime_error(err);
    if (!xl_register(dev, err)) throw std::runtime_error(err);
    if (!g_xreg[dev]) return false;
    for (int bit = 0; bit < kAdapters && out.n_tab < kXloraMaxTables; ++bit) {
        const XlStore& st = g_xs[bit];
        if (!st.on || g_xd[dev][bit].tab == nullptr) continue;
        const int i = out.n_tab++;
        out.xtab[i] = g_xd[dev][bit].tab;
        out.xtab_host[i] = st.host.data();
        out.mask[i] = 1u << bit;
        out.s_gu[i] = st.s_gu;
        out.s_dn[i] = st.s_dn;
        out.rank = st.rank; out.H = st.H; out.I = st.I; out.n_expert = st.E;
    }
    out.n_layers = kXlLayers;
    out.xhit = g_xhit[dev];
    return out.n_tab > 0;
}

// the hit counts of every loaded cache since the last call (zeroed here), and how many slices the next lora_xl_apply would move
int lora_xl_prepare() {
    std::lock_guard<std::mutex> lk(g_mu);
    int total = 0;
    for (int d = 0; d < kDevices; ++d) {
        if (!g_xreg[d] || g_xhit[d] == nullptr) continue;
        for (int bit = 0; bit < kAdapters; ++bit) {
            XlDev& x = g_xd[d][bit];
            if (!g_xs[bit].on || x.chunks.empty()) continue;
            const size_t n = (size_t) kXlLayers * g_xs[bit].E;
            uint32_t* h = g_xhit[d] + (size_t) bit * n;
            bool any = false;
            for (size_t i = 0; i < n; ++i) {
                const uint32_t c = __atomic_exchange_n(&h[i], 0u, __ATOMIC_RELAXED);
                x.pend[i] += c;
                any = any || x.pend[i] != 0;
            }
            if (!any && !x.cache.wants_fill()) continue;
            XlCache probe = x.cache;
            const int k = (int) probe.plan(x.pend.data(), kXlMovesPerApply).size();
            if (k == 0) {   // nothing to move: the round is accounted here (hits, misses, heat), no drain
                x.cache = std::move(probe);
                std::fill(x.pend.begin(), x.pend.end(), 0u);
            }
            total += k;
        }
    }
    return total;
}

// move the slices lora_xl_prepare counted: copy into slots, then the table entries; no window may be in flight
bool lora_xl_apply(std::string& err, int* moved) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (moved) *moved = 0;
    for (int d = 0; d < kDevices; ++d) {
        if (!g_xreg[d]) continue;
        for (int bit = 0; bit < kAdapters; ++bit) {
            XlDev& x = g_xd[d][bit];
            const XlStore& st = g_xs[bit];
            if (!st.on || x.chunks.empty()) continue;
            bool any = false;
            for (uint32_t c : x.pend) any = any || c != 0;
            if (!any && !x.cache.wants_fill()) continue;
            const std::vector<XlMove> moves = x.cache.plan(x.pend.data(), kXlMovesPerApply);
            std::fill(x.pend.begin(), x.pend.end(), 0u);
            if (moves.empty()) continue;
            const DevGuard on(d);
            if (g_xstream[d] == nullptr && cudaStreamCreateWithFlags(&g_xstream[d], cudaStreamNonBlocking) != cudaSuccess) {
                (void) cudaGetLastError();
                g_xstream[d] = nullptr;
            }
            bool ok = cudaDeviceSynchronize() == cudaSuccess;
            for (const XlMove& m : moves)
                ok = ok && cudaMemcpyAsync(xl_slot(x, st.sb, m.slot), (const void*) (uintptr_t) st.host[(size_t) m.slice], st.sb, cudaMemcpyHostToDevice,
                                           g_xstream[d]) == cudaSuccess;
            ok = ok && cudaStreamSynchronize(g_xstream[d]) == cudaSuccess;
            for (const XlMove& m : moves) {   // (the evicted slice back to its host address, the new one on its slot; one copy of the table)
                if (m.evict >= 0) x.tabh[(size_t) m.evict] = st.host[(size_t) m.evict];
                x.tabh[(size_t) m.slice] = (uint64_t) (uintptr_t) (xl_slot(x, st.sb, m.slot));
            }
            ok = ok && cudaMemcpy(x.tab, x.tabh.data(), x.tabh.size() * 8, cudaMemcpyHostToDevice) == cudaSuccess;
            if (!ok) {   // all slices back on the host addresses, an empty cache
                err = std::string("lora: expert slice promotion: ") + cudaGetErrorString(cudaGetLastError());
                (void) cudaDeviceSynchronize();
                std::string ignore;
                (void) xl_tab_reset(bit, d, ignore);
                x.cache.reset(kXlLayers * st.E, (int) xl_slots(bit));
                return false;
            }
            if (moved) *moved += (int) moves.size();
        }
    }
    return true;
}

uint32_t lora_xl_bits() {
    std::lock_guard<std::mutex> lk(g_mu);
    uint32_t m = 0;
    for (int bit = 0; bit < kAdapters; ++bit) m |= g_xs[bit].on ? 1u << bit : 0u;
    return m;
}

void lora_xl_set_reclaim(ArenaReclaim fn) { g_xl_reclaim = std::move(fn); }

// arena-backed pools on `dev`: the loaded ones below their cache size (a pinned adapter's pool is a plain allocation: it neither grows nor shrinks)
uint32_t lora_xl_growable() {
    std::lock_guard<std::mutex> lk(g_mu);
    uint32_t m = 0;
    for (int d = 0; d < kDevices && d < 32; ++d)
        for (int bit = 0; bit < kAdapters; ++bit) {
            const XlDev& x = g_xd[d][bit];
            if (!g_xs[bit].on || x.chunks.empty() || x.plain) continue;
            const DevGuard on(d);
            if (x.chunks.size() < xl_geom(bit).max_c) m |= 1u << d;
        }
    return m;
}

uint64_t lora_xl_grow(int dev, uint64_t keep, std::string& err) {
    if (dev < 0 || dev >= kDevices) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    if (!lora_arena_state(dev).on) return 0;
    const DevGuard on(dev);
    uint64_t added = 0;
    for (int bit = 0; bit < kAdapters; ++bit) {
        XlDev& x = g_xd[dev][bit];
        const XlStore& st = g_xs[bit];
        if (!st.on || x.chunks.empty() || x.plain) continue;
        const XlGeom G = xl_geom(bit);
        const uint64_t k = xl_sz_grow(x.chunks.size(), G.max_c, lora_arena_state(dev).free / G.cb, (keep + G.cb - 1) / G.cb);
        for (uint64_t i = 0; i < k; ++i) {
            if (!xl_add_chunk(bit, dev, err)) break;
            added += G.cb;
        }
        x.cache.grow((int) xl_have_slots(x, bit));
    }
    return added;
}

uint64_t lora_xl_shrinkable(int dev) {
    if (dev < 0 || dev >= kDevices) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    const DevGuard on(dev);
    uint64_t n = 0;
    for (int bit = 0; bit < kAdapters; ++bit) {
        const XlDev& x = g_xd[dev][bit];
        if (!g_xs[bit].on || x.chunks.empty() || x.plain) continue;
        const XlGeom G = xl_geom(bit);
        n += xl_sz_shrink(x.chunks.size(), G.min_c, x.chunks.size()) * G.cb;
    }
    return n;
}

uint64_t lora_xl_shrink(int dev, uint64_t bytes, std::string& err) {
    if (dev < 0 || dev >= kDevices) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    const DevGuard on(dev);
    uint64_t freed = 0;
    for (int bit = 0; bit < kAdapters && freed < bytes; ++bit) {
        XlDev& x = g_xd[dev][bit];
        const XlStore& st = g_xs[bit];
        if (!st.on || x.chunks.empty() || x.plain) continue;
        const XlGeom G = xl_geom(bit);
        const uint64_t k = xl_sz_shrink(x.chunks.size(), G.min_c, (bytes - freed + G.cb - 1) / G.cb);
        if (k == 0) continue;
        if (cudaDeviceSynchronize() != cudaSuccess) {   // (no kernel reads a slot from here)
            err = std::string("lora: expert slice pool: ") + cudaGetErrorString(cudaGetLastError());
            return freed;
        }
        const size_t keep_c = x.chunks.size() - k, keep_slots = (size_t) std::min<uint64_t>(xl_slots(bit), keep_c * x.spc);
        for (const int sl : x.cache.shrink((int) keep_slots)) x.tabh[(size_t) sl] = st.host[(size_t) sl];   // (the coldest: the last slots)
        if (cudaMemcpy(x.tab, x.tabh.data(), x.tabh.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = std::string("lora: expert slice table: ") + cudaGetErrorString(cudaGetLastError());
            std::string ignore;
            (void) xl_tab_reset(bit, dev, ignore);
            x.cache.reset(kXlLayers * st.E, (int) keep_slots);
            return freed;
        }
        xl_drop_chunks(dev, x, keep_c);
        freed += k * G.cb;
    }
    return freed;
}

uint64_t lora_xl_pool_bytes(int dev) {
    if (dev < 0 || dev >= kDevices) return 0;
    std::lock_guard<std::mutex> lk(g_mu);
    uint64_t n = 0;
    for (int bit = 0; bit < kAdapters; ++bit) n += g_xs[bit].on && !g_xd[dev][bit].chunks.empty() ? g_xd[dev][bit].pool_span : 0;
    return n;
}

std::string lora_xl_round_stats() {
    std::lock_guard<std::mutex> lk(g_mu);
    static uint64_t last_h[kDevices], last_m[kDevices];
    std::string s;
    for (int d = 0; d < kDevices; ++d) {
        if (!g_xreg[d]) continue;
        uint64_t h = 0, m = 0;
        for (int bit = 0; bit < kAdapters; ++bit)
            if (g_xs[bit].on) { h += g_xd[d][bit].cache.hits; m += g_xd[d][bit].cache.misses; }
        const uint64_t dh = h - last_h[d], dm = m - last_m[d];
        last_h[d] = h;
        last_m[d] = m;
        char b[96];
        std::snprintf(b, sizeof b, "CUDA%d %llu hits %llu misses (%.1f%% miss)", d, (unsigned long long) dh, (unsigned long long) dm,
                      dh + dm != 0 ? 100.0 * (double) dm / (double) (dh + dm) : 0.0);
        s += (s.empty() ? "" : ", ") + std::string(b);
    }
    return s;
}

std::string lora_xl_status() {
    std::lock_guard<std::mutex> lk(g_mu);
    std::string s = "[";
    for (int d = 0; d < kDevices; ++d)
        for (int bit = 0; bit < kAdapters; ++bit) {
            const XlDev& x = g_xd[d][bit];
            if (!g_xreg[d] || !g_xs[bit].on) continue;
            s += std::string(s.size() > 1 ? "," : "") + "{\"bit\":" + std::to_string(bit) + ",\"dev\":" + std::to_string(d) + ",\"pool\":" + std::to_string(x.pool_span) + ",\"slots\":" +
                 std::to_string(x.cache.n_slots()) + ",\"used\":" + std::to_string(x.cache.used()) + ",\"hits\":" + std::to_string(x.cache.hits) +
                 ",\"misses\":" + std::to_string(x.cache.misses) + ",\"promotions\":" + std::to_string(x.cache.promotions) + ",\"evictions\":" +
                 std::to_string(x.cache.evictions) + "}";
        }
    return s + "]";
}

uint32_t lora_kind_mask(const int* kinds, int n, int64_t lb, int64_t le) {
    uint32_t m = 0;
    for (const auto& kv : g_layout) {
        const int64_t layer = kv.first % 4096 - 1;
        if (layer < lb || layer >= le) continue;
        for (int i = 0; i < n; ++i)
            if (kv.first / 4096 == kinds[i]) m |= kv.second.mask;
    }
    return m;
}

}  // namespace basalt::kernels

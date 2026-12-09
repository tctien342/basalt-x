// src/models/qwen4exp/kernels/lora.cu - see include/basalt/models/qwen4exp/kernels/lora.hpp.
#include "basalt/core/device_copy.hpp"
#include "basalt/models/qwen4exp/kernels/lora.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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
    const uint16_t* a[kAdapters];
    const uint16_t* b[kAdapters];
    int rank[kAdapters];
    int off[kAdapters];   // the adapter's first entry in a row's packed A x
    float scale[kAdapters];
    uint32_t mask = 0;
    int R = 0;            // the packed width: every adapter's rank
    int N = 0, V = 0;     // in, out
    int ldy = 0;          // y's row stride (0: V); set per call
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
std::map<int, ModParams> g_dev[kDevices];            // process lifetime; never changed after a capture reads it

int cur_device() {
    int d = -1;
    return cudaGetDevice(&d) == cudaSuccess && d >= 0 && d < kDevices ? d : -1;
}

__device__ __forceinline__ float bf16f(uint16_t x) { return __uint_as_float((uint32_t) x << 16); }

// one block per row: u[t, off_i + j] = scale_i * A_i[j] . x_t for each adapter i of the row's mask
template <int IN>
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
        for (int j = warp; j < p.rank[i]; j += nw) {
            const uint16_t* a = p.a[i] + (size_t) j * p.N;
            float s = 0.0f;
            for (int k = lane; k < p.N; k += 32) s += bf16f(a[k]) * xs[k];
            for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (lane == 0) u[(size_t) t * p.R + p.off[i] + j] = p.scale[i] * s;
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
template <bool Y16>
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
            const uint16_t* b = p.b[i] + (size_t) v * p.rank[i];
            const float* ut = u + (size_t) t * p.R + p.off[i];
            for (int j = 0; j < p.rank[i]; ++j) acc += bf16f(b[j]) * ut[j];
        }
        store_y<Y16>(y, (size_t) t * (p.ldy ? p.ldy : p.V) + v, acc);
    }
}

__device__ __forceinline__ void bf16x8(const uint4 v, float* f) {
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        f[2 * e] = __uint_as_float(w[e] << 16);
        f[2 * e + 1] = __uint_as_float(w[e] & 0xFFFF0000u);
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
template <int IN>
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
    const uint16_t* a = P.a[i] + (size_t) (cc - P.off[i]) * P.N;
    float acc[DROWS];
#pragma unroll
    for (int r = 0; r < DROWS; ++r) acc[r] = 0.0f;
    for (int k = lane * 8; k < P.N; k += 256) {
        float af[8];
        bf16x8(*reinterpret_cast<const uint4*>(a + k), af);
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
        if (lane == 0) u[(size_t) (t0 + r) * R + c] = P.scale[i] * s;
    }
}

// one thread per output of the concatenation over a tile of UP_ROWS rows: y[t, v] += B_i[v] . u[t, ..] over the
// row's adapters; a row without one of the module's adapters is not written
template <bool Y16>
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
        const uint16_t* b = P.b[i] + (size_t) v * rank;
        const float* ui = u + p.uoff[mi] + P.off[i];
        int j = 0;
        if ((rank & 7) == 0)
            for (; j < rank; j += 8) {
                float bf[8];
                bf16x8(*reinterpret_cast<const uint4*>(b + j), bf);
#pragma unroll
                for (int r = 0; r < UP_ROWS; ++r) {
                    if (!((mr[r] >> i) & 1u)) continue;
                    const float* ut = ui + (size_t) (t0 + r) * R + j;
#pragma unroll
                    for (int e = 0; e < 8; ++e) acc[r] += bf[e] * ut[e];
                }
            }
        for (; j < rank; ++j) {
            const float bj = bf16f(b[j]);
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

bool add_module(LoraModuleHost m, std::string& err) {
    const int k = key_of(m.kind, m.layer);
    ModParams& p = g_layout[k];
    if (m.bit < 0 || m.bit >= kAdapters || ((p.mask >> m.bit) & 1u) || m.rank < 1 || m.in < 1 || m.out < 1 ||
        m.a.size() != (size_t) m.rank * m.in || m.b.size() != (size_t) m.out * m.rank || m.in > 16384 ||
        (p.mask != 0 && (p.N != m.in || p.V != m.out))) {
        err = "lora: a module of the wrong shape (kind " + std::to_string(m.kind) + ", layer " + std::to_string(m.layer) + ")";
        return false;
    }
    p.N = m.in;
    p.V = m.out;
    p.mask |= 1u << m.bit;
    p.rank[m.bit] = m.rank;
    p.off[m.bit] = p.R;
    p.scale[m.bit] = m.scale;
    p.R += m.rank;
    g_max_r = std::max(g_max_r, p.R);
    if (m.kind == kGdnAKind || m.kind == kGdnBKind) g_ab_v = std::max(g_ab_v, m.out);
    g_host[k].push_back(std::move(m));
    return true;
}

// the modules of `keys` not yet on device d, in one allocation
bool upload(int d, const std::vector<int>& keys, std::string& err, uint64_t* bytes) {
    uint64_t total = 0, resident = 0;
    for (int k : keys)
        for (const LoraModuleHost& m : g_host[k]) {
            const uint64_t b = ((m.a.size() + m.b.size()) * 2 + 255) / 256 * 256;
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
            uint8_t* b = a + m.a.size() * 2;
            at += ((m.a.size() + m.b.size()) * 2 + 255) / 256 * 256;
            if (basalt::core::device_copy(a, m.a.data(), m.a.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
                basalt::core::device_copy(b, m.b.data(), m.b.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
                err = std::string("lora: upload: ") + cudaGetErrorString(cudaGetLastError());
                return false;   // (the allocation stays: process lifetime, as the uploaded ones)
            }
            p.a[m.bit] = (const uint16_t*) a;
            p.b[m.bit] = (const uint16_t*) b;
        }
        g_dev[d][k] = p;
    }
    return true;
}

void launch(const ModParams& p, const void* x, const float* x2, int input, float* y, int T, const uint32_t* row_masks,
            uint32_t uniform, float* scratch, cudaStream_t s, bool y16) {
    const size_t smem = (size_t) p.N * sizeof(float);
    if (input == kLoraInF16)
        lora_down<kLoraInF16><<<(unsigned) T, THREADS, smem, s>>>(p, x, x2, row_masks, uniform, scratch, T);
    else if (input == kLoraInSwiglu)
        lora_down<kLoraInSwiglu><<<(unsigned) T, THREADS, smem, s>>>(p, x, x2, row_masks, uniform, scratch, T);
    else
        lora_down<kLoraInF32><<<(unsigned) T, THREADS, smem, s>>>(p, x, x2, row_masks, uniform, scratch, T);
    const dim3 up_grid((unsigned) ((p.V + THREADS - 1) / THREADS), (unsigned) ((T + UP_ROWS - 1) / UP_ROWS));
    if (y16) lora_up<true><<<up_grid, THREADS, 0, s>>>(p, y, scratch, T);
    else lora_up<false><<<up_grid, THREADS, 0, s>>>(p, y, scratch, T);
    const cudaError_t st = cudaPeekAtLastError();
    if (st != cudaSuccess) throw std::runtime_error(std::string("lora: launch: ") + cudaGetErrorString(st));
}

// modules of one input: the window kernels (one launch pair), else each module's row kernels
void launch_group(const ModParams* const* ms, float* const* ys, int nm, const void* x, const float* x2, int input, int T,
                  const uint32_t* row_masks, uint32_t uniform, float* scratch, cudaStream_t s, bool y16 = false, bool rows_only = false) {
    bool win = lora_window_path(T, rows_only) && ((uintptr_t) x & 15) == 0 && ((uintptr_t) x2 & 15) == 0;
    for (int i = 0; i < nm; ++i) win = win && ms[i]->N % 8 == 0 && ms[i]->N == ms[0]->N;
    if (!win) {
        for (int i = 0; i < nm; ++i) launch(*ms[i], x, x2, input, ys[i], T, row_masks, uniform, scratch, s, y16);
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
    const dim3 gd((unsigned) ((g.uoff[nm] + DW - 1) / DW), (unsigned) ((T + DROWS - 1) / DROWS));
    if (input == kLoraInF16)
        lora_down_win<kLoraInF16><<<gd, DW * 32, 0, s>>>(g, x, x2, row_masks, uniform, scratch, T);
    else if (input == kLoraInSwiglu)
        lora_down_win<kLoraInSwiglu><<<gd, DW * 32, 0, s>>>(g, x, x2, row_masks, uniform, scratch, T);
    else
        lora_down_win<kLoraInF32><<<gd, DW * 32, 0, s>>>(g, x, x2, row_masks, uniform, scratch, T);
    const dim3 up_grid((unsigned) ((g.voff[nm] + THREADS - 1) / THREADS), (unsigned) ((T + UP_ROWS - 1) / UP_ROWS));
    if (y16) lora_up_win<true><<<up_grid, THREADS, 0, s>>>(g, scratch, T);
    else lora_up_win<false><<<up_grid, THREADS, 0, s>>>(g, scratch, T);
    const cudaError_t st = cudaPeekAtLastError();
    if (st != cudaSuccess) throw std::runtime_error(std::string("lora: launch: ") + cudaGetErrorString(st));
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
        const int64_t v = n_vocab > 0 ? n_vocab : (h.rank > 0 ? (int64_t) (h.b.size() / (size_t) h.rank) : 0);
        LoraModuleHost m;
        m.kind = kHeadKind; m.layer = -1; m.bit = h.bit; m.rank = h.rank; m.scale = h.scale;
        m.in = (int) n_embd; m.out = (int) v;
        m.a = std::move(h.a);
        m.b = std::move(h.b);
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
    return upload(d, {key_of(kHeadKind, -1)}, err, nullptr);
}

// the widest module's packed rank, or the widest pair's of one input
static int widest_r() {
    int r = g_max_r;
    for (const auto& kv : g_layout) {
        const int p = partner_of(kv.first / 4096);
        const auto it = p < 0 ? g_layout.end() : g_layout.find(key_of(p, kv.first % 4096 - 1));
        if (it != g_layout.end()) r = std::max(r, kv.second.R + it->second.R);
    }
    return r;
}

int64_t lora_head_scratch_floats(int T) { return (int64_t) T * (widest_r() + 1) + (int64_t) 2 * T * g_ab_v; }

float* lora_ab_delta(float* scratch, int T) { return scratch + (size_t) T * (widest_r() + 1); }

void lora_head_apply(float* logits, const float* h, int T, const uint32_t* row_masks, float* scratch,
                     cudaStream_t stream) {
    lora_apply(kHeadKind, -1, h, nullptr, kLoraInF32, logits, T, row_masks, 0, scratch, stream);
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
        if (layer >= 0 && layer >= lb && layer < le) keys.push_back(kv.first);
    }
    if (keys.empty()) return true;
    const int d = cur_device();
    if (d < 0) { err = "lora: unsupported CUDA device"; return false; }
    std::lock_guard<std::mutex> lk(g_mu);
    return upload(d, keys, err, bytes);
}

int64_t lora_scratch_floats(int T) { return lora_kv_mask() == 0 ? 0 : (int64_t) T * (g_max_r + 1); }

void lora_apply(int kind, int64_t layer, const void* x, const float* x2, int input, float* y, int T,
                const uint32_t* row_masks, uint32_t uniform, float* scratch, cudaStream_t stream, bool rows_only, int ldy) {
    if (T < 1) return;
    const ModParams* m = module_of(kind, layer, row_masks, uniform);
    if (m == nullptr) return;
    if (ldy != 0 && ldy < m->V) throw std::runtime_error("lora: y's row stride is below the module's width");
    ModParams q = *m;
    q.ldy = ldy;
    const ModParams* qp = &q;
    launch_group(&qp, &y, 1, x, x2, input, T, row_masks, uniform, scratch, stream, false, rows_only);
}

void lora_apply_bf16(int kind, int64_t layer, const void* x, const float* x2, int input, uint16_t* y, int T,
                     const uint32_t* row_masks, uint32_t uniform, float* scratch, cudaStream_t stream, bool rows_only) {
    if (T < 1) return;
    const ModParams* m = module_of(kind, layer, row_masks, uniform);
    float* yf = reinterpret_cast<float*>(y);
    if (m != nullptr) launch_group(&m, &yf, 1, x, x2, input, T, row_masks, uniform, scratch, stream, true, rows_only);
}

void lora_apply_pair(int kind0, float* y0, int kind1, float* y1, int64_t layer, const float* x, int T,
                     const uint32_t* row_masks, uint32_t uniform, float* scratch, cudaStream_t stream, int ldy) {
    if (T < 1) return;
    const ModParams* ms[2];
    ModParams own[2];   // (the call's row stride, set on a copy: the tables are shared)
    float* ys[2];
    int nm = 0;
    if ((ms[nm] = module_of(kind0, layer, row_masks, uniform)) != nullptr) ys[nm++] = y0;
    if ((ms[nm] = module_of(kind1, layer, row_masks, uniform)) != nullptr) ys[nm++] = y1;
    for (int i = 0; i < nm; ++i) {
        if (ldy != 0 && ldy < ms[i]->V) throw std::runtime_error("lora: y's row stride is below the module's width");
        own[i] = *ms[i];
        own[i].ldy = ldy;
        ms[i] = &own[i];
    }
    if (nm > 0) launch_group(ms, ys, nm, x, nullptr, kLoraInF32, T, row_masks, uniform, scratch, stream);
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

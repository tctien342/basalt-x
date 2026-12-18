// src/models/mistral5/kernels/kvtier.cu - the host KV tier's kernels (basalt/models/mistral5/kvtier_kernels.hpp): the write-through
// of new rows to the pinned pool and the card's ring, and the classify + gather of a call's selected positions through the hit
// cache. The host reference of the same algorithm is src/models/mistral5/kvtier_sim.hpp; the two must agree bit for bit.
#include "basalt/models/mistral5/kvtier_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <climits>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 kvtier ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kSelThreads = 1024;   // the select block: its scans assume 32 warps

// The pool cell of position p (-1: the page is not backed).
__device__ __forceinline__ int64_t cell_of(const PoolView& pool, const TierShape& s, int64_t p) {
    const int64_t pg = p / s.page_cells;
    if (p < 0 || pg >= pool.pages) return -1;
    const int32_t page = pool.page_table[pg];
    return page < 0 ? -1 : (int64_t) page * s.page_cells + p % s.page_cells;
}

__device__ __forceinline__ uint8_t* pool_row(const PoolView& pool, int layer, int64_t cell) {
    return pool.base + ((int64_t) layer * pool.cells + cell) * kTierRowBytes;
}

__device__ __forceinline__ int ring_row(const TierShape& s, int64_t p) { return s.sinks + (int) ((p - s.sinks) % s.ring); }

// A 528-byte row (33 x 16) by one warp.
__device__ __forceinline__ void load_row(const uint8_t* src, int lane, uint4& a, uint4& b, bool through_l2) {
    const uint4* v = reinterpret_cast<const uint4*>(src);
    if (through_l2) {
        a = __ldcg(v + lane);
        if (lane == 0) b = __ldcg(v + 32);
    } else {
        a = v[lane];
        if (lane == 0) b = v[32];
    }
}
__device__ __forceinline__ void store_row(uint8_t* dst, int lane, const uint4& a, const uint4& b) {
    uint4* v = reinterpret_cast<uint4*>(dst);
    v[lane] = a;
    if (lane == 0) v[32] = b;
}

// ---------------------------------------------------------------------------------------------------- commit

// Block of one warp per row.
__global__ void __launch_bounds__(32) commit_kernel(const uint8_t* __restrict__ staging, const int32_t* __restrict__ pos, int rows,
                                                    int layer, TierShape s, PoolView pool, LayerCacheView c, TierStats* st) {
    const int r = blockIdx.x, lane = threadIdx.x;
    const int32_t p = pos[r];
    if (p < 0) return;
    uint4 a, b = make_uint4(0, 0, 0, 0);
    load_row(staging + (size_t) r * kTierRowBytes, lane, a, b, false);
    const int64_t cell = cell_of(pool, s, p);
    if (cell >= 0) {
        store_row(pool_row(pool, layer, cell), lane, a, b);   // the write-through
    } else if (lane == 0 && st) {
        atomicAdd(&st->errors, 1ull);
    }
    // a ring row several rows of the call map to takes the last of them
    const bool superseded = p >= s.sinks && r + s.ring < rows;
    if (!superseded) {
        const int row = p < s.sinks ? p : ring_row(s, p);
        store_row(c.rows + (size_t) row * kTierRowBytes, lane, a, b);
        if (lane == 0) c.tag[row] = p;
    }
    // an LRU copy of the position (an older content of it) must not outlive the rewrite
    if (lane == 0 && p < c.map_positions) {
        const int32_t m = c.map[p];
        const int lru0 = s.sinks + s.ring;
        if (m >= lru0 && m < s.rows() && c.tag[m] == p) {
            c.tag[m] = -1;
            c.stamp[m - lru0] = 0;
        }
    }
    if (cell >= 0) __threadfence_system();
}

// ---------------------------------------------------------------------------------------------------- select

// The position of entry e (row e / top_k, slot e % top_k), -1 for a slot past the row's keys.
__device__ __forceinline__ int32_t entry_pos(const int32_t* pos, const int32_t* sel, int top_k, int e) {
    const int r = e / top_k, i = e - r * top_k;
    const int64_t n = (int64_t) pos[r] + 1;
    const int64_t nk = n > top_k ? top_k : n;
    if (i >= nk) return -1;
    return n > top_k ? sel[e] : i;
}

// The exclusive prefix sum of one int a thread over the block (32 warps); `total` the block's sum. wsum: 32 ints of shared memory.
__device__ __forceinline__ int block_excl_scan(int v, int* wsum, int& total) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wsum[w] = x;
    __syncthreads();
    if (w == 0) {
        int t = wsum[lane];
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, t, o);
            if (lane >= o) t += y;
        }
        wsum[lane] = t;
    }
    __syncthreads();
    const int excl = (x - v) + (w > 0 ? wsum[w - 1] : 0);
    total = wsum[31];
    __syncthreads();   // wsum is free for the next scan
    return excl;
}

__device__ __forceinline__ int warp_sum_i(int v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

constexpr int kChunk = kSelEntries / kSelThreads;    // entries a thread classifies (contiguous: owners stay in entry order)
constexpr int kVChunk = kSelMaxLru / kSelThreads;    // LRU rows a thread scans (contiguous: victims stay in row order)
static_assert(kChunk == 16 && kVChunk == 16, "the unrolled loops below are written for 16");

struct SelArgs {
    KvtSelSeg seg[kMaxSelSegs];
};

// One block a segment (a slot's rows of one layer). The work is the same as the host reference's (kvtier_sim.hpp) step for step; what
// is different from a plain port is the schedule: every thread issues all of its loads of a step before it uses one (a step's
// dependent chain is a few global round trips, not 16), the victims are found by a radix select over the stamps' RANGE (a few passes
// of a few buckets, not four of 256 on mostly equal bytes), and the stamps stay in registers from the first scan to the last.
// kSplit (version 3): step 4 writes only the cache's tags, stamps and map and leaves a fetch list in the scratch (owners[i] = the pool cell,
// victims[i] = the LRU row, the count after both lists); fetch_kernel moves the bytes with many blocks a segment. One block alone moves
// pool rows at ~1.7 GB/s (c1 window: 626 us an 8-row call, 8.6 ms a 4-slot x 4-row window at 80% hit); the link takes ~5 GB/s.
template <bool kSplit>
__global__ void __launch_bounds__(kSelThreads) select_kernel(SelArgs args, int layer, TierShape s, TierStats* st) {
    __shared__ uint32_t hist[256];
    __shared__ int wsum[32];
    __shared__ uint32_t sh_mn[32], sh_mx[32];
    __shared__ uint32_t sh_lo, sh_hi, sh_digit, sh_need;
    __shared__ int sh_flag, sh_found;
    __shared__ unsigned int cnt[6];   // sink, ring, lru hits, misses, fetched, errors
    const KvtSelSeg& g = args.seg[blockIdx.x];
    const int32_t* __restrict__ pos = g.pos;
    const int32_t* __restrict__ sel = g.sel;
    int32_t* __restrict__ out_idx = g.out_idx;
    const PoolView pool = g.pool;
    const LayerCacheView c = g.cache;
    const int rows = g.rows;
    const int tid = threadIdx.x, T = kSelThreads;
    const int K = s.top_k, N = rows * K, lru0 = s.sinks + s.ring, total_rows = s.rows();
    int32_t* const owners = static_cast<int32_t*>(g.scratch);   // [N] the position each owner fetches
    int32_t* const victims = owners + (size_t) N;               // [lru] the rows that go
    const uint32_t now = *c.clock + 1u;
    if (tid < 6) cnt[tid] = 0;
    if (tid == 0) sh_flag = 0;
    __syncthreads();

    // 1. classify: sinks, ring, LRU hits get their row; a miss claims its position (the lowest entry wins, so the owner of a
    //    position shared by several rows does not depend on thread order), an LRU hit is refreshed.
    const int chunk = (N + T - 1) / T, e0 = tid * chunk;
    unsigned miss = 0;
    int c_sink = 0, c_ring = 0, c_lru = 0, c_miss = 0, c_err = 0;
    {
        int32_t pp[kChunk], row[kChunk], mp[kChunk];
#pragma unroll
        for (int q = 0; q < kChunk; ++q) pp[q] = (q < chunk && e0 + q < N) ? entry_pos(pos, sel, K, e0 + q) : -2;   // -2: no entry, -1: past the keys
#pragma unroll
        for (int q = 0; q < kChunk; ++q) {   // the sinks' and the ring's tag
            const int32_t p = pp[q];
            row[q] = -1;
            if (p >= 0) {
                const int rr = p < s.sinks ? p : ring_row(s, p);
                if (c.tag[rr] == p) row[q] = rr;
            }
        }
#pragma unroll
        for (int q = 0; q < kChunk; ++q) {   // the LRU's map
            const int32_t p = pp[q];
            mp[q] = -1;
            if (p >= 0 && row[q] < 0) {
                if (p < c.map_positions) mp[q] = c.map[p];
                else row[q] = -3;
            }
        }
#pragma unroll
        for (int q = 0; q < kChunk; ++q) {   // and the tag it points at
            const int32_t m = mp[q];
            if (m >= lru0 && m < total_rows) {
                if (c.tag[m] == pp[q]) row[q] = m;
            }
        }
#pragma unroll
        for (int q = 0; q < kChunk; ++q) {
            const int32_t p = pp[q];
            if (p == -2) continue;
            const int e = e0 + q;
            if (p == -1) {
                out_idx[e] = 0;
            } else if (row[q] == -3) {
                out_idx[e] = 0;
                ++c_err;
            } else if (row[q] >= 0) {
                out_idx[e] = row[q];
                if (row[q] >= lru0) {
                    ++c_lru;
                    c.stamp[row[q] - lru0] = now;
                } else if (p < s.sinks) {
                    ++c_sink;
                } else {
                    ++c_ring;
                }
            } else {
                out_idx[e] = -1;
                atomicMin(&c.map[p], INT_MIN + e);
                ++c_miss;
                miss |= 1u << q;
            }
        }
    }
    {
        const int a = warp_sum_i(c_sink), b = warp_sum_i(c_ring), d = warp_sum_i(c_lru), m = warp_sum_i(c_miss), er = warp_sum_i(c_err);
        if ((tid & 31) == 0) {
            atomicAdd(&cnt[0], (unsigned) a);
            atomicAdd(&cnt[1], (unsigned) b);
            atomicAdd(&cnt[2], (unsigned) d);
            atomicAdd(&cnt[3], (unsigned) m);
            atomicAdd(&cnt[5], (unsigned) er);
        }
    }
    __syncthreads();

    // 2. the owners (the entries that hold their position's claim), in entry order: each lists the position it fetches
    unsigned own = 0;
    int n_u = 0;   // the distinct missing positions of the call
    {
        int32_t pp[kChunk], v[kChunk];
#pragma unroll
        for (int q = 0; q < kChunk; ++q) pp[q] = ((miss >> q) & 1u) ? entry_pos(pos, sel, K, e0 + q) : -1;
#pragma unroll
        for (int q = 0; q < kChunk; ++q) v[q] = ((miss >> q) & 1u) ? c.map[pp[q]] : 0;
#pragma unroll
        for (int q = 0; q < kChunk; ++q)
            if (((miss >> q) & 1u) && v[q] == INT_MIN + (e0 + q)) own |= 1u << q;
        int rank = block_excl_scan(__popc(own), wsum, n_u);
#pragma unroll
        for (int q = 0; q < kChunk; ++q)
            if ((own >> q) & 1u) owners[rank++] = pp[q];
    }

    if (n_u > 0) {
        // 3. the victims: the n_u least recently used rows (lowest stamp, then lowest row) of those this call did not use, listed in
        //    row order. A radix select over (stamp - lowest stamp) finds the cut key and how many rows of it go.
        const int vchunk = (s.lru + T - 1) / T, j0 = tid * vchunk;
        uint32_t sv[kVChunk];
        uint32_t mn = 0xffffffffu, mx = 0;
#pragma unroll
        for (int q = 0; q < kVChunk; ++q) {
            sv[q] = now;   // (a row of this call, or past the end: not a candidate)
            if (q < vchunk && j0 + q < s.lru) sv[q] = c.stamp[j0 + q];
        }
#pragma unroll
        for (int q = 0; q < kVChunk; ++q)
            if (sv[q] != now) {
                mn = min(mn, sv[q]);
                mx = max(mx, sv[q]);
            }
        mn = __reduce_min_sync(0xffffffffu, mn);
        mx = __reduce_max_sync(0xffffffffu, mx);
        if ((tid & 31) == 0) {
            sh_mn[tid >> 5] = mn;
            sh_mx[tid >> 5] = mx;
        }
        __syncthreads();
        if (tid < 32) {
            const uint32_t lo = __reduce_min_sync(0xffffffffu, sh_mn[tid]), hi = __reduce_max_sync(0xffffffffu, sh_mx[tid]);
            if (tid == 0) {
                sh_lo = lo;
                sh_hi = hi;
            }
        }
        __syncthreads();
        const uint32_t minv = sh_lo;
        const uint32_t range = sh_hi >= sh_lo ? sh_hi - sh_lo : 0u;   // (no candidate at all: the flag below)
        if (tid == 0 && sh_hi < sh_lo) sh_flag = 1;
        const int nd = range == 0 ? 0 : (39 - __clz(range)) / 8;   // the bytes of a key
        uint32_t prefix = 0, need = (uint32_t) n_u;
        for (int d = nd - 1; d >= 0; --d) {
            if (tid < 256) hist[tid] = 0;
            if (tid == 0) sh_found = 0;
            __syncthreads();
#pragma unroll
            for (int q = 0; q < kVChunk; ++q)
                if (sv[q] != now) {
                    const uint32_t key = sv[q] - minv;
                    if (d == nd - 1 || (key >> (8 * (d + 1))) == prefix) atomicAdd(&hist[(key >> (8 * d)) & 255u], 1u);
                }
            __syncthreads();
            const int hv = tid < 256 ? (int) hist[tid] : 0;
            int tot = 0;
            const int ex = block_excl_scan(hv, wsum, tot);
            if (tid < 256 && (uint32_t) ex < need && (uint32_t) (ex + hv) >= need) {   // the bin that holds the need-th row
                sh_digit = (uint32_t) tid;
                sh_need = need - (uint32_t) ex;
                sh_found = 1;
            }
            __syncthreads();
            if (sh_found) {
                prefix = (prefix << 8) | sh_digit;
                need = sh_need;
            } else {   // fewer candidates than owners: cannot happen when rows * top_k <= lru
                prefix = (prefix << 8) | 255u;
                if (tid == 0) sh_flag = 1;
            }
            __syncthreads();
        }
        // prefix is the cut key; `need` rows of exactly that key go (the first by row)
        int lt = 0, eq = 0;
#pragma unroll
        for (int q = 0; q < kVChunk; ++q)
            if (sv[q] != now) {
                const uint32_t key = sv[q] - minv;
                if (key < prefix) ++lt;
                else if (key == prefix) ++eq;
            }
        int eq_total = 0;
        const int eq_before = block_excl_scan(eq, wsum, eq_total);
        const int take_eq = (int) max(0, min((int) need - eq_before, eq));
        int vrank_total = 0;
        int vrank = block_excl_scan(lt + take_eq, wsum, vrank_total);
        int seen_eq = 0;
#pragma unroll
        for (int q = 0; q < kVChunk; ++q)
            if (sv[q] != now) {
                const uint32_t key = sv[q] - minv;
                bool take = key < prefix;
                if (key == prefix) take = seen_eq++ < take_eq;
                if (take && vrank < n_u) victims[vrank++] = j0 + q;   // (a stray row past n_u only if the candidates ran short)
            }
        __syncthreads();

        // 4. the fetch: owner i takes victim i; a warp moves four rows at a time from the pool (zero-copy loads)
        if constexpr (kSplit) {   // the cache's bookkeeping here, the bytes in fetch_kernel
            for (int i = tid; i < n_u; i += T) {
                const int32_t p = owners[i];
                const int row = lru0 + victims[i];
                const int64_t cell = cell_of(pool, s, p);
                c.tag[row] = cell >= 0 ? p : -1;
                c.stamp[row - lru0] = now;
                c.map[p] = row;
                if (cell < 0) atomicAdd(&cnt[5], 1u);
                owners[i] = (int32_t) cell;
            }
        }
        const int warp = tid >> 5, lane = tid & 31, nwarps = T >> 5;
        for (int i0 = warp * 4; i0 < (kSplit ? 0 : n_u); i0 += nwarps * 4) {
            uint4 a[4], b[4];
            int32_t pp[4];
            int64_t cell[4];
            int row[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int i = i0 + q;
                pp[q] = -1;
                cell[q] = -1;
                row[q] = 0;
                b[q] = make_uint4(0, 0, 0, 0);
                a[q] = make_uint4(0, 0, 0, 0);
                if (i < n_u) {
                    pp[q] = owners[i];
                    row[q] = lru0 + victims[i];
                    cell[q] = cell_of(pool, s, pp[q]);
                    if (cell[q] >= 0) load_row(pool_row(pool, layer, cell[q]), lane, a[q], b[q], true);
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (pp[q] < 0) continue;
                store_row(c.rows + (size_t) row[q] * kTierRowBytes, lane, a[q], b[q]);
                if (lane == 0) {
                    c.tag[row[q]] = cell[q] >= 0 ? pp[q] : -1;
                    c.stamp[row[q] - lru0] = now;
                    c.map[pp[q]] = row[q];
                    if (cell[q] < 0) atomicAdd(&cnt[5], 1u);
                }
            }
        }
        __syncthreads();

        // 5. every miss entry takes the row its position landed in
        {
            int32_t pp[kChunk];
#pragma unroll
            for (int q = 0; q < kChunk; ++q) pp[q] = ((miss >> q) & 1u) ? entry_pos(pos, sel, K, e0 + q) : -1;
#pragma unroll
            for (int q = 0; q < kChunk; ++q)
                if ((miss >> q) & 1u) out_idx[e0 + q] = c.map[pp[q]];
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (kSplit) owners[(size_t) N + s.lru] = n_u;   // the fetch list's length
        *c.clock = now;
        if (st) {
            atomicAdd(&st->calls, 1ull);
            atomicAdd(&st->entries, (unsigned long long) (cnt[0] + cnt[1] + cnt[2] + cnt[3]));
            atomicAdd(&st->sink_hits, (unsigned long long) cnt[0]);
            atomicAdd(&st->ring_hits, (unsigned long long) cnt[1]);
            atomicAdd(&st->lru_hits, (unsigned long long) cnt[2]);
            atomicAdd(&st->miss_entries, (unsigned long long) cnt[3]);
            atomicAdd(&st->fetched_rows, (unsigned long long) n_u);
            atomicAdd(&st->errors, (unsigned long long) cnt[5] + (unsigned long long) sh_flag);
        }
    }
}

// The first select kernel (version 1, GPU-verified bit for bit 2026-12-18: 634 us an 8-row call): the same algorithm as select_kernel,
// with the plain schedule (strided classify, one 8-bit pass of 256 bins per stamp byte, a one-thread bin scan). Kept as the default
// arm of MISTRAL5_KVT_SELECT until a window measures version 2; one launch a segment. Owners list entries, not positions.
__global__ void __launch_bounds__(kSelThreads) select_kernel_v1(const int32_t* __restrict__ pos, const int32_t* __restrict__ sel, int rows,
                                                              int layer, TierShape s, PoolView pool, LayerCacheView c,
                                                              int32_t* __restrict__ out_idx, int32_t* __restrict__ owners,
                                                              int32_t* __restrict__ victims, TierStats* st) {
    __shared__ uint32_t hist[256];
    __shared__ int wsum[32];
    __shared__ uint32_t sh_prefix, sh_need;
    __shared__ int sh_flag;
    __shared__ unsigned int cnt[6];   // sink, ring, lru hits, misses, fetched, errors
    const int tid = threadIdx.x, T = kSelThreads;
    const int K = s.top_k, N = rows * K, lru0 = s.sinks + s.ring, total_rows = s.rows();
    const uint32_t now = *c.clock + 1u;
    if (tid < 6) cnt[tid] = 0;
    if (tid == 0) sh_flag = 0;
    __syncthreads();

    // 1. classify: sinks, ring, LRU hits get their row; a miss claims its position (the lowest entry wins, so the owner of a
    //    position shared by several rows does not depend on thread order), an LRU hit is refreshed
    int c_sink = 0, c_ring = 0, c_lru = 0, c_miss = 0, c_err = 0;
    for (int e = tid; e < N; e += T) {
        const int32_t p = entry_pos(pos, sel, K, e);
        if (p < 0) {
            out_idx[e] = 0;
            continue;
        }
        int row = -1;
        if (p < s.sinks) {
            if (c.tag[p] == p) {
                row = p;
                ++c_sink;
            }
        } else {
            const int rr = ring_row(s, p);
            if (c.tag[rr] == p) {
                row = rr;
                ++c_ring;
            }
        }
        if (row < 0) {
            if (p >= c.map_positions) {
                ++c_err;
                out_idx[e] = 0;
                continue;
            }
            const int32_t m = c.map[p];
            if (m >= lru0 && m < total_rows && c.tag[m] == p) {
                row = m;
                ++c_lru;
                c.stamp[m - lru0] = now;
            }
        }
        if (row >= 0) {
            out_idx[e] = row;
        } else {
            out_idx[e] = -1;
            atomicMin(&c.map[p], INT_MIN + e);
            ++c_miss;
        }
    }
    {
        const int a = warp_sum_i(c_sink), b = warp_sum_i(c_ring), d = warp_sum_i(c_lru), m = warp_sum_i(c_miss), er = warp_sum_i(c_err);
        if ((tid & 31) == 0) {
            atomicAdd(&cnt[0], (unsigned) a);
            atomicAdd(&cnt[1], (unsigned) b);
            atomicAdd(&cnt[2], (unsigned) d);
            atomicAdd(&cnt[3], (unsigned) m);
            atomicAdd(&cnt[5], (unsigned) er);
        }
    }
    __syncthreads();

    // 2. the owners (the entries that hold their position's claim), in entry order
    const int chunk = (N + T - 1) / T, e0 = tid * chunk, e1 = min(N, e0 + chunk);
    int mine = 0;
    for (int e = e0; e < e1; ++e) {
        if (out_idx[e] != -1) continue;
        const int32_t p = entry_pos(pos, sel, K, e);
        if (c.map[p] == INT_MIN + e) ++mine;
    }
    int n_u = 0;
    int rank = block_excl_scan(mine, wsum, n_u);
    for (int e = e0; e < e1; ++e) {
        if (out_idx[e] != -1) continue;
        const int32_t p = entry_pos(pos, sel, K, e);
        if (c.map[p] == INT_MIN + e) owners[rank++] = e;
    }

    if (n_u > 0) {
        // 3. the victims: the n_u least recently used rows (lowest stamp, then lowest row) of those this call did not use,
        //    listed in row order. A byte-wise radix select of the stamp finds the cut stamp T and how many rows of it go.
        uint32_t prefix = 0, need = (uint32_t) n_u;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            if (tid < 256) hist[tid] = 0;
            __syncthreads();
            for (int j = tid; j < s.lru; j += T) {
                const uint32_t v = c.stamp[j];
                if (v != now && (pass == 0 || (v >> (shift + 8)) == prefix)) atomicAdd(&hist[(v >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                uint32_t cum = 0, b = 0;
                for (; b < 256; ++b) {
                    if (cum + hist[b] >= need) break;
                    cum += hist[b];
                }
                if (b == 256) {   // fewer eligible rows than owners: cannot happen when rows * top_k <= lru
                    b = 255;
                    sh_flag = 1;
                }
                sh_need = need - cum;
                sh_prefix = (prefix << 8) | b;
            }
            __syncthreads();
            prefix = sh_prefix;
            need = sh_need;
            __syncthreads();
        }
        // prefix is the cut stamp; `need` rows of exactly that stamp go (the first by row)
        const int vchunk = (s.lru + T - 1) / T, j0 = tid * vchunk, j1 = min(s.lru, j0 + vchunk);
        int lt = 0, eq = 0;
        for (int j = j0; j < j1; ++j) {
            const uint32_t v = c.stamp[j];
            if (v == now) continue;
            if (v < prefix) ++lt;
            else if (v == prefix) ++eq;
        }
        int eq_total = 0;
        const int eq_before = block_excl_scan(eq, wsum, eq_total);
        const int take_eq = (int) max(0, min((int) need - eq_before, eq));
        int vrank_total = 0;
        int vrank = block_excl_scan(lt + take_eq, wsum, vrank_total);
        int seen_eq = 0;
        for (int j = j0; j < j1; ++j) {
            const uint32_t v = c.stamp[j];
            if (v == now) continue;
            bool take = v < prefix;
            if (v == prefix) take = seen_eq++ < take_eq;
            if (take && vrank < n_u) victims[vrank++] = j;   // (a stray row past n_u only if the eligible rows ran short)
        }
        __syncthreads();

        // 4. the fetch: owner i takes victim i; a warp moves four rows at a time from the pool (zero-copy loads)
        const int warp = tid >> 5, lane = tid & 31, nwarps = T >> 5;
        for (int i0 = warp * 4; i0 < n_u; i0 += nwarps * 4) {
            uint4 a[4], b[4];
            int32_t pp[4];
            int64_t cell[4];
            int row[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int i = i0 + q;
                pp[q] = -1;
                cell[q] = -1;
                row[q] = 0;
                b[q] = make_uint4(0, 0, 0, 0);
                a[q] = make_uint4(0, 0, 0, 0);
                if (i < n_u) {
                    pp[q] = entry_pos(pos, sel, K, owners[i]);
                    row[q] = lru0 + victims[i];
                    cell[q] = cell_of(pool, s, pp[q]);
                    if (cell[q] >= 0) load_row(pool_row(pool, layer, cell[q]), lane, a[q], b[q], true);
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (pp[q] < 0) continue;
                store_row(c.rows + (size_t) row[q] * kTierRowBytes, lane, a[q], b[q]);
                if (lane == 0) {
                    c.tag[row[q]] = cell[q] >= 0 ? pp[q] : -1;
                    c.stamp[row[q] - lru0] = now;
                    c.map[pp[q]] = row[q];
                    if (cell[q] < 0) atomicAdd(&cnt[5], 1u);
                }
            }
        }
        __syncthreads();

        // 5. every miss entry takes the row its position landed in
        for (int e = tid; e < N; e += T) {
            if (out_idx[e] != -1) continue;
            out_idx[e] = c.map[entry_pos(pos, sel, K, e)];
        }
    }
    __syncthreads();
    if (tid == 0) {
        *c.clock = now;
        if (st) {
            atomicAdd(&st->calls, 1ull);
            atomicAdd(&st->entries, (unsigned long long) (cnt[0] + cnt[1] + cnt[2] + cnt[3]));
            atomicAdd(&st->sink_hits, (unsigned long long) cnt[0]);
            atomicAdd(&st->ring_hits, (unsigned long long) cnt[1]);
            atomicAdd(&st->lru_hits, (unsigned long long) cnt[2]);
            atomicAdd(&st->miss_entries, (unsigned long long) cnt[3]);
            atomicAdd(&st->fetched_rows, (unsigned long long) n_u);
            atomicAdd(&st->errors, (unsigned long long) cnt[5] + (unsigned long long) sh_flag);
        }
    }
}


// The bytes of a split select's fetch list (version 3): grid (kFetchBlocks, segments) of 256 threads, a warp moving four rows at a time
// from the pool into the LRU rows select_kernel<true> chose; a row whose page is not backed gets zeros (as version 2 writes it).
constexpr int kFetchBlocks = 32;
__global__ void __launch_bounds__(256) fetch_kernel(SelArgs args, int layer, TierShape s) {
    const KvtSelSeg& g = args.seg[blockIdx.y];
    const int32_t* const cells = static_cast<const int32_t*>(g.scratch);
    const size_t N = (size_t) g.rows * s.top_k;
    const int32_t* const victims = cells + N;
    const int n_u = cells[N + s.lru];
    const int lane = threadIdx.x & 31, lru0 = s.sinks + s.ring;
    const int gw = blockIdx.x * 8 + (threadIdx.x >> 5), nw = gridDim.x * 8;
    for (int i0 = gw * 4; i0 < n_u; i0 += nw * 4) {
        uint4 a[4], b[4];
        int row[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int i = i0 + q;
            row[q] = -1;
            a[q] = make_uint4(0, 0, 0, 0);
            b[q] = make_uint4(0, 0, 0, 0);
            if (i < n_u) {
                row[q] = lru0 + victims[i];
                const int32_t cell = cells[i];
                if (cell >= 0) load_row(pool_row(g.pool, layer, cell), lane, a[q], b[q], true);
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (row[q] >= 0) store_row(g.cache.rows + (size_t) row[q] * kTierRowBytes, lane, a[q], b[q]);
    }
}

// ---------------------------------------------------------------------------------------------------- truncate, reset, refill

__global__ void truncate_kernel(int32_t from_pos, int lru0, int total, LayerCacheView c) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= total) return;
    if (c.tag[j] >= from_pos) {
        c.tag[j] = -1;
        if (j >= lru0) c.stamp[j - lru0] = 0;
    }
}

__global__ void reset_kernel(int lru0, int total, LayerCacheView c) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < total) c.tag[j] = -1;
    if (j >= lru0 && j < total) c.stamp[j - lru0] = 0;
    if (j == 0) *c.clock = 0;
}

// Block of one warp a position: the sinks [0, n_sink), then the ring's window [ring_from, positions).
__global__ void __launch_bounds__(32) refill_kernel(int n_sink, int64_t ring_from, int layer, TierShape s, PoolView pool, LayerCacheView c,
                                                    TierStats* st) {
    const int lane = threadIdx.x;
    const int64_t p = blockIdx.x < n_sink ? (int64_t) blockIdx.x : ring_from + (blockIdx.x - n_sink);
    const int64_t cell = cell_of(pool, s, p);
    if (cell < 0) {
        if (lane == 0 && st) atomicAdd(&st->errors, 1ull);
        return;
    }
    uint4 a, b = make_uint4(0, 0, 0, 0);
    load_row(pool_row(pool, layer, cell), lane, a, b, true);
    const int row = p < s.sinks ? (int) p : ring_row(s, p);
    store_row(c.rows + (size_t) row * kTierRowBytes, lane, a, b);
    if (lane == 0) c.tag[row] = (int32_t) p;
}

// ---------------------------------------------------------------------------------------------------- union (a prompt chunk)

// Marks every selected position of the call's rows in the bitmap.
__global__ void union_mark_kernel(const int32_t* __restrict__ pos, const int32_t* __restrict__ sel, int rows, int top_k, uint32_t* bitmap,
                                  int64_t words) {
    const int64_t n = (int64_t) rows * top_k;
    for (int64_t e = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (int64_t) gridDim.x * blockDim.x) {
        const int32_t p = entry_pos(pos, sel, top_k, (int) e);
        if (p >= 0 && (int64_t) (p >> 5) < words) atomicOr(&bitmap[p >> 5], 1u << (p & 31));
    }
}

// One block: prefix[w] = the set bits before word w; meta = {total, total > capacity}.
__global__ void __launch_bounds__(1024) union_scan_kernel(const uint32_t* __restrict__ bitmap, uint32_t* __restrict__ prefix, int64_t words,
                                                          int64_t capacity, int32_t* meta) {
    __shared__ int wsum[32];
    int64_t carry = 0;
    for (int64_t base = 0; base < words; base += 1024) {
        const int64_t w = base + threadIdx.x;
        const int v = w < words ? __popc(bitmap[w]) : 0;
        int total = 0;
        const int ex = block_excl_scan(v, wsum, total);
        if (w < words) prefix[w] = (uint32_t) (carry + ex);
        carry += total;
    }
    if (threadIdx.x == 0) {
        meta[0] = (int32_t) carry;
        meta[1] = carry > capacity ? 1 : 0;
    }
}

// A warp a bitmap word: its set positions' rows from the pool into the union's rows, in position order.
__global__ void __launch_bounds__(256) union_gather_kernel(const uint32_t* __restrict__ bitmap, const uint32_t* __restrict__ prefix, int64_t words,
                                                           int layer, TierShape s, PoolView pool, uint8_t* rows, const int32_t* meta) {
    if (meta[1]) return;   // too many: nothing is gathered
    const int64_t w = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (w >= words) return;
    uint32_t m = bitmap[w];
    uint32_t r = prefix[w];
    while (m) {
        const int b = __ffs(m) - 1;
        m &= m - 1;
        const int64_t cell = cell_of(pool, s, w * 32 + b);
        uint4 a = make_uint4(0, 0, 0, 0), c2 = make_uint4(0, 0, 0, 0);
        if (cell >= 0) load_row(pool_row(pool, layer, cell), lane, a, c2, true);
        store_row(rows + (size_t) r * kTierRowBytes, lane, a, c2);
        ++r;
    }
}

// Rewrites the selection in place: entry -> its position's row of the union (0 past a row's keys).
__global__ void union_remap_kernel(const int32_t* __restrict__ pos, int32_t* sel, int rows, int top_k, const uint32_t* __restrict__ bitmap,
                                   const uint32_t* __restrict__ prefix, int64_t words, const int32_t* meta) {
    if (meta[1]) return;   // too many: the caller falls back, with the selection as it was
    const int64_t n = (int64_t) rows * top_k;
    for (int64_t e = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; e < n; e += (int64_t) gridDim.x * blockDim.x) {
        const int32_t p = entry_pos(pos, sel, top_k, (int) e);
        int32_t out = 0;
        if (p >= 0 && (int64_t) (p >> 5) < words) out = (int32_t) (prefix[p >> 5] + __popc(bitmap[p >> 5] & ((1u << (p & 31)) - 1u)));
        sel[e] = out;
    }
}

}  // namespace

namespace {
std::atomic<int> g_select_version{0};
}

int kvt_select_version() {
    int v = g_select_version.load(std::memory_order_relaxed);
    if (v == 0) {
        const char* e = std::getenv("MISTRAL5_KVT_SELECT");
        v = e ? std::atoi(e) : 1;
        if (v != 2 && v != 3) v = 1;
        g_select_version.store(v, std::memory_order_relaxed);
    }
    return v;
}

void kvt_set_select_version(int v) { g_select_version.store(v == 2 || v == 3 ? v : 1, std::memory_order_relaxed); }

size_t kvt_scratch_bytes(int rows, const TierShape& s) { return ((size_t) rows * s.top_k + (size_t) s.lru) * sizeof(int32_t) + 256; }

size_t kvt_union_bytes(int64_t positions, int64_t capacity) {
    const size_t words = (size_t) ((positions + 31) / 32);
    return 2 * ((words * 4 + 255) & ~(size_t) 255) + 256 + (size_t) capacity * kTierRowBytes;
}

void kvt_commit(const uint8_t* staging, const int32_t* pos, int rows, int layer, const TierShape& s, const PoolView& pool,
                const LayerCacheView& c, TierStats* stats, void* stream) {
    if (rows <= 0) return;
    commit_kernel<<<rows, 32, 0, (cudaStream_t) stream>>>(staging, pos, rows, layer, s, pool, c, stats);
    check("commit");
}

void kvt_select_batch(const KvtSelSeg* segs, int n, int layer, const TierShape& s, TierStats* stats, void* stream) {
    if (s.lru > kSelMaxLru) throw std::invalid_argument("mistral5 kvt_select: the LRU is larger than the kernel's block holds (kSelMaxLru)");
    for (int i = 0; i < n; ++i)
        if (segs[i].rows > kvt_max_rows(s))
            throw std::invalid_argument("mistral5 kvt_select: more rows than the LRU holds (lru / top_k) or the block takes (kSelEntries)");
    if (kvt_select_version() == 1) {   // the first kernel: a launch a segment
        for (int i = 0; i < n; ++i) {
            const KvtSelSeg& g = segs[i];
            if (g.rows <= 0) continue;
            int32_t* owners = static_cast<int32_t*>(g.scratch);
            int32_t* victims = owners + (size_t) g.rows * s.top_k;
            select_kernel_v1<<<1, kSelThreads, 0, (cudaStream_t) stream>>>(g.pos, g.sel, g.rows, layer, s, g.pool, g.cache, g.out_idx, owners,
                                                                           victims, stats);
            check("select v1");
        }
        return;
    }
    for (int i0 = 0; i0 < n; i0 += kMaxSelSegs) {
        SelArgs a;
        int m = 0;
        for (int i = i0; i < n && m < kMaxSelSegs; ++i)
            if (segs[i].rows > 0) a.seg[m++] = segs[i];
        if (m == 0) continue;
        if (kvt_select_version() == 3) {
            select_kernel<true><<<m, kSelThreads, 0, (cudaStream_t) stream>>>(a, layer, s, stats);
            fetch_kernel<<<dim3(kFetchBlocks, m), 256, 0, (cudaStream_t) stream>>>(a, layer, s);
        } else {
            select_kernel<false><<<m, kSelThreads, 0, (cudaStream_t) stream>>>(a, layer, s, stats);
        }
        check("select");
    }
}

void kvt_select(const int32_t* pos, const int32_t* sel, int rows, int layer, const TierShape& s, const PoolView& pool,
                const LayerCacheView& c, int32_t* out_idx, void* scratch, TierStats* stats, void* stream) {
    if (rows <= 0) return;
    KvtSelSeg g;
    g.pos = pos, g.sel = sel, g.rows = rows, g.pool = pool, g.cache = c, g.out_idx = out_idx, g.scratch = scratch;
    kvt_select_batch(&g, 1, layer, s, stats, stream);
}

void kvt_union(const int32_t* pos, int32_t* sel, int rows, int layer, const TierShape& s, const PoolView& pool, const UnionBuf& u,
               int64_t keys, void* stream) {
    if (rows <= 0) return;
    const int64_t words = std::min<int64_t>(u.words, (keys + 31) / 32);
    cudaStream_t st = (cudaStream_t) stream;
    cudaMemsetAsync(u.bitmap, 0, (size_t) words * 4, st);
    union_mark_kernel<<<1024, 256, 0, st>>>(pos, sel, rows, s.top_k, u.bitmap, words);
    union_scan_kernel<<<1, 1024, 0, st>>>(u.bitmap, u.prefix, words, u.capacity, u.meta);
    union_gather_kernel<<<(unsigned) ((words + 7) / 8), 256, 0, st>>>(u.bitmap, u.prefix, words, layer, s, pool, u.rows, u.meta);
    union_remap_kernel<<<1024, 256, 0, st>>>(pos, sel, rows, s.top_k, u.bitmap, u.prefix, words, u.meta);
    check("union");
}

void kvt_truncate(int32_t from_pos, const TierShape& s, const LayerCacheView& c, void* stream) {
    const int total = s.rows();
    truncate_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t) stream>>>(from_pos, s.sinks + s.ring, total, c);
    check("truncate");
}

void kvt_reset(const TierShape& s, const LayerCacheView& c, void* stream) {
    const int total = s.rows();
    reset_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t) stream>>>(s.sinks + s.ring, total, c);
    check("reset");
}

void kvt_refill(int64_t positions, int layer, const TierShape& s, const PoolView& pool, const LayerCacheView& c, TierStats* stats,
                void* stream) {
    if (positions <= 0) return;
    const int n_sink = (int) (positions < s.sinks ? positions : s.sinks);
    const int64_t ring_from = positions > s.sinks + s.ring ? positions - s.ring : s.sinks;
    const int n_ring = positions > s.sinks ? (int) (positions - ring_from) : 0;
    if (n_sink + n_ring <= 0) return;
    refill_kernel<<<n_sink + n_ring, 32, 0, (cudaStream_t) stream>>>(n_sink, ring_from, layer, s, pool, c, stats);
    check("refill");
}

}  // namespace basalt::models::mistral5

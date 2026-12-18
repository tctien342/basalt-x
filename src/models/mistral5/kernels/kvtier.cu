// src/models/mistral5/kernels/kvtier.cu - the host KV tier's kernels (basalt/models/mistral5/kvtier_kernels.hpp): the write-through
// of new rows to the pinned pool and the card's ring, and the classify + gather of a call's selected positions through the hit
// cache. The host reference of the same algorithm is src/models/mistral5/kvtier_sim.hpp; the two must agree bit for bit.
#include "basalt/models/mistral5/kvtier_kernels.hpp"

#include <cuda_runtime.h>

#include <climits>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("mistral5 kvtier ") + what + ": " + cudaGetErrorString(e));
}

constexpr int kSelThreads = 1024;   // kvt_select's one block: its scans assume 32 warps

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

__global__ void __launch_bounds__(kSelThreads) select_kernel(const int32_t* __restrict__ pos, const int32_t* __restrict__ sel, int rows,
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

}  // namespace

size_t kvt_scratch_bytes(int rows, const TierShape& s) { return ((size_t) rows * s.top_k + (size_t) s.lru) * sizeof(int32_t) + 256; }

void kvt_commit(const uint8_t* staging, const int32_t* pos, int rows, int layer, const TierShape& s, const PoolView& pool,
                const LayerCacheView& c, TierStats* stats, void* stream) {
    if (rows <= 0) return;
    commit_kernel<<<rows, 32, 0, (cudaStream_t) stream>>>(staging, pos, rows, layer, s, pool, c, stats);
    check("commit");
}

void kvt_select(const int32_t* pos, const int32_t* sel, int rows, int layer, const TierShape& s, const PoolView& pool,
                const LayerCacheView& c, int32_t* out_idx, void* scratch, TierStats* stats, void* stream) {
    if (rows <= 0) return;
    if (rows > kvt_max_rows(s)) throw std::invalid_argument("mistral5 kvt_select: more rows than the LRU holds (lru / top_k)");
    int32_t* owners = static_cast<int32_t*>(scratch);
    int32_t* victims = owners + (size_t) rows * s.top_k;
    select_kernel<<<1, kSelThreads, 0, (cudaStream_t) stream>>>(pos, sel, rows, layer, s, pool, c, out_idx, owners, victims, stats);
    check("select");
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

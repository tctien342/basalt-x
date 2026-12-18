// src/models/mistral5/kvtier_gpu_test.cpp - the host KV tier's kernels on a card (the owner's GPU window; needs one free card, ~3 GiB
// pinned RAM, ~1.5 GiB of card memory; takes under a minute):
//   A. correctness: kvt_commit + kvt_select + sdsa_attend over the hit cache, bitwise against sdsa_attend over a full on-card cache,
//      with the index list, the tags, the stamps and the counters checked against the host simulation (kvtier_sim.hpp) step by step;
//      a fork (kvt_truncate), park / unpark (cells kept, hit cache refilled) and the elastic card bytes at 2K / 32K / 64K positions
//   B. timing: 4 slots x 8 layers x 16 rows (two 8-row calls) a window at a ~96% hit workload (the selections replay `--dump` when
//      given, else a drifting hot set), per window and per kernel call, the PCIe bytes a token-row
// Usage: mistral5_kvtier_gpu_test [--dump topk.bin] [--steps N] [--device D]
#include "basalt/models/mistral5/kernels.hpp"
#include "models/mistral5/kvtier.hpp"
#include "basalt/core/vmm.hpp"
#include "models/mistral5/kvtier_sim.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace {
using namespace basalt::models::mistral5;

int g_fail = 0;
#define CHECK(c)                                                      \
    do {                                                              \
        if (!(c)) {                                                   \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);  \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)
#define CU(x)                                                                                                    \
    do {                                                                                                         \
        const cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                                 \
            std::printf("CUDA error %s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));            \
            std::exit(2);                                                                                        \
        }                                                                                                        \
    } while (0)

constexpr int kHeads = 16;

// a valid fp8 row: codes without the NaN pattern, four small power-of-two scales
void make_row(std::mt19937& g, uint8_t* row) {
    for (int i = 0; i < 512; ++i) {
        uint8_t b = (uint8_t) g();
        if ((b & 0x7F) == 0x7F) b &= 0xBF;
        row[i] = b;
    }
    for (int j = 0; j < 4; ++j) {
        const float s = std::ldexp(1.0f, -8 + (int) (g() % 5));
        std::memcpy(row + 512 + 4 * j, &s, 4);
    }
}

struct Dev {
    template <class T>
    T* alloc(size_t n) {
        void* p = nullptr;
        CU(cudaMalloc(&p, n * sizeof(T)));
        ptrs.push_back(p);
        return static_cast<T*>(p);
    }
    ~Dev() {
        for (void* p : ptrs) cudaFree(p);
    }
    std::vector<void*> ptrs;
};

// The selections: positions of a row among 0..pos, ascending, ~ 8% sinks/recent, the rest from a hot set that drifts.
struct Selector {
    std::mt19937 g;
    std::vector<int32_t> hot;
    unsigned churn = 12;   // percent of the hot set replaced a window
    explicit Selector(uint32_t seed, unsigned churn_pct = 12) : g(seed), churn(churn_pct) {}
    void drift(int64_t n) {
        std::uniform_int_distribution<int64_t> any(0, n - 1);
        if (hot.empty()) {
            while (hot.size() < 3500) hot.push_back((int32_t) any(g));
        }
        for (size_t i = 0; i < hot.size(); ++i)
            if (g() % 100 < churn) hot[i] = (int32_t) any(g);   // (12: ~88% of the hot set survives a step)
    }
    void pick(int64_t pos, int K, int32_t* out) {
        const int64_t n = pos + 1;
        std::vector<int32_t> v;
        std::uniform_int_distribution<int64_t> any(0, n - 1);
        auto add = [&](int32_t p) {
            if (p >= 0 && p < n && std::find(v.begin(), v.end(), p) == v.end()) v.push_back(p);
        };
        for (int p = 0; p < 20; ++p) add(p);
        for (int p = 0; p < 140; ++p) add((int32_t) (pos - p));
        while ((int) v.size() < K) add(g() % 100 < 90 ? hot[g() % hot.size()] : (int32_t) any(g));
        v.resize((size_t) K);
        std::sort(v.begin(), v.end());
        std::copy(v.begin(), v.end(), out);
    }
};

// ----------------------------------------------------------------------------------------------------- A. correctness

void correctness() {
    std::printf("== A. correctness\n");
    KvTierConfig c;
    c.slots = 2;
    c.pool_cells = 20 * 4096;   // 80K cells: slot 0's 64K, slot 1's page and room
    c.max_positions = 65536;
    c.stage_rows = 4096;
    c.select_rows = 8;
    const TierShape& s = c.shape;
    const int K = s.top_k, L = c.layers;
    KvTier tier;
    std::string err;
    if (!tier.open(c, err)) {
        std::printf("FAIL open: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    cudaStream_t st;
    CU(cudaStreamCreate(&st));
    // elastic card bytes: idle, 32K, 64K, and back
    CHECK(tier.ensure(0, 2048, nullptr, st, err));
    const uint64_t b2k = tier.card_bytes(0);
    CHECK(tier.ensure(0, 32768, nullptr, st, err));
    const uint64_t b32k = tier.card_bytes(0);
    CHECK(tier.ensure(0, 65536, nullptr, st, err));
    const uint64_t b64k = tier.card_bytes(0);
    std::printf("  card bytes of slot 0: 2K %.1f MiB, 32K %.1f MiB, 64K %.1f MiB (arithmetic: %.1f / %.1f / %.1f; all-on-card KV at 64K: %.1f)\n",
                b2k / 1048576.0, b32k / 1048576.0, b64k / 1048576.0, tier_card_bytes(c, 2048) / 1048576.0, tier_card_bytes(c, 32768) / 1048576.0,
                tier_card_bytes(c, 65536) / 1048576.0, tier_baseline_card_bytes(c, 65536) / 1048576.0);
    // each (slot, layer) array backs whole allocation granules (one a step): the exact expectation rounds every array up to it
    const uint64_t gran = basalt::core::vmm::granularity();
    std::printf("  allocation granule %.1f MiB: expected with rounding %.1f / %.1f / %.1f MiB\n", gran / 1048576.0, tier_card_bytes(c, 2048, gran) / 1048576.0,
                tier_card_bytes(c, 32768, gran) / 1048576.0, tier_card_bytes(c, 65536, gran) / 1048576.0);
    CHECK(b2k == tier_card_bytes(c, 2048, gran) && b32k == tier_card_bytes(c, 32768, gran) && b64k == tier_card_bytes(c, 65536, gran));
    CHECK(b2k < b32k && b32k < b64k && b64k >= tier_card_bytes(c, 65536));
    tier.trim(0, 2048, true, nullptr, st);
    CHECK(tier.card_bytes(0) <= b2k + (64u << 20) && tier.pool().pages().positions(0) == 4096);   // granule rounding aside, the room is back
    CHECK(tier.ensure(0, 65536, nullptr, st, err));
    CHECK(tier.ensure(1, 4096, nullptr, st, err));

    // the reference: every row of every layer on the card (what the engine has today)
    std::mt19937 g(777);
    std::vector<std::vector<uint8_t>> host((size_t) L, std::vector<uint8_t>((size_t) 65536 * kTierRowBytes));
    for (int l = 0; l < L; ++l)
        for (int p = 0; p < 65536; ++p) make_row(g, host[(size_t) l].data() + (size_t) p * kTierRowBytes);
    Dev dev;
    std::vector<uint8_t*> ref((size_t) L);
    for (int l = 0; l < L; ++l) {
        ref[(size_t) l] = dev.alloc<uint8_t>((size_t) 65536 * kTierRowBytes);
        CU(cudaMemcpy(ref[(size_t) l], host[(size_t) l].data(), host[(size_t) l].size(), cudaMemcpyHostToDevice));
    }
    int32_t* d_pos = dev.alloc<int32_t>(c.stage_rows);
    auto commit = [&](int slot, int layer, int64_t p0, int n) {
        std::vector<int32_t> pos((size_t) n);
        for (int i = 0; i < n; ++i) pos[(size_t) i] = (int32_t) (p0 + i);
        CU(cudaMemcpyAsync(d_pos, pos.data(), (size_t) n * 4, cudaMemcpyHostToDevice, st));
        CU(cudaMemcpyAsync(tier.staging(), host[(size_t) layer].data() + (size_t) p0 * kTierRowBytes, (size_t) n * kTierRowBytes,
                           cudaMemcpyHostToDevice, st));
        kvt_commit(tier.staging(), d_pos, n, layer, s, tier.pool_view(slot), tier.cache(slot, layer), tier.stats_dev(), st);
        CU(cudaStreamSynchronize(st));
    };
    std::vector<std::vector<std::unique_ptr<HitCacheSim>>> sim(2);
    for (int sl = 0; sl < 2; ++sl)
        for (int l = 0; l < L; ++l) sim[(size_t) sl].push_back(std::make_unique<HitCacheSim>(s, 65536));
    auto sim_commit = [&](int slot, int layer, int64_t p0, int n) {
        std::vector<int32_t> pos((size_t) n);
        for (int i = 0; i < n; ++i) pos[(size_t) i] = (int32_t) (p0 + i);
        sim[(size_t) slot][(size_t) layer]->commit(pos.data(), n);
    };
    // the context so far: positions 0..head-1 in chunks of 4096 (a prompt)
    const int64_t head0 = 30000;
    for (int l = 0; l < L; ++l)
        for (int64_t p = 0; p < head0; p += 4096) {
            const int n = (int) std::min<int64_t>(4096, head0 - p);
            commit(0, l, p, n);
            sim_commit(0, l, p, n);
        }
    // the pool holds every committed row bitwise
    {
        std::vector<uint8_t> got(528);
        bool same = true;
        for (int l = 0; l < L && same; ++l)
            for (int p : {0, 1, 4095, 4096, 12345, 29999}) {
                tier.pool().copy_out(0, l, p, 1, got.data());
                same = same && std::memcmp(got.data(), host[(size_t) l].data() + (size_t) p * kTierRowBytes, 528) == 0;
            }
        CHECK(same);
    }
    // decode steps
    const int64_t kBound = 65536;
    float* d_q = dev.alloc<float>((size_t) 8 * kHeads * 256);
    float* d_out_t = dev.alloc<float>((size_t) 8 * kHeads * 256);
    float* d_out_r = dev.alloc<float>((size_t) 8 * kHeads * 256);
    int32_t* d_sel = dev.alloc<int32_t>((size_t) 8 * K);
    int32_t* d_posr = dev.alloc<int32_t>(8);
    void* scratch = dev.alloc<uint8_t>(attn_scratch_bytes(8, kHeads, K, kBound));
    std::vector<Selector> selectors;
    for (int l = 0; l < L; ++l) selectors.emplace_back(1000 + l);
    std::mt19937 gq(99);
    std::normal_distribution<float> nd(0.f, 0.4f);
    int64_t head = head0;
    SimStats dev_total, sim_total;
    int bad_idx = 0, bad_attn = 0, bad_tags = 0, calls = 0;
    const int steps = 60;
    for (int step = 0; step < steps; ++step) {
        const int rows = 1 + step % 4;   // windows of 1..4 rows
        for (int l = 0; l < L; ++l) {
            commit(0, l, head, rows);
            sim_commit(0, l, head, rows);
            std::vector<int32_t> pos((size_t) rows), sel((size_t) rows * K);
            selectors[(size_t) l].drift(head);
            for (int r = 0; r < rows; ++r) {
                pos[(size_t) r] = (int32_t) (head + r);
                selectors[(size_t) l].pick(head + r, K, sel.data() + (size_t) r * K);
            }
            CU(cudaMemcpyAsync(d_posr, pos.data(), (size_t) rows * 4, cudaMemcpyHostToDevice, st));
            CU(cudaMemcpyAsync(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice, st));
            std::vector<float> q((size_t) rows * kHeads * 256);
            for (float& x : q) x = nd(gq);
            CU(cudaMemcpyAsync(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice, st));
            // the tier: classify + gather, then the attention over the hit cache
            kvt_select(d_posr, d_sel, rows, l, s, tier.pool_view(0), tier.cache(0, l), tier.index_list(), tier.scratch(), tier.stats_dev(), st);
            SdsaCache ct, cr;
            ct.kv = tier.cache_rows(0, l), ct.idx = tier.idx_keys(0, l);
            cr.kv = ref[(size_t) l], cr.idx = tier.idx_keys(0, l);
            const float scale = 1.0f / 16.0f;
            sdsa_attend(d_q, (int64_t) kHeads * 256, d_posr, tier.index_list(), rows, kHeads, K, scale, ct, kBound, scratch, d_out_t, st);
            sdsa_attend(d_q, (int64_t) kHeads * 256, d_posr, d_sel, rows, kHeads, K, scale, cr, kBound, scratch, d_out_r, st);
            CU(cudaStreamSynchronize(st));
            std::vector<float> ot((size_t) rows * kHeads * 256), orr(ot.size());
            CU(cudaMemcpy(ot.data(), d_out_t, ot.size() * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(orr.data(), d_out_r, orr.size() * 4, cudaMemcpyDeviceToHost));
            bad_attn += std::memcmp(ot.data(), orr.data(), ot.size() * 4) != 0;
            // the index list and the cache state against the simulation
            std::vector<int32_t> idx((size_t) rows * K), want;
            CU(cudaMemcpy(idx.data(), tier.index_list(), idx.size() * 4, cudaMemcpyDeviceToHost));
            SimStats ss;
            sim[0][(size_t) l]->select(pos.data(), sel.data(), rows, want, &ss);
            sim_total += ss;
            bad_idx += idx != want;
            ++calls;
        }
        head += rows;
        if (step % 10 == 9) {
            for (int l = 0; l < L; ++l) {
                std::vector<int32_t> tag((size_t) s.rows());
                std::vector<uint32_t> stamp((size_t) s.lru);
                const LayerCacheView cv = tier.cache(0, l);
                CU(cudaMemcpy(tag.data(), cv.tag, tag.size() * 4, cudaMemcpyDeviceToHost));
                CU(cudaMemcpy(stamp.data(), cv.stamp, stamp.size() * 4, cudaMemcpyDeviceToHost));
                bad_tags += tag != sim[0][(size_t) l]->tags() || stamp != sim[0][(size_t) l]->stamps();
            }
        }
    }
    const TierStats ds = tier.read_stats(st);
    std::printf("  %d calls: bad attention outputs %d, bad index lists %d, bad tag/stamp dumps %d\n", calls, bad_attn, bad_idx, bad_tags);
    std::printf("  counters device: entries %llu sink %llu ring %llu lru %llu miss %llu fetched %llu errors %llu | sim: entries %llu sink %llu ring %llu lru %llu miss %llu fetched %llu\n",
                ds.entries, ds.sink_hits, ds.ring_hits, ds.lru_hits, ds.miss_entries, ds.fetched_rows, ds.errors,
                (unsigned long long) sim_total.entries, (unsigned long long) sim_total.sink_hits, (unsigned long long) sim_total.ring_hits,
                (unsigned long long) sim_total.lru_hits, (unsigned long long) sim_total.miss_entries, (unsigned long long) sim_total.fetched);
    CHECK(bad_attn == 0 && bad_idx == 0 && bad_tags == 0);
    CHECK(ds.errors == 0 && ds.entries == sim_total.entries && ds.sink_hits == sim_total.sink_hits && ds.ring_hits == sim_total.ring_hits &&
          ds.lru_hits == sim_total.lru_hits && ds.miss_entries == sim_total.miss_entries && ds.fetched_rows == sim_total.fetched);

    // a fork: the conversation rewinds 500 positions; the rows past it are rewritten (other content) and attended again
    const int64_t fork = head - 500;
    for (int l = 0; l < L; ++l) {
        kvt_truncate((int32_t) fork, s, tier.cache(0, l), st);
        sim[0][(size_t) l]->truncate((int32_t) fork);
        for (int p = (int) fork; p < (int) head + 8; ++p) make_row(g, host[(size_t) l].data() + (size_t) p * kTierRowBytes);
        CU(cudaMemcpy(ref[(size_t) l] + (size_t) fork * kTierRowBytes, host[(size_t) l].data() + (size_t) fork * kTierRowBytes,
                      (size_t)(head + 8 - fork) * kTierRowBytes, cudaMemcpyHostToDevice));
    }
    head = fork;
    int bad_fork = 0;
    for (int step = 0; step < 6; ++step) {
        const int rows = 4;
        for (int l = 0; l < L; ++l) {
            commit(0, l, head, rows);
            sim_commit(0, l, head, rows);
            std::vector<int32_t> pos((size_t) rows), sel((size_t) rows * K);
            for (int r = 0; r < rows; ++r) {
                pos[(size_t) r] = (int32_t) (head + r);
                selectors[(size_t) l].pick(head + r, K, sel.data() + (size_t) r * K);
            }
            CU(cudaMemcpy(d_posr, pos.data(), (size_t) rows * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
            std::vector<float> q((size_t) rows * kHeads * 256);
            for (float& x : q) x = nd(gq);
            CU(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
            kvt_select(d_posr, d_sel, rows, l, s, tier.pool_view(0), tier.cache(0, l), tier.index_list(), tier.scratch(), tier.stats_dev(), st);
            SdsaCache ct, cr;
            ct.kv = tier.cache_rows(0, l), cr.kv = ref[(size_t) l], ct.idx = cr.idx = tier.idx_keys(0, l);
            sdsa_attend(d_q, (int64_t) kHeads * 256, d_posr, tier.index_list(), rows, kHeads, K, 1.0f / 16, ct, kBound, scratch, d_out_t, st);
            sdsa_attend(d_q, (int64_t) kHeads * 256, d_posr, d_sel, rows, kHeads, K, 1.0f / 16, cr, kBound, scratch, d_out_r, st);
            CU(cudaStreamSynchronize(st));
            std::vector<float> ot((size_t) rows * kHeads * 256), orr(ot.size());
            CU(cudaMemcpy(ot.data(), d_out_t, ot.size() * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(orr.data(), d_out_r, orr.size() * 4, cudaMemcpyDeviceToHost));
            bad_fork += std::memcmp(ot.data(), orr.data(), ot.size() * 4) != 0;
        }
        head += rows;
    }
    std::printf("  fork (rewind 500, rewritten rows): bad attention outputs %d\n", bad_fork);
    CHECK(bad_fork == 0);

    // park: the cells stay, the card state goes; unpark refills the sinks and the ring; the same selections give the same attention
    const uint64_t card_before = tier.card_bytes(0);
    const int64_t cells_before = tier.pool().pages().positions(0);
    CellPages::Parked token = tier.park(0, nullptr, st);
    CU(cudaStreamSynchronize(st));
    std::printf("  park: card bytes %.1f -> %.1f MiB, pool pages kept %lld\n", card_before / 1048576.0, tier.card_bytes(0) / 1048576.0,
                (long long) token.pages.size());
    CHECK(tier.card_bytes(0) == 0 && tier.pool().pages().positions(0) == 0 && (int64_t) token.pages.size() * 4096 == cells_before);
    // another conversation in slot 1 meanwhile uses cells of its own
    CHECK(tier.pool().pages().stats().parked_pages == (int64_t) token.pages.size());
    CHECK(tier.unpark(0, std::move(token), head, kBound, nullptr, st, err));
    CU(cudaStreamSynchronize(st));
    for (int l = 0; l < L; ++l) {
        sim[0][(size_t) l]->reset();
        sim[0][(size_t) l]->refill(head);
    }
    int bad_unpark = 0;
    for (int step = 0; step < 4; ++step) {
        const int rows = 2;
        for (int l = 0; l < L; ++l) {
            commit(0, l, head, rows);
            sim_commit(0, l, head, rows);
            std::vector<int32_t> pos((size_t) rows), sel((size_t) rows * K);
            for (int r = 0; r < rows; ++r) {
                pos[(size_t) r] = (int32_t) (head + r);
                selectors[(size_t) l].pick(head + r, K, sel.data() + (size_t) r * K);
            }
            CU(cudaMemcpy(d_posr, pos.data(), (size_t) rows * 4, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
            std::vector<float> q((size_t) rows * kHeads * 256);
            for (float& x : q) x = nd(gq);
            CU(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
            kvt_select(d_posr, d_sel, rows, l, s, tier.pool_view(0), tier.cache(0, l), tier.index_list(), tier.scratch(), tier.stats_dev(), st);
            SdsaCache ct, cr;
            ct.kv = tier.cache_rows(0, l), cr.kv = ref[(size_t) l], ct.idx = cr.idx = tier.idx_keys(0, l);
            sdsa_attend(d_q, (int64_t) kHeads * 256, d_posr, tier.index_list(), rows, kHeads, K, 1.0f / 16, ct, kBound, scratch, d_out_t, st);
            sdsa_attend(d_q, (int64_t) kHeads * 256, d_posr, d_sel, rows, kHeads, K, 1.0f / 16, cr, kBound, scratch, d_out_r, st);
            CU(cudaStreamSynchronize(st));
            std::vector<float> ot((size_t) rows * kHeads * 256), orr(ot.size());
            CU(cudaMemcpy(ot.data(), d_out_t, ot.size() * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(orr.data(), d_out_r, orr.size() * 4, cudaMemcpyDeviceToHost));
            bad_unpark += std::memcmp(ot.data(), orr.data(), ot.size() * 4) != 0;
            std::vector<int32_t> idx((size_t) rows * K), want;
            CU(cudaMemcpy(idx.data(), tier.index_list(), idx.size() * 4, cudaMemcpyDeviceToHost));
            sim[0][(size_t) l]->select(pos.data(), sel.data(), rows, want);
            bad_unpark += idx != want;
        }
        head += 2;
    }
    std::printf("  unpark (cells adopted, ring refilled, LRU cold): bad outputs/lists %d\n", bad_unpark);
    CHECK(bad_unpark == 0);

    // the chunk path: a prompt chunk's rows (24, more than a window) through the union of their selections, gathered once from the pool
    {
        const int rows = 24;
        const int l = 3;
        commit(0, l, head, rows);   // the chunk's own rows are in the pool (the write-through) before they are selected
        std::vector<int32_t> pos((size_t) rows), sel((size_t) rows * K);
        for (int r = 0; r < rows; ++r) {
            pos[(size_t) r] = (int32_t) (head + r);
            selectors[(size_t) l].pick(head + r, K, sel.data() + (size_t) r * K);
        }
        std::set<int32_t> distinct;
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < K; ++i) distinct.insert(sel[(size_t) r * K + i]);
        int32_t* d_posc = dev.alloc<int32_t>((size_t) rows);
        int32_t* d_selc = dev.alloc<int32_t>((size_t) rows * K);
        int32_t* d_selr = dev.alloc<int32_t>((size_t) rows * K);
        float* d_qc = dev.alloc<float>((size_t) rows * kHeads * 256);
        float* d_ot = dev.alloc<float>((size_t) rows * kHeads * 256);
        float* d_or = dev.alloc<float>((size_t) rows * kHeads * 256);
        void* scr = dev.alloc<uint8_t>(attn_scratch_bytes(rows, kHeads, K, kBound));
        std::vector<float> q((size_t) rows * kHeads * 256);
        for (float& x : q) x = nd(gq);
        CU(cudaMemcpy(d_posc, pos.data(), (size_t) rows * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_selc, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_selr, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_qc, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        const UnionBuf& u = tier.union_buf();
        kvt_union(d_posc, d_selc, rows, l, s, tier.pool_view(0), u, kBound, st);
        int32_t meta[2] = {-1, -1};
        CU(cudaMemcpy(meta, u.meta, 8, cudaMemcpyDeviceToHost));
        SdsaCache cu, cr;
        cu.kv = u.rows, cu.idx = tier.idx_keys(0, l);
        cr.kv = ref[(size_t) l], cr.idx = tier.idx_keys(0, l);
        sdsa_attend(d_qc, (int64_t) kHeads * 256, d_posc, d_selc, rows, kHeads, K, 1.0f / 16, cu, kBound, scr, d_ot, st);
        sdsa_attend(d_qc, (int64_t) kHeads * 256, d_posc, d_selr, rows, kHeads, K, 1.0f / 16, cr, kBound, scr, d_or, st);
        CU(cudaStreamSynchronize(st));
        std::vector<float> ot(q.size()), orr(q.size());
        CU(cudaMemcpy(ot.data(), d_ot, ot.size() * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(orr.data(), d_or, orr.size() * 4, cudaMemcpyDeviceToHost));
        const int bad = std::memcmp(ot.data(), orr.data(), ot.size() * 4) != 0;
        std::printf("  union (%d rows, %zu distinct positions of %d entries): meta nu %d over %d, bad attention outputs %d\n", rows, distinct.size(),
                    rows * K, meta[0], meta[1], bad);
        CHECK(meta[0] == (int32_t) distinct.size() && meta[1] == 0 && bad == 0);
        // a union past the buffer: nothing gathered, the selection untouched
        UnionBuf small = u;
        small.capacity = (int64_t) distinct.size() - 1;
        CU(cudaMemcpy(d_selc, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
        kvt_union(d_posc, d_selc, rows, l, s, tier.pool_view(0), small, kBound, st);
        CU(cudaStreamSynchronize(st));
        CU(cudaMemcpy(meta, u.meta, 8, cudaMemcpyDeviceToHost));
        std::vector<int32_t> back(sel.size());
        CU(cudaMemcpy(back.data(), d_selc, back.size() * 4, cudaMemcpyDeviceToHost));
        std::printf("  union past its capacity: flag %d, selection untouched %d\n", meta[1], (int) (back == sel));
        CHECK(meta[1] == 1 && back == sel);
        // a row with at most top_k keys selects positions 0..pos: the union holds them in position order
        {
            std::vector<int32_t> p1 = {1000, 1500}, s1((size_t) 2 * K, 0);
            int32_t* d_p1 = dev.alloc<int32_t>(2);
            int32_t* d_s1 = dev.alloc<int32_t>((size_t) 2 * K);
            CU(cudaMemcpy(d_p1, p1.data(), 8, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_s1, s1.data(), s1.size() * 4, cudaMemcpyHostToDevice));
            kvt_union(d_p1, d_s1, 2, l, s, tier.pool_view(0), u, kBound, st);
            CU(cudaStreamSynchronize(st));
            std::vector<int32_t> o(s1.size());
            CU(cudaMemcpy(o.data(), d_s1, o.size() * 4, cudaMemcpyDeviceToHost));
            bool ok = true;
            for (int i = 0; i < 1001; ++i) ok = ok && o[(size_t) i] == i && o[(size_t) K + i] == i;
            for (int i = 1001; i < 1501; ++i) ok = ok && o[(size_t) K + i] == i;
            for (int i = 1001; i < K; ++i) ok = ok && o[(size_t) i] == 0;   // past a row's keys: 0
            std::printf("  union of short rows (<= top_k keys): identity map %d\n", (int) ok);
            CHECK(ok);
        }
    }
    CU(cudaStreamDestroy(st));
}

// ----------------------------------------------------------------------------------------------------- B. timing

// One window = what the engine does per decode window at the tier: for every SDSA layer and slot, the rows' write-through
// (kvt_commit) and the select over `rows` rows of the slot (groups of 8). Three identical tiers run the same selections: V1 launches the
// first kernel (MISTRAL5_KVT_SELECT=1) a (slot, layer, group) - the shape the engine had - A the rewritten kernel the same way and B the
// rewritten kernel once a (layer, group) over the 4 slots (kvt_select_batch, MISTRAL5_KVT_SELECT=2). They must end bit for bit equal. Everything the window reads (positions, selections) is uploaded before the timed part: the numbers are GPU time only.
// Before this rewrite (synthetic 85% hit, 16 rows a slot, the hit 'median 37.9 ms' per window, 634 us for one host-synchronised 8-row call).
void timing(int rows_per_slot, int windows, unsigned churn = 12) {
    std::printf("== B. timing: windows of 4 slots x 8 layers x %d rows a slot (%s), synthetic drifting hot set, churn %u%%\n", rows_per_slot,
                rows_per_slot <= 8 ? "a real decode window has 4 rows a slot" : "the shape of the first timing run", churn);
    KvTierConfig c;
    c.slots = 4;
    c.pool_cells = 160 * 4096;   // 640K cells: four slots of 160K positions
    c.max_positions = 163840;
    c.stage_rows = 64;
    c.select_rows = 8;
    c.union_rows = 1024;   // (unused here)
    const TierShape& s = c.shape;
    const int K = s.top_k, L = c.layers, S = 4;
    const int groups = (rows_per_slot + 7) / 8;
    std::string err;
    constexpr int kArms = 4;
    KvTier tier_v1, tier_a, tier_b, tier_c;
    cudaStream_t st;
    CU(cudaStreamCreate(&st));
    KvTier* tiers[kArms] = {&tier_v1, &tier_a, &tier_b, &tier_c};
    const int version[kArms] = {1, 2, 2, 3};
    const int64_t kBound = 163840, ctx = 150000;
    for (KvTier* t : tiers) {
        if (!t->open(c, err)) {
            std::printf("FAIL open: %s\n", err.c_str());
            ++g_fail;
            return;
        }
        for (int sl = 0; sl < S; ++sl) CHECK(t->ensure(sl, kBound, nullptr, st, err));
        for (int sl = 0; sl < S; ++sl)
            for (int l = 0; l < L; ++l) kvt_refill(ctx, l, s, t->pool_view(sl), t->cache(sl, l), t->stats_dev(), st);   // the prompt's last rows are on the card
    }
    Dev dev;
    // per window: positions [slot][16], selections [slot][layer][group][8][K], index lists [slot][layer][group] (not read: the timing)
    const size_t sel_group = (size_t) 8 * K;
    int32_t* d_pos = dev.alloc<int32_t>((size_t) S * 16);
    int32_t* d_sel = dev.alloc<int32_t>((size_t) S * L * groups * sel_group);
    int32_t* d_out = dev.alloc<int32_t>((size_t) S * groups * sel_group);
    std::vector<Selector> selectors;
    for (int sl = 0; sl < S; ++sl)
        for (int l = 0; l < L; ++l) selectors.emplace_back(5000 + sl * 16 + l, churn);
    // slot 0 of tier A is also run through the host reference for the first windows
    std::vector<std::unique_ptr<HitCacheSim>> sim;
    for (int l = 0; l < L; ++l) {
        sim.push_back(std::make_unique<HitCacheSim>(s, kBound));
        sim.back()->refill(ctx);
    }
    const int kSimWindows = 6;
    int bad_sim = 0;
    cudaEvent_t e0[kArms], e1[kArms];
    for (int v = 0; v < kArms; ++v) {
        CU(cudaEventCreate(&e0[v]));
        CU(cudaEventCreate(&e1[v]));
    }
    std::vector<double> us[kArms];
    int64_t head[4] = {ctx, ctx, ctx, ctx};
    for (KvTier* t : tiers) t->clear_stats(st);
    for (int w = 0; w < windows; ++w) {
        const bool measured = w >= 8;
        if (w == 8)
            for (KvTier* t : tiers) t->clear_stats(st);
        std::vector<int32_t> hpos((size_t) S * 16, 0), hsel((size_t) S * L * groups * sel_group, 0);
        for (int sl = 0; sl < S; ++sl) {
            for (int r = 0; r < 16; ++r) hpos[(size_t) sl * 16 + r] = (int32_t) (head[sl] + r);
            for (int l = 0; l < L; ++l) {
                Selector& se = selectors[(size_t) sl * L + l];
                se.drift(head[sl]);
                for (int g = 0; g < groups; ++g)
                    for (int r = 0; r < std::min(8, rows_per_slot - 8 * g); ++r)
                        se.pick(head[sl] + g * 8 + r, K, hsel.data() + (((size_t) sl * L + l) * groups + g) * sel_group + (size_t) r * K);
            }
        }
        CU(cudaMemcpy(d_pos, hpos.data(), hpos.size() * 4, cudaMemcpyHostToDevice));
        CU(cudaMemcpy(d_sel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice));
        for (int v = 0; v < kArms; ++v) {
            KvTier& t = *tiers[v];
            kvt_set_select_version(version[v]);
            CU(cudaStreamSynchronize(st));
            CU(cudaEventRecord(e0[v], st));
            for (int l = 0; l < L; ++l) {
                for (int sl = 0; sl < S; ++sl)
                    kvt_commit(t.staging(), d_pos + sl * 16, rows_per_slot, l, s, t.pool_view(sl), t.cache(sl, l), t.stats_dev(), st);
                for (int g = 0; g < groups; ++g) {
                    const int n = std::min(8, rows_per_slot - 8 * g);
                    if (v < 2) {
                        for (int sl = 0; sl < S; ++sl)
                            kvt_select(d_pos + sl * 16 + 8 * g, d_sel + (((size_t) sl * L + l) * groups + g) * sel_group, n, l, s, t.pool_view(sl),
                                       t.cache(sl, l), d_out + ((size_t) sl * groups + g) * sel_group, t.scratch(sl), t.stats_dev(), st);
                    } else {
                        KvtSelSeg seg[S];
                        for (int sl = 0; sl < S; ++sl) {
                            seg[sl].pos = d_pos + sl * 16 + 8 * g, seg[sl].sel = d_sel + (((size_t) sl * L + l) * groups + g) * sel_group;
                            seg[sl].rows = n, seg[sl].pool = t.pool_view(sl), seg[sl].cache = t.cache(sl, l);
                            seg[sl].out_idx = d_out + ((size_t) sl * groups + g) * sel_group, seg[sl].scratch = t.scratch(sl);
                        }
                        kvt_select_batch(seg, S, l, s, t.stats_dev(), st);
                    }
                }
            }
            CU(cudaEventRecord(e1[v], st));
            CU(cudaEventSynchronize(e1[v]));
            float ms = 0;
            CU(cudaEventElapsedTime(&ms, e0[v], e1[v]));
            if (measured) us[v].push_back(ms * 1000.0);
        }
        if (w < kSimWindows) {   // slot 0's caches against the host reference
            for (int l = 0; l < L; ++l) {
                std::vector<int32_t> p(16), out;
                for (int r = 0; r < 16; ++r) p[(size_t) r] = (int32_t) (head[0] + r);
                sim[(size_t) l]->commit(p.data(), rows_per_slot);
                for (int g = 0; g < groups; ++g) {
                    const int n = std::min(8, rows_per_slot - 8 * g);
                    sim[(size_t) l]->select(p.data() + 8 * g, hsel.data() + (((size_t) 0 * L + l) * groups + g) * sel_group, n, out);
                }
                std::vector<int32_t> tag((size_t) s.rows());
                std::vector<uint32_t> stamp((size_t) s.lru);
                for (int v = 0; v < kArms; ++v) {
                    const LayerCacheView cv = tiers[v]->cache(0, l);
                    CU(cudaMemcpy(tag.data(), cv.tag, tag.size() * 4, cudaMemcpyDeviceToHost));
                    CU(cudaMemcpy(stamp.data(), cv.stamp, stamp.size() * 4, cudaMemcpyDeviceToHost));
                    bad_sim += tag != sim[(size_t) l]->tags() || stamp != sim[(size_t) l]->stamps();
                }
            }
        }
        for (int sl = 0; sl < S; ++sl) head[sl] += rows_per_slot;
    }
    // V1, A and B must have ended with identical caches
    int bad_ab = 0;
    for (int sl = 0; sl < S; ++sl)
        for (int l = 0; l < L; ++l) {
            std::vector<int32_t> ta((size_t) s.rows()), tb(ta.size());
            std::vector<uint32_t> sa((size_t) s.lru), sb(sa.size());
            const LayerCacheView ca = tier_a.cache(sl, l);
            CU(cudaMemcpy(ta.data(), ca.tag, ta.size() * 4, cudaMemcpyDeviceToHost));
            CU(cudaMemcpy(sa.data(), ca.stamp, sa.size() * 4, cudaMemcpyDeviceToHost));
            for (KvTier* o : {&tier_v1, &tier_b, &tier_c}) {
                const LayerCacheView cb = o->cache(sl, l);
                CU(cudaMemcpy(tb.data(), cb.tag, tb.size() * 4, cudaMemcpyDeviceToHost));
                CU(cudaMemcpy(sb.data(), cb.stamp, sb.size() * 4, cudaMemcpyDeviceToHost));
                bad_ab += ta != tb || sa != sb;
            }
        }
    const TierStats t1 = tier_v1.read_stats(st), ta = tier_a.read_stats(st), tb = tier_b.read_stats(st), tc = tier_c.read_stats(st);
    for (int v = 0; v < kArms; ++v) std::sort(us[v].begin(), us[v].end());
    const double rows_total = (double) ta.entries / K;
    std::printf("  hit %.2f%% (sink %.2f ring %.2f lru %.2f) | fetched %.1f rows per layer-row = %.3f MB per token-row (8 layers) | errors %llu/%llu\n",
                100.0 * (ta.sink_hits + ta.ring_hits + ta.lru_hits) / (double) ta.entries, 100.0 * ta.sink_hits / (double) ta.entries,
                100.0 * ta.ring_hits / (double) ta.entries, 100.0 * ta.lru_hits / (double) ta.entries, (double) ta.fetched_rows / rows_total,
                8.0 * ta.fetched_rows / rows_total * kTierRowBytes / 1e6, ta.errors, tb.errors + t1.errors + tc.errors);
    const char* name[kArms] = {"V1 first kernel, one launch a (slot, layer, group)", "A rewritten kernel, one launch a (slot, layer, group)",
                               "B rewritten kernel, one launch a (layer, group) over the slots",
                               "C version 3: B + the fetch as a second launch of many blocks"};
    for (int v = 0; v < kArms; ++v)
        if (!us[v].empty())
            std::printf("  window, %s: median %.0f us, p10 %.0f, p90 %.0f (%d launches)\n", name[v], us[v][us[v].size() / 2], us[v][us[v].size() / 10],
                        us[v][us[v].size() * 9 / 10], v < 2 ? S * L * groups : (v == 3 ? 2 : 1) * L * groups);
    std::printf("  caches of V1, A, B and C identical after the run: %s; slot 0 against the host reference (first %d windows): %s\n",
                bad_ab == 0 ? "yes" : "NO", kSimWindows, bad_sim == 0 ? "yes" : "NO");
    CHECK(bad_ab == 0 && bad_sim == 0 && t1.errors == 0 && ta.errors == 0 && tb.errors == 0 && tc.errors == 0 &&
          ta.fetched_rows == tb.fetched_rows && t1.fetched_rows == ta.fetched_rows && tc.fetched_rows == ta.fetched_rows);
    // one call alone, host-synchronised (the first run's 634 us), each kernel
    for (int ver = 1; ver <= 3; ++ver) {
        kvt_set_select_version(ver);
        std::vector<double> one;
        cudaEvent_t k0, k1;
        CU(cudaEventCreate(&k0));
        CU(cudaEventCreate(&k1));
        std::vector<int32_t> hpos(8), hsel(sel_group);
        Selector se(99);
        se.drift(head[0]);
        for (int i = 0; i < 24; ++i) {
            for (int r = 0; r < 8; ++r) {
                hpos[(size_t) r] = (int32_t) (head[0] + r);
                se.pick(head[0] + r, K, hsel.data() + (size_t) r * K);
            }
            CU(cudaMemcpy(d_pos, hpos.data(), 32, cudaMemcpyHostToDevice));
            CU(cudaMemcpy(d_sel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice));
            CU(cudaEventRecord(k0, st));
            kvt_select(d_pos, d_sel, 8, 0, s, tier_a.pool_view(0), tier_a.cache(0, 0), d_out, tier_a.scratch(0), tier_a.stats_dev(), st);
            CU(cudaEventRecord(k1, st));
            CU(cudaEventSynchronize(k1));
            float ms = 0;
            CU(cudaEventElapsedTime(&ms, k0, k1));
            if (i >= 8) one.push_back(ms * 1000.0);
            head[0] += 8;
            se.drift(head[0]);
        }
        std::sort(one.begin(), one.end());
        std::printf("  one 8-row select call alone, host-synchronised, kernel %d: median %.0f us, p10 %.0f, p90 %.0f\n", ver, one[one.size() / 2],
                    one[one.size() / 10], one[one.size() * 9 / 10]);
    }
    CU(cudaStreamDestroy(st));
}

}  // namespace

int main(int argc, char** argv) {
    int windows = 40, device = 0;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--steps") && i + 1 < argc) windows = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--device") && i + 1 < argc) device = std::atoi(argv[++i]);
    }
    CU(cudaSetDevice(device));
    for (int ver = 1; ver <= 3; ++ver) {   // A. with each select kernel (MISTRAL5_KVT_SELECT)
        kvt_set_select_version(ver);
        std::printf("-- select kernel %d\n", ver);
        correctness();
    }
    timing(4, windows);    // a decode window's rows a slot
    timing(4, windows, 2);   // the same with a slower drift (a hit rate nearer the real dump's ~96%)
    timing(16, windows);   // the shape of the first timing run (2 x 8 rows)
    if (g_fail) {
        std::printf("kvtier_gpu_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("kvtier_gpu_test: PASS\n");
    return 0;
}

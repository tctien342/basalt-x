// src/models/mistral5/kvtier.cpp - the host KV tier's host side (kvtier.hpp).
#include "models/mistral5/kvtier.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5 {

namespace {
uint64_t align256(uint64_t n) { return (n + 255) & ~(uint64_t) 255; }
constexpr uint64_t kMiB = 1ull << 20;
}  // namespace

// ---- byte arithmetic -------------------------------------------------------------------------------------------------------

uint64_t tier_card_bytes(const KvTierConfig& c, int64_t positions, uint64_t granule) {
    if (positions <= 0) return 0;
    const uint64_t L = (uint64_t) c.layers;
    const auto up = [&](uint64_t n) { return granule > 0 ? (n + granule - 1) / granule * granule : n; };
    return L * (up(kTierIdxRowBytes * (uint64_t) positions) + up(4ull * (uint64_t) positions) +
                up((uint64_t) kTierRowBytes * (uint64_t) kvt_rows_for(positions, c.shape)));
}

uint64_t tier_fixed_card_bytes(const KvTierConfig& c) {
    const uint64_t layer = align256((uint64_t) c.shape.rows() * 4 + (uint64_t) c.shape.lru * 4 + 16);
    const uint64_t slot = (uint64_t) c.layers * layer + align256((uint64_t) c.max_pages() * 4);
    return (uint64_t) c.slots * slot + align256((uint64_t) c.stage_rows * kTierRowBytes) + align256((uint64_t) c.stage_rows * 4) +
           (uint64_t) kMaxSelSegs * align256(kvt_scratch_bytes(c.select_rows, c.shape)) +
           align256((uint64_t) std::max(c.select_rows, c.window_rows) * c.shape.top_k * 4) + kvt_union_bytes(c.max_positions, c.union_rows) +
           sizeof(TierStats);
}

uint64_t tier_baseline_card_bytes(const KvTierConfig& c, int64_t positions) {
    return positions <= 0 ? 0 : (uint64_t) c.layers * (kTierRowBytes + kTierIdxRowBytes) * (uint64_t) positions;
}

// ---- CellPages -------------------------------------------------------------------------------------------------------------

bool CellPages::open(int64_t cells, int page_cells, int slots, int64_t max_positions, std::string& err) {
    const std::lock_guard<std::mutex> lk(mu_);
    if (page_cells <= 0 || (page_cells & (page_cells - 1)) != 0 || slots <= 0 || cells < page_cells || max_positions <= 0) {
        err = "kv tier pages: page_cells must be a power of two, with slots, cells and positions positive";
        return false;
    }
    page_cells_ = page_cells;
    slots_ = slots;
    total_pages_ = cells / page_cells;
    max_pages_ = (max_positions + page_cells - 1) / page_cells;
    parked_ = 0;
    free_.clear();
    for (int64_t i = 0; i < total_pages_; ++i) free_.insert((int32_t) i);
    table_.assign((size_t) slots, std::vector<int32_t>((size_t) max_pages_, -1));
    version_.assign((size_t) slots, 0);
    return true;
}

int64_t CellPages::held_(int slot) const {
    int64_t n = 0;
    for (int32_t v : table_[(size_t) slot]) n += v >= 0;
    return n;
}

bool CellPages::ensure(int slot, int64_t positions) {
    const std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= slots_) return false;
    const int64_t need = (positions + page_cells_ - 1) / page_cells_;
    if (need > max_pages_) return false;
    auto& t = table_[(size_t) slot];
    int64_t have = 0;
    while (have < max_pages_ && t[(size_t) have] >= 0) ++have;   // pages are a prefix
    if (need <= have) return true;
    if ((int64_t) free_.size() < need - have) return false;
    for (int64_t i = have; i < need; ++i) {
        t[(size_t) i] = *free_.begin();
        free_.erase(free_.begin());
    }
    ++version_[(size_t) slot];
    return true;
}

void CellPages::trim(int slot, int64_t positions) {
    const std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= slots_) return;
    const int64_t keep = positions <= 0 ? 0 : (positions + page_cells_ - 1) / page_cells_;
    auto& t = table_[(size_t) slot];
    bool changed = false;
    for (int64_t i = keep; i < max_pages_; ++i)
        if (t[(size_t) i] >= 0) {
            free_.insert(t[(size_t) i]);
            t[(size_t) i] = -1;
            changed = true;
        }
    if (changed) ++version_[(size_t) slot];
}

int64_t CellPages::positions(int slot) const {
    const std::lock_guard<std::mutex> lk(mu_);
    return held_(slot) * page_cells_;
}

int64_t CellPages::cell(int slot, int64_t p) const {
    const std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= slots_ || p < 0 || p / page_cells_ >= max_pages_) return -1;
    const int32_t page = table_[(size_t) slot][(size_t) (p / page_cells_)];
    return page < 0 ? -1 : (int64_t) page * page_cells_ + p % page_cells_;
}

void CellPages::copy_table(int slot, int32_t* out) const {
    const std::lock_guard<std::mutex> lk(mu_);
    std::memcpy(out, table_[(size_t) slot].data(), (size_t) max_pages_ * sizeof(int32_t));
}

uint64_t CellPages::version(int slot) const {
    const std::lock_guard<std::mutex> lk(mu_);
    return version_[(size_t) slot];
}

CellPages::Parked CellPages::park(int slot) {
    const std::lock_guard<std::mutex> lk(mu_);
    Parked p;
    if (slot < 0 || slot >= slots_) return p;
    auto& t = table_[(size_t) slot];
    for (int32_t& v : t)
        if (v >= 0) {
            p.pages.push_back(v);
            v = -1;
        }
    parked_ += (int64_t) p.pages.size();
    if (!p.pages.empty()) ++version_[(size_t) slot];
    return p;
}

bool CellPages::adopt(int slot, Parked&& p) {
    const std::lock_guard<std::mutex> lk(mu_);
    if (slot < 0 || slot >= slots_ || held_(slot) != 0 || (int64_t) p.pages.size() > max_pages_) return false;
    auto& t = table_[(size_t) slot];
    for (size_t i = 0; i < p.pages.size(); ++i) t[i] = p.pages[i];
    parked_ -= (int64_t) p.pages.size();
    p.pages.clear();
    ++version_[(size_t) slot];
    return true;
}

void CellPages::release(Parked&& p) {
    const std::lock_guard<std::mutex> lk(mu_);
    for (int32_t v : p.pages) free_.insert(v);
    parked_ -= (int64_t) p.pages.size();
    p.pages.clear();
}

CellPages::Stats CellPages::stats() const {
    const std::lock_guard<std::mutex> lk(mu_);
    Stats s;
    s.total_pages = total_pages_;
    s.free_pages = (int64_t) free_.size();
    s.parked_pages = parked_;
    for (int i = 0; i < slots_; ++i) s.slot_pages.push_back(held_(i));
    return s;
}

// ---- HostKvPool ------------------------------------------------------------------------------------------------------------

HostKvPool::~HostKvPool() {
    if (base_ && backing_.release) backing_.release(base_);
}

bool HostKvPool::open(const KvTierConfig& c, std::string& err, const Backing* backing) {
    if (base_) {
        err = "the host KV pool is open";
        return false;
    }
    if (!pages_.open(c.pool_cells, c.shape.page_cells, c.slots, c.max_positions, err)) return false;
    if (backing) {
        backing_ = *backing;
    } else {
        backing_.alloc = [](size_t bytes, std::string& e) -> uint8_t* {
            void* p = nullptr;
            const cudaError_t r = cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
            if (r != cudaSuccess) {
                e = std::string("cudaHostAlloc of the KV pool: ") + cudaGetErrorString(r);
                cudaGetLastError();
                return nullptr;
            }
            return static_cast<uint8_t*>(p);
        };
        backing_.release = [](uint8_t* p) { cudaFreeHost(p); };
    }
    cells_ = (int64_t) (c.pool_cells / c.shape.page_cells) * c.shape.page_cells;   // whole pages only
    bytes_ = (uint64_t) c.layers * (uint64_t) cells_ * kTierRowBytes;
    base_ = backing_.alloc((size_t) bytes_, err);
    if (!base_) return false;
    return true;
}

bool HostKvPool::copy_out(int slot, int layer, int64_t pos0, int64_t n, uint8_t* dst) const {
    for (int64_t i = 0; i < n; ++i) {
        const int64_t cell = pages_.cell(slot, pos0 + i);
        if (cell < 0) return false;
        std::memcpy(dst + (size_t) i * kTierRowBytes, row(layer, cell), kTierRowBytes);
    }
    return true;
}

bool HostKvPool::copy_in(int slot, int layer, int64_t pos0, int64_t n, const uint8_t* src) {
    for (int64_t i = 0; i < n; ++i) {
        const int64_t cell = pages_.cell(slot, pos0 + i);
        if (cell < 0) return false;
        std::memcpy(row(layer, cell), src + (size_t) i * kTierRowBytes, kTierRowBytes);
    }
    return true;
}

// ---- ElasticRows -----------------------------------------------------------------------------------------------------------

bool ElasticRows::open(int slots, int layers, uint64_t elem_bytes, int64_t max_rows, std::string& err) {
    slots_ = slots, layers_ = layers, elem_ = elem_bytes;
    arr_.clear();
    rows_.assign((size_t) slots, 0);
    for (int i = 0; i < slots * layers; ++i) {
        arr_.push_back(std::make_unique<core::ElasticArray>());
        if (!arr_.back()->open((uint64_t) max_rows * elem_bytes, err, 1)) return false;   // one granule a step: an idle slot backs little
    }
    return true;
}

uint64_t ElasticRows::growth(int slot, int64_t rows) const {
    uint64_t n = 0;
    for (int l = 0; l < layers_; ++l) n += arr_[(size_t) slot * layers_ + l]->growth((uint64_t) rows * elem_);
    return n;
}

uint64_t ElasticRows::backed_bytes(int slot) const {
    uint64_t n = 0;
    for (int l = 0; l < layers_; ++l) n += arr_[(size_t) slot * layers_ + l]->backed();
    return n;
}

bool ElasticRows::ensure(int slot, int64_t rows, uint64_t keep_free, void* stream, std::string& err) {
    if (rows <= rows_[(size_t) slot]) return true;
    for (int l = 0; l < layers_; ++l) {
        if (arr_[(size_t) slot * layers_ + l]->ensure((uint64_t) rows * elem_, keep_free, err, stream)) continue;
        for (int k = 0; k <= l; ++k) arr_[(size_t) slot * layers_ + k]->trim((uint64_t) rows_[(size_t) slot] * elem_);
        return false;
    }
    rows_[(size_t) slot] = rows;
    return true;
}

void ElasticRows::trim(int slot, int64_t rows) {
    rows = std::max<int64_t>(rows, 0);
    if (rows >= rows_[(size_t) slot]) return;
    for (int l = 0; l < layers_; ++l) arr_[(size_t) slot * layers_ + l]->trim((uint64_t) rows * elem_);
    rows_[(size_t) slot] = rows;
}

// ---- the tier lender -------------------------------------------------------------------------------------------------------

Lender make_tier_lender(core::ExpertTier* tier, std::function<bool(std::string&)> drain, std::function<void()> resume) {
    Lender l;
    if (!tier) return l;
    l.keep_free = [tier] { return tier->free_floor(); };
    l.drain = [tier, drain](std::string& err) {
        if (drain && !drain(err)) return false;
        tier->settle();
        return true;
    };
    l.lend = [tier](uint64_t need) {
        if (!(tier->partial_lend() && tier->lend(need + 64 * kMiB))) tier->lend_all();
        tier->settle();
    };
    l.lend_all = [tier] {
        tier->lend_all();
        tier->settle();
    };
    l.restore = [tier, resume] {
        std::string r;
        if (!tier->reclaim(r, true)) basalt::log::warn("basalt mistral5", "kv tier: the tier takes back its copies: %s", r.c_str());
        tier->grow();
        if (resume) resume();
    };
    return l;
}

LendGrow lend_and_grow(const Lender* lender, const std::function<uint64_t()>& need, const std::function<bool()>& grow, std::string& err) {
    if (grow()) return LendGrow::Grown;
    if (!lender || !*lender) return LendGrow::Failed;
    const uint64_t n = need();
    if (!lender->drain || !lender->drain(err)) return LendGrow::NotDrained;
    lender->lend(n);
    bool ok = grow();
    if (!ok && lender->lend_all) {
        lender->lend_all();
        ok = grow();
    }
    if (lender->restore) lender->restore();
    return ok ? LendGrow::Grown : LendGrow::Failed;
}

void give_back(const Lender* lender, bool shrank) {
    std::string e;
    if (shrank && lender && *lender && lender->drain && lender->drain(e) && lender->restore) lender->restore();
}

// ---- KvTier ----------------------------------------------------------------------------------------------------------------

namespace {
bool cuda_ok(cudaError_t r, const char* what, std::string& err) {
    if (r == cudaSuccess) return true;
    err = std::string(what) + ": " + cudaGetErrorString(r);
    cudaGetLastError();
    return false;
}
}  // namespace

KvTier::~KvTier() {
    cudaFree(meta_);
    cudaFree(staging_);
    cudaFree(iota_);
    cudaFree(index_);
    cudaFree(scratch_);
    cudaFree(union_mem_);
    cudaFree(stats_);
}

bool KvTier::open(const KvTierConfig& c, std::string& err) {
    cfg_ = c;
    const TierShape& s = c.shape;
    if (c.select_rows <= 0 || c.select_rows > kvt_max_rows(s) || c.stage_rows <= 0 || c.layers <= 0 || c.slots <= 0) {
        err = "kv tier: select_rows must be 1..lru/top_k, with positive stage_rows, layers and slots";
        return false;
    }
    if (!pool_.open(c, err)) return false;
    if (!idx_.open(c.slots, c.layers, kTierIdxRowBytes, c.max_positions, err) || !map_.open(c.slots, c.layers, 4, c.max_positions, err) ||
        !rows_.open(c.slots, c.layers, kTierRowBytes, s.rows(), err))
        return false;
    meta_layer_ = align256((uint64_t) s.rows() * 4 + (uint64_t) s.lru * 4 + 16);
    meta_slot_ = (size_t) c.layers * meta_layer_ + align256((uint64_t) c.max_pages() * 4);
    void* p = nullptr;
    if (!cuda_ok(cudaMalloc(&p, meta_slot_ * (size_t) c.slots), "kv tier meta", err)) return false;
    meta_ = static_cast<uint8_t*>(p);
    if (!cuda_ok(cudaMemset(meta_, 0, meta_slot_ * (size_t) c.slots), "kv tier meta clear", err)) return false;
    if (!cuda_ok(cudaMalloc(&p, (size_t) c.stage_rows * kTierRowBytes), "kv tier staging", err)) return false;
    staging_ = static_cast<uint8_t*>(p);
    if (!cuda_ok(cudaMalloc(&p, (size_t) c.stage_rows * 4), "kv tier iota", err)) return false;
    iota_ = static_cast<int32_t*>(p);
    std::vector<int32_t> io((size_t) c.stage_rows);
    for (int i = 0; i < c.stage_rows; ++i) io[(size_t) i] = i;
    if (!cuda_ok(cudaMemcpy(iota_, io.data(), io.size() * 4, cudaMemcpyHostToDevice), "kv tier iota copy", err)) return false;
    if (c.window_rows <= 0 || c.union_rows <= 0) {
        err = "kv tier: window_rows and union_rows must be positive";
        return false;
    }
    if (!cuda_ok(cudaMalloc(&p, (size_t) std::max(c.select_rows, c.window_rows) * s.top_k * 4), "kv tier index list", err)) return false;
    index_ = static_cast<int32_t*>(p);
    scratch_stride_ = (size_t) align256(kvt_scratch_bytes(c.select_rows, s));
    if (!cuda_ok(cudaMalloc(&scratch_, scratch_stride_ * kMaxSelSegs), "kv tier scratch", err)) return false;
    {   // the chunk path's union: bitmap and prefix words (a bit a position), the meta words, the rows
        const size_t words = (size_t) ((c.max_positions + 31) / 32), wb = (size_t) align256(words * 4);
        if (!cuda_ok(cudaMalloc(&p, kvt_union_bytes(c.max_positions, c.union_rows)), "kv tier union", err)) return false;
        union_mem_ = static_cast<uint8_t*>(p);
        union_.bitmap = reinterpret_cast<uint32_t*>(union_mem_);
        union_.prefix = reinterpret_cast<uint32_t*>(union_mem_ + wb);
        union_.meta = reinterpret_cast<int32_t*>(union_mem_ + 2 * wb);
        union_.rows = union_mem_ + 2 * wb + 256;
        union_.words = (int64_t) words;
        union_.capacity = c.union_rows;
    }
    if (!cuda_ok(cudaMalloc(&p, sizeof(TierStats)), "kv tier stats", err)) return false;
    stats_ = static_cast<TierStats*>(p);
    if (!cuda_ok(cudaMemset(stats_, 0, sizeof(TierStats)), "kv tier stats clear", err)) return false;
    table_host_.assign((size_t) c.max_pages(), -1);
    for (int sl = 0; sl < c.slots; ++sl) {
        upload_table(sl, nullptr);
        reset_meta(sl, nullptr);
    }
    return cuda_ok(cudaDeviceSynchronize(), "kv tier init", err);
}

PoolView KvTier::pool_view(int slot) const {
    PoolView v;
    v.base = pool_.base();
    v.cells = pool_.cells();
    v.page_table = reinterpret_cast<const int32_t*>(meta_ + (size_t) slot * meta_slot_ + (size_t) cfg_.layers * meta_layer_);
    v.pages = (int32_t) cfg_.max_pages();
    return v;
}

LayerCacheView KvTier::cache(int slot, int layer) const {
    const TierShape& s = cfg_.shape;
    uint8_t* m = meta_ + (size_t) slot * meta_slot_ + (size_t) layer * meta_layer_;
    LayerCacheView v;
    v.rows = rows_.data(slot, layer);
    v.tag = reinterpret_cast<int32_t*>(m);
    v.stamp = reinterpret_cast<uint32_t*>(m + (size_t) s.rows() * 4);
    v.clock = reinterpret_cast<uint32_t*>(m + (size_t) s.rows() * 4 + (size_t) s.lru * 4);
    v.map = reinterpret_cast<int32_t*>(map_.data(slot, layer));
    v.map_positions = map_.backed_rows(slot);
    return v;
}

void KvTier::upload_table(int slot, void* stream) {
    pool_.pages().copy_table(slot, table_host_.data());
    cudaMemcpyAsync(const_cast<int32_t*>(pool_view(slot).page_table), table_host_.data(), table_host_.size() * 4, cudaMemcpyHostToDevice,
                    (cudaStream_t) stream);
}

void KvTier::reset_meta(int slot, void* stream) {
    for (int l = 0; l < cfg_.layers; ++l) kvt_reset(cfg_.shape, cache(slot, l), stream);
}

void KvTier::reset_cache(int slot, void* stream) { reset_meta(slot, stream); }

uint64_t KvTier::card_bytes(int slot) const { return idx_.backed_bytes(slot) + map_.backed_bytes(slot) + rows_.backed_bytes(slot); }

uint64_t KvTier::growth(int slot, int64_t positions) const {
    return idx_.growth(slot, positions) + map_.growth(slot, positions) + rows_.growth(slot, kvt_rows_for(positions, cfg_.shape));
}

void KvTier::refill(int slot, int64_t length, void* stream) {
    reset_meta(slot, stream);
    for (int l = 0; l < cfg_.layers; ++l) kvt_refill(length, l, cfg_.shape, pool_view(slot), cache(slot, l), stats_, stream);
}

bool KvTier::grow_card(int slot, int64_t positions, uint64_t keep, void* stream, std::string& e) {
    const int64_t pi = idx_.backed_rows(slot), pm = map_.backed_rows(slot), pr = rows_.backed_rows(slot);
    if (idx_.ensure(slot, positions, keep, stream, e) && map_.ensure(slot, positions, keep, stream, e) &&
        rows_.ensure(slot, kvt_rows_for(positions, cfg_.shape), keep, stream, e))
        return true;
    idx_.trim(slot, pi);
    map_.trim(slot, pm);
    rows_.trim(slot, pr);
    return false;
}

bool KvTier::ensure(int slot, int64_t positions, const Lender* lender, void* stream, std::string& err) {
    if (positions > cfg_.max_positions) {
        err = "kv tier: " + std::to_string((long long) positions) + " positions are past the slot's context";
        return false;
    }
    const int64_t prev_cells = pool_.pages().positions(slot);
    if (!pool_.pages().ensure(slot, positions)) {
        err = "the host KV pool cannot back " + std::to_string((long long) positions) + " positions for this slot (" +
              std::to_string((long long) pool_.pages().stats().free_pages) + " free pages of " + std::to_string(cfg_.shape.page_cells) + " cells)";
        return false;
    }
    const uint64_t keep = lender && lender->keep_free ? lender->keep_free() : (256ull << 20);
    std::string e;
    const LendGrow r = lend_and_grow(
        lender, [&] { return growth(slot, positions); },
        [&] {
            e.clear();
            return grow_card(slot, positions, keep, stream, e);
        },
        err);
    if (r == LendGrow::NotDrained) {
        pool_.pages().trim(slot, prev_cells);
        if (err.empty()) err = "kv tier: the tier could not be drained";
        return false;
    }
    if (r == LendGrow::Failed) {
        pool_.pages().trim(slot, prev_cells);
        err = "kv tier cannot back " + std::to_string((long long) positions) + " positions on the card: " + e;
        return false;
    }
    upload_table(slot, stream);
    if (positions > prev_cells)
        basalt::log::info("basalt mistral5", "kv tier (slot %d): %lld positions backed, %.0f MiB on the card", slot, (long long) positions,
                          (double) card_bytes(slot) / (1024.0 * 1024.0));
    return true;
}

void KvTier::trim_card(int slot, int64_t positions, void* stream) {
    const TierShape& s = cfg_.shape;
    cudaStreamSynchronize((cudaStream_t) stream);
    idx_.trim(slot, positions);
    map_.trim(slot, positions);
    rows_.trim(slot, kvt_rows_for(positions, s));
    for (int l = 0; l < cfg_.layers; ++l) {
        const LayerCacheView c = cache(slot, l);
        if (positions <= s.sinks + s.ring) {   // the LRU's rows are gone: forget them
            cudaMemsetAsync(c.tag + s.sinks + s.ring, 0xFF, (size_t) s.lru * 4, (cudaStream_t) stream);
            cudaMemsetAsync(c.stamp, 0, (size_t) s.lru * 4, (cudaStream_t) stream);
        }
        kvt_truncate((int32_t) std::min<int64_t>(positions, INT32_MAX), s, c, stream);
    }
}

void KvTier::trim(int slot, int64_t positions, bool host_too, const Lender* lender, void* stream) {
    const uint64_t before = card_bytes(slot);
    trim_card(slot, positions, stream);
    if (host_too) {
        pool_.pages().trim(slot, positions);
        upload_table(slot, stream);
    }
    cudaStreamSynchronize((cudaStream_t) stream);
    give_back(lender, card_bytes(slot) < before);
}

CellPages::Parked KvTier::park(int slot, const Lender* lender, void* stream) {
    CellPages::Parked token = pool_.pages().park(slot);
    upload_table(slot, stream);
    trim(slot, 0, false, lender, stream);
    reset_meta(slot, stream);
    return token;
}

bool KvTier::unpark(int slot, CellPages::Parked&& cells, int64_t length, int64_t bound, const Lender* lender, void* stream, std::string& err) {
    if (!pool_.pages().adopt(slot, std::move(cells))) {
        err = "kv tier: the slot still holds cells";
        return false;
    }
    if (!ensure(slot, std::max(bound, length), lender, stream, err)) {
        cells = pool_.pages().park(slot);
        upload_table(slot, stream);
        return false;
    }
    refill(slot, length, stream);
    return true;
}

TierStats KvTier::read_stats(void* stream) const {
    TierStats s{};
    cudaStreamSynchronize((cudaStream_t) stream);
    cudaMemcpy(&s, stats_, sizeof s, cudaMemcpyDeviceToHost);
    return s;
}

void KvTier::clear_stats(void* stream) {
    cudaStreamSynchronize((cudaStream_t) stream);
    cudaMemset(stats_, 0, sizeof(TierStats));
}

}  // namespace basalt::models::mistral5

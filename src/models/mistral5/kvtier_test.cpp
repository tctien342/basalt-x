// src/models/mistral5/kvtier_test.cpp - the host KV tier on the CPU (kvtier.hpp, kvtier_sim.hpp): the pool's page accounting and
// addressing, the byte arithmetic, the hit-cache policy (the simulation the GPU kernels are checked against) on hand cases and a
// randomised content check, and - when KVTIER_TOPK (or argv[1]) names a top-k dump (M5TOPK01, from MISTRAL5_TOPK_LOG) - the hit
// rate of the real selections of a 32K and a 128K run against the numbers kvt_stats.py measured. No GPU.
#include "models/mistral5/kvtier.hpp"
#include "models/mistral5/kvtier_sim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>

namespace {
using namespace basalt::models::mistral5;

int failures = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);   \
            ++failures;                                                \
        }                                                              \
    } while (0)

// ---------------------------------------------------------------------------------------------------- pool pages

void pages() {
    CellPages cp;
    std::string err;
    CHECK(!cp.open(100, 3, 4, 1000, err));   // not a power of two
    CHECK(cp.open(8 * 4096, 4096, 3, 6 * 4096, err));
    CHECK(cp.total_pages() == 8 && cp.max_pages() == 6);
    // lowest free page first, a slot's pages are a prefix
    CHECK(cp.ensure(0, 1) && cp.positions(0) == 4096 && cp.cell(0, 0) == 0 && cp.cell(0, 4095) == 4095 && cp.cell(0, 4096) == -1);
    CHECK(cp.ensure(1, 4097) && cp.positions(1) == 8192 && cp.cell(1, 0) == 4096 && cp.cell(1, 4096) == 2 * 4096 + 0);
    CHECK(cp.ensure(0, 6 * 4096) && cp.cell(0, 4096) == 3 * 4096);
    CHECK(cp.positions(0) == 6 * 4096);
    // all-or-nothing: 8 pages, 6 + 2 held -> a slot wanting 2 more fails and changes nothing
    const auto before = cp.stats();
    CHECK(before.free_pages == 0);
    CHECK(!cp.ensure(2, 4096));
    CHECK(cp.positions(2) == 0);
    CHECK(!cp.ensure(0, 7 * 4096));   // past the slot's context (6 pages) 
    // trim gives back the tail; positions rounds up to a page
    cp.trim(0, 4097);
    CHECK(cp.positions(0) == 2 * 4096 && cp.stats().free_pages == 4);
    CHECK(cp.ensure(2, 3 * 4096) && cp.cell(2, 0) == 4 * 4096);   // reuses the lowest freed pages (1.. no: 4,5,6 are free)
    // park keeps the cells, the slot is empty, a token adopts into any slot
    const uint64_t v0 = cp.version(1);
    CellPages::Parked tok = cp.park(1);
    CHECK(tok.pages.size() == 2 && cp.positions(1) == 0 && cp.stats().parked_pages == 2 && cp.version(1) != v0);
    CHECK(!cp.adopt(0, std::move(tok)));   // slot 0 holds pages
    CHECK(tok.pages.size() == 2);          // a refused adopt leaves the token whole
    cp.trim(0, 0);
    CHECK(cp.adopt(0, std::move(tok)) && tok.empty());
    CHECK(cp.positions(0) == 2 * 4096 && cp.cell(0, 0) == 1 * 4096 && cp.stats().parked_pages == 0);
    CellPages::Parked t2 = cp.park(0);
    cp.release(std::move(t2));
    CHECK(cp.stats().parked_pages == 0 && cp.positions(0) == 0);
    int32_t table[6];
    cp.copy_table(2, table);
    CHECK(table[0] >= 0 && table[1] >= 0 && table[2] >= 0 && table[3] == -1);
    // accounting adds up
    const auto st = cp.stats();
    int64_t held = 0;
    for (int64_t n : st.slot_pages) held += n;
    CHECK(held + st.free_pages + st.parked_pages == st.total_pages);
}

void pool_memory() {
    KvTierConfig c;
    c.slots = 2;
    c.pool_cells = 4 * 4096;
    c.max_positions = 3 * 4096;
    HostKvPool pool;
    uint8_t* mem = nullptr;
    HostKvPool::Backing b;
    b.alloc = [&](size_t bytes, std::string&) { return mem = static_cast<uint8_t*>(std::calloc(bytes, 1)); };
    b.release = [](uint8_t* p) { std::free(p); };
    std::string err;
    CHECK(pool.open(c, err, &b));
    CHECK(pool.bytes() == 8ull * 4 * 4096 * 528);
    CHECK(pool.row(0, 0) == mem && pool.row(1, 0) == mem + 4 * 4096 * 528ull && pool.row(7, 4 * 4096 - 1) == mem + pool.bytes() - 528);
    CHECK(pool.pages().ensure(0, 100) && pool.pages().ensure(1, 4097));
    std::vector<uint8_t> src(528 * 20), got(528 * 5);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t) (i * 7 + 3);
    CHECK(pool.copy_in(1, 3, 4094, 5, src.data()));   // crosses a page edge: positions 4094..4098 of slot 1
    CHECK(pool.copy_out(1, 3, 4094, 5, got.data()) && std::memcmp(got.data(), src.data(), 528 * 5) == 0);
    CHECK(std::memcmp(pool.row(3, pool.pages().cell(1, 4096)), src.data() + 2 * 528, 528) == 0);
    CHECK(!pool.copy_in(0, 0, 4090, 20, src.data()));   // slot 0 backs one page only
}

void bytes() {
    KvTierConfig c;   // the design's geometry: 4 slots, 512K, 2M cells, W 4K, C 16K
    c.slots = 4;
    CHECK(c.pool_bytes() == 8ll * 2097152 * 528 && c.pool_bytes() == 8858370048ll);   // 8.25 GiB
    CHECK(kvt_rows_for(2048, c.shape) == 2048 && kvt_rows_for(4160, c.shape) == 4160 && kvt_rows_for(4161, c.shape) == 64 + 4096 + 16384);
    CHECK(kvt_max_rows(c.shape) == 8);
    const uint64_t at512 = tier_card_bytes(c, 524288);
    CHECK(at512 == 8ull * 132 * 524288 + 8ull * 4 * 524288 + 8ull * 528 * 20544);
    const double mib = (double) at512 / (1 << 20);
    CHECK(mib > 540 && mib < 640);   // idx 528 MiB + map 16 + rows 83: the card side of one 512K slot
    CHECK(tier_baseline_card_bytes(c, 524288) == 8ull * 660 * 524288);
    CHECK(tier_card_bytes(c, 0) == 0 && tier_card_bytes(c, 32768) < 8ull * 660 * 32768);
    // an idle slot (<= 2K positions) costs little: that room goes back to the expert cache
    CHECK(tier_card_bytes(c, 2048) < (8ull << 20) * 2);
    const uint64_t fixed = tier_fixed_card_bytes(c);
    CHECK(fixed > 4ull * 8 * (20544 * 8) && fixed < (128ull << 20));   // tags + stamps + staging + index list + scratch + the chunk path's union (69 MiB)
    CHECK(tier_card_bytes(c, 2048, 2u << 20) == 8ull * 3 * (2u << 20) + 8ull * 0 && tier_card_bytes(c, 2048, 2u << 20) == 48ull << 20);   // granule floor: 24 arrays
    CHECK(tier_card_bytes(c, 32768, 2u << 20) == 160ull << 20 && tier_card_bytes(c, 65536, 2u << 20) == 192ull << 20);   // the gpu test's measured 160 / 192 MiB
    CHECK(tier_card_bytes(c, 524288, 2u << 20) >= tier_card_bytes(c, 524288) && tier_card_bytes(c, 524288, 1) == tier_card_bytes(c, 524288, 0));
    // a slot at 512K costs under a quarter of the all-on-card KV (indexer keys stay: 132 of the 660 bytes a position and layer)
    CHECK(4 * tier_card_bytes(c, 524288) < tier_baseline_card_bytes(c, 524288));
}

// ---------------------------------------------------------------------------------------------------- the policy

TierShape tiny() {
    TierShape s;
    s.sinks = 4, s.ring = 16, s.lru = 64, s.top_k = 8, s.page_cells = 64;
    return s;
}

std::vector<int32_t> pick_sorted(std::mt19937& g, int64_t n, int k, const std::vector<int32_t>& favour) {
    std::vector<int32_t> v;
    std::uniform_int_distribution<int64_t> any(0, n - 1);
    std::uniform_int_distribution<int> coin(0, 99);
    while ((int) v.size() < k) {
        int32_t p = !favour.empty() && coin(g) < 70 ? favour[(size_t) (g() % favour.size())] : (int32_t) any(g);
        if (p >= n) continue;
        if (std::find(v.begin(), v.end(), p) == v.end()) v.push_back(p);
    }
    std::sort(v.begin(), v.end());
    return v;
}

void policy_cases() {
    const TierShape s = tiny();   // rows: 4 sinks | 16 ring | 64 lru
    HitCacheSim sim(s, 400);
    // positions 0..199 committed in windows of 4
    for (int p0 = 0; p0 < 200; p0 += 4) {
        const int32_t pos[4] = {p0, p0 + 1, p0 + 2, p0 + 3};
        sim.commit(pos, 4);
    }
    // sinks and the last 16 positions are resident; the ring layout is the identity below sinks + ring
    CHECK(sim.tag(0) == 0 && sim.tag(3) == 3);
    CHECK(sim.ring_row(4) == 4 && sim.ring_row(19) == 19 && sim.ring_row(20) == 4 && sim.ring_row(199) == 4 + (199 - 4) % 16);
    for (int p = 184; p < 200; ++p) CHECK(sim.tag(sim.ring_row(p)) == p);
    // a row at pos 199 selecting 2 sinks, 3 recent, 3 old: the old ones miss and fetch
    int32_t pos = 199;
    std::vector<int32_t> sel = {0, 3, 50, 60, 70, 190, 195, 199}, out;
    SimStats st;
    sim.select(&pos, sel.data(), 1, out, &st);
    CHECK(st.sink_hits == 2 && st.ring_hits == 3 && st.lru_hits == 0 && st.miss_entries == 3 && st.fetched == 3);
    CHECK(out[0] == 0 && out[1] == 3 && out[5] == sim.ring_row(190) && out[7] == sim.ring_row(199));
    const int lru0 = s.sinks + s.ring;
    for (int i : {2, 3, 4}) CHECK(out[(size_t) i] >= lru0 && sim.tag(out[(size_t) i]) == sel[(size_t) i]);
    // empty LRU rows are all stamp 0: the first victims are the lowest rows, handed out in entry order
    CHECK(out[2] == lru0 + 0 && out[3] == lru0 + 1 && out[4] == lru0 + 2);
    // the same selection again: everything hits, the 3 rows are refreshed
    SimStats st2;
    sim.select(&pos, sel.data(), 1, out, &st2);
    CHECK(st2.lru_hits == 3 && st2.miss_entries == 0 && st2.fetched == 0 && sim.clock() == 2 && sim.stamp(0) == 2);
    // two rows asking for the same missing position fetch it once (the lowest entry owns it)
    int32_t pos2[2] = {198, 199};
    std::vector<int32_t> sel2 = {10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12, 13, 14, 15, 16, 18}, out2;
    SimStats st3;
    sim.select(pos2, sel2.data(), 2, out2, &st3);
    CHECK(st3.miss_entries == 16 && st3.fetched == 9);   // 10..17 and 18: 9 distinct positions
    for (int e = 0; e < 8; ++e) CHECK(out2[(size_t) e] == out2[(size_t) (8 + e)] || e == 7);
    for (int e = 0; e < 16; ++e) CHECK(sim.tag(out2[(size_t) e]) == sel2[(size_t) e]);
    // LRU: touch row of position 50 again, then fetch enough new positions to evict; 50 survives, the untouched oldest go first
    HitCacheSim lru(s, 400);
    for (int p0 = 0; p0 < 200; p0 += 4) {
        const int32_t q[4] = {p0, p0 + 1, p0 + 2, p0 + 3};
        lru.commit(q, 4);
    }
    int32_t at = 199;
    std::vector<int32_t> o;
    for (int base = 20; base < 20 + 8 * 8; base += 8) {   // 8 calls x 8 new positions fill the 64 LRU rows
        std::vector<int32_t> s8;
        for (int i = 0; i < 8; ++i) s8.push_back(base + i);
        lru.select(&at, s8.data(), 1, o);
    }
    for (int p = 20; p < 84; ++p) {
        int32_t m = lru.map(p);
        CHECK(m >= lru0 && lru.tag(m) == p);
    }
    std::vector<int32_t> keep = {20, 21, 22, 23, 24, 25, 26, 27};   // refresh the oldest group
    lru.select(&at, keep.data(), 1, o);
    std::vector<int32_t> fresh = {100, 101, 102, 103, 104, 105, 106, 107};   // 8 misses: the victims are the next oldest (28..35)
    SimStats sf;
    lru.select(&at, fresh.data(), 1, o, &sf);
    CHECK(sf.fetched == 8);
    for (int p = 20; p < 28; ++p) CHECK(lru.tag(lru.map(p)) == p);   // kept
    for (int p = 28; p < 36; ++p) CHECK(!(lru.map(p) >= lru0 && lru.tag(lru.map(p)) == p));   // evicted (the map entry is stale, the tag says so)
    for (int p = 36; p < 84; ++p) CHECK(lru.tag(lru.map(p)) == p);
    // commit over a cached position drops the stale copy; truncate forgets everything from a position; refill restores the window
    lru.commit(&(at = 100), 1);   // position 100 rewritten
    CHECK(!(lru.map(100) >= lru0 && lru.tag(lru.map(100)) == 100));
    lru.truncate(60);
    for (int j = 0; j < s.rows(); ++j) CHECK(lru.tag(j) < 60);
    HitCacheSim rf(s, 400);
    rf.refill(300);
    for (int p = 0; p < 4; ++p) CHECK(rf.tag(p) == p);
    for (int p = 284; p < 300; ++p) CHECK(rf.tag(rf.ring_row(p)) == p);
    // a short context (n <= top_k) lists positions 0..n-1, all resident below sinks + ring: row == position
    HitCacheSim shortc(s, 400);
    for (int p0 = 0; p0 < 8; p0 += 4) {
        const int32_t q[4] = {p0, p0 + 1, p0 + 2, p0 + 3};
        shortc.commit(q, 4);
    }
    int32_t p5 = 5;
    std::vector<int32_t> dummy(8, 0);
    shortc.select(&p5, dummy.data(), 1, o);
    for (int i = 0; i < 6; ++i) CHECK(o[(size_t) i] == i);
}

// Many random calls: every index points at a row that holds the asked position (the bitwise content of a gather from a full
// cache), a second sim fed the same calls is identical in every tag, stamp, map entry and index list, and counts add up.
void policy_random() {
    TierShape s = tiny();
    std::mt19937 g(12345);
    HitCacheSim a(s, 5000), b(s, 5000);
    int64_t head = 0;
    SimStats total;
    for (int step = 0; step < 600; ++step) {
        const int rows = 1 + (int) (g() % kvt_max_rows(s));   // up to 8 rows
        std::vector<int32_t> pos((size_t) rows);
        for (int r = 0; r < rows; ++r) pos[(size_t) r] = (int32_t) (head + r);
        a.commit(pos.data(), rows), b.commit(pos.data(), rows);
        std::vector<int32_t> sel((size_t) rows * s.top_k);
        std::vector<int32_t> hot;
        for (int p = std::max<int64_t>(0, head - 400); p < head; p += 3) hot.push_back(p);
        for (int r = 0; r < rows; ++r) {
            const int64_t n = pos[(size_t) r] + 1;
            const std::vector<int32_t> v = n > s.top_k ? pick_sorted(g, n, s.top_k, hot) : std::vector<int32_t>();
            for (int i = 0; i < (int) v.size(); ++i) sel[(size_t) r * s.top_k + i] = v[(size_t) i];
        }
        std::vector<int32_t> oa, ob;
        SimStats sa;
        a.select(pos.data(), sel.data(), rows, oa, &sa);
        b.select(pos.data(), sel.data(), rows, ob);
        CHECK(oa == ob);
        for (int r = 0; r < rows; ++r) {
            const int64_t n = pos[(size_t) r] + 1;
            for (int i = 0; i < (int) std::min<int64_t>(n, s.top_k); ++i) {
                const int32_t want = n > s.top_k ? sel[(size_t) r * s.top_k + i] : i;
                const int row = oa[(size_t) r * s.top_k + i];
                if (a.tag(row) != want) {
                    std::printf("step %d row %d i %d want %d got row %d tag %d\n", step, r, i, want, row, a.tag(row));
                    CHECK(false);
                    return;
                }
            }
        }
        CHECK(sa.entries == sa.sink_hits + sa.ring_hits + sa.lru_hits + sa.miss_entries && sa.errors == 0);
        total += sa;
        head += 1 + (int) (g() % 5);
        if (step % 150 == 149) {   // a fork: the conversation rewinds 40 positions
            head -= 40;
            a.truncate((int32_t) head), b.truncate((int32_t) head);
        }
    }
    CHECK(a.tags() == b.tags() && a.stamps() == b.stamps() && a.clock() == b.clock());
    for (int64_t p = 0; p < 5000; ++p) CHECK(a.map(p) == b.map(p));
    std::printf("  random calls: hit %.1f%% of %llu entries\n", 100 * total.hit_rate(), (unsigned long long) total.entries);
    CHECK(total.hit_rate() > 0.05);
}

// ---------------------------------------------------------------------------------------------------- the real dump

struct Rec {
    int64_t step, pos;
    int layer;
    std::vector<int32_t> sel;
};

bool read_dump(const char* path, int& top_k, std::vector<Rec>& out) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    char magic[8];
    uint32_t hdr[2];
    if (std::fread(magic, 1, 8, f) != 8 || std::memcmp(magic, "M5TOPK01", 8) != 0 || std::fread(hdr, 4, 2, f) != 2) {
        std::fclose(f);
        return false;
    }
    top_k = (int) hdr[0];
    for (;;) {
        int64_t h[2];
        int32_t t[2];
        if (std::fread(h, 8, 2, f) != 2 || std::fread(t, 4, 2, f) != 2) break;
        if (t[1] < 0 || t[1] > 1 << 20) break;
        Rec r;
        r.step = h[0], r.pos = h[1], r.layer = t[0] & 0xFF;
        r.sel.resize((size_t) t[1]);
        if (std::fread(r.sel.data(), 4, r.sel.size(), f) != r.sel.size()) break;
        if (!(t[0] & 0x100)) out.push_back(std::move(r));   // decode rows only
    }
    std::fclose(f);
    return true;
}

// Replays the dump's decode selections through a hit cache per layer: a window's rows of a layer are one call (committed first,
// as the engine does), a break in the positions (-16..+64 from the layer's last record) starts a new request whose ring and
// sinks the prompt had written.
SimStats replay(const std::vector<Rec>& recs, int top_k, int sinks, int ring, int lru, std::vector<SimStats>* per_layer = nullptr) {
    TierShape s;
    s.sinks = sinks, s.ring = ring, s.lru = lru, s.top_k = top_k;
    int64_t maxp = 0;
    for (const Rec& r : recs) maxp = std::max<int64_t>(maxp, r.pos + 1);
    std::vector<std::unique_ptr<HitCacheSim>> sim(8);
    std::vector<int64_t> last(8, INT64_MIN);
    SimStats all;
    if (per_layer) per_layer->assign(8, SimStats());
    size_t i = 0;
    while (i < recs.size()) {
        // one window: the records of one step, grouped by layer in file order
        size_t j = i;
        std::map<int, std::vector<const Rec*>> by_layer;
        while (j < recs.size() && recs[j].step == recs[i].step) by_layer[recs[j].layer].push_back(&recs[j]), ++j;
        for (auto& [layer, rs] : by_layer) {
            for (size_t k = 0; k < rs.size(); k += (size_t) kvt_max_rows(s)) {
                const size_t n = std::min<size_t>((size_t) kvt_max_rows(s), rs.size() - k);
                const Rec& first = *rs[k];
                if (!sim[(size_t) layer] || !(first.pos - last[(size_t) layer] >= -16 && first.pos - last[(size_t) layer] <= 64)) {
                    sim[(size_t) layer] = std::make_unique<HitCacheSim>(s, maxp + 1);
                    sim[(size_t) layer]->refill(first.pos);
                }
                std::vector<int32_t> pos(n), sel(n * (size_t) top_k, 0), out;
                for (size_t r = 0; r < n; ++r) {
                    pos[r] = (int32_t) rs[k + r]->pos;
                    std::copy(rs[k + r]->sel.begin(), rs[k + r]->sel.end(), sel.begin() + (long) (r * (size_t) top_k));
                }
                // rows of a verify window are consecutive positions; a repeat after a rewind is committed as one run
                sim[(size_t) layer]->commit(pos.data(), (int) n);
                SimStats st;
                sim[(size_t) layer]->select(pos.data(), sel.data(), (int) n, out, &st);
                all += st;
                if (per_layer) (*per_layer)[(size_t) layer] += st;
                last[(size_t) layer] = pos[n - 1];
            }
        }
        i = j;
    }
    return all;
}

void dump_replay(const char* path) {
    int top_k = 0;
    std::vector<Rec> recs;
    if (!read_dump(path, top_k, recs)) {
        std::printf("FAIL cannot read the top-k dump %s\n", path);
        ++failures;
        return;
    }
    std::printf("dump %s: top_k %d, %zu decode records\n", path, top_k, recs.size());
    CHECK(top_k == 2048 && recs.size() > 1000);
    std::vector<SimStats> per;
    const SimStats main = replay(recs, top_k, 64, 4096, 16384, &per);
    std::printf("  sinks 64 + ring 4096 + lru 16384: hit %.2f%%  miss rows/layer-row %.1f  PCIe %.3f MB/token-row\n", 100 * main.hit_rate(),
                (double) main.fetched / (double) (main.entries / top_k), 8.0 * (double) main.fetched / (double) (main.entries / top_k) * 528 / 1e6);
    for (int l = 0; l < 8; ++l) std::printf("    layer %d: hit %.2f%%\n", l, 100 * per[(size_t) l].hit_rate());
    // kvt_stats.py measured 97.1% for W 4K C 16K (96.2% from 64K up); 96.3% for C 8K; 75.9-76.6% for C 2K
    CHECK(main.hit_rate() > 0.955 && main.hit_rate() < 0.99);
    CHECK(main.errors == 0);
    const SimStats c8 = replay(recs, top_k, 64, 4096, 8192);
    std::printf("  lru 8192: hit %.2f%% (kvt_stats 96.3%%)\n", 100 * c8.hit_rate());
    CHECK(c8.hit_rate() > 0.945 && c8.hit_rate() < 0.98 && c8.hit_rate() < main.hit_rate());
    const SimStats c2 = replay(recs, top_k, 64, 4096, 2048);
    std::printf("  lru 2048: hit %.2f%% (kvt_stats 76.6%%)\n", 100 * c2.hit_rate());
    CHECK(c2.hit_rate() > 0.70 && c2.hit_rate() < 0.85);
}

// ---------------------------------------------------------------------------------------------------- lending (the order of the calls)

// A card of `free` bytes the growth takes `want` of, and an expert tier holding `copies` bytes it lends and takes back; every call logged.
struct FakeCard {
    uint64_t free = 0, want = 0, copies = 0, lent = 0;
    bool drain_ok = true, partial = true;
    std::string log;
    Lender lender() {
        Lender l;
        l.keep_free = [] { return (uint64_t) 0; };
        l.drain = [this](std::string& err) {
            log += "D";
            if (!drain_ok) err = "drain refused";
            return drain_ok;
        };
        l.lend = [this](uint64_t need) {
            log += "L";
            const uint64_t n = partial ? std::min(need, copies) : copies;
            copies -= n, free += n, lent += n;
        };
        l.lend_all = [this] {
            log += "A";
            free += copies, lent += copies, copies = 0;
        };
        l.restore = [this] {   // the tier takes back what is free (the growth's bytes are gone from `free`)
            log += "R";
            copies += free, lent = 0, free = 0;
        };
        return l;
    }
    bool grow() {
        log += "G";
        if (want > free) return false;
        free -= want;
        return true;
    }
};

void lending() {
    std::string err;
    {   // room on the card: no lending at all
        FakeCard f{.free = 100, .want = 60, .copies = 1000};
        const Lender l = f.lender();
        CHECK(lend_and_grow(&l, [&] { return f.want; }, [&] { return f.grow(); }, err) == LendGrow::Grown);
        CHECK(f.log == "G" && f.copies == 1000 && f.free == 40);
    }
    {   // short: the tier lends what the growth needs, then takes back the rest
        FakeCard f{.free = 10, .want = 60, .copies = 1000};
        const Lender l = f.lender();
        CHECK(lend_and_grow(&l, [&] { return f.want; }, [&] { return f.grow(); }, err) == LendGrow::Grown);
        CHECK(f.log == "GDLGR");
        CHECK(f.copies == 950 && f.free == 0 && f.lent == 0);   // only the growth's bytes left the tier
    }
    {   // a partial lend falls short: lend_all, then the rest goes back
        FakeCard f{.free = 0, .want = 60, .copies = 1000};
        const Lender l = f.lender();
        CHECK(lend_and_grow(&l, [&] { return f.want - 20; }, [&] { return f.grow(); }, err) == LendGrow::Grown);
        CHECK(f.log == "GDLGAGR" && f.copies == 940);
    }
    {   // not enough even with every copy lent: Failed, and the tier has every byte back
        FakeCard f{.free = 0, .want = 600, .copies = 500};
        const Lender l = f.lender();
        CHECK(lend_and_grow(&l, [&] { return f.want; }, [&] { return f.grow(); }, err) == LendGrow::Failed);
        CHECK(f.log == "GDLGAGR" && f.copies == 500 && f.lent == 0);
    }
    {   // the drain refused: nothing lent, the message kept
        FakeCard f{.free = 0, .want = 60, .copies = 500, .drain_ok = false};
        const Lender l = f.lender();
        err.clear();
        CHECK(lend_and_grow(&l, [&] { return f.want; }, [&] { return f.grow(); }, err) == LendGrow::NotDrained);
        CHECK(f.log == "GD" && f.copies == 500 && err == "drain refused");
    }
    {   // no lender: the card's memory only
        FakeCard f{.free = 0, .want = 60};
        CHECK(lend_and_grow(nullptr, [&] { return f.want; }, [&] { return f.grow(); }, err) == LendGrow::Failed);
        Lender none;
        CHECK(lend_and_grow(&none, [&] { return f.want; }, [&] { return f.grow(); }, err) == LendGrow::Failed);
        CHECK(f.log == "GG");
    }
    {   // a trim: the room goes back to the tier only when the card bytes went down (idle slots give the experts their copies)
        FakeCard f{.free = 0, .copies = 500};
        const Lender l = f.lender();
        f.free = 300;   // what the trim freed
        give_back(&l, false);
        CHECK(f.log.empty() && f.copies == 500);
        give_back(&l, true);
        CHECK(f.log == "DR" && f.copies == 800 && f.free == 0);
        give_back(nullptr, true);
    }
    std::printf("lending: the lend/grow/restore order on 7 cases checked\n");
}

}  // namespace

int main(int argc, char** argv) {
    pages();
    pool_memory();
    bytes();
    policy_cases();
    policy_random();
    lending();
    const char* dump = argc > 1 ? argv[1] : std::getenv("KVTIER_TOPK");
    if (dump && dump[0]) dump_replay(dump);
    else std::printf("SKIP the dump replay (no KVTIER_TOPK)\n");
    if (failures) {
        std::printf("kvtier_test: %d FAILED\n", failures);
        return 1;
    }
    std::printf("kvtier_test: PASS\n");
    return 0;
}

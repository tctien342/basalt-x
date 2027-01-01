#include "models/qwen4exp/serve/decision_root.hpp"

#include <cstdio>
#include <vector>

using namespace basalt::models::qwen4exp::serve;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    // two stages: the first holds the PLE and 3 QSA layers, the second 2 QSA layers and no PLE
    const std::vector<RootStageSizes> z = {{1000, 40, 8, 4, 2, 3}, {900, 0, 8, 4, 2, 2}};
    const size_t head = 100;
    const RootLayout l = root_layout(head, z);
    CHECK(l.stage_at.size() == 2);
    CHECK(l.stage_at[0] == 100);
    CHECK(l.stage_at[1] == 100 + 1000 + 40 + 3 * 14);
    CHECK(l.total == l.stage_at[1] + 900 + 2 * 14);
    CHECK(l.gdn_at(1) == l.stage_at[1]);
    CHECK(l.ple_at(0, z) == 1100);
    CHECK(l.tail_at(0, 0, z) == 1140);
    CHECK(l.dead_at(0, 0, z) == 1148);
    CHECK(l.pos_at(0, 0, z) == 1152);
    CHECK(l.tail_at(0, 2, z) == 1140 + 2 * 14);
    CHECK(l.tail_at(1, 1, z) == l.stage_at[1] + 900 + 14);
    // the last piece of the last layer ends at the total
    CHECK(l.pos_at(1, 1, z) + z[1].block_pos == l.total);
    // every piece of a stage lies inside it
    CHECK(l.pos_at(0, 2, z) + z[0].block_pos == l.stage_at[1]);
    // the copy-out writes the regions after the head, from the start of a buffer of the state's whole size: nothing past the end
    CHECK(copy_out_end(0, head, z) == l.total);
    CHECK(copy_out_end(head, head, z) == l.total + head);   // the start of the regions as `host`: `head` bytes too far
    // the production split (2 cards, 40 layers, a QSA layer every 4th: 5 on each; the PLE history on the first card only)
    const std::vector<RootStageSizes> prod = {{2195456u * 15, 4096, 512, 64, 8, 5}, {2195456u * 15, 0, 512, 64, 8, 5}};
    const RootLayout lp = root_layout(8192, prod);
    CHECK(lp.stage_at[1] == 8192 + prod[0].bytes());
    CHECK(lp.total == 8192 + prod[0].bytes() + prod[1].bytes());
    CHECK(copy_out_end(0, 8192, prod) == lp.total);
    // a stage with nothing
    CHECK(root_layout(8, {}).total == 8);
    CHECK(root_layout(8, {RootStageSizes{}}).stage_at[0] == 8);

    // a prefix is kept the second time it shows; the store drops the least recently used
    const int32_t pa[] = {1, 2, 3}, pb[] = {1, 2, 4};
    CHECK(root_key(pa, 3, false, 0) != root_key(pb, 3, false, 0));
    CHECK(root_key(pa, 3, false, 0) != root_key(pa, 3, true, 0));
    CHECK(root_key(pa, 3, false, 0) != root_key(pa, 3, false, 4));
    CHECK(root_key(pa, 3, false, 0) == root_key(pa, 3, false, 0));
    RootSeen seen;
    CHECK(!seen.again(root_key(pa, 3, false, 4)));
    CHECK(seen.has(root_key(pa, 3, false, 4)) && !seen.has(root_key(pb, 3, false, 4)));
    CHECK(seen.again(root_key(pa, 3, false, 4)));
    CHECK(!seen.again(root_key(pb, 3, false, 4)));
    for (uint64_t k = 0; k < 2 * RootSeen::kMax; ++k) CHECK(!seen.again(1000 + k));   // one-off prefixes only push each other out
    CHECK(!seen.again(root_key(pa, 3, false, 4)));                                    // (and the oldest is forgotten)
    std::vector<uint32_t> uses = {40, 3, 3};
    CHECK(root_victim({1, 9, 5}, uses) == 2);                                         // (the oldest of the least used, not the system prompt of stamp 1)
    CHECK(uses == std::vector<uint32_t>({20, 1, 1}));
    uses = {0};
    CHECK(root_victim({7}, uses) == 0);
    CHECK(!prefix_first(30, 90, false) && !prefix_first(30, 90, true) && !prefix_first(280, 900, false) && prefix_first(280, 900, true));
    CHECK(prefix_first(600, 650, false));

    const std::vector<int32_t> root = {1, 2, 3, 4, 5};
    const int32_t ids[] = {1, 2, 3, 4, 5, 6, 7};
    CHECK(root_fits(root, ids, 7, 5));
    CHECK(!root_fits(root, ids, 5, 5));     // nothing left after the mark
    CHECK(!root_fits(root, ids, 7, 4));     // another mark
    CHECK(!root_fits(root, ids, 7, 1));
    const int32_t other[] = {1, 2, 9, 4, 5, 6, 7};
    CHECK(!root_fits(root, other, 7, 5));
    // a prompt of 2500 tokens, 1800 of them its shared prefix, in reads of at most 1000: they stop at the prefix's end, and the last token is left
    CHECK(grow_to(0, 1800, 2500, 1000) == 1000);
    CHECK(grow_to(1000, 1800, 2500, 1000) == 1800);
    CHECK(grow_to(0, 300, 4000, 1000) == 300);
    CHECK(grow_to(300, 300, 4000, 1000) == 1300);
    CHECK(grow_to(1800, 1800, 2500, 1000) == 2499);
    CHECK(pocket_fits(5, 7, 16));
    CHECK(pocket_fits(5, 16, 16));
    CHECK(!pocket_fits(5, 17, 16));
    CHECK(!pocket_fits(5, 5, 16));
    return fails == 0 ? 0 : 1;
}

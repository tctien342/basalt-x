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
    // a stage with nothing
    CHECK(root_layout(8, {}).total == 8);
    CHECK(root_layout(8, {RootStageSizes{}}).stage_at[0] == 8);

    const std::vector<int32_t> root = {1, 2, 3, 4, 5};
    const int32_t ids[] = {1, 2, 3, 4, 5, 6, 7};
    CHECK(root_fits(root, ids, 7, 5));
    CHECK(!root_fits(root, ids, 5, 5));     // nothing left after the mark
    CHECK(!root_fits(root, ids, 7, 4));     // another mark
    CHECK(!root_fits(root, ids, 7, 1));
    const int32_t other[] = {1, 2, 9, 4, 5, 6, 7};
    CHECK(!root_fits(root, other, 7, 5));
    CHECK(pocket_fits(5, 7, 16));
    CHECK(pocket_fits(5, 16, 16));
    CHECK(!pocket_fits(5, 17, 16));
    CHECK(!pocket_fits(5, 5, 16));
    return fails == 0 ? 0 : 1;
}

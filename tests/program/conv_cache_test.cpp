// tests/program/conv_cache_test.cpp - the conversation cache's retention policy: the shared root survives,
// the leaves rotate by least recent use.
//
// The scenarios, in the serve loop's terms (src/program/serve): checkpoints are a prefix chain - stamps[0] is
// the root, the deepest point every request so far has shared (the end of the system prompt, in practice).
// A stamp advances on creation, when a new checkpoint lands on an existing length, and when a request
// mounts through the checkpoint.
//
//   1. one conversation over its budget: the oldest leaf leaves - with fresh stamps in creation order this
//      is exactly the previous first-in-first-out behaviour;
//   2. the root survives arbitrarily many newer checkpoints however old its stamp is;
//   3. a mount advances a checkpoint's stamp and the rotation then takes a different leaf;
//   4. a one-slot budget has no room for root and leaf, so the pin is off and the oldest leaves (the
//      newest point stays, as before);
//   5. the policy is pure: the same stamps, the same victim.
#include "basalt/program/conv_cache.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using basalt::program::conv_cache::eviction_victim;

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    std::printf("  %-66s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}
}  // namespace

int main() {
    std::printf("conv_cache_test\n");
    {
        const std::vector<uint64_t> stamps = {1, 2, 3, 4, 5, 6, 7};   // chat A: root + six turns, one over
        check(eviction_victim(stamps.data(), stamps.size(), 6) == 1,
              "over budget with fresh stamps: the oldest leaf leaves (the FIFO it was)");
    }
    {
        // chat B mounts through the root long after it was created; its stamp stays ancient
        const std::vector<uint64_t> stamps = {1, 100, 101, 102, 103, 104, 105};
        const size_t v = eviction_victim(stamps.data(), stamps.size(), 6);
        check(v == 1, "the root's stale stamp never makes it the victim");
        check(v != 0, "the root - the shared prefix - is never the victim");
    }
    {
        // the same chain after mounting checkpoint 1: its stamp jumps, the rotation moves to the next leaf
        const std::vector<uint64_t> stamped = {1, 8, 3, 4, 5, 6, 7};
        check(eviction_victim(stamped.data(), stamped.size(), 6) == 2,
              "after a mount, the rotation takes the next least recently used leaf");
    }
    {
        const std::vector<uint64_t> stamps = {1, 90, 91, 92};
        check(eviction_victim(stamps.data(), stamps.size(), 2) == 1,
              "a two-slot budget keeps root + newest and drops the leaf in between");
        check(eviction_victim(stamps.data(), stamps.size(), 1) == 0,
              "a one-slot budget has no pin: the oldest leaves, the newest point stays");
    }
    {
        const std::vector<uint64_t> stamps = {7, 3, 3, 5};
        const size_t a = eviction_victim(stamps.data(), stamps.size(), 4);
        const size_t b = eviction_victim(stamps.data(), stamps.size(), 4);
        check(a == 1 && b == 1, "ties among equally stale leaves: the earlier index, deterministically");
    }
    {
        using namespace basalt::program::conv_cache;
        struct Media {
            int64_t start;
            uint64_t hash;
            bool operator==(const Media&) const = default;
        };
        const std::vector<Media> held{{10, 3}, {30, 5}}, unchanged = held;
        const std::vector<Media> replaced{{10, 8}, {30, 5}}, shifted{{11, 3}, {30, 5}};
        const std::vector<Media> appended{{10, 3}, {30, 5}, {90, 9}}, empty;
        check(first_media_change(held, unchanged, 100) == -1, "same media stays compatible");
        check(first_media_change(held, replaced, 100) == 10, "same pad IDs but changed embedding stops reuse");
        check(first_media_change(held, shifted, 100) == 10, "shifted image stops reuse at earliest start");
        check(first_media_change(held, empty, 100) == 10, "removed image stops reuse at its old start");
        check(first_media_change(held, appended, 90) == -1, "image at or after held extent leaves old prefix intact");
        check(first_media_change(held, replaced, 8) == -1, "media after a short comparison does not change that prefix");
        check(after_last_media(held, 40, 8, 99, 98),
              "complete pictures allow a terminal checkpoint");
        check(!after_last_media(held, 30, 8, 99, 98) &&
              !after_last_media(held, 31, 99, 99, 98) &&
              !after_last_media(held, 40, 98, 99, 98) &&
              !after_last_media(empty, 40, 8, 99, -1),
              "terminal media path requires media and a boundary after its padding");

        constexpr int64_t root = 22004, terminal = 297572;
        std::vector<int32_t> previous(terminal + 8, 1);
        auto retry = previous;
        retry[terminal] = 7;   // the previous output tail is not part of this request
        const int64_t raw = std::mismatch(previous.begin(), previous.end(), retry.begin(), retry.end()).first
                         - previous.begin();
        const auto restore = [&](const auto& media, bool saved_terminal) {
            const auto changed = first_media_change(held, media, raw);
            const auto compatible = changed < 0 ? raw : std::min(raw, changed);
            if (saved_terminal && compatible >= terminal) return terminal;
            return compatible >= root ? root : int64_t{0};
        };
        check(restore(unchanged, false) == root && restore(unchanged, true) == terminal,
              "returning branch can reuse its parked prompt when its output tail diverges");
        check(restore(replaced, true) == 0, "saved checkpoint never bypasses a changed image");
    }
    std::printf(g_fail ? "FAIL\n" : "PASS\n");
    return g_fail ? 1 : 0;
}

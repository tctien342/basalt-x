#include "program/serve/media_cache.hpp"

#include <cstdio>
#include <memory>
#include <vector>

namespace {
struct Block {
    std::shared_ptr<const std::vector<float>> rows;
    int metadata = 0;
};
Block make(int n) { return {std::make_shared<const std::vector<float>>(4, (float) n), n}; }
}

int run_media_cache_test() {
    using basalt::program::serve::MediaCache;
    int failures = 0;
    const auto check = [&](bool ok, const char* text) {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", text);
        if (!ok) ++failures;
    };
    MediaCache<Block> cache(32);
    const auto a = cache.put(make(1));
    const auto b = cache.put(make(2));
    Block held, found;
    check(cache.get(a, held) && held.metadata == 1, "handle resolves immutable rows and metadata");
    const auto c = cache.put(make(3));
    check(!cache.get(b, found) && cache.get(a, found) && cache.get(c, found), "lookup refreshes LRU before eviction");
    cache.put(make(4));
    cache.put(make(5));
    check(!cache.get(a, found) && (*held.rows)[0] == 1, "eviction leaves in-flight request ownership intact");
    Block oversized{std::make_shared<const std::vector<float>>(9), 9};
    check(cache.put(oversized).empty(), "oversized records use legacy bytes");
    MediaCache<Block> restarted(32);
    const auto fresh = restarted.put(make(1));
    check(fresh != a && !restarted.get(a, found), "restart does not resolve an old process handle");
    check(!cache.get("unknown", found), "unknown handle misses");
    const uint64_t hits = cache.hits(), asked = cache.asked();
    const auto last = cache.put(make(6));
    check(cache.get(last, held) && cache.hits() == hits + 1 && cache.asked() == asked + 1, "lookups are counted");
    cache.clear();
    check(cache.size() == 0 && cache.bytes() == 0 && !cache.get(last, found) && held.metadata == 6, "clear forgets the handles, a held block stays");
    check(!cache.put(make(7)).empty() && cache.size() == 1, "and it fills again");
    return failures;
}

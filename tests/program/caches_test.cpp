// The caches behind `CACHE` and `CACHE RESET key` (src/program/serve/caches.hpp): the listing, a reset, and what a refused one leaves.
#include "caches.hpp"

#include <cstdio>
#include <string>

using basalt::model::CacheUse;
using namespace basalt::program::serve;

static int failures = 0;

static void expect(const std::string& got, const std::string& want, const char* what) {
    if (got == want) return;
    std::printf("FAIL %s\n  got  %s\n  want %s\n", what, got.c_str(), want.c_str());
    ++failures;
}

int main() {
    CacheTable t;
    CacheUse rows{.bytes = 900, .room = 9000, .entries = 10, .most = 100, .hits = 70, .asked = 80};
    CacheUse chats{.bytes = 5, .oldest_s = 61.9};
    bool saw_busy = false;
    t.rows.push_back({.key = "rows", .place = "ram", .use = [&] { return rows; },
                      .reset = [&](bool busy) {
                          saw_busy = busy;
                          if (busy) return std::string("a request is running");
                          rows.bytes = 0; rows.entries = 0;   // (the engine's counters run on)
                          return std::string();
                      }});
    t.rows.push_back({.key = "chats", .place = "ssd", .use = [&] { return chats; }, .note = [] { return std::string("a \"note\""); }});

    const std::string chats_json = ",{\"key\":\"chats\",\"place\":\"ssd\",\"bytes\":5,\"room\":0,\"oldest_s\":61,\"filling_s\":";
    expect(t.json(30),
           "CACHE {\"caches\":[{\"key\":\"rows\",\"place\":\"ram\",\"bytes\":900,\"room\":9000,\"entries\":10,\"most\":100,\"hits\":70,\"asked\":80,"
           "\"filling_s\":30,\"reset\":true}" + chats_json + "30,\"note\":\"a \\\"note\\\"\",\"reset\":false}]}", "listing");

    expect(t.reset("rows", true, 40), "CACHE ERR rows: a request is running", "refused while a request runs");
    if (!saw_busy || rows.bytes != 900) { std::printf("FAIL a refused reset changes nothing\n"); ++failures; }
    expect(t.reset("chats", false, 40), "CACHE ERR chats cannot be emptied while the engine runs", "a cache that is only shown");
    expect(t.reset("row", false, 40), "CACHE ERR row: no such cache in this engine", "an unknown key");

    expect(t.reset("rows", false, 50), "CACHE OK rows bytes=900", "a reset says what the cache holds less");
    rows.bytes = 90; rows.entries = 1; rows.hits = 71; rows.asked = 90;
    expect(t.json(60),
           "CACHE {\"caches\":[{\"key\":\"rows\",\"place\":\"ram\",\"bytes\":90,\"room\":9000,\"entries\":1,\"most\":100,\"hits\":1,\"asked\":10,"
           "\"filling_s\":10,\"reset\":true}" + chats_json + "60,\"note\":\"a \\\"note\\\"\",\"reset\":false}]}", "hits count from the reset");

    for (const char* line : {"CACHE", "CACHE RESET rows"})
        if (!is_cache_line(line)) { std::printf("FAIL %s is a cache line\n", line); ++failures; }
    for (const char* line : {"CACHE CLEAR", "CACHE RESET", "CACHES"})
        if (is_cache_line(line)) { std::printf("FAIL %s is no cache line of this table\n", line); ++failures; }
    if (failures == 0) std::printf("caches_test: ok\n");
    return failures == 0 ? 0 : 1;
}

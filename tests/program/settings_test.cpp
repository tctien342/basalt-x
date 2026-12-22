// The settings table behind `SET` (src/program/serve/settings.hpp): the listing, and that a refused value changes nothing.
#include "settings.hpp"

#include <cstdio>
#include <string>
#include <vector>

using basalt::model::LiveSetting;
using namespace basalt::program::serve;

static int failures = 0;

static void expect(const std::string& got, const std::string& want, const char* what) {
    if (got == want) return;
    std::printf("FAIL %s\n  got  %s\n  want %s\n", what, got.c_str(), want.c_str());
    ++failures;
}

int main() {
    double every = 16, share = 0.75, wide = 16;
    int writes = 0;
    std::vector<LiveSetting> table;
    table.push_back({.key = "adapt-every", .group = "cpu", .label = "Adapt every", .help = "a \"quoted\" help", .unit = "windows",
                     .min = 1, .max = 64, .get = [&] { return every; },
                     .set = [&](double v) { every = v; ++writes; return std::string(); }, .def = 16});
    table.push_back({.key = "share", .group = "cpu", .label = "Share", .help = "h", .min = 0, .max = 1, .step = 0.05, .real = true,
                     .get = [&] { return share; }, .set = [&](double v) { share = v; ++writes; return std::string(); },
                     .note = [] { return std::string("in use"); }, .def = 0.75});
    table.push_back({.key = "wide", .group = "thinking", .label = "Wide", .help = "h", .get = [&] { return wide; },
                     .set = [&](double v) { if (v == 16) return std::string("not now"); wide = v; ++writes; return std::string(); },
                     .choices = {0, 16}, .def = 16});

    expect(settings_json(table),
           "{\"settings\":[{\"key\":\"adapt-every\",\"group\":\"cpu\",\"label\":\"Adapt every\",\"help\":\"a \\\"quoted\\\" help\","
           "\"unit\":\"windows\",\"type\":\"int\",\"value\":16,\"default\":16,\"min\":1,\"max\":64,\"step\":1},"
           "{\"key\":\"share\",\"group\":\"cpu\",\"label\":\"Share\",\"help\":\"h\",\"unit\":\"\",\"type\":\"float\",\"value\":0.75,"
           "\"default\":0.75,\"min\":0,\"max\":1,\"step\":0.05,\"note\":\"in use\"},"
           "{\"key\":\"wide\",\"group\":\"thinking\",\"label\":\"Wide\",\"help\":\"h\",\"unit\":\"\",\"type\":\"choice\",\"value\":16,"
           "\"default\":16,\"choices\":[0,16]}]}",
           "listing");

    for (const auto& [args, reply] : std::vector<std::pair<const char*, const char*>>{
             {"adapt-every 0", "ERR SET: adapt-every: expects 1..64"},
             {"adapt-every 65", "ERR SET: adapt-every: expects 1..64"},
             {"adapt-every 2.5", "ERR SET: adapt-every: expects a whole number"},
             {"adapt-every 8x", "ERR SET: adapt-every: expects a number"},
             {"adapt-every", "ERR SET: adapt-every: expects a number"},
             {"share nan", "ERR SET: share: expects a number"},
             {"wide 8", "ERR SET: wide: expects one of 0, 16"},
             {"wide 16", "ERR SET: wide: not now"},
             {"nope 1", "ERR SET: nope: no such setting while the engine runs"}})
        expect(settings_apply(table, args), reply, args);
    expect(std::to_string(writes), "0", "a refused value changes nothing");

    expect(settings_apply(table, "adapt-every 8"), "OK adapt-every 8", "apply int");
    expect(settings_apply(table, "share 0.5"), "OK share 0.5", "apply float");
    expect(settings_apply(table, "wide 0"), "OK wide 0", "apply choice");
    expect(std::to_string(writes), "3", "three writes");

    // conversation-cache-mib's bound: RAM less 40 GiB, or the start's value; the RAM is MemTotal (a container's)
    const uint64_t ram = meminfo_total("MemFree:  1 kB\nMemTotal:       159383552 kB\n");
    expect(std::to_string(ram), std::to_string(159383552ull << 10), "MemTotal");
    expect(std::to_string(meminfo_total("MemFree: 1 kB\n")), "0", "no MemTotal");
    expect(std::to_string((long long) ram_cache_most_mib(32768, ram)), std::to_string(159383552 / 1024 - 40960), "RAM less 40 GiB");
    expect(std::to_string((long long) ram_cache_most_mib(32768, 48ull << 30)), "32768", "never below the start's value");

    if (!is_set_line("SET") || !is_set_line("SET a 1") || is_set_line("SETX") || is_set_line("STATS")) {
        std::printf("FAIL is_set_line\n");
        ++failures;
    }
    return failures == 0 ? 0 : 1;
}

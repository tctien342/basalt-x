#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include <utility>

namespace basalt::qwen4exp {

struct ExpertRefresh {
    using Cohort = std::vector<std::pair<int, int64_t>>;
    struct Entry { int recent{}, cpu_windows{}; };
    std::vector<Entry> heat;
    std::vector<int> routes;
    std::vector<unsigned char> cpu_seen, layers;
    Cohort cohort;
    int windows{}, high{}, cooldown{}, total{}, cpu{}, covered{};
    bool drain{};

    void clear() {
        std::fill(heat.begin(), heat.end(), Entry{});
        windows = high = 0;
    }
    void reset() { cohort.clear(); clear(); drain = false; }
    void membership(Cohort next) {
        if (cohort == next) return;
        drain = cohort.size() > 1 && next.size() == 1 &&
                std::find(cohort.begin(), cohort.end(), next.front()) != cohort.end();
        cohort = std::move(next);
        clear();
    }
    void begin(size_t n, size_t nl) {
        if (heat.size() != n) { heat.assign(n, {}); clear(); }
        routes.assign(n, 0);
        cpu_seen.assign(n, 0);
        layers.assign(nl, 0);
        total = cpu = covered = 0;
    }
    void record(int l, int experts, const int32_t* ids, const int32_t* kind, int n) {
        if (l < 0 || size_t(l) >= layers.size() || experts <= 0 || size_t(experts) * layers.size() != routes.size()) return;
        if (!layers[l]) { layers[l] = 1; ++covered; }
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= experts) continue;
            const size_t j = size_t(l) * experts + ids[i];
            ++routes[j]; ++total;
            if (kind[i] < 0) { cpu_seen[j] = 1; ++cpu; }
        }
    }
    void finish(bool ok) {
        if (!ok || covered != int(layers.size()) || !total) { clear(); drain = false; return; }
        if (cooldown) --cooldown;
        if (windows == 8) { clear(); drain = false; }
        ++windows;
        high = int64_t(cpu) * 100 >= int64_t(total) * 45 ? high + 1 : 0;
        for (size_t i = 0; i < heat.size(); ++i) {
            heat[i].recent += routes[i];
            heat[i].cpu_windows += cpu_seen[i];
        }
    }
    bool ready() const { return !cooldown && windows >= 4 && (drain || high >= 4); }
    static int gain(Entry incoming, Entry victim) {
        return incoming.cpu_windows >= 3 && incoming.recent >= victim.recent + 2
            ? incoming.recent - victim.recent : 0;
    }
    void attempted() { clear(); drain = false; cooldown = 24; }
};

inline thread_local ExpertRefresh* expert_refresh_capture = nullptr;
struct ExpertRefreshCapture {
    ExpertRefresh* previous;
    explicit ExpertRefreshCapture(ExpertRefresh* target) : previous(expert_refresh_capture) { expert_refresh_capture = target; }
    ~ExpertRefreshCapture() { expert_refresh_capture = previous; }
};

} // namespace basalt::qwen4exp

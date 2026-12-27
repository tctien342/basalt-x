// include/basalt/model/cache_row.hpp - one cache of the serving engine as the `CACHE` line tells of it and empties it
// (src/program/serve/caches.hpp).  A model names its own in ModelSession::caches.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace basalt::model {

struct CacheUse {
    uint64_t bytes = 0, room = 0;       ///< held now, and the most it may hold (0: no limit of its own)
    int64_t entries = -1, most = -1;    ///< -1: not counted
    int64_t hits = -1, asked = -1;      ///< since the engine's start: found here, and looked for
    double oldest_s = -1;               ///< seconds since the entry unused longest was used
};

struct CacheRow {
    const char* key;
    const char* place;                  ///< vram, ram or ssd: where its bytes are
    std::function<CacheUse()> use;
    /// Empties it, on the engine thread between two windows; `busy`: a request holds a slot.  Empty, or why it is refused
    /// (nothing has changed then).  Without one it is only shown.
    std::function<std::string(bool busy)> reset{};
    std::function<std::string()> note{};   ///< said beside the figures
};

}  // namespace basalt::model

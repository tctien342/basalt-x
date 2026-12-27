// src/program/serve/caches.hpp - the caches' two answers: `CACHE` (one line of JSON) and `CACHE RESET key`
// (`CACHE OK key bytes=N`, what it held less, or `CACHE ERR why`).
#pragma once

#include "basalt/model/cache_row.hpp"
#include "settings.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::program::serve {

inline bool is_cache_line(const std::string& line) { return line == "CACHE" || line.rfind("CACHE RESET ", 0) == 0; }

/// The table and since when each cache has filled: its hits count from the last reset, not from the start.
class CacheTable {
public:
    std::vector<basalt::model::CacheRow> rows;

    std::string json(double now_s) const {
        std::string out = "CACHE {\"caches\":[";
        for (size_t i = 0; i < rows.size(); ++i) {
            const basalt::model::CacheRow& r = rows[i];
            const basalt::model::CacheUse u = r.use();
            const auto it = since_.find(r.key);
            const Since from = it == since_.end() ? Since{} : it->second;
            out += std::string(i ? "," : "") + "{\"key\":" + setting_text(r.key) + ",\"place\":" + setting_text(r.place) +
                   ",\"bytes\":" + std::to_string(u.bytes) + ",\"room\":" + std::to_string(u.room);
            const auto number = [&](const char* name, int64_t v) { if (v >= 0) out += std::string(",\"") + name + "\":" + std::to_string(v); };
            number("entries", u.entries);
            number("most", u.most);
            if (u.hits >= 0) number("hits", std::max<int64_t>(0, u.hits - from.hits));
            if (u.asked >= 0) number("asked", std::max<int64_t>(0, u.asked - from.asked));
            if (u.oldest_s >= 0) number("oldest_s", (int64_t) u.oldest_s);
            number("filling_s", (int64_t) std::max(0.0, now_s - from.at));
            if (r.note) if (const std::string note = r.note(); !note.empty()) out += ",\"note\":" + setting_text(note);
            out += std::string(",\"reset\":") + (r.reset ? "true" : "false") + "}";
        }
        return out + "]}";
    }

    std::string reset(const std::string& key, bool busy, double now_s) {
        for (basalt::model::CacheRow& r : rows) {
            if (key != r.key) continue;
            if (!r.reset) return "CACHE ERR " + key + " cannot be emptied while the engine runs";
            const basalt::model::CacheUse was = r.use();
            if (const std::string why = r.reset(busy); !why.empty()) return "CACHE ERR " + key + ": " + why;
            const basalt::model::CacheUse now = r.use();
            since_[r.key] = {now_s, std::max<int64_t>(0, now.hits), std::max<int64_t>(0, now.asked)};
            return "CACHE OK " + key + " bytes=" + std::to_string(was.bytes > now.bytes ? was.bytes - now.bytes : 0);
        }
        return "CACHE ERR " + key + ": no such cache in this engine";
    }

private:
    struct Since { double at = 0; int64_t hits = 0, asked = 0; };
    std::map<std::string, Since> since_;
};

}  // namespace basalt::program::serve

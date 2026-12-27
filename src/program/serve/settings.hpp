// src/program/serve/settings.hpp - the settings table's two answers: `SET` (one line of JSON) and `SET key value`
// (`OK key value` or `ERR SET: why`).
#pragma once

#include "basalt/model/live_setting.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace basalt::program::serve {

/// MemTotal of /proc/meminfo's text in bytes, 0 when it has none: in a container the container's RAM, where sysconf
/// still gives the host's.
inline uint64_t meminfo_total(const std::string& meminfo) {
    const size_t at = meminfo.find("MemTotal:");
    return at == std::string::npos ? 0 : (uint64_t) std::strtoull(meminfo.c_str() + at + 9, nullptr, 10) << 10;
}

/// The most `conversation-cache-mib` may be set to: the RAM less 40 GiB, or the start's value when that is more.
inline double ram_cache_most_mib(int64_t start_mib, uint64_t ram_bytes) {
    return std::max((double) start_mib, (double) (ram_bytes >> 20) - 40.0 * 1024);
}

/// `PROFILE` asks, `PROFILE <n>` measures the next n decode windows, `PROFILE 0` ends it.
inline bool is_profile_line(const std::string& line) { return line == "PROFILE" || line.rfind("PROFILE ", 0) == 0; }
inline bool is_set_line(const std::string& line) { return line == "SET" || line.rfind("SET ", 0) == 0; }

inline std::string setting_number(const basalt::model::LiveSetting& s, double v) {
    char b[32];
    if (s.real) std::snprintf(b, sizeof b, "%.6g", v);
    else std::snprintf(b, sizeof b, "%lld", (long long) std::llround(v));
    return b;
}

inline std::string setting_text(const std::string& text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        out += (unsigned char) c < 0x20 ? ' ' : c;
    }
    return out + "\"";
}

inline std::string settings_json(const std::vector<basalt::model::LiveSetting>& table) {
    std::string out = "{\"settings\":[";
    for (size_t i = 0; i < table.size(); ++i) {
        const basalt::model::LiveSetting& s = table[i];
        const bool choice = !s.choices.empty();
        out += std::string(i ? "," : "") + "{\"key\":" + setting_text(s.key) + ",\"group\":" + setting_text(s.group) +
               ",\"label\":" + setting_text(s.label) + ",\"help\":" + setting_text(s.help) + ",\"unit\":" + setting_text(s.unit) +
               ",\"type\":\"" + (choice ? "choice" : s.real ? "float" : "int") + "\",\"value\":" + setting_number(s, s.get()) +
               ",\"default\":" + setting_number(s, s.def);
        if (choice) {
            out += ",\"choices\":[";
            for (size_t c = 0; c < s.choices.size(); ++c) out += (c ? "," : "") + setting_number(s, s.choices[c]);
            out += "]";
        } else {
            out += ",\"min\":" + setting_number(s, s.min) + ",\"max\":" + setting_number(s, s.max) +
                   ",\"step\":" + setting_number(s, s.step);
        }
        if (s.note) out += ",\"note\":" + setting_text(s.note());
        out += "}";
    }
    return out + "]}";
}

/// `key value` against the table: applied and `OK key value`, or `ERR SET: why` with nothing changed.
inline std::string settings_apply(std::vector<basalt::model::LiveSetting>& table, const std::string& args) {
    const size_t space = args.find(' ');
    const std::string key = args.substr(0, space);
    const std::string text = space == std::string::npos ? std::string() : args.substr(space + 1);
    for (basalt::model::LiveSetting& s : table) {
        if (key != s.key) continue;
        char* end = nullptr;
        const double v = std::strtod(text.c_str(), &end);
        if (text.empty() || *end != '\0' || !std::isfinite(v)) return "ERR SET: " + key + ": expects a number";
        if (!s.real && v != std::floor(v)) return "ERR SET: " + key + ": expects a whole number";
        if (!s.choices.empty()) {
            bool known = false;
            std::string list;
            for (const double c : s.choices) {
                known = known || c == v;
                list += (list.empty() ? "" : ", ") + setting_number(s, c);
            }
            if (!known) return "ERR SET: " + key + ": expects one of " + list;
        } else if (v < s.min || v > s.max) {
            return "ERR SET: " + key + ": expects " + setting_number(s, s.min) + ".." + setting_number(s, s.max);
        }
        if (const std::string why = s.set(v); !why.empty()) return "ERR SET: " + key + ": " + why;
        return "OK " + key + " " + setting_number(s, s.get());
    }
    return "ERR SET: " + key + ": no such setting while the engine runs";
}

}  // namespace basalt::program::serve

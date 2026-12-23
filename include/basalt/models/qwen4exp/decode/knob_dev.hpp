#pragma once
// DEVELOPMENT ONLY (branch decode): name=value lines of $DECODE_KNOBS, read again at most every 20 ms by the host thread.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
namespace basalt::core {
inline double dec_knob(const char* name, double def) {
    static const char* const path = std::getenv("DECODE_KNOBS");
    if (path == nullptr) return def;
    static std::string text;
    static std::chrono::steady_clock::time_point last{};
    const auto now = std::chrono::steady_clock::now();
    if (now - last > std::chrono::milliseconds(20)) {
        last = now;
        text = "\n";
        if (FILE* f = std::fopen(path, "r")) {
            char b[1024];
            const size_t n = std::fread(b, 1, sizeof b, f);
            std::fclose(f);
            text.append(b, n);
        }
    }
    const size_t p = text.find("\n" + std::string(name) + "=");
    return p == std::string::npos ? def : std::atof(text.c_str() + p + 2 + std::strlen(name));
}
}  // namespace basalt::core

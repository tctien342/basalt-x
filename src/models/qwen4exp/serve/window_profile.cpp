// src/models/qwen4exp/serve/window_profile.cpp - see window_profile.hpp.
#include "window_profile.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>

namespace basalt::models::qwen4exp::serve {

namespace {
constexpr const char* kLaneName[4] = {"gpu0", "gpu1", "cpu", "ssd"};
constexpr const char* kStageName[WindowProfile::kStages] = {"mixer", "router", "shared", "experts0", "wait", "ngram_wait", "other", "head", "draft",
                                                            "upkeep", "between", "experts1", "cpu", "ngram"};
constexpr WindowProfile::Lane kStageLane[WindowProfile::kStages] = {
    WindowProfile::kGpu0, WindowProfile::kGpu0, WindowProfile::kGpu0, WindowProfile::kGpu0, WindowProfile::kGpu0, WindowProfile::kGpu0, WindowProfile::kGpu0,
    WindowProfile::kGpu0, WindowProfile::kGpu0, WindowProfile::kCpu,  WindowProfile::kCpu,  WindowProfile::kGpu1, WindowProfile::kCpu,  WindowProfile::kSsd};
std::string num(double v, int digits = 3) {
    char b[32];
    std::snprintf(b, sizeof b, "%.*f", digits, std::isfinite(v) ? v : 0.0);
    return b;
}
}  // namespace

void WindowProfile::start(int windows, int layers) {
    want_ = std::clamp(windows, 1, kMax);
    layers_ = layers;
    seen_rows_ = 0;
    windows_.clear();
}

void WindowProfile::add(Window&& w, double between) {
    if (!wanted() || w.kept <= 0 || w.ms <= 0) return;
    const uint64_t bit = 1ull << std::min(w.rows, 63);
    const bool first = (seen_rows_ & bit) == 0;
    seen_rows_ |= bit;
    if (first || between > kPauseMs) return;
    windows_.push_back(std::move(w));
}

std::string WindowProfile::json(const std::string& kinds, bool on) const {
    std::string out = "{\"layers\":" + std::to_string(kinds.size()) + ",\"want\":" + std::to_string(want_) + ",\"done\":" + std::to_string(done()) +
                      ",\"on\":" + (on ? "true" : "false") + ",\"result\":";
    if (windows_.empty()) return out + "null}";
    const double n = (double) windows_.size();
    double ms = 0, rows = 0, kept = 0, drafted = 0, for1 = 0, forc = 0, reads = 0, mib = 0, copies = 0, busy[4] = {};
    std::array<double, kStages> stage{};
    std::vector<std::array<double, kStages>> layer((size_t) layers_);
    struct Rows { int n = 0; double ms = 0, kept = 0; };
    std::map<int, Rows> by;
    for (const Window& w : windows_) {
        ms += w.ms; rows += w.rows; kept += w.kept; drafted += w.drafted;
        for1 += w.wait_gpu1; forc += w.wait_cpu; reads += w.reads; mib += w.mib; copies += w.copies_mib;
        Rows& r = by[w.rows];
        ++r.n; r.ms += w.ms; r.kept += w.kept;
        for (const Span& s : w.spans) {
            const double d = s.to - s.from;
            stage[s.stage] += d;
            if (s.stage != kWait && s.stage != kNgramWait) busy[s.lane] += d;
            if (s.layer >= 0 && s.layer < layers_) layer[(size_t) s.layer][s.stage] += d;
        }
    }
    const Window* near = &windows_.front();   // the real window shown: the one nearest to the mean
    for (const Window& w : windows_)
        if (std::fabs(w.ms - ms / n) + std::fabs(w.rows - rows / n) < std::fabs(near->ms - ms / n) + std::fabs(near->rows - rows / n)) near = &w;
    out += "{\"windows\":" + std::to_string(windows_.size()) + ",\"ms\":" + num(ms / n) + ",\"rows\":" + num(rows / n) + ",\"tokens\":" + num(kept / n) +
           ",\"drafted\":" + num(drafted / n) + ",\"wait_for\":{\"gpu1\":" + num(for1 / n) + ",\"cpu\":" + num(forc / n) + "},\"lanes\":[";
    for (int i = 0; i < 4; ++i) {
        out += std::string(i ? "," : "") + "{\"id\":\"" + kLaneName[i] + "\",\"busy\":" + num(busy[i] / n) + ",\"wait\":" +
               num(i == kGpu0 ? (stage[kWait] + stage[kNgramWait]) / n : 0.0);
        if (i == kSsd) out += ",\"reads\":" + num(reads / n, 1) + ",\"mib\":" + num(mib / n) + ",\"copies_mib\":" + num(copies / n);
        out += "}";
    }
    out += "],\"stages\":[";
    for (int i = 0; i < kStages; ++i)
        out += std::string(i ? "," : "") + "{\"id\":\"" + kStageName[i] + "\",\"lane\":\"" + kLaneName[kStageLane[i]] + "\",\"ms\":" + num(stage[(size_t) i] / n) +
               ",\"path\":" + (i < kPath ? "true" : "false") + "}";
    out += "],\"layers\":[";
    for (int l = 0; l < layers_; ++l) {
        out += std::string(l ? "," : "") + "{\"kind\":\"" + (l < (int) kinds.size() && kinds[(size_t) l] == 'a' ? "attention" : "gdn") + "\"";
        for (const Stage s : {kMixer, kRouter, kShared, kExperts0, kWait, kExperts1, kCpuExperts})
            out += std::string(",\"") + kStageName[s] + "\":" + num(layer[(size_t) l][s] / n, 4);
        out += "}";
    }
    out += "],\"by_rows\":[";
    bool first = true;
    for (const auto& [r, x] : by) {
        out += std::string(first ? "" : ",") + "{\"rows\":" + std::to_string(r) + ",\"windows\":" + std::to_string(x.n) + ",\"ms\":" + num(x.ms / x.n) + ",\"tokens\":" + num(x.kept / x.n) + "}";
        first = false;
    }
    out += "],\"sample\":{\"ms\":" + num(near->ms) + ",\"rows\":" + std::to_string(near->rows) + ",\"tokens\":" + std::to_string(near->kept) + ",\"spans\":[";
    first = true;
    for (const Span& s : near->spans) {
        out += std::string(first ? "" : ",") + "[\"" + kLaneName[s.lane] + "\",\"" + kStageName[s.stage] + "\"," + std::to_string(s.layer) + "," + num(s.from) + "," + num(s.to) + "]";
        first = false;
    }
    return out + "]}}}";
}

}  // namespace basalt::models::qwen4exp::serve

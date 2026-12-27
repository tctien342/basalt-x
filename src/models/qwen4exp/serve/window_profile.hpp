// src/models/qwen4exp/serve/window_profile.hpp - where the time of decode windows goes, measured for a number of windows on request
// (`PROFILE <n>`, the Engine page's Profile view): one record a window, their means and one real window as spans on four lanes.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::serve {

class WindowProfile {
public:
    enum Lane : uint8_t { kGpu0, kGpu1, kCpu, kSsd };
    /// `kMixer` to `kBetween` follow one another (the time a token waits for); the last three run beside them.
    enum Stage : uint8_t { kMixer, kRouter, kShared, kExperts0, kWait, kNgramWait, kOther, kHead, kDraft, kUpkeep, kBetween, kExperts1, kCpuExperts, kNgram, kStages };
    static constexpr int kPath = kExperts1;
    static constexpr int kMax = 256;          ///< windows a measurement may take
    static constexpr double kPauseMs = 20;    ///< the server between two windows longer than this: the reply ended there

    struct Span { Lane lane; Stage stage; int16_t layer; float from, to; };   ///< ms since the window's begin
    struct Window {
        int rows = 0, kept = 0, drafted = 0;
        double ms = 0;                        ///< begin to the next window's begin
        double wait_gpu1 = 0, wait_cpu = 0;   ///< of kWait: which of the two came last
        double reads = 0, mib = 0, copies_mib = 0;
        std::vector<Span> spans;
    };

    void start(int windows, int layers);
    void stop() { want_ = 0; }
    int want() const { return want_; }
    int done() const { return (int) windows_.size(); }
    bool wanted() const { return done() < want_; }
    /// Takes a window. Left out: the first of each number of rows (its graph was captured in it), and one a reply ended in.
    void add(Window&& w, double between);
    /// One line of JSON: {"layers", "want", "done", "result"}; `kinds`: a letter a layer, g (GDN) or a (attention).
    std::string json(const std::string& kinds, bool on) const;

private:
    int want_ = 0, layers_ = 0;
    uint64_t seen_rows_ = 0;
    std::vector<Window> windows_;
};

}  // namespace basalt::models::qwen4exp::serve

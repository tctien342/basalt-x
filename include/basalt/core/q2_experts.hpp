// include/basalt/core/q2_experts.hpp - Q2_0 copies of experts in RAM, for the misses that weigh little.
//
// An expert no card holds is computed by the CPU from the pack's own weights.  A second GGUF of the same model at Q2_0 has every expert at half
// the bytes: a few GiB of them, the ones missed most, stand here, and the pool computes a missed expert from its copy when every row that asks
// for it may (expert_dispatch.cpp decides).  A copy that is not here yet is never waited for: the pack's weights serve that miss.
#pragma once

#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

class ExpertSource;

class Q2Experts {
public:
    static constexpr int kRoundWindows = 64;      ///< windows between two rounds of the loader once the places are full
    static constexpr int kRoundLoads = 32;        ///< the most copies such a round replaces
    static constexpr int kFillLoads = 256;        ///< ... and the most a round brings into free places
    static constexpr double kMargin = 1.2;        ///< a copy leaves for one that is wanted this much more
    static constexpr double kHalfWindows = 4096;  ///< the windows after which a want counts half

    struct Options {
        std::string path;        ///< the GGUF with the Q2_0 experts
        double gib = 8;
        std::string heat_path;   ///< what was wanted, kept across starts (empty: not)
        double node_share = 0;   ///< the pool's groups are NUMA nodes: node 0's share of the rows (ExpertPool::split_by_groups)
        bool freeze = false;     ///< the start's copies stay as they are (a repeatable run)
    };
    struct Stats { uint64_t missed = 0, allowed = 0, used = 0, entries = 0, loaded = 0, held = 0, places = 0; };   ///< missed, allowed, used: experts a window and layer

    ~Q2Experts();
    /// False (with the reason): the feature stays off.  `pack`: the loaded pack's experts, of which a few are compared with their copies.
    bool open(const Options& o, ExpertSource& pack, std::string& err);
    bool on() const { return on_; }
    bool started() const { return started_; }   ///< on, or off since a read failed: a request may still ask and gets the pack's weights

    /// Before a decode window's first layer, on the thread that dispatches the misses: what the loader brought is taken in, its next round goes out.
    void window(const std::function<bool(int64_t, int64_t)>& on_card);
    /// The copy, or null.  Valid until the next `window`.
    const uint8_t* find(int64_t layer, int64_t expert) const {
        const int32_t s = map_[(size_t) (layer * n_expert_ + expert)];
        return s < 0 ? nullptr : base_ + (size_t) s * slot_bytes_;
    }
    void want(int64_t layer, int64_t expert) { heat_[(size_t) (layer * n_expert_ + expert)] += unit_; }
    const basalt::kernels::cpu::NativeFmt& fmt(int64_t layer) const { return fmt_[(size_t) layer]; }
    void save() const;

    /// A row may take a copy of the pick whose better-ranked picks weigh more than this together (the row's picks weigh 1).
    double score = 0.6;
    Stats stats;

private:
    struct Load { int32_t slot, key; };
    enum State : int { kIdle, kBusy, kDone, kFailed };

    bool read_layout(const std::string& path, std::string& err);
    bool same_model(ExpertSource& pack, std::string& err) const;
    bool read_expert(class ExpertReader& in, int32_t key, uint8_t* slot, std::string& err) const;
    void run(const std::string& path, double node_share);
    void hand_out(std::vector<Load> loads);
    void take_in();
    void stop(const std::string& why);

    bool on_ = false, started_ = false, freeze_ = false;
    int64_t n_layers_ = 0, n_expert_ = 0;
    size_t slot_bytes_ = 0;
    int64_t n_slots_ = 0;
    uint64_t source_size_ = 0, source_hash_ = 0;
    std::string path_, heat_path_;
    std::vector<uint64_t> at_;                                 // layers x 3: the file offset of the gate, up and down experts
    std::vector<basalt::kernels::cpu::NativeFmt> fmt_;
    RamAllocation ram_;
    uint8_t* base_ = nullptr;
    std::vector<int32_t> map_, owner_, free_;                  // (layer, expert) -> place or -1; place -> (layer, expert) or -1; the places without one
    std::vector<double> heat_;
    double unit_ = 1;
    int64_t windows_ = 0;

    std::thread thread_;
    std::mutex m_;
    std::condition_variable cv_;
    std::vector<Load> round_;
    std::string fail_;
    std::atomic<int> state_{kIdle};
    bool quit_ = false;
};

}  // namespace basalt::core

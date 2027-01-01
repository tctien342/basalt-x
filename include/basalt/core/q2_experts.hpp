// include/basalt/core/q2_experts.hpp - Q2_0 copies of experts in RAM, for the misses that weigh little.
//
// An expert no card holds is computed by the CPU from the pack's own weights.  A second GGUF of the same model at Q2_0 has every expert at half
// the bytes: a few GiB of them, the ones whose misses cost the CPU most time, stand here, and the pool computes a missed expert from its copy when every row that asks
// for it may (expert_dispatch.cpp decides).  A copy that is not here yet is never waited for: the pack's weights serve that miss.
// A prompt read in performance mode takes every missed expert that has a copy from it (prefill/copies.cpp), on the CPU and, once the copies are
// page-locked, over the cards' links.
//
// The RAM for them changes while the engine runs (`resize`).  The address range has room for every expert from the start; its memory comes and goes
// from the end in parts of kPart places, on the loader's thread.  Which place holds what changes under `use_`, only while nothing computes from the
// copies: at a window's start, or by the loader itself between requests (`rest`), and never while a `Q2Read` is open.
#pragma once

#include "basalt/core/ram_load.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"

#include <algorithm>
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
    static constexpr int kRoundWindows = 4;       ///< the least windows between two rounds of the loader; one waits for the round before it
    static constexpr int kQuietWindows = 64;      ///< after so many windows without a want no copy is replaced: replies that take none cost no reads
    static constexpr int kRoundLoads = 256;       ///< the most copies a round brings: the cards swap about a hundred experts a window, and what leaves them is missed next (up to 2 GB/s from the file)
    static constexpr double kMargin = 1.2;        ///< a copy leaves for one that is worth this much more
    static constexpr double kHalfWindows = 4096;  ///< the windows with a want after which one counts half: those of replies that take no copies do not age it
    static constexpr int64_t kPart = 64;          ///< the places whose memory comes, goes and is page-locked at once: whole pages for any place of a multiple of 64 bytes, so no copy lies in two parts
    static constexpr uint64_t kKeptFree = 8ull << 30;   ///< the available RAM the copies leave to the machine (more where --ram-reserve-mib is)
    static constexpr bool kResizes = !basalt::platform::kBoundHostRegistration;   ///< whether the OS takes a part of an allocation back (not on Windows)

    struct Options {
        std::string path;        ///< the GGUF with the Q2_0 experts
        double gib = 8;
        std::string heat_path;   ///< what was wanted, kept across starts (empty: not)
        double node_share = 0;   ///< the pool's groups are NUMA nodes: node 0's share of the rows (ExpertPool::split_by_groups)
        bool freeze = false;     ///< the start's copies stay as they are (a repeatable run)
        // what a test puts its own in for
        std::function<double(int64_t layer)> saves;   ///< the CPU time a copy of this layer saves (empty: by the pack's formats)
        std::function<uint64_t()> available = basalt::platform::available_memory;
        std::function<bool(void*, uint64_t, std::string&)> hold = hold_ram;
        std::function<void(void*, uint64_t)> release = release_ram;
    };
    /// missed, allowed, used: experts a window and layer since the start; read_: those of prompts in performance mode.  loaded: copies read since the
    /// start, loading: those the loader's round still has to read.  room: places now, target: places wanted, linked: places page-locked.
    /// moving: the loader's thread is at work, so the figures change without a window too.
    struct Stats { uint64_t missed = 0, allowed = 0, used = 0, loaded = 0, loading = 0, held = 0, room = 0, target = 0, linked = 0, read_missed = 0, read_used = 0; bool moving = false; };

    ~Q2Experts();
    /// False (with the reason): the feature stays off.  `pack`: the loaded pack's experts, of which a few are compared with their copies.
    bool open(const Options& o, ExpertSource& pack, std::string& err);
    bool on() const { return on_.load(std::memory_order_acquire); }
    bool started() const { return started_; }   ///< on, or off since a read failed: a request may still ask and gets the pack's weights

    /// Before a decode window's first layer, on the thread that dispatches the misses: what the loader brought is taken in, its next round goes out.
    void window(const std::function<bool(int64_t, int64_t)>& on_card);
    /// No window runs and none computes from the copies before the next `window`: until then the loader's thread takes in what it brought and goes on
    /// with a `resize` by itself.
    void rest();

    /// Any thread: RAM for the copies from now on.  Empty, or why it is refused (nothing changes then).  It returns at once; the loader's thread brings
    /// or frees the memory.  More RAM keeps every copy, less keeps the most wanted ones.
    std::string resize(double gib);
    /// Between requests: no copy is held and none is wanted any more, here or in the file the next start reads; the RAM stays for the copies to
    /// come.  Empty, or why it is refused (nothing changes then).
    std::string forget();
    double gib() const { return gib_.load(std::memory_order_relaxed); }   ///< what was asked for (less where the machine ran short of RAM on the way)
    double most_gib() const { return (double) ((uint64_t) all_ * slot_bytes_) / 1073741824.0; }   ///< what every expert takes
    int64_t experts() const { return all_; }
    size_t copy_bytes() const { return slot_bytes_; }
    /// The copy, or null.  Valid until the next `window`.
    /// Where (layer, expert) is in the tables: in the row the layer uses (ExpertLayout::row).
    size_t at(int64_t layer, int64_t expert) const { return (size_t) (basalt::kernels::cpu::expert_layout().row(layer) * n_expert_ + expert); }
    const uint8_t* find(int64_t layer, int64_t expert) const {
        const int32_t s = map_[at(layer, expert)];
        return s < 0 ? nullptr : base_ + (size_t) s * slot_bytes_;
    }
    void want(int64_t layer, int64_t expert) { heat_[at(layer, expert)] += unit_; asked_ = true; }
    const basalt::kernels::cpu::NativeFmt& fmt(int64_t layer) const { return fmt_[(size_t) layer]; }

    Stats stats() const;   ///< any thread, no lock; `moving` is read first: false says the other figures are final
    void count(bool allowed, bool used) { add(missed_, 1); add(allowed_, allowed); add(used_, used); }   ///< an expert a decode window found on no card
    void count_read(bool used) { add(read_missed_, 1); add(read_used_, used); }                          ///< ... for a short prompt in performance mode
    /// The copies are page-locked for the cards' links by the loader's thread, a part at a time; the first `Q2Read` asks for it, so an engine nobody
    /// asks keeps the video memory the mapping takes (1/512 of the copies, on each card). This takes it back, before the engine sleeps; no `Q2Read`
    /// may be open.
    void unlink();
    void save() const;
    /// Any thread: the loader waits this much of the time each of its reads took (percent), so that the SSD runs cooler.
    void set_rest(int percent) { rest_percent_.store(percent, std::memory_order_relaxed); }
    int rest_percent() const { return rest_percent_.load(std::memory_order_relaxed); }

    /// A row may take a copy of the pick whose better-ranked picks weigh more than this together (the row's picks weigh 1).
    double score = 0.6;

private:
    friend class Q2Read;
    struct Load { int32_t slot, key, from = -1; };   // from: the place the copy moves from, -1: it is read from the file
    enum State : int { kIdle, kBusy, kDone, kFailed };

    bool read_layout(const std::string& path, std::string& err);
    bool same_model(ExpertSource& pack, std::string& err) const;
    bool read_experts(class ExpertReader& in, const Load* loads, int n, uint8_t* base, std::string& err) const;   // each to its place from `base`
    static void add(std::atomic<uint64_t>& to, uint64_t n) { to.fetch_add(n, std::memory_order_relaxed); }
    int64_t slots_for(double gib) const;
    double worth(int32_t key) const { return heat_[(size_t) key] * saves_[(size_t) (key / n_expert_)]; }   // which copies stand here: the wants times the time each saves
    static uint64_t kept() { return std::max(kKeptFree, basalt::platform::ram_reserve()); }
    int64_t fitting(int64_t want, int64_t here, uint64_t avail) const;

    // under use_, while nothing computes from the copies; true: something changed
    bool settle();
    bool take_in();
    void move_down();
    void stop(const std::string& why);
    void hand_out(std::vector<Load> loads);

    // the loader's thread
    void run(const std::string& path);
    bool settle_at_rest();
    bool memory_part();
    bool link_part();
    void place(int64_t from, int64_t to, int threads);
    bool give_way();   // waits while a window's own reads are out; false: quit
    void nudge();   // (any thread: there may be work for it)

    std::atomic<bool> on_{false};
    bool started_ = false, freeze_ = false;
    int64_t n_layers_ = 0, n_expert_ = 0, all_ = 0;   // all_: every expert of the model, and the places the address range has
    size_t slot_bytes_ = 0;
    double node_share_ = 0;
    std::vector<basalt::platform::MemoryNode> nodes_;   // the two the rows are divided over, or empty
    std::function<uint64_t()> available_;
    std::function<bool(void*, uint64_t, std::string&)> hold_;
    std::function<void(void*, uint64_t)> release_;
    uint64_t source_size_ = 0, source_hash_ = 0;
    std::string path_, heat_path_;
    std::vector<uint64_t> at_;                                 // layers x 3: the file offset of the gate, up and down experts
    std::vector<basalt::kernels::cpu::NativeFmt> fmt_;
    RamAllocation ram_;
    uint8_t* base_ = nullptr;
    // under use_ (`find` and `want` without it: between a `window` and the next, or while a read is open, nothing else touches them)
    std::vector<int32_t> map_, owner_, free_;                  // (layer, expert) -> place or -1; place -> (layer, expert) or -1; the places neither held nor in the round
    std::vector<int32_t> first_;                               // what the start still has to read, the most wanted last
    std::vector<double> heat_;
    std::vector<double> saves_;                                // per layer
    bool asked_ = false;                                       // a want since the last window
    int64_t n_slots_ = 0, target_ = 0;                         // the places in use, and those wanted
    int64_t backed_ = 0;                                       // the places whose memory is there: never below n_slots_
    bool computing_ = false;                                   // a window has begun and `rest` has not been said since
    std::atomic<double> gib_{0};
    double unit_ = 1;
    int64_t windows_ = 0, quiet_ = 0;                          // quiet_: windows since the last want

    std::atomic<int> rest_percent_{0};
    std::thread thread_;
    std::mutex m_;
    std::condition_variable cv_;
    std::vector<Load> round_;
    std::string fail_;
    std::atomic<int> state_{kIdle};
    bool quit_ = false, nudged_ = false, ended_ = false;   // ended_: the loader's thread is, after a read that failed
    std::atomic<bool> moving_{false};            // the loader's thread has not come back to its wait since the last nudge

    std::mutex use_;                             // taken before m_, never held over a read, a copy or a system call for memory
    int reads_ = 0;
    std::vector<int32_t> handed_;                // what finished reads missed, for the next `window`
    std::mutex link_;                            // one part's page-locking, or taking all back
    bool link_asked_ = false;                    // under use_: a read has asked for it
    std::atomic<bool> link_open_{false};         // the loader has parts left to page-lock
    std::atomic<int64_t> linked_slots_{0};       // written under link_
    std::atomic<const uint8_t*> linked_{nullptr};   // the copies before it are page-locked

    // the counts of `stats`
    std::atomic<uint64_t> missed_{0}, allowed_{0}, used_{0}, read_missed_{0}, read_used_{0}, loaded_{0}, loading_{0}, held_{0}, room_{0}, wanted_{0};
};

/// A prompt read that computes from the copies, on any thread: until it goes, `Q2Experts::window` changes nothing, so what `find` answers stays
/// valid beside the decode windows.  At its end what the read missed counts as wanted.
class Q2Read {
public:
    explicit Q2Read(Q2Experts& q);
    ~Q2Read();
    Q2Read(const Q2Read&) = delete;
    Q2Read& operator=(const Q2Read&) = delete;
    bool on() const { return on_; }
    const uint8_t* find(int64_t layer, int64_t expert) const { return q_.find(layer, expert); }
    bool linked(const uint8_t* copy) const { return copy < q_.linked_.load(std::memory_order_acquire); }   ///< page-locked: a card may read it
    const basalt::kernels::cpu::NativeFmt& fmt(int64_t layer) const { return q_.fmt(layer); }
    /// An expert no card holds, and whether its copy served it.
    void missed(int64_t layer, int64_t expert, bool used) { wants_.push_back((int32_t) q_.at(layer, expert)); used_ += used; }
    uint64_t missed() const { return wants_.size(); }
    uint64_t used() const { return used_; }

private:
    Q2Experts& q_;
    bool on_ = false;
    std::vector<int32_t> wants_;
    uint64_t used_ = 0;
};

}  // namespace basalt::core

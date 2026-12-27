// include/basalt/core/kept_experts.hpp - the expert copy an earlier engine left in RAM (--resident-keep FILE).
//
// A copy that holds every expert, laid out by NUMA node, is only read once it is loaded (shared_experts.hpp).  In a file of a
// RAM file system it outlives the engine: the next start checks it and uses it in place of reading the pack.  Its table says
// which pack it is from and what each expert adds up to; a copy that was being filled or had given its pages back is not used.
#pragma once

#include "basalt/core/ram_load.hpp"
#include "basalt/platform/file.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

class KeptExperts {
public:
    KeptExperts() = default;
    ~KeptExperts() { drop(); }
    KeptExperts(const KeptExperts&) = delete;
    KeptExperts& operator=(const KeptExperts&) = delete;

    /// Names the file, and adds up a copy that lies in it on threads of its own.  Until `take` its RAM counts as free
    /// (platform::set_claimed_ram): the copy a plan makes room for is this one, or takes its place.
    void open(const std::string& file, int64_t experts);
    const std::string& file() const { return file_; }   ///< empty: nothing is kept
    /// The copy, when it is the one asked for: of this pack, each expert at its place and unchanged.  False: there is none, and
    /// what lay in the file is freed.
    bool take(const platform::FileIdentity& pack, const std::vector<uint64_t>& offsets, uint64_t bytes,
              const std::function<uint64_t(size_t)>& expert_bytes, RamAllocation& into);

    /// The engine's copy lies in the file (`take`, or made there by the plan).
    bool holds = false;
    /// Whether it stays there at the exit; the setting `fast-start` changes it while the engine runs.
    bool stays = true;
    /// The engine ends: without `stays` the file goes, and its RAM with the process.
    void at_exit();

private:
    void drop();
    std::string file_;
    size_t experts_ = 0;
    RamAllocation ram_;
    std::thread check_;
    std::atomic<bool> same_{false};
    double check_s_ = 0;
};

}  // namespace basalt::core

// include/basalt/platform/system.hpp - what the engine asks the host system, so the engine itself never names one.
//
// Each call is the same question on every platform; where a platform has nothing to answer with, the call says so in
// its return value (an empty path, -1, a zero count) rather than the caller testing which OS it is on.
#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace basalt::platform {

/// This process's id.
int64_t process_id();

/// The kind of system the program runs on, for a benchmark row: "Linux", "Windows", or "WSL2" for Linux inside the
/// Windows subsystem.
std::string host_os_name();

/// The Python the server runs under: the virtual environment in `root` (`install_root()`) when it has one, else the interpreter name
/// the platform puts on PATH.
std::string python_interpreter(const std::string& root);

/// Asks that this process be the one ended first if the machine runs out of memory. No effect where the OS has no
/// such knob.
void prefer_oom_victim();

/// Asks that this process keep running at full speed while its window is in the background or minimized. Windows
/// otherwise lowers such a process's quality of service, which on a hybrid CPU keeps its threads on the efficiency
/// cores, where the CPU expert pool's workers wait on each other. False when the OS refused; true where the OS has no
/// such knob.
bool keep_full_speed();

/// Whether the GPU driver pages device memory out to system memory when a card is full, so that an allocation past
/// the end succeeds and the work using it stalls, instead of failing the allocation.
bool gpu_memory_pages();

/// Puts the three standard streams in binary mode where the C runtime defaults them to text, which would turn each
/// "\n" the serve protocol writes into "\r\n" and fold a "\r\n" in a request to "\n". For a process whose standard
/// streams are pipes carrying bytes; a console wants its text mode. Nothing to do where text and binary are the same.
void set_stdio_binary();

/// Whether standard error is a terminal that takes ANSI line control (a status line rewritten in place); false for a
/// pipe or a file.
bool stderr_is_terminal();

/// Where the OS keeps its memory accounting as text files, for the readers that parse them: the system's
/// `meminfo`, this process's cgroup membership and the cgroup mount. Empty where there is no such file, and the OS
/// call (`available_memory`) is the reading.
std::string meminfo_path();
std::string self_cgroup_path();
std::string cgroup_root();

/// Required cgroup-v2 usage counters for the conservative cache-reclaim allowance.
struct CgroupMemoryStat {
    uint64_t current = 0;
    uint64_t inactive_file = 0;
    uint64_t file_dirty = 0;
    uint64_t file_writeback = 0;
    bool valid = false;
    uint64_t file = 0;  // active and inactive file cache, including shmem on v2
    uint64_t shmem = 0;
};

/// Parse a cgroup-v2 memory.stat text (inactive_file, file_dirty, file_writeback required; file optional).
/// False on a malformed or incomplete text.
bool parse_cgroup_memory_stat(const std::string& text, uint64_t current, CgroupMemoryStat& stat);

// Use only inactive disk-backed cache for snapshots. Expert loading retains its existing estimate.
enum class CgroupCacheReclaim { ExpertLoad, Snapshot };

/// Calculate additional bytes under a finite cgroup limit after reclaiming clean file cache.
/// Returns false when the required memory.stat counters were unavailable.
bool cgroup_available_bytes(uint64_t limit, const CgroupMemoryStat& stat, uint64_t& bytes,
                            CgroupCacheReclaim reclaim = CgroupCacheReclaim::ExpertLoad);

/// the RAM this process can get.  `available`: MemAvailable, lowered to the room under the tightest cgroup limit;
/// `cgroup_limit`: that tightest limit itself (v2 memory.max of the group and its ancestors, or v1
/// memory.limit_in_bytes), ~0 when there is none - what a container can never exceed.
struct HostMemory {
    uint64_t available = 0;
    uint64_t cgroup_limit = ~uint64_t{0};
};

/// This reads `meminfo`, `self_cgroup` and the cgroup tree under `cgroup_root` (the parameters are for tests; an
/// empty one is the system's own file, see platform::meminfo_path - and on a system with none, the OS's available-RAM
/// reading is the whole answer and no container limit is tighter than it).  A v1 memory controller line wins over the unified line (the hybrid layout): v1 reads
/// `<root>/memory/<path>` (memory.limit_in_bytes - memory.usage_in_bytes, clean inactive file cache counted as free),
/// v2 reads `<root>/<path>` (memory.max, memory.current, memory.stat).  A group not visible here is read at the mount's
/// root (a container's own namespace); groups without a readable limit add none; no cgroup file or line is MemAvailable
/// alone.  False when MemAvailable is missing or a visible v2 limit or its memory.stat is malformed.
bool host_available_memory(HostMemory& m, const std::string& meminfo = "", const std::string& self_cgroup = "",
                           const std::string& cgroup_root = "",
                           CgroupCacheReclaim reclaim = CgroupCacheReclaim::ExpertLoad);

/// This process's own memory use, for the stall report. Every field is 0 where the OS gives no reading.
struct ProcessMemory {
    unsigned long long faults = 0;       ///< hard page faults
    unsigned long long rss_mib = 0;      ///< resident set
    unsigned long long avail_mib = 0;    ///< RAM the system can hand out
    unsigned long long commit_mib = 0;   ///< what is swapped out
};
ProcessMemory process_memory();

/// Whether the file at `path` is on a rotational disk (1), not (0) or unknown (-1); `dev` names the disk when known.
int disk_rotational(const std::string& path, std::string& dev);

/// The threads of this process in uninterruptible sleep (almost always waiting for the disk), counted by where in the
/// kernel they wait. `threads` is 0 where the OS has no such listing.
struct ThreadWaits {
    int waiting = 0, threads = 0;
    std::map<std::string, int> where;
};
ThreadWaits threads_in_disk_wait();

/// What a program writes to its standard output, run with `argv` (argv[0] found on PATH) and read to the end. With
/// `include_stderr` its standard error is mixed in, otherwise it is thrown away. nullopt when the program cannot be
/// started.
std::optional<std::string> capture_output(const std::vector<std::string>& argv, bool include_stderr);

}  // namespace basalt::platform

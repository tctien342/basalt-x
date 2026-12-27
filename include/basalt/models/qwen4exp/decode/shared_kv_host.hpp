// include/basalt/models/qwen4exp/decode/shared_kv_host.hpp - the host memory behind SharedKvPages: one block a QSA layer, page-locked and
// read by the cards at its host address, whose free pages a deep SLEEP gives back to the OS.
//
// The blocks are ordinary memory registered with the driver, not cudaHostAlloc's: that one can only be freed whole, and
// the graphs hold its addresses. A block stays where it is; the cells a slot leases keep their bytes.
#pragma once

#include "basalt/core/conversation_cache.hpp"   // HostPin
#include "basalt/models/qwen4exp/decode/shared_kv_pages.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::core {

/// Page-locks a block mapped into every card at its host address (cudaHostRegister); refused where the driver maps it at another.
extern const HostPin kMappedPin;

class SharedKvHost {
public:
    explicit SharedKvHost(const HostPin& pin = kMappedPin) : pin_(pin) {}
    ~SharedKvHost();
    SharedKvHost(const SharedKvHost&) = delete;
    SharedKvHost& operator=(const SharedKvHost&) = delete;

    /// A layer's block: planes one after another, `page_bytes[i]` bytes of plane i to each of the pool's `pages`. Its address on
    /// the host and on every card; null with `err` when there is no memory. Its pages are taken and locked on a thread: finish().
    uint8_t* add(uint32_t pages, std::vector<uint64_t> page_bytes, std::string& err);
    /// Every block has its pages and is locked; false with `err` when the driver refused one. Before anything uses the pool, and
    /// before a card's free memory is read for what is sized from it (the lock's mapping takes some).
    bool finish(std::string& err);
    /// Nothing on a card reads or writes the blocks until restore(): they are unlocked, and the pages no slot leases go
    /// back to the OS. The bytes.
    uint64_t release(const SharedKvPages& pages);
    /// All of it there and locked again, on the memory node it was on; false when the OS or the driver refuses.
    bool restore(std::string& err);

private:
    struct Block {
        uint8_t* base = nullptr;
        uint64_t bytes = 0;
        std::vector<uint64_t> page_bytes;
        bool locked = false;
        std::unique_ptr<bool> made = std::make_unique<bool>(false);   ///< its thread's answer
        int node = -1;                                         ///< the node its first page lay on
        std::vector<std::pair<uint8_t*, uint64_t>> dropped;    ///< the ranges restore() makes again
    };
    const HostPin& pin_;
    std::vector<Block> blocks_;
    std::vector<std::thread> making_;   ///< one a block, from add() to finish()
};

}  // namespace basalt::core

// include/basalt/core/conversation_store.hpp - parked conversations on disk, the tier under the RAM cache.
//
// A conversation leaves the session (a switch to another one, an eviction from the RAM cache, the end of the process)
// as a SavedConversation; the store writes it to its directory and keeps an index of every conversation it may
// restore: the live tokens, the pictures in them and the checkpoint lengths.  A later prompt that starts with one of
// those prefixes reads it back cut at that prefix (the K/V up to it, the running state there, the root checkpoint)
// instead of reading the tokens again - after a restart too, since the index is rebuilt from the files.
//
// A conversation is one file for its tokens, live state and the K/V past its last whole block, plus shared files: one
// per block of K/V cells and one per checkpoint state, each named by its token prefix and its bytes.  The same
// conversation written again a few turns on writes only its new blocks and states; files no conversation refers to
// are removed.  Every name carries the identity it was written under (the model file and every setting
// that changes the state's bytes).  Reads are fail-closed: header, section table and every 1 MiB block of payload carry
// hashes, a shared file must match its name, and any mismatch drops the conversation.  The directory keeps to a byte
// budget, least recently used conversations first.
#pragma once

#include "basalt/core/conversation_cache.hpp"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <chrono>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace basalt::core {

/// The stored-conversation format, written in every file header; a file of another format is dropped.  Change it
/// whenever the stored bytes of a conversation change: the file layouts, the snapshot layout, the K/V or GDN state
/// layout, a checkpoint state.
inline constexpr uint32_t kConversationFormat = 2;

struct ConversationStoreBuffer;

class ConversationStore {
public:
    /// Cells behind one pooled row of a K/V layer's index (before open).
    void set_row_cells(int64_t cells) { row_cells_ = cells; }
    struct Match {
        uint64_t entry_id = 0;
        int64_t tokens = 0;
    };
    struct Stats {
        size_t files = 0, written = 0, restored = 0, evicted = 0, dropped = 0;
        uint64_t bytes = 0, written_bytes = 0, read_bytes = 0;
        uint64_t whole_bytes = 0;   ///< what the written conversations hold, their shared files counted in full
    };

    ConversationStore();
    ~ConversationStore();
    ConversationStore(const ConversationStore&) = delete;
    ConversationStore& operator=(const ConversationStore&) = delete;

    /// Creates `dir` if needed and indexes the files written under `identity`.  `budget` bytes of files at most (every
    /// identity's files count).  False with `error` when the directory cannot be used.
    bool open(const std::string& dir, uint64_t identity, uint64_t budget, std::string& error);
    bool open_recovery(const std::string& dir, uint64_t identity, uint64_t budget, std::string& error,
                       const std::shared_ptr<int>& root_lock);
    bool enabled() const { return open_; }

    /// Pools the disk budget of two opened, unused stores with the same limit and separate directories.
    /// After linking, either namespace can consume the unused budget until its entries are evicted.
    void share_budget_with(ConversationStore& peer);
    /// Links opened, unused namespaces with the same configured limit.
    static void share_budget(std::span<ConversationStore* const> stores);
    static void share_recovery_budget(std::span<ConversationStore* const> stores,
                                      std::shared_ptr<int> root_lock);
    static uint64_t serialized_write_bound(uint64_t payload_bytes);
    /// Whole managed tmpfs root, including unindexed files. UINT64_MAX defers admission.
    uint64_t recovery_file_bytes(const std::string& root) const;
    /// Acquire before opening any writable namespace of a capped cache root.
    static std::shared_ptr<int> lock_write_root(const std::string& root);
    static std::shared_ptr<int> lock_recovery_root(const std::string& root);
    /// Cold NVMe only. A zero minimum preserves the existing writer policy.
    static void share_budget(std::span<ConversationStore* const> stores, uint64_t min_write_tokens,
                             const std::string& journal_dir, uint64_t daily_bytes, uint64_t burst_bytes,
                             std::shared_ptr<int> write_lock, bool recovery_envelope = false,
                             bool compress_kv = false);
    static bool supports_zstd();

    /// The longest stored prefix of `prompt` (live tokens or a checkpoint, with the same pictures and control-vector
    /// state), at most prompt.size() - 1 tokens; tokens == 0 when there is none.
    Match best(const int32_t* prompt, size_t n, const std::vector<ConversationImageKey>& images, bool cvec) const;
    Match best(const int32_t* prompt, size_t n, const std::vector<ConversationImageKey>& images,
               bool cvec, bool committed) const;

    /// Bytes `load` allocates for `m` (the RAM admission's figure).
    uint64_t load_bytes(const Match& m) const;

    /// The image of `m` cut at m.tokens: `out.live` is the state there, `out.kv` the K/V up to it, `out.checkpoints`
    /// the chain's root (its shortest checkpoint) and that state once more when it is a checkpoint.  A file that fails
    /// any check is deleted and false returned with `error`; the file stays otherwise (a later prompt may match it).
    bool load(const Match& m, SavedConversation& out, std::string& error);

    /// Queues `image` for writing; the writer thread owns it from here.  Files it supersedes (the same conversation
    /// a turn back) are dropped.  False when the queue is over its byte cap (nothing queued).
    bool put(SavedConversation&& image, uint64_t queue_cap);
    bool can_queue(uint64_t bytes, uint64_t queue_cap) const;
    bool accepts_token_extent(uint64_t tokens) const;

    /// Whether an image with these live tokens is stored or queued.
    bool holds(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images, bool cvec) const;
    bool holds(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
               bool cvec, bool committed) const;

    /// Waits until every queued image is written.
    void flush();

    Stats stats() const;
    uint64_t queued_bytes() const;
    uint64_t queued_serialized_bound() const;
    void account_queue_payload(ConversationPayloadLedger& ledger) const;

private:
    bool open_impl(const std::string& dir, uint64_t identity, uint64_t budget, std::string& error,
                   bool exclusive_recovery);
    struct Entry;
    struct Job;
    struct SharedBudget;
    struct PartFile {                        ///< a block or state file: its size and the conversations that use it
        uint64_t bytes = 0;
        int refs = 0;
        int64_t mtime = 0;
    };
    void writer();
    bool write_job(Job& job, std::span<ConversationStore* const> stores,
                   uint64_t& wrote, uint64_t& whole, std::string& error,
                   uint64_t* attempted = nullptr, uint64_t attempted_limit = 0);
    bool make_write_room(std::span<ConversationStore* const> stores, uint64_t bytes, std::string& error);
    bool write_budget_may_fit_locked(uint64_t bytes) const;
    bool evict_one_locked(std::span<ConversationStore* const> stores, bool owned_only);
    Entry* entry_locked(uint64_t id) const;
    void evict_locked(std::span<ConversationStore* const> stores = {});
    bool drop_locked(size_t index, bool corrupt = false);
    bool managed_recovery() const;
    bool recovery_unsafe() const;
    void release_locked(const std::vector<std::string>& refs);
    void gc_locked(int64_t min_age);         ///< removes unused block and state files at least `min_age` s old

    std::string dir_;
    uint64_t identity_ = 0, budget_ = 0;
    bool open_ = false;
    mutable std::mutex mu_;
    std::condition_variable cv_, idle_;
    std::vector<std::unique_ptr<Entry>> entries_;
    std::map<std::string, PartFile> parts_;   ///< block and state files of this identity, by name
    std::deque<std::shared_ptr<Job>> queue_;
    uint64_t queue_bytes_ = 0, entry_id_ = 0;
    std::shared_ptr<SharedBudget> shared_budget_;
    bool stop_ = false, busy_ = false;
    std::chrono::steady_clock::time_point retry_write_after_{};
    Stats stats_;
    std::vector<std::unique_ptr<ConversationStoreBuffer>> read_bufs_;   ///< the loads' aligned read buffers, kept
    std::thread thread_;
    int64_t row_cells_ = 1;
};

/// The 64-bit hash the store's identity and file checks use (XXH64's rounds).
uint64_t conversation_store_hash(const void* data, size_t n, uint64_t seed);
/// `seed` hashed on with a file's size and samples of its bytes: what names the model file in a store's identity.
uint64_t conversation_store_hash_file(const std::string& path, uint64_t seed);

}  // namespace basalt::core

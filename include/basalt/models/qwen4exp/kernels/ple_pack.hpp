// include/basalt/models/qwen4exp/kernels/ple_pack.hpp - knowledge packs: rows of the PLE table replaced for the conversations that ask.
//
//   PlePack     one file (PLEOVLY1: 128-byte header, JSON manifest, records of u64 row id + one Q8_0 row), read whole into RAM.
//               The layout is ngram-knowledge-injector's (MIT, github.com/ortegaalfredo/ngram-knowledge-injector).
//   PlePackSet  the packs of one request at their strengths, as one finished row per changed row id.  Made off the hot path.
//
// The table itself never changes.  A gather reads the stock rows as always; a session whose `PleRun::packs` is set then has the rows
// of its set decoded over them.  Without packs that is one null test per gather.
#pragma once

#include "basalt/model/ple_packs.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::kernels {

class PleTable;

inline constexpr uint32_t PLE_PACK_ROWS_MAX = 1000000;
inline constexpr size_t PLE_PACK_ID_BYTES = 8;       ///< the row id before each row's bytes

class PlePack {
public:
    /// Reads and checks `path` for `table` (a Q8_0 table): the header, the exact file size, ids ascending and inside the table, finite
    /// scales, and that the records hash to `digest`.  Null with the reason in `err`.
    static std::shared_ptr<const PlePack> load(const std::string& path, uint64_t digest, const PleTable& table, std::string& err);

    uint64_t digest() const { return digest_; }
    size_t rows() const { return rows_; }
    uint32_t row_id(size_t i) const;
    const uint8_t* row(size_t i) const { return data() + i * record_ + PLE_PACK_ID_BYTES; }

    /// Rows read by gathers whose set has this pack, and those of them the pack changes ("hit %").
    mutable std::atomic<uint64_t> read{0}, used{0};

private:
    const uint8_t* data() const { return (const uint8_t*) records_.data(); }
    std::string records_;
    size_t rows_ = 0, record_ = 0;
    uint64_t digest_ = 0;
};

/// THE RULE (model::kPlePackRule = 1): stock + sum(strength x (pack row - stock)), summed in the order given, encoded once as Q8_0.
/// `rows` are the packs' stored rows of one row id, never mixed ones; `hd` values each.
void ple_pack_mix(const uint8_t* stock, const uint8_t* const* rows, const float* strength, size_t n, int hd, uint8_t* out);

class PlePackSet {
public:
    /// `packs[i]` at `strength[i]`, in digest order.  A row that one pack alone changes, at exactly 1.0, is that pack's stored bytes; the
    /// others are mixed from the stored rows and the table's.  Null with the reason in `err` when the table cannot be read.
    static std::shared_ptr<const PlePackSet> make(std::vector<std::shared_ptr<const PlePack>> packs, const std::vector<float>& strength,
                                                  PleTable& table, std::string& err);

    /// The set's row for `row`, or null: the stock one.
    const uint8_t* find(uint32_t row) const {
        const Entry* const e = entry(row);
        return e == nullptr ? nullptr : e->bytes;
    }
    /// The rows of the set decoded over a gather's: `out` holds `n` rows of `head_dim` values, row i the table's `rows[i]`.
    void apply(const PleTable& table, const uint32_t* rows, size_t n, float* out) const;

    size_t rows() const { return rows_; }     ///< changed rows
    size_t mixed() const { return mixed_n_; } ///< those that had to be mixed
    const std::vector<std::shared_ptr<const PlePack>>& packs() const { return packs_; }

private:
    struct Entry {
        const uint8_t* bytes = nullptr;   ///< null: a free place
        uint32_t row = 0;
        uint32_t from = 0;                ///< the packs that change the row, one bit each
    };
    const Entry* entry(uint32_t row) const {
        for (size_t i = place(row);; i = (i + 1) & mask_) {
            if (index_[i].bytes == nullptr) return nullptr;
            if (index_[i].row == row) return &index_[i];
        }
    }
    size_t place(uint32_t row) const { return (size_t) ((row * 0x9E3779B97F4A7C15ull) >> 32) & mask_; }

    std::vector<std::shared_ptr<const PlePack>> packs_;
    std::vector<Entry> index_;                ///< open addressing, at most half full
    size_t mask_ = 0, rows_ = 0, mixed_n_ = 0;
    std::vector<uint8_t> mixed_;
};

/// What a pack is made for: the table's rows, width, type, hash constants and a sample of its bytes, as the JSON object a pack's
/// manifest carries under "table".  Empty with the reason in `err` when the table cannot be read.
struct PleConsts;
std::string ple_table_identity(PleTable& table, const PleConsts& consts, std::string& err);

}  // namespace basalt::kernels

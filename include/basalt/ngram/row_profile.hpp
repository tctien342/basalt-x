// include/basalt/ngram/row_profile.hpp - which rows of the n-gram table the row cache held, for the next start.
//
// Only the rows' numbers and how often each was asked for are kept, never their bytes: those come from the table again, so a
// file that is old or not this table's can cost reads, but never put a wrong row in the cache.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::ngram {

struct RowUse {
    uint32_t row = 0;
    uint8_t uses = 0;   ///< times asked for, 255 at most
};

/// The table the rows are numbered in.
struct RowTable {
    uint64_t file_bytes = 0;
    uint64_t offset = 0;       ///< of row 0 in the file
    uint64_t n_rows = 0;
    uint32_t row_bytes = 0;
    bool operator==(const RowTable&) const = default;
};

/// Written whole to `<path>.tmp`, then renamed over `path`.
bool write_row_profile(const std::string& path, const RowTable& table, const std::vector<RowUse>& rows, std::string& err);
/// False, with the reason in `why` and `rows` empty, for a file that is missing, damaged or another table's.
bool read_row_profile(const std::string& path, const RowTable& table, std::vector<RowUse>& rows, std::string& why);

/// The most used first; among rows used about as often (the same power of two) by their place in the table, so that neighbours
/// are read together.
void order_rows(std::vector<RowUse>& rows);

/// One read of whole pages that holds the rows [first, first + count) of an ordered list.
struct RowRead {
    uint64_t offset = 0;
    uint32_t bytes = 0;
    size_t first = 0, count = 0;
};
inline constexpr uint32_t ROW_READ_MAX = 64 * 1024;
/// The read that begins with row `at`: its pages, and those of the rows after it while each page follows the last (at most
/// ROW_READ_MAX together).
RowRead row_read(const std::vector<RowUse>& rows, size_t at, const RowTable& table);

}  // namespace basalt::ngram

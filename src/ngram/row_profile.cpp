// src/ngram/row_profile.cpp - see include/basalt/ngram/row_profile.hpp.
#include "basalt/ngram/row_profile.hpp"

#include "basalt/ngram/ple_reader.hpp"
#include "basalt/platform/file.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <memory>

namespace basalt::ngram {
namespace {

struct Head {
    char magic[8] = {'N', 'G', 'R', 'O', 'W', 'S', '0', '1'};
    uint64_t file_bytes = 0, offset = 0, n_rows = 0, row_bytes = 0;
    uint64_t count = 0;   // the rows' numbers (u32 each), then their uses (u8 each)
    uint64_t sum = 0;     // over both
};

using File = std::unique_ptr<FILE, int (*)(FILE*)>;

uint64_t checksum(const std::vector<uint32_t>& row, const std::vector<uint8_t>& uses) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < row.size(); ++i) h = (h ^ (row[i] | (uint64_t) uses[i] << 32)) * 1099511628211ull;
    return h;
}

}  // namespace

bool write_row_profile(const std::string& path, const RowTable& table, const std::vector<RowUse>& rows, std::string& err) {
    std::vector<uint32_t> row(rows.size());
    std::vector<uint8_t> uses(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) { row[i] = rows[i].row; uses[i] = rows[i].uses; }
    Head h;
    h.file_bytes = table.file_bytes; h.offset = table.offset; h.n_rows = table.n_rows; h.row_bytes = table.row_bytes;
    h.count = rows.size();
    h.sum = checksum(row, uses);
    const std::string tmp = path + ".tmp";
    FILE* const f = std::fopen(tmp.c_str(), "wb");
    bool ok = f != nullptr && std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(row.data(), 4, row.size(), f) == row.size() &&
              std::fwrite(uses.data(), 1, uses.size(), f) == uses.size();
    ok = (f == nullptr || std::fclose(f) == 0) && ok;
    ok = ok && platform::rename_replace(tmp, path);
    if (!ok) {
        if (f != nullptr) (void) platform::remove_file(tmp);
        err = "cannot write " + path;
    }
    return ok;
}

bool read_row_profile(const std::string& path, const RowTable& table, std::vector<RowUse>& rows, std::string& why) {
    rows.clear();
    const File f(std::fopen(path.c_str(), "rb"), &std::fclose);
    uint64_t bytes = 0;
    if (f == nullptr || !platform::file_size(path, bytes)) { why = "there is none yet"; return false; }
    Head h;
    if (std::fread(&h, sizeof h, 1, f.get()) != 1 || std::memcmp(h.magic, Head().magic, sizeof h.magic) != 0) { why = "it is not a list of rows"; return false; }
    if (!(RowTable{h.file_bytes, h.offset, h.n_rows, (uint32_t) h.row_bytes} == table)) { why = "it belongs to another table"; return false; }
    if (h.count > table.n_rows || bytes != sizeof h + h.count * 5) { why = "it is damaged"; return false; }
    std::vector<uint32_t> row((size_t) h.count);
    std::vector<uint8_t> uses((size_t) h.count);
    if (std::fread(row.data(), 4, row.size(), f.get()) != row.size() || std::fread(uses.data(), 1, uses.size(), f.get()) != uses.size() ||
        checksum(row, uses) != h.sum || std::any_of(row.begin(), row.end(), [&](uint32_t r) { return r >= table.n_rows; })) {
        why = "it is damaged";
        return false;
    }
    rows.resize(row.size());
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = {row[i], uses[i]};
    return true;
}

void order_rows(std::vector<RowUse>& rows) {
    std::sort(rows.begin(), rows.end(), [](const RowUse& a, const RowUse& b) {
        const int x = std::bit_width(a.uses), y = std::bit_width(b.uses);
        return x != y ? x > y : a.row < b.row;
    });
}

RowRead row_read(const std::vector<RowUse>& rows, size_t at, const RowTable& table) {
    const auto first_page = [&](size_t i) { return (table.offset + (uint64_t) rows[i].row * table.row_bytes) / PAGE; };
    const auto last_page = [&](size_t i) { return (table.offset + ((uint64_t) rows[i].row + 1) * table.row_bytes - 1) / PAGE; };
    const uint64_t begin = first_page(at);
    uint64_t end = last_page(at);
    size_t i = at + 1;
    // (the order starts again at the table's front with the next, less used rows)
    for (; i < rows.size() && rows[i].row >= rows[i - 1].row && first_page(i) <= end + 1 && last_page(i) - begin < ROW_READ_MAX / PAGE; ++i) end = last_page(i);
    return {begin * PAGE, (uint32_t) ((end - begin + 1) * PAGE), at, i - at};
}

}  // namespace basalt::ngram

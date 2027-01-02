// tests/ngram/row_profile_test.cpp - which rows the n-gram table's cache held, over a restart: the file, the order they are read
// back in, and what the reading gives way to.  CPU and a temp file only.
#include "basalt/ngram/ple_reader.hpp"
#include "basalt/ngram/row_profile.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/file.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace ng = basalt::ngram;

namespace {

int g_fail = 0;
#define CHECK(c, ...)                                                 \
    do {                                                              \
        if (!(c)) {                                                   \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
            ++g_fail;                                                 \
        }                                                             \
    } while (0)

constexpr uint64_t kHeader = 192;   // rows straddle pages, as in the real table
constexpr uint32_t kRows = 200000, kRowBytes = 170;

void expected_row(uint32_t row, uint8_t* out) {
    for (uint32_t b = 0; b < kRowBytes; ++b) out[b] = (uint8_t) ((row * 2654435761u + b * 97u) >> 7);
    std::memcpy(out, &row, 4);
}

/// Asks for the rows and checks their bytes.
void ask(ng::PleReader& r, const std::vector<uint32_t>& rows, const char* what) {
    std::vector<uint8_t> out(rows.size() * kRowBytes), want(kRowBytes);
    std::string err;
    CHECK(r.collect(r.issue(rows.data(), rows.size(), out.data()), err), "%s: %s", what, err.c_str());
    size_t bad = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        expected_row(rows[i], want.data());
        bad += std::memcmp(want.data(), &out[i * kRowBytes], kRowBytes) != 0;
    }
    CHECK(bad == 0, "%s: %zu wrong rows", what, bad);
}

bool comes_to(const ng::PleReader& r, uint64_t held, int ms) {
    for (; ms > 0 && r.cache_size() != held; ms -= 5) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    return r.cache_size() == held;
}

void order() {
    const ng::RowTable t{0, kHeader, kRows, kRowBytes};
    // rows 5 and 6 lie on page 0, 24 and 30 on page 1, 2000 and 2001 far from both
    std::vector<ng::RowUse> v{{2001, 1}, {5, 1}, {24, 1}, {90000, 200}, {2000, 1}, {7, 130}, {6, 2}, {30, 1}};   // {row, uses}
    ng::order_rows(v);
    const std::vector<uint32_t> want{7, 90000, 6, 5, 24, 30, 2000, 2001};
    for (size_t i = 0; i < want.size(); ++i) CHECK(v[i].row == want[i], "place %zu holds row %u, not %u", i, v[i].row, want[i]);
    const ng::RowRead one = ng::row_read(v, 3, t);
    CHECK(one.count == 3 && one.offset == 0 && one.bytes == 2 * ng::PAGE, "the rows 5, 24 and 30: %zu rows, %u bytes at %llu", one.count, one.bytes, (unsigned long long) one.offset);
    // every row lies whole in its read, reads are whole pages and bounded, and no row is left out
    std::vector<ng::RowUse> many;
    for (uint32_t r = 0; r < kRows; r += 1 + r % 7) many.push_back({r, (uint8_t) (r % 5)});
    ng::order_rows(many);
    size_t at = 0, reads = 0;
    for (; at < many.size(); ++reads) {
        const ng::RowRead x = ng::row_read(many, at, t);
        CHECK(x.first == at && x.count > 0 && x.offset % ng::PAGE == 0 && x.bytes % ng::PAGE == 0 && x.bytes <= ng::ROW_READ_MAX, "read %zu: %u bytes, %zu rows", reads, x.bytes, x.count);
        if (x.count == 0) return;
        for (size_t i = at; i < at + x.count; ++i) {
            const uint64_t a = kHeader + (uint64_t) many[i].row * kRowBytes;
            CHECK(a >= x.offset && a + kRowBytes <= x.offset + x.bytes, "row %u is not in its read", many[i].row);
        }
        at += x.count;
    }
    CHECK(at == many.size() && reads < many.size() / 8, "%zu rows in %zu reads", many.size(), reads);
}

void file(const std::string& dir) {
    const std::string p = dir + "/list";
    const ng::RowTable t{1000, kHeader, kRows, kRowBytes};
    const std::vector<ng::RowUse> v{{3, 1}, {199999, 255}, {17, 9}};
    std::vector<ng::RowUse> got;
    std::string why;
    CHECK(!ng::read_row_profile(p, t, got, why) && !why.empty(), "a missing file was read");
    CHECK(ng::write_row_profile(p, t, v, why), "write: %s", why.c_str());
    CHECK(!std::filesystem::exists(p + ".tmp"), "the temporary file stayed");
    CHECK(ng::read_row_profile(p, t, got, why) && got.size() == 3 && got[1].row == 199999 && got[1].uses == 255 && got[2].uses == 9, "read back: %s", why.c_str());
    ng::RowTable other = t;
    other.file_bytes = 1001;
    CHECK(!ng::read_row_profile(p, other, got, why) && got.empty(), "another table's list was taken");
    other = t;
    other.row_bytes = 90;
    CHECK(!ng::read_row_profile(p, other, got, why) && got.empty(), "the list of a table in another row format was taken");
    std::ifstream in(p, std::ios::binary);
    const std::string whole((std::istreambuf_iterator<char>(in)), {});
    in.close();
    const auto put = [&](const std::string& s) { std::ofstream(p, std::ios::binary | std::ios::trunc) << s; };
    std::string s = whole;
    s[s.size() - 6] ^= 1;
    put(s);
    CHECK(!ng::read_row_profile(p, t, got, why) && got.empty(), "a changed list was taken");
    put(whole.substr(0, whole.size() - 1));
    CHECK(!ng::read_row_profile(p, t, got, why) && got.empty(), "a cut list was taken");
    put("");
    CHECK(!ng::read_row_profile(p, t, got, why), "an empty file was taken");
    CHECK(!ng::write_row_profile(dir + "/no/such/list", t, v, why) && !why.empty(), "a write into no folder went well");
}

void restart(const std::string& dir) {
    const std::string table = dir + "/table", list = dir + "/rows";
    {
        std::ofstream f(table, std::ios::binary);
        std::vector<uint8_t> r(kRowBytes);
        f.write(std::string(kHeader, 'x').c_str(), kHeader);
        for (uint32_t i = 0; i < kRows; ++i) { expected_row(i, r.data()); f.write((const char*) r.data(), kRowBytes); }
    }
    std::string err;
    std::vector<uint32_t> old;
    for (uint32_t i = 0; i < 5000; ++i) old.push_back(i * 37 % kRows);
    const auto open = [&](ng::PleReader& r, uint64_t rows) { CHECK(r.open(table, kHeader, kRows, 64, rows, err, kRowBytes), "open: %s", err.c_str()); };
    uint64_t held = 0;
    {
        ng::PleReader r;
        open(r, 65536);
        CHECK(r.save_rows(list, err) && !std::filesystem::exists(list), "a cache without rows was written");
        ask(r, old, "the first run");
        ask(r, {old[7]}, "one of them again");
        held = r.cache_size();
        CHECK(r.save_rows(list, err), "save: %s", err.c_str());
        const auto when = std::filesystem::last_write_time(list);
        CHECK(r.save_rows(list, err) && std::filesystem::last_write_time(list) == when, "written again with nothing asked for since");
    }
    std::vector<ng::RowUse> v;
    uint64_t bytes = 0;
    (void) basalt::platform::file_size(table, bytes);
    CHECK(ng::read_row_profile(list, {bytes, kHeader, kRows, kRowBytes}, v, err) && v.size() == held, "the list: %s", err.c_str());
    for (const auto& x : v) CHECK(x.uses == (x.row == old[7] ? 2 : 1), "row %u was asked for %d times", x.row, x.uses);
    {   // they come back, with their bytes, and are served without a read
        ng::PleReader r;
        open(r, 65536);
        r.fill_rows(list, nullptr);
        CHECK(comes_to(r, held, 5000), "%llu of %llu rows came back", (unsigned long long) r.cache_size(), (unsigned long long) held);
        ask(r, old, "after the restart");
        CHECK(r.counts().ssd == 0, "%llu rows were read again", (unsigned long long) r.counts().ssd);
    }
    {   // replies and the owner's word go first; a save meanwhile keeps the rows still to come; a reset ends it
        ng::PleReader r;
        open(r, 65536);
        std::atomic<bool> busy{true};
        basalt::platform::urgent_readers.fetch_add(1);
        r.fill_rows(list, [&] { return busy.load(); });
        CHECK(!comes_to(r, held, 100) && r.cache_size() == 0, "rows came while a reply's were read");
        basalt::platform::urgent_readers.fetch_sub(1);
        CHECK(!comes_to(r, held, 100) && r.cache_size() == 0, "rows came while the copies were read");
        busy = false;
        for (int i = 0; i < 10; ++i) {
            ask(r, {1, 2, old[9]}, "beside it");   // old[9] is one of those to come: not twice in the list
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        CHECK(r.cache_size() == 3, "%llu rows came while a reply ran", (unsigned long long) r.cache_size() - 3);
        CHECK(r.save_rows(list + ".new", err) && ng::read_row_profile(list + ".new", {bytes, kHeader, kRows, kRowBytes}, v, err), "saved in between: %s", err.c_str());
        CHECK(v.size() == held + 3 - std::count_if(old.begin(), old.end(), [](uint32_t x) { return x == 1 || x == 2; }) - 1, "%zu rows were saved of %llu to come and 3 held", v.size(), (unsigned long long) held);
        busy = true;
        r.drop_rows();
        busy = false;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        CHECK(r.cache_size() == 0, "%llu rows came back after a reset", (unsigned long long) r.cache_size());
        ask(r, {1, 2, 3}, "after the reset");
        CHECK(r.save_rows(list + ".new", err) && std::filesystem::exists(list + ".new"), "nothing is saved after a reset");
    }
    {   // rows of new requests stay: a full cache takes none of the old
        ng::PleReader r;
        open(r, 64);
        std::vector<uint32_t> now;
        for (uint32_t i = 0; i < 2000; ++i) now.push_back(100000 + i);
        ask(r, now, "new rows");
        CHECK(r.cache_size() == r.cache_capacity(), "the cache is not full");
        std::vector<uint32_t> kept;
        CHECK(r.save_rows(list + ".new", err) && ng::read_row_profile(list + ".new", {bytes, kHeader, kRows, kRowBytes}, v, err), "the new rows: %s", err.c_str());
        for (const auto& x : v) kept.push_back(x.row);
        r.fill_rows(list, nullptr);
        std::this_thread::sleep_for(std::chrono::milliseconds(2500));   // (a reply counts as running for 2 s)
        r.end_fill();
        const uint64_t before = r.counts().ssd;
        ask(r, kept, "the new rows again");
        CHECK(r.counts().ssd == before, "%llu new rows were thrown out", (unsigned long long) (r.counts().ssd - before));
    }
    {   // closing in the middle, and a file that is none
        ng::PleReader r;
        open(r, 65536);
        r.fill_rows(list, [] { return true; });
        r.close();
        open(r, 65536);
        r.fill_rows(table, nullptr);
        r.end_fill();
        CHECK(r.cache_size() == 0, "rows came from a file that is no list");
        ask(r, old, "after it");
    }
}

}  // namespace

int main() {
    const std::string dir = (std::filesystem::temp_directory_path() / ("row_profile_test_" + std::to_string((long long) basalt::platform::now_us()))).string();
    std::filesystem::create_directories(dir);
    order();
    file(dir);
    restart(dir);
    std::filesystem::remove_all(dir);
    if (g_fail == 0) std::puts("row_profile_test: OK");
    return g_fail != 0;
}

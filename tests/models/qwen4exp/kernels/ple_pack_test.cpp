// tests/models/qwen4exp/kernels/ple_pack_test.cpp - knowledge packs over a small synthetic Q8_0 table (host, no model): the file's
// checks, the rule, the packs of a set over a gather, the `packs=` key and its tag.
#include "basalt/platform/sha256.hpp"
#include "basalt/model/lora_weights.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/kernels/ple_pack.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

namespace k = basalt::kernels;
namespace m = basalt::model;

constexpr uint32_t kRows = 40960;
constexpr size_t kRow = k::PLE_ROW_BYTES_Q8_0;
int failures = 0;

void check(bool ok, const std::string& what, const std::string& got = "") {
    std::printf("ple_pack %-72s %s\n", what.c_str(), ok ? "ok" : "FAILED");
    if (!ok && !got.empty()) std::printf("  got: %s\n", got.c_str());
    failures += !ok;
}

template <typename T>
void put(std::string& b, T v) { b.append((const char*) &v, sizeof v); }

std::string random_row(uint32_t seed) {
    std::mt19937 rng(seed);
    std::string r;
    for (int b = 0; b < 5; ++b) {
        put<uint16_t>(r, (uint16_t) (0x1400 + rng() % 0x0C00));   // scales of about 0.001 to 0.02
        for (int i = 0; i < 32; ++i) put<int8_t>(r, (int8_t) ((int) (rng() % 255) - 127));
    }
    return r;
}

std::string write_table(const std::filesystem::path& dir) {
    std::string b;
    put<uint32_t>(b, 0x46554747u);
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 1);
    put<uint64_t>(b, 0);
    const std::string name = "per_layer_token_embd.weight";
    put<uint64_t>(b, name.size());
    b += name;
    put<uint32_t>(b, 2);
    put<uint64_t>(b, k::PLE_HEAD_DIM);
    put<uint64_t>(b, kRows);
    put<uint32_t>(b, 8);
    put<uint64_t>(b, 0);
    b.resize((b.size() + 31) / 32 * 32);
    for (uint32_t r = 0; r < kRows; ++r) b += random_row(r);
    const std::string path = (dir / "table.gguf").string();
    std::ofstream(path, std::ios::binary).write(b.data(), (std::streamsize) b.size());
    return path;
}

using Rows = std::map<uint32_t, std::string>;

struct File {
    std::string path;
    uint64_t digest = 0;
};

File write_pack(const std::filesystem::path& dir, const std::string& name, const Rows& rows, uint64_t width = 160, uint16_t version = 1,
                const std::string& tail = "") {
    std::string records;
    for (const auto& [id, r] : rows) {
        put<uint64_t>(records, id);
        records += r;
    }
    const std::string manifest = "{\"format\":\"ple-overlay-v1\"}";
    std::string b = "PLEOVLY1";
    put<uint16_t>(b, version);
    put<uint16_t>(b, 0);
    put<uint32_t>(b, 8);
    put<uint64_t>(b, width);
    put<uint64_t>(b, kRow);
    put<uint64_t>(b, rows.size());
    put<uint64_t>(b, manifest.size());
    put<uint64_t>(b, 0);
    b += "per_layer_token_embd.weight";
    b.resize(128);
    b += manifest + records + tail;
    File f{(dir / name).string()};
    std::ofstream(f.path, std::ios::binary).write(b.data(), (std::streamsize) b.size());
    m::ple_digest_parse(basalt::platform::sha256_hex(records).substr(0, 16), f.digest);
    return f;
}

std::string bytes_of(const k::PlePackSet& s, uint32_t row) {
    const uint8_t* const p = s.find(row);
    return p == nullptr ? std::string() : std::string((const char*) p, kRow);
}

// the rule by hand, from the decoded rows; the encoder's own error is at most half a step of the block's scale
bool near_rule(const k::PleTable& t, uint32_t row, const std::string& got, const std::vector<std::pair<std::string, float>>& from) {
    float base[160], v[160], g[160], want[160];
    t.read_row(row, base);
    std::copy(base, base + 160, want);
    for (const auto& [bytes, w] : from) {
        t.decode_row(row, (const uint8_t*) bytes.data(), v);
        for (int i = 0; i < 160; ++i) want[i] += w * (v[i] - base[i]);
    }
    t.decode_row(row, (const uint8_t*) got.data(), g);
    for (int b = 0; b < 5; ++b) {
        float top = 0;
        for (int i = 0; i < 32; ++i) top = std::max(top, std::fabs(want[b * 32 + i]));
        for (int i = 0; i < 32; ++i)
            if (std::fabs(g[b * 32 + i] - want[b * 32 + i]) > top / 127 * 0.57f) return false;   // (half a step, and the scale's f16 rounding)
    }
    return true;
}

void files(const std::filesystem::path& dir, const k::PleTable& t) {
    const Rows rows{{3, random_row(90001)}, {700, random_row(90002)}};
    std::string e;
    const auto refused = [&](const File& f, const char* why, const char* what) {
        e.clear();
        const auto p = k::PlePack::load(f.path, f.digest, t, e);
        check(p == nullptr && e.find(why) != std::string::npos, what, e);
    };
    const File good = write_pack(dir, "good", rows);
    const auto p = k::PlePack::load(good.path, good.digest, t, e);
    check(p != nullptr && p->rows() == 2 && p->row_id(1) == 700 && std::memcmp(p->row(1), rows.at(700).data(), kRow) == 0, "a good file loads", e);
    refused(write_pack(dir, "narrow", rows, 128), "made for another table", "a pack of a 128-wide table is refused");
    refused(write_pack(dir, "version", rows, 160, 2), "version", "another version is refused");
    refused(write_pack(dir, "long", rows, 160, 1, "x"), "size", "bytes after the last record are refused");
    refused(write_pack(dir, "outside", {{kRows, random_row(1)}}), "outside", "a row outside the table is refused");
    std::string inf = random_row(5);
    inf[34 + 1] = 0x7C;
    refused(write_pack(dir, "inf", {{4, inf}}), "not finite", "a scale that is not finite is refused");
    File other = good;
    other.digest ^= 1;
    refused(other, "digest", "rows that are not the digest's are refused");
    std::string cut;
    {
        std::ifstream in(good.path, std::ios::binary);
        cut.assign(std::istreambuf_iterator<char>(in), {});
    }
    std::string swapped = cut;
    std::swap_ranges(swapped.end() - 178, swapped.end(), swapped.end() - 356);
    File f{(dir / "swapped").string(), good.digest};
    std::ofstream(f.path, std::ios::binary).write(swapped.data(), (std::streamsize) swapped.size());
    refused(f, "ascend", "ids that do not ascend are refused");
    f.path = (dir / "cut").string();
    std::ofstream(f.path, std::ios::binary).write(cut.data(), (std::streamsize) cut.size() - 1);
    refused(f, "size", "a cut file is refused");
}

void sets(const std::filesystem::path& dir, k::PleTable& t) {
    Rows a, b;
    for (uint32_t i = 0; i < 3000; ++i) a[i * 7 + 1] = random_row(100000 + i);
    for (uint32_t i = 0; i < 3000; ++i) b[i * 11 + 1] = random_row(200000 + i);
    std::string e;
    const File fa = write_pack(dir, "a", a), fb = write_pack(dir, "b", b);
    const auto pa = k::PlePack::load(fa.path, fa.digest, t, e), pb = k::PlePack::load(fb.path, fb.digest, t, e);
    const auto one = k::PlePackSet::make({pa}, {1.0f}, t, e);
    check(one != nullptr && one->rows() == a.size() && one->mixed() == 0, "one pack at 1.0 mixes nothing", e);
    bool same = true;
    for (const auto& [id, r] : a) same = same && bytes_of(*one, id) == r;
    for (uint32_t r = 0; r < kRows; ++r) same = same && (a.count(r) != 0) == (one->find(r) != nullptr);
    check(same, "its rows are the stored bytes, and no other row is touched");

    const auto both = k::PlePackSet::make({pa, pb}, {1.0f, 0.75f}, t, e);
    size_t shared = 0;
    bool right = true;
    for (uint32_t r = 0; r < kRows; ++r) {
        const auto ia = a.find(r), ib = b.find(r);
        const std::string got = bytes_of(*both, r);
        if (ia == a.end() && ib == b.end()) { right = right && got.empty(); continue; }
        std::vector<std::pair<std::string, float>> from;
        if (ia != a.end()) from.push_back({ia->second, 1.0f});
        if (ib != b.end()) from.push_back({ib->second, 0.75f});
        shared += from.size() == 2;
        if (ib == b.end()) right = right && got == ia->second;
        else right = right && near_rule(t, r, got, from);
    }
    check(right && shared > 100 && both->mixed() == b.size(), "two packs: stock + sum(strength x difference), 1.0 alone as stored",
          std::to_string(shared) + " shared, " + std::to_string(both->mixed()) + " mixed");
    const auto again = k::PlePackSet::make({pa, pb}, {1.0f, 0.75f}, t, e);
    same = true;
    for (uint32_t r = 0; r < kRows; ++r) same = same && bytes_of(*both, r) == bytes_of(*again, r);
    check(same, "the same set twice is the same bytes");

    // over a gather: every row the stock's or the set's, whichever way it was read
    std::mt19937 rng(3);
    std::vector<uint32_t> rows(200 * k::PLE_N_HEADS);
    for (uint32_t& r : rows) r = rng() % kRows;
    std::vector<float> stock(rows.size() * 160), out(rows.size() * 160);
    check(t.gather_rows(rows.data(), 200, stock.data(), e) && t.gather_batch(rows.data(), 200, out.data(), e) && out == stock, "a gather without packs", e);
    const uint64_t read0 = pa->read, used0 = pa->used;
    both->apply(t, rows.data(), rows.size(), out.data());
    same = true;
    uint64_t hits = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        float want[160];
        const std::string r = bytes_of(*both, rows[i]);
        if (r.empty()) std::copy_n(stock.data() + i * 160, 160, want);
        else t.decode_row(rows[i], (const uint8_t*) r.data(), want);
        same = same && std::memcmp(want, out.data() + i * 160, sizeof want) == 0;
        hits += a.count(rows[i]);
    }
    check(same, "a gather with packs: the set's rows, the stock's elsewhere");
    check(pa->read - read0 == rows.size() && pa->used - used0 == hits && hits > 0, "the hit counters count rows read and rows used");
}

void key() {
    std::vector<m::PlePackUse> u, v;
    std::string e;
    const std::string a = "00000000000000aa", b = "00000000000000bb";
    check(m::ple_packs_parse(b + ":0.5," + a + ":1", u, e) && u.size() == 2 && u[0].digest == 0xaa && u[1].strength == 0.5f, "packs= parses, in digest order", e);
    for (const char* bad : {"", "xyz:1", "00000000000000AA:1", "00000000000000aa", "00000000000000aa:", "00000000000000aa:0", "00000000000000aa:2.1",
                            "00000000000000aa:nan", "00000000000000aa:-1", "00000000000000aa:1,", "00000000000000aa:1,00000000000000aa:1"})
        check(!m::ple_packs_parse(bad, v, e), std::string("packs=") + bad + " is refused");
    std::string many;
    for (int i = 0; i < 17; ++i) { char d[24]; std::snprintf(d, sizeof d, "%s%016x:1", i ? "," : "", i + 1); many += d; }
    check(!m::ple_packs_parse(many, v, e), "17 packs are refused");
    const auto tag = [&](const std::string& s, uint32_t w = 0) { m::ple_packs_parse(s, v, e); return m::ple_pack_tag(w, v); };
    check(m::ple_pack_tag(0, {}) == 0 && m::ple_pack_tag(77, {}) == 77, "no packs: the tag stays as it was");
    const uint32_t t = tag(a + ":1," + b + ":1");
    check(t != 0 && t == tag(b + ":1.0," + a + ":1"), "the order of the list does not change the tag");
    check(t != tag(a + ":1") && t != tag(a + ":1," + b + ":1.05") && t != tag(a + ":1," + b + ":1", 77) && tag(a + ":1") != tag(b + ":1"),
          "a pack, a strength or the adapter weights change it");
}

}  // namespace

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("ple_pack_test." + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    const std::string path = write_table(dir);
    std::string first;
    for (const k::PleIo mode : {k::PleIo::Mmap, k::PleIo::Direct}) {
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = mode;
        std::string e;
        if (!t.open(path, e, io)) { std::printf("open: %s\n", e.c_str()); return 1; }
        std::printf("-- %s\n", mode == k::PleIo::Direct ? "direct" : "mapped");
        files(dir, t);
        sets(dir, t);
        k::PleConsts c{};
        const std::string id = k::ple_table_identity(t, c, e);
        check(id.rfind("{\"rows\":40960,\"width\":160,\"type\":\"Q8_0\",", 0) == 0 && (first.empty() || id == first), "the table's identity", id + e);
        first = id;
    }
    key();
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::printf("ple_pack_test: %d failed\n", failures);
    return failures != 0;
}

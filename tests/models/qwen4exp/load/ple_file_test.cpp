// --ple-pack on small GGUF files: a table of another row format is read in place of the model's own, one that does not fit is refused, and so is
// a table whose space was freed. MODEL PACK [ROWS]: the same with two real packs, read only (ROWS seeded rows against the pack's own bytes).
#include "../../../core/gguf_fixture.hpp"
#include "models/qwen4exp/load/ple_file.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/options.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

namespace {
namespace q = basalt::models::qwen4exp;
namespace k = basalt::kernels;
int fails = 0;
void check(bool ok, const std::string& what) { std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str()); fails += !ok; }

constexpr uint64_t kRows = 4096;
constexpr uint32_t kIq4Nl = 20, kQ8 = 8;

struct Made {
    uint64_t width = 160, rows = kRows;
    uint32_t type = kQ8;
    std::vector<uint64_t> mult{23, 20, 8}, vocab, offset;
    uint32_t eos = 248044, image = 248056;
    Made() { for (uint64_t h = 0; h < 16; ++h) { vocab.push_back(251 + h); offset.push_back(h * 256); } }
};

fixture::Written write(const std::string& path, const Made& m) {
    return fixture::write(path, {fixture::u32arr("qwen4exp.ple.layer_multipliers", m.mult), fixture::u32arr("qwen4exp.ple.head_vocab_sizes", m.vocab),
                                 fixture::u32arr("qwen4exp.ple.head_offsets", m.offset), fixture::u32("qwen4exp.ple.eos_token_id", m.eos),
                                 fixture::u32("qwen4exp.ple.image_token_id", m.image)},
                          {{"token_embd.weight", {32, 4}, 0, 3}, {"per_layer_token_embd.weight", {m.width, m.rows}, m.type, 7}});
}

void small(const std::string& dir) {
    const std::string own = dir + "/own.gguf", other = dir + "/other.gguf";
    Made iq4;
    iq4.type = kIq4Nl;
    write(own, iq4);
    const fixture::Written w = write(other, Made());
    const auto misfit = [&] { return q::ple_table_misfit(basalt::GgufFile(own), basalt::GgufFile(other)); };
    check(misfit().empty(), "an IQ4_NL model takes a Q8_0 table: " + misfit());

    // the rows are the other file's, in both ways of reading, and the sizes the start plans with too
    q::Options o;
    o.model = own;
    check(o.ple_file() == own && k::PleTable::table_bytes(o.ple_file()) == kRows * 90, "without --ple-pack: the model's own");
    o.ple_pack = other;
    check(k::PleTable::table_bytes(o.ple_file()) == kRows * 170, "the table's size is the other's");
    std::ifstream f(other, std::ios::binary);
    const std::string bytes((std::istreambuf_iterator<char>(f)), {});
    for (const k::PleIo mode : {k::PleIo::Direct, k::PleIo::Mmap}) {
        k::PleTable t;
        k::PleIoOptions io;
        io.mode = mode;
        std::string e;
        if (!t.open(o.ple_file(), e, io)) { check(false, "open: " + e); continue; }
        std::vector<uint32_t> ids;
        for (uint32_t i = 0; i < 512; ++i) ids.push_back(i * 2654435761u % kRows);
        std::vector<uint8_t> got(ids.size() * 170);
        bool same = t.row_bytes() == 170 && t.raw_rows(ids.data(), ids.size(), got.data(), e);
        for (size_t i = 0; same && i < ids.size(); ++i) same = std::memcmp(&got[i * 170], bytes.data() + w.data_start + w.offsets[1] + ids[i] * 170ull, 170) == 0;
        check(same && std::string(t.format()) == "Q8_0", std::string("512 rows are the other table's, ") + (mode == k::PleIo::Direct ? "direct" : "mapped"));
    }

    const auto refused = [&](const char* why, const std::function<void(Made&)>& change) {
        Made m;
        change(m);
        write(other, m);
        check(misfit().find(why) != std::string::npos, std::string("refused, ") + why + ": " + misfit());
    };
    refused("160 x 4080", [](Made& m) { m.rows = 4080; });
    refused("128 x 4096", [](Made& m) { m.width = 128; });
    refused("layer_multipliers", [](Made& m) { m.mult[2] = 9; });
    refused("head_vocab_sizes", [](Made& m) { m.vocab[15] -= 1; });
    refused("head_offsets", [](Made& m) { m.offset[3] += 1; });
    refused("eos_token_id", [](Made& m) { m.eos = 1; });
    refused("image_token_id", [](Made& m) { m.image = 1; });
    fixture::write(other, {}, {{"token_embd.weight", {32, 4}, 0, 3}});
    check(misfit() == "the pack has no n-gram table", "refused, a pack without a table: " + misfit());
    std::string e;
    const bool taken = q::take_ple_pack(own, dir + "/none.basalt", e);
    check(!taken && !e.empty(), "refused, no such file: " + e);

    // a freed table: whole, the first tenth only, and one row that is zeros by itself
    const fixture::Written mine = write(own, iq4);
    const auto zero = [&](uint64_t rows) {
        write(own, iq4);
        std::fstream s(own, std::ios::binary | std::ios::in | std::ios::out);
        s.seekp((std::streamoff) (mine.data_start + mine.offsets[1]));
        s << std::string(rows * 90, '\0');
    };
    for (const k::PleIo mode : {k::PleIo::Direct, k::PleIo::Mmap})
        for (const uint64_t rows : {kRows, kRows / 10, uint64_t(1)}) {
            zero(rows);
            k::PleTable t;
            k::PleIoOptions io;
            io.mode = mode;
            e.clear();
            const bool open = t.open(own, e, io);
            check(rows == 1 ? open : !open && !t.is_open() && e.find("--ple-pack") != std::string::npos, std::to_string(rows) + " rows of zeros: " + (open ? "opened" : e));
        }
}

// Two real packs: what a start with --ple-pack reads, against bytes read from the file by hand.
int real(const std::string& model, const std::string& pack, uint32_t n) {
    basalt::core::ModelFile own, other;
    std::string e;
    if (!own.open(model, e) || !own.load_meta(e) || !own.register_gguf_view(e)) { std::printf("%s\n", e.c_str()); return 2; }
    const auto t0 = std::chrono::steady_clock::now();
    if (!q::take_ple_pack(model, pack, e)) { std::printf("refused: %s\n", e.c_str()); return 1; }
    q::Options o;
    o.model = model;
    o.ple_pack = pack;
    k::PleTable t;
    if (!t.open(o.ple_file(), e)) { std::printf("refused: %s\n", e.c_str()); return 1; }
    std::printf("taken and opened in %.0f ms: %s, %llu rows of %u bytes\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), t.format(),
                (unsigned long long) t.rows(), t.row_bytes());
    const basalt::GgufFile g(pack), mine(model);
    const basalt::TensorInfo &table = *g.find("per_layer_token_embd.weight"), &old = *mine.find("per_layer_token_embd.weight");
    std::mt19937_64 rng(65);
    std::vector<uint32_t> ids((n + 15) / 16 * 16);
    for (uint32_t& id : ids) id = (uint32_t) (rng() % t.rows());
    ids.front() = 0;
    ids.back() = (uint32_t) t.rows() - 1;
    const size_t rb = t.row_bytes(), hd = (size_t) t.head_dim();
    std::vector<uint8_t> raw(ids.size() * rb), want(rb);
    std::vector<float> rows(ids.size() * hd), one(hd);
    if (!t.raw_rows(ids.data(), ids.size(), raw.data(), e) || !t.gather_rows(ids.data(), ids.size() / 16, rows.data(), e)) { std::printf("%s\n", e.c_str()); return 1; }
    std::ifstream f(pack, std::ios::binary);
    size_t bad = 0, unlike = 0, zeros = 0;
    double least = 1;
    for (size_t i = 0; i < ids.size(); ++i) {
        f.seekg((std::streamoff) (g.data_start() + table.offset + ids[i] * (uint64_t) rb));
        f.read((char*) want.data(), (std::streamsize) rb);
        t.decode_row(ids[i], want.data(), one.data());
        bad += !f || std::memcmp(want.data(), &raw[i * rb], rb) != 0 || std::memcmp(one.data(), &rows[i * hd], hd * sizeof(float)) != 0;
        if (std::strcmp(old.type_name(), "IQ4_NL") == 0) {   // the same table in the model's own format: nearly the same direction
            k::iq4nl_dequant_row(mine.tensor_data(old) + ids[i] * (uint64_t) 90, one.data());
            double ab = 0, aa = 0, bb = 0;
            for (size_t j = 0; j < hd; ++j) { const double a = one[j], b = rows[i * hd + j]; ab += a * b; aa += a * a; bb += b * b; }
            if (aa == 0 && bb == 0) { ++zeros; continue; }   // the padding behind the last head
            least = std::min(least, ab / std::sqrt(aa * bb));
            unlike += !(ab > 0.98 * std::sqrt(aa * bb));
        }
    }
    std::printf("%zu rows: %zu differ from the pack's own bytes; %zu lie far from the model's own row (least cosine %.4f, %zu zeros in both)\n", ids.size(), bad, unlike, least, zeros);
    return bad != 0 || unlike != 0;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 2) return real(argv[1], argv[2], argc > 3 ? (uint32_t) std::atoi(argv[3]) : 20000);
    const std::string dir = (std::filesystem::temp_directory_path() / ("ple_file_test." + std::to_string(::getpid()))).string();
    std::filesystem::create_directory(dir);
    small(dir);
    std::filesystem::remove_all(dir);
    std::printf("%d failures\n", fails);
    return fails != 0;
}

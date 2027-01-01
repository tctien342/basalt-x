// Layers that use another layer's experts (ExpertLayout::row) on a made pack whose blobs all differ, so a lookup by the layer itself is
// seen: the file and the RAM copy answer with the row's bytes, rankings and counts fold onto the rows, and a layer shares only when a
// comparison of this very pack said so.
#include "models/qwen4exp/load/repeats.hpp"
#include "models/qwen4exp/serve/tier_rank.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/ggml/ggml.h"
#include "../../../core/model_file_fixture.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numeric>

using namespace basalt;
using namespace basalt::models::qwen4exp;
namespace cpu = basalt::kernels::cpu;

namespace {
int fails = 0;
void check(bool ok, const char* what) { if (!ok) { ++fails; std::printf("FAIL %s\n", what); } }
constexpr int64_t L = 5, E = 4;
const std::vector<int32_t> kRows{0, 1, 1, 1, 4};

uint64_t lay_out(int odd_layer = -1) {   // `odd_layer` has another format
    cpu::NativeFmt a, b;
    std::string err, text;
    cpu::native_fmt(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, 2560, 640, a, err);
    cpu::native_fmt(GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, 2560, 640, b, err);
    uint64_t at = 0;
    for (int64_t l = 0; l < L; ++l) {
        const bool odd = l == odd_layer;
        const uint64_t n = odd ? b.bytes : a.bytes;
        text += std::to_string(l) + ' ' + std::to_string(odd ? GGML_TYPE_IQ4_NL : GGML_TYPE_IQ3_XXS) + ' ' + std::to_string(GGML_TYPE_IQ4_NL) + ' ' + std::to_string(at) + ' ' + std::to_string(n) + '\n';
        at += n * E;
    }
    if (!cpu::expert_layout_load_text(text, L, E, err, 2560, 640)) check(false, err.c_str());
    return a.bytes;
}

// a pack of the experts, each blob filled by `value(layer, expert)`, with a hash in its table (the reader does not check it)
template <class F> std::string pack(const std::filesystem::path& p, uint64_t blob, F value, char hash = 7) {
    std::string data;
    for (int64_t l = 0; l < L; ++l) for (int64_t e = 0; e < E; ++e) data.append((size_t) blob, (char) value(l, e));
    const std::string out = core::fixture::write_model(p, {{"experts", data}});
    std::fstream f(out, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp((std::streamoff) (sizeof(core::FileHeader) + offsetof(core::SectionEntry, sha256)));
    const std::string h(32, hash);
    f.write(h.data(), 32);
    return out;
}
int own(int64_t l, int64_t e) { return (int) (l * 16 + e + 1); }                              // every blob another
int repeated(int64_t l, int64_t e) { return own(kRows[(size_t) l], e); }
}  // namespace

int main() {
    const core::fixture::TempDir dir;
    const uint64_t blob = lay_out();
    const auto& lay = cpu::expert_layout();
    core::ModelGeometry g;
    g.n_layers = L; g.n_expert = E;
    check(repeated_rows(g, lay).empty(), "a model without runs has no rows to share");
    for (int64_t l = 0; l < L; ++l) check(!lay.shared() && lay.row(l) == l, "a layer's row is its own");
    g.run_first = 1; g.run_len = 1; g.runs_made = 3;
    check(repeated_rows(g, lay) == kRows, "the rows of a layer that stands three times");
    lay_out(3);
    check(repeated_rows(g, cpu::expert_layout()).empty(), "a repeated layer of another format: none shared");
    lay_out();

    // ---- who may share
    const std::string file = (dir.path / "learned.prof.repeats").string();
    std::atomic<bool> stop{false};
    std::string err;
    core::ModelFile same, differ, other;
    const std::string path = pack(dir.path / "same.basalt", blob, repeated);
    check(same.open(path, err), err.c_str());
    check(differ.open(pack(dir.path / "differ.basalt", blob, [&](int64_t l, int64_t e) { return repeated(l, e) + (l == 3 && e == 3); }), err), err.c_str());
    check(other.open(pack(dir.path / "other.basalt", blob, repeated, 8), err), err.c_str());
    const auto shares = [&](const core::ModelFile& p, const std::string& f) {
        cpu::expert_layout_share({});
        share_repeats(p, g, f);
        const bool yes = cpu::expert_layout().shared();
        cpu::expert_layout_share({});
        return yes;
    };
    const auto note = [&](const std::string& s) { std::ofstream(file, std::ios::trunc) << s; };
    check(compare_repeats(same, kRows, stop) == SameExperts::Yes, "the same bytes");
    check(compare_repeats(differ, kRows, stop) == SameExperts::No, "one expert differs");
    int asked = 0;
    check(compare_repeats(same, kRows, stop, [&] { return ++asked <= 3; }) == SameExperts::Yes && asked > 3, "it waits while a reply runs, then reads on");
    check(compare_repeats(same, kRows, stop, [&] { stop = true; return true; }) == SameExperts::Unknown, "its end does not wait for the reply");
    stop = true;
    check(compare_repeats(same, kRows, stop) == SameExperts::Unknown, "a comparison that was stopped says nothing");
    check(!shares(same, file) && !shares(same, ""), "no file: not shared");
    check(write_repeats(file, same, kRows, true) && shares(same, file), "a file that says the same: shared");
    std::string good;
    { std::ifstream in(file); std::getline(in, good); }
    check(!shares(other, file), "another hash: not shared");
    check(!shares(differ, file), "another pack: not shared");
    for (const std::string& bad : {std::string(), std::string("same"), good.substr(0, good.size() - 1), good + " ", good.substr(0, good.size() - 5) + " differ", std::string(200, '\0')}) {
        note(bad);
        check(!shares(same, file), "a damaged file: not shared");
    }
    note(good + "\n");
    check(shares(same, file), "the whole file again: shared");
    core::ModelGeometry less = g;
    less.runs_made = 2;
    share_repeats(same, less, file);
    check(!cpu::expert_layout().shared(), "other rows than those compared: not shared");
    std::filesystem::last_write_time(path, std::filesystem::last_write_time(path) + std::chrono::seconds(2));
    check(!shares(same, file), "the pack was written since: not shared");
    check(write_repeats(file, differ, kRows, false) && !shares(differ, file), "a file that says they differ: not shared");

    // ---- where the bytes come from: every blob of this file is another, so the layer's own would show
    core::ModelFile apart;
    check(apart.open(pack(dir.path / "apart.basalt", blob, own), err), err.c_str());
    for (const bool shared : {false, true}) {
        cpu::expert_layout_share(shared ? kRows : std::vector<int32_t>{});
        const auto row = [&](int64_t l) { return shared ? (int64_t) kRows[(size_t) l] : l; };
        core::FileExpertSource src;
        if (!src.open(apart.range("experts"), L, E, err)) { check(false, err.c_str()); break; }
        const auto reads_rows = [&](const char* what) {
            for (int64_t l = 0; l < L; ++l) for (int64_t e = 0; e < E; ++e) {
                const uint8_t* b = src.blob(l, e);
                check(b != nullptr && b[0] == own(row(l), e) && b[blob - 1] == own(row(l), e) && b == src.blob(row(l), e), what);
            }
        };
        reads_rows("the file's blob is the row's");
        for (int64_t l = 0; l < L; ++l) {
            int fd = -1, fd2 = -1;
            uint64_t a = 0, b = 1;
            check(src.file_extent(l, 2, fd, a) && src.file_extent(row(l), 2, fd2, b) && a == b && fd == fd2, "the file's range is the row's");
        }
        int cards = 0;
        if (cudaGetDeviceCount(&cards) != cudaSuccess || cards == 0) { std::puts("the RAM copy is not tested: it is planned around a card's cache, and there is no card"); continue; }
        core::ExpertCache one;   // (holds nothing)
        if (!one.open(1, L, E, (int64_t) blob, err) || !src.pin_cache_complement(one, err, false)) { check(false, err.c_str()); break; }
        reads_rows("the RAM copy's blob is the row's");
        int64_t places = 0;
        for (int64_t l = 0; l < L; ++l) for (int64_t e = 0; e < E; ++e) places += src.has_resident(l, e);
        check(places == (shared ? 3 : 5) * E, "one place in RAM for the same bytes");
    }

    // ---- rankings and counts
    std::vector<std::pair<int32_t, int32_t>> all, ranked;
    for (int32_t k = 0; k < L * E; ++k) all.push_back({(int32_t) ((k * 7 % (L * E)) / E), (int32_t) ((k * 7 % (L * E)) % E)});   // a file of every pair, as an engine before this wrote it
    std::vector<int> n((size_t) (L * E));
    std::iota(n.begin(), n.end(), 1);
    cpu::expert_layout_share({});
    ranked = all;
    serve::rank_rows(ranked, L, E);
    check(ranked == all && serve::by_row(n, E) == n, "no rows shared: the ranking and the counts stay as they are");
    cpu::expert_layout_share(kRows);
    serve::rank_rows(ranked, L, E);
    std::vector<std::pair<int32_t, int32_t>> want;
    for (auto p : all) { p.first = kRows[(size_t) p.first]; if (std::find(want.begin(), want.end(), p) == want.end()) want.push_back(p); }
    check(ranked == want && ranked.size() == 3 * E, "each row's expert once, at its first place");
    const std::vector<int> sum = serve::by_row(n, E);
    check(std::accumulate(sum.begin(), sum.end(), 0) == std::accumulate(n.begin(), n.end(), 0) && sum[1 * E + 2] == n[1 * E + 2] + n[2 * E + 2] + n[3 * E + 2] &&
          sum[2 * E + 2] == 0 && sum[3 * E + 2] == 0 && sum[4 * E + 2] == n[4 * E + 2], "three layers' counts on one row");
    if (fails == 0) std::puts("expert_rows_test: OK");
    return fails != 0;
}

// find_runs on small GGUF files: a block that stands three times, none, a changed byte, two blocks.  With a pack's path: what it finds there.
#include "models/qwen4exp/load/repeats.hpp"
#include "models/qwen4exp/meta.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

namespace {
int fails = 0;
void check(bool ok, const char* what) { if (!ok) { ++fails; std::printf("FAIL %s\n", what); } }

template <class T> void put(std::string& s, T v) { s.append((const char*) &v, sizeof v); }
void text(std::string& s, const std::string& v) { put<uint64_t>(s, v.size()); s += v; }

// a GGUF whose layer l has two FP32 tensors of 64 values made from seed[l]; `odd`: the last byte of layer `odd` is changed
basalt::core::ModelGeometry runs(const std::vector<int>& seed, int odd = -1) {
    std::string h = "GGUF", data;
    put<uint32_t>(h, 3); put<uint64_t>(h, seed.size() * 2); put<uint64_t>(h, 0);
    for (size_t l = 0; l < seed.size(); ++l)
        for (const char* n : {"a.weight", "b.weight"}) {
            text(h, "blk." + std::to_string(l) + "." + n);
            put<uint32_t>(h, 1); put<uint64_t>(h, 64); put<uint32_t>(h, 0); put<uint64_t>(h, data.size());
            for (int i = 0; i < 64; ++i) put<float>(data, (float) (seed[l] * 1000 + i + (n[0] == 'b' ? 500 : 0)));
            if ((int) l == odd && n[0] == 'b') data.back() ^= 1;
        }
    h.resize((h.size() + 31) / 32 * 32);
    const std::string p = (std::filesystem::temp_directory_path() / ("repeats_test." + std::to_string(::getpid()) + ".gguf")).string();
    std::ofstream(p, std::ios::binary) << h << data;
    basalt::core::ModelGeometry g;
    g.n_layers = (int64_t) seed.size();
    { basalt::GgufFile f(p); basalt::models::qwen4exp::find_runs(f, g); }
    std::filesystem::remove(p);
    return g;
}
}  // namespace

int pack(const char* path) {
    basalt::core::ModelFile f;
    std::string err;
    if (!f.open(path, err, true) || !f.load_meta(err) || !f.register_gguf_view(err)) { std::printf("%s\n", err.c_str()); return 2; }
    basalt::GgufFile g(path);
    basalt::core::ModelGeometry m;
    if (const std::string no = basalt::models::qwen4exp::geometry_from_meta(g, m); !no.empty()) { std::printf("%s\n", no.c_str()); return 2; }
    basalt::models::qwen4exp::find_runs(g, m);
    std::printf("%lld layers; runs: first %lld, %lld layers, %d times\n", (long long) m.n_layers, (long long) m.run_first, (long long) m.run_len, m.runs_made);
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1) return pack(argv[1]);
    const auto g = runs({0, 1, 2, 3, 2, 3, 2, 3, 8});
    check(g.run_first == 2 && g.run_len == 2 && g.runs_made == 3, "two layers three times");
    check(g.run_of(1) == -1 && g.run_of(2) == 0 && g.run_of(5) == 1 && g.run_of(7) == 2 && g.run_of(8) == -1, "the run of a layer");
    check(runs({0, 1, 2, 3, 4}).runs_made == 0, "no repeats");
    check(runs({0, 1, 2, 3, 2, 3, 2, 3, 8}, 7).runs_made == 0, "one byte differs in the last run: not a whole block");
    check(runs({0, 1, 1, 2, 3, 3, 4}).runs_made == 0, "two blocks: as they stand");
    check(runs({1, 1, 1, 1, 1, 1}).runs_made == 0, "more runs than a row has gains for");
    check(basalt::core::ModelGeometry{}.run_of(20) == -1, "a model without runs");
    basalt::core::SessionState s;
    check(s.run_gain(0) == 1.0f && s.run_gain(2) == 1.0f && s.run_gain(-1) == 1.0f, "all runs: nothing changes");
    s.runs = 2;
    s.run_scale = 1.5f;
    check(s.run_gain(-1) == 1.0f && s.run_gain(1) == 1.5f && s.run_gain(2) == 0.0f, "two of three");
    basalt::core::SessionState t;
    t.take_request(s);
    check(t.runs == 2 && t.run_scale == 1.5f, "a view takes them");
    if (fails == 0) std::puts("repeats_test: OK");
    return fails != 0;
}

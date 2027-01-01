// find_runs on small GGUF files: a block that stands three times, none, a changed byte, two blocks.
// PACK [PROFILE]: what it finds there, and whether any expert's row, address or rank is another than without shared rows.
// PACK --compare FILE: compares the repeated layers' experts and writes what the start reads (repeats_file).
#include "models/qwen4exp/load/repeats.hpp"
#include "models/qwen4exp/meta.hpp"
#include "models/qwen4exp/serve/qfn_decision.hpp"
#include "models/qwen4exp/serve/tier_rank.hpp"
#include "basalt/core/expert_cache.hpp"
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

int pack(const char* path, const std::string& a, const std::string& file) {
    basalt::core::ModelFile f;
    std::string err;
    if (!f.open(path, err, true) || !f.load_meta(err) || !f.register_gguf_view(err)) { std::printf("%s\n", err.c_str()); return 2; }
    basalt::GgufFile g(path);
    basalt::core::ModelGeometry m;
    if (const std::string no = basalt::models::qwen4exp::geometry_from_meta(g, m); !no.empty()) { std::printf("%s\n", no.c_str()); return 2; }
    basalt::models::qwen4exp::find_runs(g, m);
    std::printf("%lld layers; runs: first %lld, %lld layers, %d times\n", (long long) m.n_layers, (long long) m.run_first, (long long) m.run_len, m.runs_made);
    namespace cpu = basalt::kernels::cpu;
    std::vector<uint8_t> text;
    if (!basalt::core::read_range(f.range("experts.layout"), text, err) || !cpu::expert_layout_load_text(std::string(text.begin(), text.end()), m.n_layers, m.n_expert, err, m.n_embd, m.n_ff)) {
        std::printf("%s\n", err.c_str());
        return 2;
    }
    const auto& lay = cpu::expert_layout();
    const std::vector<int32_t> rows = basalt::models::qwen4exp::repeated_rows(m, lay);
    if (a == "--compare") {
        const std::atomic<bool> stop{false};
        const auto same = basalt::models::qwen4exp::compare_repeats(f, rows, stop);
        const bool yes = same == basalt::models::qwen4exp::SameExperts::Yes;
        if (rows.empty() || same == basalt::models::qwen4exp::SameExperts::Unknown || !basalt::models::qwen4exp::write_repeats(file, f, rows, yes)) { std::puts("nothing written"); return 1; }
        basalt::models::qwen4exp::share_repeats(f, m, file);
        std::printf("the experts are %s; a start with %s shares: %s\n", yes ? "the same" : "not the same", file.c_str(), lay.shared() ? "yes" : "no");
        return yes ? 0 : 1;
    }
    std::vector<std::pair<int32_t, int32_t>> ranked;
    int64_t slots = 0;
    if (!a.empty() && !basalt::core::read_expert_profile(basalt::core::FileRange(a), m.n_layers, m.n_expert, ranked, slots, err)) { std::printf("%s\n", err.c_str()); return 2; }
    basalt::models::qwen4exp::share_repeats(f, m, file.empty() ? a : file);   // (a file that is no result: as with none)
    auto after = ranked;
    basalt::models::qwen4exp::serve::rank_rows(after, m.n_layers, m.n_expert);
    int64_t other = 0;
    for (int64_t l = 0; l < m.n_layers; ++l) other += lay.row(l) != l;
    std::printf("repeated rows: %s; layers with another's row: %lld of %lld; ranking of %zu experts: %s\n", rows.empty() ? "none" : "yes", (long long) other, (long long) m.n_layers,
                ranked.size(), after == ranked ? "unchanged" : ("now " + std::to_string(after.size())).c_str());
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1) return pack(argv[1], argc > 2 ? argv[2] : "", argc > 3 ? argv[3] : "");
    const auto g = runs({0, 1, 2, 3, 2, 3, 2, 3, 8});
    check(g.run_first == 2 && g.run_len == 2 && g.runs_made == 3, "two layers three times");
    check(g.run_of(1) == -1 && g.run_of(2) == 0 && g.run_of(5) == 1 && g.run_of(7) == 2 && g.run_of(8) == -1, "the run of a layer");
    check(runs({0, 1, 2, 3, 4}).runs_made == 0, "no repeats");
    check(runs({0, 1, 2, 3, 2, 3, 2, 3, 8}, 7).runs_made == 0, "one byte differs in the last run: not a whole block");
    check(runs({0, 1, 1, 2, 3, 3, 4}).runs_made == 0, "two blocks: as they stand");
    check(runs({1, 1, 1, 1, 1, 1}).runs_made == 0, "more runs than a row has gains for");
    check(basalt::core::ModelGeometry{}.run_of(20) == -1, "a model without runs");
    // the layers a window of fewer runs computes, as the recorder and the host's service of its rings each walk them
    for (int kept = 0; kept <= g.runs_made; ++kept) {
        std::vector<int64_t> walk, want;
        for (int64_t l = 0; l < g.n_layers; l = g.layer_after(l, kept)) walk.push_back(l);
        for (int64_t l = 0; l < g.n_layers; ++l) if (kept == 0 || g.run_of(l) < kept) want.push_back(l);
        check(walk == want, "the layers a window computes");
        bool ok = (int64_t) want.size() == g.n_layers - g.left_out_before(g.n_layers, kept);
        for (size_t k = 0; k < want.size(); ++k)
            ok = ok && g.layer_of_ring((int64_t) k, kept) == want[k] && want[k] - g.left_out_before(want[k], kept) == (int64_t) k &&
                 (k == 0 || g.layer_before(want[k], kept) == want[k - 1]);
        check(ok, "a layer's ring, and the layer before it");
    }
    {   // a model without runs: every layer, whatever is asked
        basalt::core::ModelGeometry plain;
        plain.n_layers = 48;
        bool ok = plain.left_out_before(48, 0) == 0;
        for (int64_t l = 0; l < 48; ++l)
            ok = ok && plain.layer_after(l, 0) == l + 1 && plain.layer_before(l, 0) == l - 1 && plain.layer_of_ring(l, 0) == l && !plain.left_out(l, 0);
        check(ok, "a model without runs walks every layer");
    }
    basalt::core::SessionState s;
    check(s.run_gain(0) == 1.0f && s.run_gain(2) == 1.0f && s.run_gain(-1) == 1.0f, "all runs: nothing changes");
    s.runs = 2;
    s.run_scale = 1.5f;
    check(s.run_gain(-1) == 1.0f && s.run_gain(1) == 1.5f && s.run_gain(2) == 0.0f, "two of three");
    basalt::core::SessionState t;
    t.take_request(s);
    check(t.runs == 2 && t.run_scale == 1.5f, "a view takes them");
    // a decision's stored prefix: read on only by a prompt of as many runs, and its key names them (all of them: the key of a model without)
    {
        basalt::models::qwen4exp::serve::DecisionRoot root;
        check(root.read_with(false, 0, root.lora_w.w, 0) && !root.read_with(false, 0, root.lora_w.w, 1), "all runs: not read on with one");
        root.runs = 1;
        check(root.read_with(false, 0, root.lora_w.w, 1) && !root.read_with(false, 0, root.lora_w.w, 0) && !root.read_with(false, 0, root.lora_w.w, 2),
              "one run: not read on with all or two");
        check(!root.read_with(true, 0, root.lora_w.w, 1) && !root.read_with(false, 2, root.lora_w.w, 1), "nor with another ucen or LoRA");
        const auto tag = [](int n) { return basalt::core::experts_tag(5, basalt::core::runs_name(n, 0)); };
        check(tag(0) == 5 && tag(1) != 5 && tag(2) != 5 && tag(1) != tag(2), "the tag of a prefix's key");
        check(g.run_scale(0) == 1.0f && g.run_scale(1) == 3.0f && g.run_scale(2) == 1.5f && g.run_scale(3) == 1.0f, "what the kept runs' writes are times");
        check(basalt::core::ModelGeometry{}.run_scale(0) == 1.0f, "a model without runs");
    }
    if (fails == 0) std::puts("repeats_test: OK");
    return fails != 0;
}

// tests/models/qwen4exp/mtp_plan_bytes_test.cpp - what the draft layer's load() allocates from VRAM (the expert
// cache sizing reserves it): the pack's dense section plus the routed experts' blobs - Q2_0 without an
// `mtp/experts.layout` section, NVFP4 with one whose single row says so (anything else is refused).  Host only.
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace {
int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        std::exit(1);
    }
}
}  // namespace

int main() {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "basalt_mtp_plan_bytes_test";
    std::filesystem::create_directories(dir);
    const basalt::core::ModelGeometry g{};
    basalt::core::ModelGeometry gg = g;
    gg.n_expert = 4;
    gg.n_embd = 2048;
    gg.n_ff = 512;
    const uint64_t blob = basalt::kernels::cpu::q2_blob_bytes(gg.n_embd, gg.n_ff);
    check(blob > 0, "the Q2_0 blob size at the draft layer's widths");
    const uint64_t n = 8192;
    const auto dense = dir / "dense";
    const auto index = dir / "index";
    const auto experts = dir / "experts";
    {
        std::ofstream f(dense, std::ios::binary);
        const std::string pad((size_t) n, 'x');
        f.write(pad.data(), (std::streamsize) n);
    }
    {
        std::ofstream f(index);
        f << "fc_hidden.weight bf16 16 256 0 " << n << "\n";
    }
    {
        std::ofstream f(experts, std::ios::binary);
        const std::string pad((size_t) (4 * blob), 'y');
        f.write(pad.data(), (std::streamsize) (4 * blob));
    }
    basalt::core::MtpFiles files;
    files.dense = basalt::core::FileRange(dense.string(), 0, n);
    files.index = basalt::core::FileRange(index.string(), 0, 0);
    files.experts = basalt::core::FileRange(experts.string(), 0, 0);
    uint64_t out = 0;
    std::string err;
    basalt::core::MtpDrafter::ExpertFormat xf;
    check(basalt::core::MtpDrafter::plan_bytes(files, gg, out, err), "plan_bytes computed");
    check(out == n + 4 * blob, "plan_bytes = the dense section + the experts' blobs");
    const basalt::core::ModelGeometry d = basalt::core::MtpDrafter::draft_geometry(files, gg);
    check(d.n_expert == 4, "draft_geometry counts the experts file's blobs");
    check(basalt::core::MtpDrafter::expert_format(files, gg, xf, err) && !xf.nvfp4 && xf.blob == blob, "no layout section: Q2_0 at the Q2_0 blob size");

    // ---- the NVFP4 drafter: `mtp/experts.layout` with one row, `experts` = n blobs back to back
    const uint64_t nv = 1769488;   // one NVFP4 expert at 2048 x 512 (3 x 2048 x 512 x 9/16 B of codes + the 16-byte scale tail)
    const auto nv_experts = dir / "nv_experts";
    {
        std::ofstream f(nv_experts, std::ios::binary);
        const std::string pad((size_t) (4 * nv), 'z');
        f.write(pad.data(), (std::streamsize) (4 * nv));
    }
    auto with_layout = [&](const std::string& text, basalt::core::MtpFiles& fl) {
        const auto lay = dir / "nv_layout";
        std::ofstream(lay, std::ios::binary) << text;
        fl = files;
        fl.experts = basalt::core::FileRange(nv_experts.string(), 0, 0);
        fl.experts_layout = basalt::core::FileRange(lay.string(), 0, 0);
    };
    const std::string row = "0 40 40 0 " + std::to_string(nv) + "\n";
    basalt::core::MtpFiles nf;
    with_layout("# experts v6: nvfp4\n" + row, nf);
    basalt::core::ModelGeometry g4 = gg;
    g4.n_expert = 512;   // the target's own count: draft_geometry replaces it
    const basalt::core::ModelGeometry nd = basalt::core::MtpDrafter::draft_geometry(nf, g4);
    check(nd.n_expert == 4, "NVFP4: draft_geometry counts blobs at the layout's blob size");
    err.clear();
    check(basalt::core::MtpDrafter::expert_format(nf, nd, xf, err) && xf.nvfp4 && xf.blob == nv && xf.n_expert == 4,
          "NVFP4: the layout's row is accepted");
    check(xf.lay.gu_type == 40 && xf.lay.d_type == 40 && xf.lay.bytes == nv, "NVFP4: the grouped kernels' layout");
    uint64_t nout = 0;
    check(basalt::core::MtpDrafter::plan_bytes(nf, nd, nout, err) && nout == n + 4 * nv, "NVFP4: plan_bytes = dense + n x 1769488");
    with_layout("# experts v6: nvfp4 (n_expert 4)\n" + row, nf);
    check(basalt::core::MtpDrafter::expert_format(nf, nd, xf, err) && xf.n_expert == 4, "NVFP4: a header count that agrees");
    auto refused = [&](const std::string& text, const char* what) {
        basalt::core::MtpFiles bad;
        with_layout(text, bad);
        std::string e;
        const bool no = !basalt::core::MtpDrafter::expert_format(bad, nd, xf, e) && !e.empty();
        uint64_t o = 0;
        check(no && !basalt::core::MtpDrafter::plan_bytes(bad, nd, o, e), what);
    };
    refused("# experts v6: q2\n0 42 42 0 " + std::to_string(blob) + "\n", "refused: a Q2_0 layout row");
    refused("# experts v6: q4\n0 12 12 0 1\n", "refused: another type (and a blob size its formats do not make)");
    refused("# experts v6\n" + row + "1 40 40 " + std::to_string(nv) + " " + std::to_string(nv) + "\n", "refused: two rows");
    refused("# experts v6\n0 40 40 0 " + std::to_string(nv + 16) + "\n", "refused: a blob size the formats do not make");
    refused("# experts v6 (n_expert 8)\n" + row, "refused: a header count that disagrees with the section");
    refused("# experts v6\n", "refused: no row");
    {
        basalt::core::MtpFiles odd;
        with_layout("# experts v6\n" + row, odd);
        const auto cut = dir / "nv_experts_cut";
        std::ofstream(cut, std::ios::binary) << std::string((size_t) (3 * nv + 7), 'z');
        odd.experts = basalt::core::FileRange(cut.string(), 0, 0);
        std::string e;
        check(!basalt::core::MtpDrafter::expert_format(odd, nd, xf, e) && !e.empty(), "refused: a section that is not whole blobs");
    }
    std::printf("mtp_plan_bytes_test: %d checks ok (dense %llu + 4 x %llu = %llu bytes)\n", checks,
                (unsigned long long) n, (unsigned long long) blob, (unsigned long long) out);
    return 0;
}

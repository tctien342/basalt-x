// tests/models/qwen4exp/tp_experts_test.cpp - the routed experts of a tensor-parallel T stage: the half layout (sizes, offsets,
// refusals) on a synthetic NVFP4 layout, then the real pack's layer 12: every sampled expert's two halves are byte-for-byte
// expert_ff_slice's and 884,752 bytes (the first argument or the production pack; exit 77 without it). Host only, no CUDA.
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/decode/expert_ff_slice.hpp"
#include "models/qwen4exp/load/tp_experts.hpp"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace basalt;
using basalt::kernels::cpu::ExpertLayout;
using basalt::models::qwen4exp::tp_expert_layout;
using basalt::models::qwen4exp::tp_fill_half_blobs;
using basalt::models::qwen4exp::tp_half_blob;

static int failures = 0;
static void say(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

constexpr int kHidden = 2048, kFf = 512;
constexpr uint64_t kPadded = 884880;   // expert_ff_slice_bytes: the half blob padded to 144
constexpr uint64_t kWhole = 1769488, kHalfBytes = 884752;

// a v7 layout text of `types[l]` (gate/up/down type per layer), contiguous, `n_expert` experts of the real widths
static bool load_layout(const std::vector<int>& types, int64_t n_expert, int64_t n_ff, std::string& err) {
    std::ostringstream t;
    t << "# experts v7: synthetic (n_expert " << n_expert << ")\n";
    uint64_t off = 0;
    for (size_t l = 0; l < types.size(); ++l) {
        kernels::cpu::NativeFmt f;
        if (!kernels::cpu::native_fmt(types[l], types[l], kHidden, n_ff, f, err, 0.f, types[l])) return false;
        t << l << ' ' << types[l] << ' ' << types[l] << ' ' << off << ' ' << f.bytes << ' ' << types[l] << '\n';
        off += f.bytes * (uint64_t) n_expert;
    }
    return kernels::cpu::expert_layout_load_text(t.str(), (int64_t) types.size(), n_expert, err, kHidden, n_ff);
}

static void synthetic() {
    std::string err;
    // 6 layers of NVFP4 (type 40); core layers [2, 5)
    if (!load_layout(std::vector<int>(6, 40), 4, kFf, err)) {
        say(false, "synthetic layout loads: " + err);
        return;
    }
    const ExpertLayout& full = kernels::cpu::expert_layout();
    say(full.blob_bytes(0) == kWhole, "whole blob is 1,769,488 bytes");
    ExpertLayout h = tp_expert_layout(full, 2, 5, err);
    say(h.native && err.empty(), "half layout built " + err);
    if (!h.native) return;
    bool sizes = true;
    for (int l = 0; l < 6; ++l) {
        const bool in = l >= 2 && l < 5;
        sizes = sizes && h.blob_bytes(l) == (in ? kHalfBytes : kWhole) && h.fmt[(size_t) l].n_ff == (in ? 256 : 512);
    }
    say(sizes, "layers [2,5) are 884,752-byte ff-256 blobs, the others whole");
    bool dense = h.offset[0] == 0;
    uint64_t at = 0, mx = 0;
    for (int l = 0; l < 6; ++l) {
        dense = dense && h.offset[(size_t) l] == at;
        at += h.blob_bytes(l) * 4;
        mx = std::max(mx, h.blob_bytes(l));
    }
    say(dense && h.total == at && h.max_blob == mx && mx == kWhole, "offsets dense in layer order, total and max_blob consistent");
    say(h.blob_offset(3, 2) == h.offset[3] + 2 * kHalfBytes, "blob_offset strides by the half size");
    say(h.n_layers == full.n_layers && h.n_expert == full.n_expert && h.version == full.version, "header fields copied");
    say(full.blob_bytes(3) == kWhole && full.total == 6 * 4 * kWhole, "the whole layout is untouched");
    ExpertLayout all = tp_expert_layout(full, 0, 6, err);
    say(all.native && all.max_blob == kHalfBytes && all.total == 6 * 4 * kHalfBytes, "a range over every layer");

    // fill: the halves of 4 random experts equal expert_ff_slice
    std::mt19937_64 rng(7);
    std::vector<uint8_t> src(4 * kWhole), d0(4 * kHalfBytes), d1(4 * kHalfBytes), ref(kPadded);
    for (auto& b : src) b = (uint8_t) rng();
    say(tp_fill_half_blobs(full, src.data(), 3, 0, d0.data(), err) && tp_fill_half_blobs(full, src.data(), 3, 1, d1.data(), err),
        "fill both halves " + err);
    bool same = true;
    for (int e = 0; e < 4; ++e) {
        core::expert_ff_slice(src.data() + e * kWhole, kHidden, kFf, 0, ref.data());
        same = same && std::memcmp(ref.data(), d0.data() + e * kHalfBytes, kHalfBytes) == 0;
        core::expert_ff_slice(src.data() + e * kWhole, kHidden, kFf, 1, ref.data());
        same = same && std::memcmp(ref.data(), d1.data() + e * kHalfBytes, kHalfBytes) == 0;
    }
    say(same, "synthetic halves equal expert_ff_slice byte for byte (up to the tail)");
    bool pad = core::expert_ff_slice_bytes(kHidden, kFf) == kPadded && core::expert_ff_slice(src.data(), kHidden, kFf, 1, ref.data());
    for (uint64_t i = kHalfBytes; i < kPadded; ++i) pad = pad && ref[(size_t) i] == 0;
    say(pad, "expert_ff_slice's 884,880 bytes are the 884,752 plus 128 zero padding bytes");
    say(!tp_half_blob(full, 3, 2, src.data(), d0.data(), err) && !err.empty(), "half 2 is refused: " + err);

    // refusals
    err.clear();
    say(!tp_expert_layout(full, 3, 3, err).native && !err.empty(), "an empty range is refused: " + err);
    err.clear();
    say(!tp_expert_layout(full, -1, 2, err).native && !err.empty(), "a negative start is refused");
    err.clear();
    say(!tp_expert_layout(full, 2, 7, err).native && !err.empty(), "a range past the layers is refused: " + err);
    err.clear();
    say(!tp_fill_half_blobs(full, src.data(), 9, 0, d0.data(), err) && !err.empty(), "a layer outside the layout is refused");
    // a non-NVFP4 layer (Q8_0, type 8) in range, and a layout with ff 640
    if (load_layout({40, 40, 8, 40}, 2, kFf, err)) {
        std::string e2;
        const ExpertLayout& m = kernels::cpu::expert_layout();
        say(!tp_expert_layout(m, 1, 3, e2).native && e2.find("NVFP4") != std::string::npos, "a non-NVFP4 layer in range is refused: " + e2);
        e2.clear();
        say(tp_expert_layout(m, 0, 2, e2).native, "the NVFP4 layers around it still cut " + e2);
    } else {
        std::printf("note   no Q8_0 native format here (%s); mixed-type refusal not run\n", err.c_str());
    }
    err.clear();
    if (load_layout(std::vector<int>(3, 40), 2, 640, err)) {
        std::string e2;
        say(!tp_expert_layout(kernels::cpu::expert_layout(), 0, 3, e2).native && e2.find("ff 640") != std::string::npos,
            "ff 640 is refused: " + e2);
    } else {
        std::printf("note   ff 640 layout does not load (%s); ff refusal not run\n", err.c_str());
    }
}

static bool pread_all(int fd, void* p, size_t n, uint64_t off) {
    uint8_t* b = (uint8_t*) p;
    while (n > 0) {
        const ssize_t r = ::pread(fd, b, n, (off_t) off);
        if (r <= 0) return false;
        b += r;
        n -= (size_t) r;
        off += (uint64_t) r;
    }
    return true;
}

static int real_pack(const std::string& path) {
    core::ModelFile mf;
    std::string err;
    if (!mf.open(path, err)) {
        say(false, "the pack opens: " + err);
        return 1;
    }
    std::vector<uint8_t> text;
    const core::FileRange ex = mf.range("experts");
    if (!mf.read("experts.layout", text, err) || ex.empty()) {
        say(false, "the pack has experts and experts.layout: " + err);
        return 1;
    }
    if (!kernels::cpu::expert_layout_load_text(std::string(text.begin(), text.end()), 40, 256, err, kHidden, kFf)) {
        say(false, "the pack's layout loads: " + err);
        return 1;
    }
    const ExpertLayout& full = kernels::cpu::expert_layout();
    ExpertLayout h = tp_expert_layout(full, 12, 28, err);
    say(h.native, "the pack's layers [12, 28) halve " + err);
    if (!h.native) return 1;
    say(full.blob_bytes(12) == kWhole && h.blob_bytes(12) == kHalfBytes && h.blob_bytes(27) == kHalfBytes && h.blob_bytes(11) == full.blob_bytes(11),
        "layer 12: 1,769,488 -> 884,752 bytes");
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        say(false, "the pack reads");
        return 1;
    }
    const int sample[] = {0, 1, 77, 255};
    std::vector<uint8_t> whole(kWhole), ref(kPadded), got(kHalfBytes);
    bool same = true;
    for (int e : sample) {
        same = same && pread_all(fd, whole.data(), kWhole, ex.offset + full.blob_offset(12, e));
        for (int half = 0; half < 2; ++half) {
            core::expert_ff_slice(whole.data(), kHidden, kFf, half, ref.data());
            same = same && tp_half_blob(full, 12, half, whole.data(), got.data(), err) && std::memcmp(ref.data(), got.data(), kHalfBytes) == 0;
        }
    }
    say(same, "layer 12, experts 0 1 77 255: both halves equal expert_ff_slice byte for byte");
    // the whole layer, half 1: the first 4 experts of a layer cut in place
    std::vector<uint8_t> four(4 * kWhole), out(4 * kHalfBytes);
    ExpertLayout four_l = full;
    four_l.n_expert = 4;
    bool layer_ok = pread_all(fd, four.data(), four.size(), ex.offset + full.layer_offset(12));
    layer_ok = layer_ok && tp_fill_half_blobs(four_l, four.data(), 12, 1, out.data(), err);
    for (int e = 0; layer_ok && e < 4; ++e) {
        core::expert_ff_slice(four.data() + e * kWhole, kHidden, kFf, 1, ref.data());
        layer_ok = std::memcmp(ref.data(), out.data() + e * kHalfBytes, kHalfBytes) == 0;
    }
    say(layer_ok, "tp_fill_half_blobs of layer 12 (half 1) equals the per-expert slices");
    ::close(fd);
    return 0;
}

int main(int argc, char** argv) {
    synthetic();
    const std::string path = argc > 1 ? argv[1] : "/srv/qwen38-models/qwen4-35b-a3b-nvfp4-v070/Qwen4-35B-A3B-NVFP4.basalt";
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) {
        std::printf("SKIP   no pack at %s\n", path.c_str());
        return failures ? 1 : 77;
    }
    if (real_pack(path) != 0) ++failures;
    std::printf("%s\n", failures ? "FAILED" : "PASSED");
    return failures ? 1 : 0;
}

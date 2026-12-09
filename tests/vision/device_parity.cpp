// tests/vision/device_parity.cpp - the CUDA encoder on two cards gives the same rows, bit for bit.
//
//   vision_device_parity <model.basalt | mmproj.gguf> [device_a [device_b]]     (defaults 0 and 1)
//
// The in-engine encoder runs on a tier card instead of CUDA0 (qwen4exp --vision); this checks that the move changes no
// bit of what it hands the prompt path. On each card: a CudaEncoder staged, created and warmed on that card (its own
// cudaMalloc arena), the same deterministic picture and one two-frame video group encoded. The rows of the two cards
// are compared bitwise; the card A run is also repeated against itself, so a difference between the cards can be told
// from run-to-run noise. Prints PASS or FAIL with the largest absolute difference. Exit status 0 on PASS, 1 on FAIL, 2 when
// it could not run (fewer than two cards, a bad file).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "basalt/core/model_file.hpp"
#include "basalt/vision/encoder_cuda.hpp"
#include "basalt/vision/mmproj.hpp"
#include "basalt/vision/preprocess.hpp"
#include "basalt/vision/video.hpp"

using namespace basalt::vision;

namespace {

// a picture of smooth bands, a checker and a diagonal, so every channel and patch differs
Image synthetic(int w, int h, int phase) {
    Image img;
    img.w = w;
    img.h = h;
    img.rgb.resize((size_t) w * h * 3);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            uint8_t* p = &img.rgb[((size_t) y * w + x) * 3];
            p[0] = (uint8_t) ((x * 255 / w + phase * 7) & 255);
            p[1] = (uint8_t) ((y * 255 / h + ((x / 16 + y / 16) & 1) * 60) & 255);
            p[2] = (uint8_t) (((x + y + phase * 13) * 3) & 255);
        }
    return img;
}

struct Rows {
    std::vector<float> image, video;
};

// One card's run: everything is made on `dev`, as the engine's start does on the tier card.
bool run_on(int dev, const std::string& model, Size sz, const std::vector<float>& patches, const std::vector<float>& pair,
            int repeats, std::vector<Rows>& out, std::string& name) {
    if (cudaSetDevice(dev) != cudaSuccess) { std::printf("cannot select CUDA%d\n", dev); return false; }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) name = prop.name;
    std::string err;
    basalt::core::ModelFile file;
    basalt::core::FileRange range(model);
    if (model.size() > 7 && model.compare(model.size() - 7, 7, ".basalt") == 0) {
        if (!file.open(model, err) || file.range("vision/mmproj").empty()) { std::printf("no vision/mmproj in %s %s\n", model.c_str(), err.c_str()); return false; }
        range = file.range("vision/mmproj");
    }
    Mmproj mp;
    if (!mp.open(range, err)) { std::printf("%s\n", err.c_str()); return false; }
    CudaEncoder enc;
    if (!enc.stage(mp, true, err) || !enc.create(err)) { std::printf("CUDA%d stage/create: %s\n", dev, err.c_str()); return false; }
    mp.release();
    const int tokens = sz.w / 32 * (sz.h / 32);
    const size_t bytes = enc.arena_bytes(tokens);
    void* arena = nullptr;
    if (cudaMalloc(&arena, bytes) != cudaSuccess || !enc.attach(arena, bytes, tokens, err)) {
        std::printf("CUDA%d attach (%.2f GiB): %s\n", dev, (double) bytes / 1073741824.0, err.c_str());
        return false;
    }
    bool ok = true;
    for (int r = 0; r < repeats && ok; ++r) {
        Rows rows;
        ok = enc.encode(patches, sz, rows.image) && enc.encode(pair, sz, rows.video);
        if (!ok) std::printf("CUDA%d encode: %s\n", dev, enc.last_error().c_str());
        out.push_back(std::move(rows));
    }
    enc.detach();
    cudaFree(arena);
    return ok;
}

// bitwise comparison of two row sets; prints the line and returns whether they match
bool compare(const char* what, const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) {
        std::printf("  %-24s FAIL: %zu vs %zu values\n", what, a.size(), b.size());
        return false;
    }
    size_t diff = 0;
    double worst = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        if (x != y) {
            ++diff;
            worst = std::max(worst, std::fabs((double) a[i] - (double) b[i]));
        }
    }
    std::printf("  %-24s %zu values, %zu differ bitwise, max abs diff %.3e  %s\n", what, a.size(), diff, worst, diff == 0 ? "PASS" : "FAIL");
    return diff == 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::printf("usage: vision_device_parity <model.basalt | mmproj.gguf> [device_a [device_b]]\n"); return 2; }
    const int da = argc > 2 ? std::atoi(argv[2]) : 0, db = argc > 3 ? std::atoi(argv[3]) : 1;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || da == db || da < 0 || db < 0 || da >= n_dev || db >= n_dev) {
        std::printf("needs two different CUDA devices below %d (asked %d and %d)\n", n_dev, da, db);
        return 2;
    }
    const Geometry geo;
    const Image img = synthetic(640, 480, 0);
    const Size sz = fit_size(img.w, img.h, geo);
    std::vector<float> planar, patches, pair;
    normalize_planar(to_canvas(img, sz), planar);
    patchify(planar, sz, geo, patches);
    // one video group: two different frames of the picture's canvas
    std::vector<uint8_t> frames;
    for (int f = 0; f < 2; ++f) {
        const Image fr = to_canvas(synthetic(640, 480, 1 + f), sz);
        frames.insert(frames.end(), fr.rgb.begin(), fr.rgb.end());
    }
    patchify_video(frames, 2, sz, geo, pair);
    std::printf("canvas %dx%d (%d merged tokens), picture rows %zu patch values, video group %zu\n", sz.w, sz.h,
                sz.w / 32 * (sz.h / 32), patches.size(), pair.size());

    std::vector<Rows> a, b;
    std::string name_a, name_b;
    if (!run_on(da, argv[1], sz, patches, pair, 2, a, name_a) || !run_on(db, argv[1], sz, patches, pair, 1, b, name_b)) return 2;
    std::printf("CUDA%d %s, CUDA%d %s\n", da, name_a.c_str(), db, name_b.c_str());
    bool pass = true;
    pass &= compare("picture, a run twice", a[0].image, a[1].image);
    pass &= compare("video group, a run twice", a[0].video, a[1].video);
    pass &= compare("picture, a vs b", a[0].image, b[0].image);
    pass &= compare("video group, a vs b", a[0].video, b[0].video);
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}

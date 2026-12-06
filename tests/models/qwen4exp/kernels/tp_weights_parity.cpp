// tests/models/qwen4exp/kernels/tp_weights_parity.cpp - the dense weights of a tensor-parallel stage (load/tp_weights.hpp) on two GPUs:
// layers 12..27, half 0 on device 0 and half 1 on device 1, from the real pack. Every tensor of layers 12 (GDN) and 15 (QSA) is
// downloaded and compared bit for bit with the host's cut of the pack's own bytes (tp_apply; the whole bytes for a replicated
// tensor), and the shape of every tensor of all 16 layers is checked against tp_half. Prints the bytes each card holds.
//   tp_weights_parity [PACK]      default /srv/qwen38-models/qwen4-35b-a3b-nvfp4-v070/Qwen4-35B-A3B-NVFP4.basalt (read only)
// Exit 77 without two GPUs or without the pack; --help exits before any CUDA call.
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "models/qwen4exp/load/dense_i8.hpp"
#include "models/qwen4exp/load/tp_slice.hpp"
#include "models/qwen4exp/load/tp_weights.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <sys/stat.h>
#include <vector>

using namespace basalt;
using namespace basalt::models::qwen4exp;

namespace {

constexpr int kLb = 12, kLe = 28;
constexpr const char* kPack = "/srv/qwen38-models/qwen4-35b-a3b-nvfp4-v070/Qwen4-35B-A3B-NVFP4.basalt";

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL   %s\n", what.c_str());
        ++failures;
    }
}

struct Row {
    uint64_t src_off = 0, src_bytes = 0;
};

// the dense index's rows: name -> where the bytes of a bf16 / f32 tensor lie in the dense section
std::map<std::string, Row> read_index(const core::FileRange& index, std::set<std::string>& names, std::string& err) {
    std::map<std::string, Row> rows;
    std::vector<uint8_t> raw;
    if (!core::read_range(index, raw, err)) return rows;
    const std::string text(raw.begin(), raw.end());
    for (size_t at = 0; at < text.size();) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        char name[256];
        int file = 0, kind = 0;
        unsigned long long so = 0, sb = 0;
        if (text[at] != '#' && std::sscanf(text.c_str() + at, "%255s %d %d %llu %llu", name, &file, &kind, &so, &sb) == 5) {
            names.insert(name);
            rows[name] = Row{so, sb};
        }
        at = nl + 1;
    }
    return rows;
}

std::vector<uint8_t> download(const void* dev, size_t n) {
    std::vector<uint8_t> v(n);
    if (n > 0 && cudaMemcpy(v.data(), dev, n, cudaMemcpyDeviceToHost) != cudaSuccess) v.clear();
    return v;
}

struct Pack {
    core::ModelFile mf;
    core::FileRange dense, di_range;
    std::map<std::string, Row> index;
    std::set<std::string> names;
    const core::Json* di_t = nullptr;
};

// the pack's own bytes of a whole tensor, read by this test (not by the loader): codes plane and scales plane
bool read_whole(const Pack& p, const TpTensor& t, std::vector<uint8_t>& codes, std::vector<uint8_t>& scales, std::string& err) {
    codes.assign((size_t) (t.rows() * t.row_len()) * t.code_bytes(), 0);
    scales.assign((size_t) t.rows() * t.scale_bytes(), 0);
    if (t.store == TpStore::I8Row) {
        const core::Json* e = p.di_t->get(t.name);
        if (e == nullptr) return err = t.name + " not in meta.dense_i8", false;
        return core::read_range_at(p.di_range, e->get("offset")->u64(), codes.data(), codes.size(), err) &&
               core::read_range_at(p.di_range, e->get("scales_offset")->u64(), scales.data(), scales.size(), err);
    }
    if (t.store == TpStore::Fp8Row) {
        const core::HcFp8Copy* c = core::hc_fp8_find(t.name, (int) t.ne1, (int) t.ne0);
        if (c == nullptr) return err = t.name + " not in meta.hc_fp8", false;
        const core::FileRange f(c->path);
        return core::read_range_at(f, c->codes, codes.data(), codes.size(), err) &&
               core::read_range_at(f, c->scales, scales.data(), scales.size(), err);
    }
    const auto it = p.index.find(t.name);
    if (it == p.index.end() || it->second.src_bytes != codes.size()) return err = t.name + " not in the dense index", false;
    return core::read_range_at(p.dense, it->second.src_off, codes.data(), codes.size(), err);
}

// one tensor of one card against the host's cut: shape, then every byte
void check_tensor(const Pack& p, const TpGeom& g, const TpTensor& t, int card, const core::WeightTable& wt, bool bytes, uint64_t& held) {
    const TpHalf h = tp_half(g, t, card);
    const core::WeightRef* r = wt.find(t.name);
    if (!h.ok || r == nullptr) return check(false, t.name + (h.ok ? ": no row in the table" : ": " + h.why));
    const bool cut = t.cls() != TpClass::Replicated;
    check(r->ne0 == h.t.ne0 && r->ne1 == h.t.ne1, t.name + ": shape " + std::to_string(r->ne0) + " x " + std::to_string(r->ne1) + ", wanted " +
                                                      std::to_string(h.t.ne0) + " x " + std::to_string(h.t.ne1));
    held += h.t.bytes();
    if (!bytes) return;
    std::vector<uint8_t> codes, scales, want_c((size_t) h.t.rows() * h.t.row_len() * h.t.code_bytes()), want_s((size_t) h.t.rows() * h.t.scale_bytes());
    std::string err;
    if (!read_whole(p, t, codes, scales, err)) return check(false, t.name + ": host read " + err);
    tp_apply(t, h, codes.data(), scales.empty() ? nullptr : scales.data(), want_c.data(), want_s.empty() ? nullptr : want_s.data());
    const void *dc = nullptr, *ds = nullptr;
    switch (t.store) {
        case TpStore::I8Row: dc = r->i8, ds = r->i8_scales; break;
        case TpStore::Fp8Row: dc = r->data, ds = r->fp8_scales; break;
        default: dc = r->data; break;
    }
    check(dc != nullptr && (want_s.empty() || ds != nullptr), t.name + ": the row has no device bytes");
    if (dc == nullptr) return;
    const std::vector<uint8_t> got_c = download(dc, want_c.size()), got_s = want_s.empty() ? std::vector<uint8_t>() : download(ds, want_s.size());
    check(got_c == want_c, t.name + ": codes differ from the host's " + (cut ? "cut" : "whole copy"));
    check(got_s == want_s, t.name + ": scales differ from the host's " + (cut ? "cut" : "whole copy"));
    if (t.store == TpStore::I8Row) {   // decode's native int8-row matrix, where the production loader makes one
        const bool want = core::NativeDense::projection_name(t.name);
        check((r->native_data != nullptr) == want && (!want || (r->native_data == r->i8 && r->native_type == kernels::kNativeI8Row)),
              t.name + ": native int8-row matrix");
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::string path = kPack;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--help") || !std::strcmp(argv[i], "-h")) {
            std::printf("usage: tp_weights_parity [PACK]\n  loads layers 12..27 half 0 on CUDA0 and half 1 on CUDA1 from PACK (default %s) and compares\n"
                        "  every tensor of layers 12 and 15 with the host's cut of the pack's bytes; exit 77 without 2 GPUs or the pack\n", kPack);
            return 0;
        }
        path = argv[i];
    }
    struct stat st;
    int n_dev = 0;
    if (::stat(path.c_str(), &st) != 0) return std::printf("SKIP   no pack at %s\n", path.c_str()), 77;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 2) return std::printf("SKIP   needs 2 GPUs\n"), 77;

    Pack p;
    std::string err;
    if (!p.mf.open(path, err) || !p.mf.load_meta(err)) return std::printf("FAIL   the pack opens: %s\n", err.c_str()), 1;
    core::ModelSources srcs;
    core::model_sources(p.mf, srcs);
    const core::PackFiles pack = core::PackFiles::from(srcs);
    p.dense = p.mf.range("dense");
    p.di_range = p.mf.range("dense_i8");
    p.index = read_index(pack.index, p.names, err);
    const core::Json* di = p.mf.meta().get("dense_i8");
    p.di_t = di != nullptr ? di->get("tensors") : nullptr;
    if (p.index.empty() || p.di_t == nullptr || p.dense.empty() || p.di_range.empty() || !core::hc_fp8_read(p.mf, err) || !core::hc_fp8_loaded())
        return std::printf("FAIL   the pack has dense, dense.index, dense_i8 and hc_fp8: %s\n", err.c_str()), 1;
    DenseI8 i8;
    if (!i8.open(di, p.names, err)) return std::printf("FAIL   dense_i8: %s\n", err.c_str()), 1;
    const TpGeom g = tp_geom(kA3b);

    core::WeightTable wt[2];
    TpWeights tw[2];
    for (int c = 0; c < 2; ++c) {
        cudaSetDevice(c);
        void* q8_1 = nullptr;
        if (cudaMalloc(&q8_1, kernels::native_q8_1_bytes(8192)) != cudaSuccess) return std::printf("FAIL   scratch on CUDA%d\n", c), 1;
        core::LoadPlan reads;
        const auto t0 = std::chrono::steady_clock::now();
        bool ok = tp_weights_load(p.mf, pack, i8, g, c, kLb, kLe, c, q8_1, wt[c], reads, tw[c], err);
        if (ok) {
            core::Loader loader;
            ok = loader.run(reads, err) && cudaDeviceSynchronize() == cudaSuccess;
        }
        if (!ok) return std::printf("FAIL   CUDA%d load: %s\n", c, err.c_str()), 1;
        std::printf("CUDA%d half %d: layers %d..%d loaded in %.1f s: arena %.1f MiB (replicated dense), block %.1f MiB (cut halves %.1f MiB + int8 copies, padded), "
                    "fp8 hc %.1f MiB\n", c, c, kLb, kLe - 1, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                    tw[c].arena_bytes / 1048576.0, tw[c].block_bytes / 1048576.0, tw[c].cut_bytes / 1048576.0, tw[c].fp8_bytes / 1048576.0);
    }

    // shapes of every tensor of every layer; bytes of layers 12 and 15
    for (int c = 0; c < 2; ++c) {
        cudaSetDevice(c);
        uint64_t all = 0;
        for (int l = kLb; l < kLe; ++l) {
            const int before = failures;
            uint64_t held = 0;
            const bool bytes = l == 12 || l == 15;
            for (const TpTensor& t : tp_layer_tensors(g, l)) check_tensor(p, g, t, c, wt[c], bytes, held);
            all += held;
            if (bytes) {
                const uint64_t want = l == 12 ? 28262016ull : 28850688ull;   // the slicer's table (g1-w3 report), per card
                check(held == want, "layer " + std::to_string(l) + " card " + std::to_string(c) + ": " + std::to_string(held) + " bytes, wanted " + std::to_string(want));
                std::printf("CUDA%d layer %d (%s): %llu bytes held (%llu expected), %s\n", c, l, l % 4 == 3 ? "QSA" : "GDN", (unsigned long long) held,
                            (unsigned long long) want, failures == before ? "every byte equals the host's cut" : "MISMATCH");
            }
        }
        std::printf("CUDA%d layers %d..%d: %llu tensor bytes held (%.1f MiB)\n", c, kLb, kLe - 1, (unsigned long long) all, all / 1048576.0);
    }
    for (int c = 0; c < 2; ++c) {
        cudaSetDevice(c);
        tw[c].release();
    }
    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}

// tp_core_bench.cu - does a 2-card tensor split of Qwen4-35B-A3B's core layers 12..27 beat today's 2 x 8 layer pipeline?
// STANDALONE microbenchmark, never part of the engine (see NOTES.md).  Engine kernels through their public launch APIs.
//
//   tp_core_bench --pack P [--part layers|reduce|prefill|tp|all] [--t 1,2,4,8] [--reps 50] [--ctx 8192] [--corr 0.7]
//                 [--synth] [--full16] [--b 4,8,16] [--seed 7] [--rows 1024,2048,4096] [--sub 1,2,4,8]
//
// part=layers  one card: FULL 8 layers (dev0: 12..19, dev1: 20..27; the engine's pieces) [+16 with --full16], HALF 16 layers.
// part=reduce  tp_allreduce of a [T][2048] partial: B blocks, fp32/bf16 wire, with and without a ~50 us kernel between.
// part=tp      HALF 16 layers on BOTH cards at once, tp_allreduce after every mixer out-proj and every MoE combine.
// part=prefill the cross-card sum of a prefill chunk's [C][2048] fp32 partial (C = --rows, in S = --sub sub-chunks): fp32/bf16 wire, copy engine / SM stores;
//              under 128 MiB host copies; beside the engine's int8 prefill GEMM.  Eager streams and events, synthetic data, no --pack; not part of `all`.
// Each timed unit of the other parts is one CUDA graph replayed `reps` times.  RESULT lines are machine readable.
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/gdn_window.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_dec_attn.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "kernels/cuda/expert_tma.cuh"   // needs -I src (the engine's own NVFP4 tensor-core expert kernels)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace K = basalt::kernels;
namespace xt = basalt::kernels::xt;
using K::PdlScope;

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error in %s: %s\n", w, cudaGetErrorString(e));
        throw std::runtime_error(std::string("CUDA error in ") + w + ": " + cudaGetErrorString(e));   // a part catches it; the process exits != 0 at the end
    }
}
template<class T> static T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 256), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 256), "memset");
    return p;
}
template<class T> static T* dup(const std::vector<T>& v) {
    T* d = dalloc<T>(v.size());
    ck(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    return d;
}
static uint16_t bf16_of(float x) { uint32_t u; std::memcpy(&u, &x, 4); return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
static float bf16_to_f(uint16_t h) { uint32_t u = (uint32_t) h << 16; float f; std::memcpy(&f, &u, 4); return f; }

constexpr int N = 2048, HC = 4, D = N * HC, LR = 256, NE = 256, KT = 8, TMAX = 8, L0 = 12, L1 = 28;
constexpr int I8 = K::kNativeI8Row;   // the pack's int8-row projections: codes [out][in], then one FP32 scale per row
constexpr float EPS = 1e-6f;

// ============================================================================ the real pack (BASALTMF v2, the one-copy v070 pack)
struct Pack {
    int fd = -1;
    std::map<std::string, std::pair<uint64_t, uint64_t>> sec;   // section -> (offset, bytes)
    std::map<std::string, std::pair<uint64_t, uint64_t>> dense;   // dense.index: tensor -> (pool offset, bytes)
    std::string meta;
    std::vector<uint64_t> eoff;   // experts.layout: offset of layer l inside `experts`
    size_t blob = 1769488;
    void rd(uint64_t off, void* dst, size_t n) const {
        size_t got = 0;
        while (got < n) {
            const ssize_t r = pread(fd, (char*) dst + got, n - got, (off_t) (off + got));
            if (r <= 0) { std::fprintf(stderr, "pack read failed at %llu\n", (unsigned long long) off); std::exit(2); }
            got += (size_t) r;
        }
    }
    std::string text(const char* name) const {
        const auto& e = sec.at(name);
        std::string t(e.second, '\0');
        rd(e.first, t.data(), t.size());
        return t;
    }
    void open_pack(const char* path) {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) { std::fprintf(stderr, "cannot open %s\n", path); std::exit(2); }
        char hdr[64];
        rd(0, hdr, 64);
        uint32_t n = 0;
        if (std::memcmp(hdr, "BASALTMF", 8) != 0) { std::fprintf(stderr, "not a BASALTMF pack\n"); std::exit(2); }
        std::memcpy(&n, hdr + 12, 4);
        for (uint32_t i = 0; i < n; ++i) {   // entries: name[64], offset, bytes, sha[32], reserved[16]
            char e[128];
            rd(64 + (uint64_t) i * 128, e, 128);
            uint64_t off, sz;
            std::memcpy(&off, e + 64, 8);
            std::memcpy(&sz, e + 72, 8);
            sec[std::string(e, strnlen(e, 64))] = {off, sz};
        }
        for (const char* need : {"meta", "experts", "experts.layout", "dense", "dense.index", "dense_i8", "hc_fp8"})
            if (!sec.count(need)) { std::fprintf(stderr, "this pack has no %s section (the bench needs the one-copy v070 pack)\n", need); std::exit(2); }
        meta = text("meta");
        const std::string lay = text("experts.layout");
        eoff.assign(40, 0);
        size_t pos = 0;
        while (pos < lay.size()) {   // "layer gu_type d_type offset blob_bytes"
            const size_t nl = lay.find('\n', pos);
            const std::string line = lay.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
            pos = nl == std::string::npos ? lay.size() : nl + 1;
            if (line.empty() || line[0] == '#') continue;
            unsigned long long l, g, d, off, b;
            if (std::sscanf(line.c_str(), "%llu %llu %llu %llu %llu", &l, &g, &d, &off, &b) == 5 && l < 40) { eoff[l] = off; blob = b; }
        }
        const std::string idx = text("dense.index");   // v3 rows: name 0 kind at len pool_off dst_bytes ne0 ne1 ...
        pos = 0;
        while (pos < idx.size()) {
            const size_t nl = idx.find('\n', pos);
            std::istringstream ss(idx.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos));
            pos = nl == std::string::npos ? idx.size() : nl + 1;
            std::string nm, f[8];
            if (!(ss >> nm) || nm[0] == '#') continue;
            for (auto& x : f) ss >> x;
            dense[nm] = {std::strtoull(f[4].c_str(), nullptr, 10), std::strtoull(f[5].c_str(), nullptr, 10)};
        }
    }
    // a number of a tensor entry of meta[section].tensors (the meta JSON is compact: "sec":{...,"tensors":{"name":{"key":N,...}}})
    uint64_t jnum(const char* section, const std::string& name, const char* key) const {
        size_t q = meta.find(std::string("\"") + section + "\":{");
        q = q == std::string::npos ? q : meta.find("\"tensors\":{", q);
        q = q == std::string::npos ? q : meta.find("\"" + name + "\":{", q);
        if (q == std::string::npos) { std::fprintf(stderr, "%s: %s not in the pack's meta\n", section, name.c_str()); std::exit(2); }
        const size_t e = meta.find('}', q), k = meta.find(std::string("\"") + key + "\":", q);
        if (k == std::string::npos || k > e) { std::fprintf(stderr, "no %s for %s\n", key, name.c_str()); std::exit(2); }
        return (uint64_t) std::strtoull(meta.c_str() + meta.find(':', k) + 1, nullptr, 10);
    }
    // rows [0, nrows) of a small tensor of the dense pool (BF16 / F32; rows of rb bytes), the first `take` bytes of each row
    std::vector<uint8_t> small(int l, const char* suffix, size_t nrows, size_t rb, size_t take) const {
        const std::string nm = "blk." + std::to_string(l) + "." + suffix;
        const auto it = dense.find(nm);
        if (it == dense.end() || it->second.second < nrows * rb) { std::fprintf(stderr, "%s not in the dense pool (or too small)\n", nm.c_str()); std::exit(2); }
        std::vector<uint8_t> all(nrows * rb), out(nrows * take);
        rd(sec.at("dense").first + it->second.first, all.data(), all.size());
        for (size_t r = 0; r < nrows; ++r) std::memcpy(&out[r * take], &all[r * rb], take);
        return out;
    }
    // dense_i8 projection rows [0, out_rows) of a [out][in_full] int8 matrix, the first in_take codes of each row, then the FP32 row scales
    // (the engine's int8-row form: scales right behind the codes); a half row of codes keeps its row's scale, which stays valid
    std::vector<uint8_t> i8(int l, const char* suffix, size_t out_rows, size_t in_full, size_t in_take) const {
        const std::string nm = "blk." + std::to_string(l) + "." + suffix;
        const uint64_t base = sec.at("dense_i8").first, co = jnum("dense_i8", nm, "offset"), so = jnum("dense_i8", nm, "scales_offset");
        std::vector<uint8_t> all(out_rows * in_full), out(out_rows * in_take + out_rows * 4);
        rd(base + co, all.data(), all.size());
        for (size_t r = 0; r < out_rows; ++r) std::memcpy(&out[r * in_take], &all[r * in_full], in_take);
        rd(base + so, &out[out_rows * in_take], out_rows * 4);
        return out;
    }
    // an hc_fp8 matrix (E4M3 codes [rows][cols], BF16 row scales [rows]) as the engine places it: codes padded to 256 bytes, then the scales
    std::vector<uint8_t> hc(int l, const std::string& name, size_t rows, size_t cols, size_t& scale_off) const {
        const std::string nm = "blk." + std::to_string(l) + "." + name;
        const uint64_t base = sec.at("hc_fp8").first;
        if (jnum("hc_fp8", nm, "rows") != rows || jnum("hc_fp8", nm, "cols") != cols) { std::fprintf(stderr, "%s: unexpected shape\n", nm.c_str()); std::exit(2); }
        scale_off = (rows * cols + 255) & ~(size_t) 255;
        std::vector<uint8_t> out(scale_off + ((rows * 2 + 255) & ~(size_t) 255), 0);
        rd(base + jnum("hc_fp8", nm, "codes"), out.data(), rows * cols);
        rd(base + jnum("hc_fp8", nm, "scales"), &out[scale_off], rows * 2);
        return out;
    }
};

// ============================================================================ model configurations
struct Cfg {   // FULL = the model; HALF = one card's half of every core layer
    bool half;
    int hk, hv, C, ZV, nh, nkv, ff;
    K::QsaShapes qs(int64_t ctx) const {
        K::QsaShapes s = K::qsa_real_shapes();
        s.n_head = nh; s.n_head_kv = nkv; s.head_dim = 256; s.n_rot = 64; s.idx_n_head = 4; s.idx_dim = 128; s.idx_block = 4;
        s.idx_top_k = 2048; s.page_size = 4;
        (void) ctx;
        return s;
    }
    uint64_t gdn_floats() const { return (uint64_t) 128 * hv * 128 + (uint64_t) C * 3; }
};
static const Cfg kFull{false, 16, 32, 8192, 4096, 16, 2, 512}, kHalf{true, 8, 16, 4096, 2048, 8, 1, 256};
// an NVFP4 row of v values is v / 64 * 36 bytes: gate/up rows (v = 2048) 1152, down rows (v = ff) ff / 64 * 36
static size_t expert_bytes(int ff) { return (size_t) 2 * ff * (N / 64 * 36) + (size_t) N * (ff / 64 * 36) + 16; }

struct Common {   // replicated across the split: hc, router, indexer
    float *hn[2];
    uint8_t *hd[2], *hu[2];       // the E4M3 hc_fp8 codes of w_down / w_up (registered with hc_fp8_mix, which is keyed by them)
    uint16_t *hi[2], *router, *gi, *iq, *ik;
};
struct Kv {   // one QSA layer's int8 KV pool, indexer keys, page table (synthetic contents)
    int8_t *kq, *vq;
    uint16_t *ks, *vs, *pooled, *dead;
    int32_t* pt;
};
struct LW {   // one layer's weights in one configuration
    const Cfg* c = nullptr;
    int l = 0;
    bool qsa = false;
    const Common* cm = nullptr;
    void *qkv = nullptr, *z = nullptr, *out = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;   // dense int8-row
    uint16_t *alpha = nullptr, *beta = nullptr;
    float *dt = nullptr, *a = nullptr, *conv = nullptr, *gamma = nullptr;
    void *sg = nullptr, *su = nullptr, *sd = nullptr;
    uint8_t* arena = nullptr;
    size_t stride = 0;
    Kv kv{};
    float* lg = nullptr;   // synthetic router logits [TMAX][NE] (the routing is synthetic, the router GEMV is timed anyway)
};

// ============================================================================ per card state
struct ArCtx {
    float* recv[2];        // this card's receive buffers (by seq parity)
    float* peer_recv[2];   // the peer's, as P2P pointers
    unsigned *flag, *peer_flag;   // [64] per-block flags (own / peer's)
    unsigned *epoch, *err;
};
struct Dev {
    int id = 0;
    cudaStream_t cs, sh, qs[3];
    cudaEvent_t fork, join, rg, qev[5];
    std::map<int, Common> common;
    std::map<int, LW> full, half;
    // activations (sized for TMAX rows and the FULL widths; HALF uses prefixes)
    float *R, *R0, *bo, *inj, *inj2, *lo, *rs, *mixed, *xn, *qkv, *h, *gate, *beta, *z, *y, *gab, *qfull, *qcur, *attn, *attn32,
        *qidx, *idxraw, *scores, *attn_scratch, *lgr, *shg, *wts, *parts, *shared, *shgate, *shup;
    void *xq, *sh_xq, *xh16, *h16;
    int32_t *ids, *sel, *step, *plan, *res;
    uint32_t* plan_err;
    ArCtx ar{};
    std::map<std::pair<int, int>, K::SegRow*> segs;   // (half, T) -> device table
    std::map<int, float*> gstate;                     // half -> state base
    int64_t ctx = 8192, max_blocks = 0;
};
static int64_t CAP = 0;   // qsa_selection_width(kTopkMaxCells, s): verify/lifecycle.cpp:187, what qsa_block_topk and qsa_dec_attn require (2051 here, not idx_top_k)
static bool g_no_qsa_core = false;   // --no-qsa-core: QSA layers skip block scores / top-k / attention (a fallback if that core fails)
// the guards inside the QSA launchers (qsa_select.cu:1145,1305,1409; qsa_dec_attn_body.inc:1175-1186), checked here so a bad geometry is a message, not an exit(1)
static void check_qsa(const char* name, const K::QsaShapes& s, int64_t cap) {
    const int64_t width = K::qsa_selection_width(K::kTopkMaxCells, s);
    auto bad = [&](const char* what) { throw std::runtime_error(std::string("QSA geometry ") + name + ": " + what); };
    if (s.idx_dim != 128 || s.idx_n_head != 4 || s.idx_block != 4) bad("block scores need idx_dim 128, idx_n_head 4, idx_block 4");
    if (cap < width) bad("cap below qsa_selection_width(kTopkMaxCells)");
    if (s.head_dim != 256 || s.n_head != 8 * s.n_head_kv) bad("qsa_dec_attn needs head_dim 256 and 8 query heads per KV head");
}

static void dev_init(Dev& d, int id, int64_t ctx) {
    d.id = id; d.ctx = ctx;
    CAP = K::qsa_selection_width(K::kTopkMaxCells, kFull.qs(ctx));
    if (CAP != K::qsa_selection_width(K::kTopkMaxCells, kHalf.qs(ctx))) throw std::runtime_error("FULL and HALF selection widths differ");
    check_qsa("FULL", kFull.qs(ctx), CAP);
    check_qsa("HALF", kHalf.qs(ctx), CAP);
    ck(cudaSetDevice(id), "dev");
    int lo = 0, hi = 0;
    ck(cudaDeviceGetStreamPriorityRange(&lo, &hi), "prio");
    ck(cudaStreamCreate(&d.cs), "s");
    ck(cudaStreamCreateWithPriority(&d.sh, cudaStreamNonBlocking, hi), "s");
    for (auto& q : d.qs) ck(cudaStreamCreateWithFlags(&q, cudaStreamNonBlocking), "s");
    for (cudaEvent_t* e : {&d.fork, &d.join, &d.rg}) ck(cudaEventCreateWithFlags(e, cudaEventDisableTiming), "e");
    for (auto& e : d.qev) ck(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "e");
    K::hc_fused_init();
    const size_t T = TMAX;
    d.R = dalloc<float>(T * D); d.R0 = dalloc<float>(T * D);
    d.bo = dalloc<float>(T * N); d.inj = dalloc<float>(T * HC); d.inj2 = dalloc<float>(T * HC); d.lo = dalloc<float>(T * LR);
    d.rs = dalloc<float>(T * HC); d.mixed = dalloc<float>(T * N); d.xn = dalloc<float>(T * D);
    d.qkv = dalloc<float>(T * 8192); d.h = dalloc<float>(T * 8192); d.gate = dalloc<float>(T * 32); d.beta = dalloc<float>(T * 32);
    d.z = dalloc<float>(T * 4096); d.y = dalloc<float>(T * 4096); d.gab = dalloc<float>(2 * T * 32);
    d.qfull = dalloc<float>(T * 16 * 512); d.qcur = dalloc<float>(T * 16 * 256); d.attn = dalloc<float>(T * 4096);
    d.attn32 = dalloc<float>(T * 4096); d.qidx = dalloc<float>(T * 512); d.idxraw = dalloc<float>(T * 128);
    d.max_blocks = ctx / 4 + 8;
    d.scores = dalloc<float>(T * d.max_blocks); d.sel = dalloc<int32_t>(T * CAP); d.step = dalloc<int32_t>(T * K::kStepCount);
    d.attn_scratch = dalloc<float>(T * K::qsa_decode_attn_scratch_floats(CAP, kFull.qs(ctx)));
    d.xq = dalloc<uint8_t>(T * 4096 / 32 * 36 + 64); d.sh_xq = dalloc<uint8_t>(T * 2048 / 32 * 36 + 64);
    d.lgr = dalloc<float>(T * NE); d.shg = dalloc<float>(16); d.wts = dalloc<float>(T * KT);
    d.ids = dalloc<int32_t>(T * KT);
    d.parts = dalloc<float>(T * KT * N); d.shared = dalloc<float>(T * N); d.shgate = dalloc<float>(T * 512); d.shup = dalloc<float>(T * 512);
    d.xh16 = dalloc<uint16_t>(T * N); d.h16 = dalloc<uint16_t>(T * KT * 512);
    d.plan = dalloc<int32_t>(16 * T * KT + 64); d.plan_err = dalloc<uint32_t>(16);
    std::vector<int32_t> ident(NE);
    for (int e = 0; e < NE; ++e) ident[e] = e;
    d.res = dup(ident);
    // synthetic data for the activations
    std::mt19937 rng(11 + id);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> r(T * D);
    for (auto& x : r) x = nd(rng);
    ck(cudaMemcpy(d.R0, r.data(), r.size() * 4, cudaMemcpyHostToDevice), "R0");
    std::vector<float> q(T * 16 * 256), qi(T * 512);
    for (auto& x : q) x = 0.5f * nd(rng);
    for (auto& x : qi) x = nd(rng);
    ck(cudaMemcpy(d.qcur, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "q");
    ck(cudaMemcpy(d.qfull, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "q");
    ck(cudaMemcpy(d.qidx, qi.data(), qi.size() * 4, cudaMemcpyHostToDevice), "qi");
    std::vector<int32_t> st(T * K::kStepCount);
    for (int t = 0; t < (int) T; ++t) K::qsa_step_fill(&st[t * K::kStepCount], ctx + t, kFull.qs(ctx));
    ck(cudaMemcpy(d.step, st.data(), st.size() * 4, cudaMemcpyHostToDevice), "step");
}

// the segment table of a window (T rows = segments of 2 rows, one row when T == 1) and the GDN state it points at
static K::SegRow* seg_table(Dev& d, const Cfg& c, int T) {
    auto key = std::make_pair((int) c.half, T);
    auto it = d.segs.find(key);
    if (it != d.segs.end()) return it->second;
    ck(cudaSetDevice(d.id), "dev");
    if (!d.gstate.count(c.half)) d.gstate[c.half] = dalloc<float>((size_t) 4 * 12 * c.gdn_floats());   // 4 segments x 12 GDN layers
    const int L = T >= 2 ? 2 : 1, nseg = T / L;
    std::vector<K::SegRow> h(T);
    for (int i = 0; i < T; ++i) {
        h[i] = K::SegRow{};
        h[i].j = 1;   // no segment: its blocks exit
        if (i < nseg) {
            h[i].gdn = d.gstate[c.half] + (size_t) i * 12 * c.gdn_floats();
            h[i].row0 = i * L; h[i].j = 0; h[i].n = L; h[i].n_keep = L; h[i].slot = i; h[i].pos = (int32_t) d.ctx;
        }
    }
    return d.segs[key] = dup(h);
}

// ============================================================================ loading
static void fill_synth_blob(uint8_t* b, size_t bytes, std::mt19937_64& rng) {   // valid NVFP4 codes: scale bytes 1.0, random codes
    for (size_t o = 0; o + 16 < bytes; ++o) b[o] = (uint8_t) rng();
    for (size_t o = 0; o + 16 < bytes; o += 36) std::memset(&b[o], 0x38, 4);
    const float tail[4] = {1e-4f, 1e-4f, 1e-4f, 0.f};
    std::memcpy(b + bytes - 16, tail, 16);
}
template<class T> static T* up_bytes(const std::vector<uint8_t>& v) { return (T*) dup(v); }

static const Common& get_common(Dev& d, const Pack& p, int l) {
    auto it = d.common.find(l);
    if (it != d.common.end()) return it->second;
    ck(cudaSetDevice(d.id), "dev");
    Common c{};
    const char* pre[2] = {"hc_attn_", "hc_ffn_"};
    for (int h = 0; h < 2; ++h) {
        auto nm = [&](const char* s) { return std::string(pre[h]) + s + ".weight"; };
        c.hn[h] = up_bytes<float>(p.small(l, nm("norm").c_str(), 1, D * 4, D * 4));
        c.hi[h] = up_bytes<uint16_t>(p.small(l, nm("inject").c_str(), HC, D * 2, D * 2));   // w_inject stays BF16
        for (int up = 0; up < 2; ++up) {   // w_down [LR][D] and w_up [D][LR] as the pack's FP8 rows, registered on this card
            size_t so = 0;
            const std::vector<uint8_t> v = p.hc(l, nm(up ? "up" : "down"), up ? D : LR, up ? LR : D, so);
            uint8_t* codes = up_bytes<uint8_t>(v);
            K::hc_fp8_mix_register(codes, codes, (const uint16_t*) (codes + so));
            (up ? c.hu : c.hd)[h] = codes;
        }
    }
    c.router = up_bytes<uint16_t>(p.small(l, "ffn_gate_inp.weight", NE, N * 2, N * 2));
    c.gi = up_bytes<uint16_t>(p.small(l, "ffn_gate_inp_shexp.weight", 1, N * 2, N * 2));
    if (l % 4 == 3) {   // the indexer's projections stay BF16 in the pack (they are not in dense_i8's native set)
        c.iq = up_bytes<uint16_t>(p.small(l, "indexer.q_proj.weight", 512, N * 2, N * 2));
        c.ik = up_bytes<uint16_t>(p.small(l, "indexer.k_proj.weight", 128, N * 2, N * 2));
    }
    return d.common[l] = c;
}

static Kv make_kv(const Cfg& c, int64_t ctx, std::mt19937& rng) {
    const int64_t cells = ctx + 16, pages = cells / 4, rows = pages * c.nkv * 4;
    Kv k{};
    k.kq = dalloc<int8_t>(rows * 256); k.vq = dalloc<int8_t>(rows * 256);
    ck(cudaMemset(k.kq, 0x07, rows * 256), "kv"); ck(cudaMemset(k.vq, 0x05, rows * 256), "kv");
    std::vector<uint16_t> sc(rows * 4, 0x2400);   // fp16 0.0156
    k.ks = dup(sc); k.vs = dup(sc);
    std::vector<int32_t> pt(pages);
    for (int i = 0; i < pages; ++i) pt[i] = i;
    std::shuffle(pt.begin(), pt.end(), rng);   // a permuted page table
    k.pt = dup(pt);
    std::vector<uint16_t> pk((size_t) (ctx / 4 + 8) * 128), dd(128);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& x : pk) { const __half h = __float2half(nd(rng)); std::memcpy(&x, &h, 2); }
    k.pooled = dup(pk);
    k.dead = dup(dd);
    return k;
}

// one layer's weights in one configuration; `raw`: the layer's 256 real expert blobs (or synthetic) as [256][blob]
static LW make_lw(Dev& d, const Pack& p, const Cfg& c, int l, const std::vector<uint8_t>& raw, const std::vector<float>& lg, std::mt19937& rng,
                  int64_t ctx) {
    ck(cudaSetDevice(d.id), "dev");
    LW w;
    w.c = &c; w.l = l; w.qsa = l % 4 == 3; w.cm = &get_common(d, p, l);
    const int hv = c.hv;
    if (!w.qsa) {   // GDN: row slices take the first rows (real bytes, not the exact head runs: same shapes and bytes)
        w.qkv = up_bytes<void>(p.i8(l, "attn_qkv.weight", c.C, N, N));
        w.z = up_bytes<void>(p.i8(l, "attn_gate.weight", c.ZV, N, N));
        w.out = up_bytes<void>(p.i8(l, "ssm_out.weight", N, 4096, c.ZV));   // the first ZV codes of each row, the row's scale
        w.alpha = up_bytes<uint16_t>(p.small(l, "ssm_alpha.weight", hv, N * 2, N * 2));
        w.beta = up_bytes<uint16_t>(p.small(l, "ssm_beta.weight", hv, N * 2, N * 2));
        w.dt = up_bytes<float>(p.small(l, "ssm_dt.bias", 1, 128, hv * 4));
        w.a = up_bytes<float>(p.small(l, "ssm_a", 1, 128, hv * 4));
        w.conv = up_bytes<float>(p.small(l, "ssm_conv1d.weight", 1, 8192 * 16, (size_t) c.C * 16));
        w.gamma = up_bytes<float>(p.small(l, "ssm_norm.weight", 1, 512, 512));
    } else {
        w.q = up_bytes<void>(p.i8(l, "attn_q.weight", (size_t) c.nh * 512, N, N));
        w.k = up_bytes<void>(p.i8(l, "attn_k.weight", (size_t) c.nkv * 256, N, N));
        w.v = up_bytes<void>(p.i8(l, "attn_v.weight", (size_t) c.nkv * 256, N, N));
        w.o = up_bytes<void>(p.i8(l, "attn_output.weight", N, 4096, (size_t) c.nh * 256));
        w.kv = make_kv(c, ctx, rng);
    }
    w.sg = up_bytes<void>(p.i8(l, "ffn_gate_shexp.weight", c.ff, N, N));
    w.su = up_bytes<void>(p.i8(l, "ffn_up_shexp.weight", c.ff, N, N));
    w.sd = up_bytes<void>(p.i8(l, "ffn_down_shexp.weight", N, 512, c.ff));
    // routed experts: FULL = the real blobs; HALF = gate/up rows [0, ff) and down columns [0, ff) of each (a row slice is contiguous)
    const size_t fb = expert_bytes(512), hb = expert_bytes(c.ff);
    const size_t stride = c.half ? ((hb + 255) & ~(size_t) 255) : ((fb + 255) & ~(size_t) 255);
    std::vector<uint8_t> host((size_t) NE * stride);
    for (int e = 0; e < NE; ++e) {
        const uint8_t* s = raw.data() + (size_t) e * fb;
        uint8_t* t = host.data() + (size_t) e * stride;
        if (!c.half) { std::memcpy(t, s, fb); continue; }
        const size_t gu = (size_t) c.ff * (N / 64 * 36), srcu = (size_t) 512 * (N / 64 * 36), dr = (size_t) c.ff / 64 * 36, sdr = 512 / 64 * 36;
        std::memcpy(t, s, gu);
        std::memcpy(t + gu, s + srcu, gu);
        for (int r = 0; r < N; ++r) std::memcpy(t + 2 * gu + (size_t) r * dr, s + 2 * srcu + (size_t) r * sdr, dr);
        std::memcpy(t + 3 * gu, s + fb - 16, 16);
    }
    w.arena = (uint8_t*) dalloc<uint8_t>(host.size());
    ck(cudaMemcpy(w.arena, host.data(), host.size(), cudaMemcpyHostToDevice), "experts");
    w.stride = stride;
    w.lg = dup(lg);
    return w;
}

// ============================================================================ the layer, as the engine launches it (verify batch window, T <= 8)
static void dense_proj(int bit, const void* w, const void* xq, float* y, int n_in, int n_out, int n, cudaStream_t s) {
    // verify/projection.cpp:25: dense_tc where its mask has the bit and the shape qualifies, else native_mmvq (the pack's projections are all int8 rows)
    const int mask = K::dense_tc_mask() | (n_in == 2048 ? 2 | 32 : 0);
    if ((mask & bit) && K::dense_tc_supported(I8, n_in, n_out, w) && K::dense_tc_type_on(I8)) K::dense_tc(I8, w, xq, y, n_in, n_out, n, s);
    else K::native_mmvq(I8, w, xq, y, n_in, n_out, n, s);
}

// moe_tile.cu's launchers (kHidden = 2048, kFf = 512 there) for any ff: the same kernels and shapes below 256 pairs
using GateUpSmall = xt::TmaCfg<N, 4, 8, 4, true>;
template<int FF> using Down = xt::TmaCfg<FF, 4, 8, 2>;
template<class C> static int grid_of(const void* kern, int items) {
    int dev = 0, sms = 0, per = 0;
    cudaGetDevice(&dev);
    ck(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM), "smem");
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, kern, C::NT, C::SMEM);
    const int resident = sms * (per > 0 ? per : 1);
    return items < resident ? items : resident;
}
static K::NativeExpertLayout layout_of(int ff) {
    K::NativeExpertLayout L;
    L.gu_type = L.d_type = L.up_type = xt::kNvfp4;
    L.n_embd = N; L.n_ff = ff;
    L.gu_row = L.up_row = (size_t) N / 64 * 36;
    L.d_row = (size_t) ff / 64 * 36;
    L.up_off = (size_t) ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = expert_bytes(ff);
    return L;
}
template<int FF> static void moe_tiles(const LW& w, Dev& d, int T, cudaStream_t s) {
    const int32_t* pl = d.plan;
    const long long capx = 64;
    const int32_t* counts = pl; const int32_t* start = pl + 4; const int32_t* dst = start + capx + 1; const int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    xt::Plan P;
    P.ptr = (const unsigned long long*) (pl + ptr_off); P.start = start; P.n_groups = counts; P.dst = dst; P.tok = tok;
    const int pairs = T * KT;
    const K::NativeExpertLayout L = layout_of(FF);
    {
        using C = GateUpSmall;
        auto* kern = xt::gate_up_tma<N, C>;
        const int items = xt::max_tiles(pairs, NE, C::TT) * (2 * FF / C::ROWS);
        K::launch_pdl(kern, dim3((unsigned) grid_of<C>((const void*) kern, items)), dim3(C::NT), (size_t) C::SMEM, s, P, L, (const void*) d.mixed,
                      (uint16_t*) d.h16);
    }
    {
        using C = Down<FF>;
        auto* kern = xt::down_tma<FF, C>;
        const int items = xt::max_tiles(pairs, NE, C::TT) * (N / C::ROWS);
        K::launch_pdl(kern, dim3((unsigned) grid_of<C>((const void*) kern, items)), dim3(C::NT), (size_t) C::SMEM, s, P, L, (const uint16_t*) d.h16,
                      d.parts);
    }
    (void) w;
}

using ArHook = void (*)(Dev&, float* bo, int T, int idx, void* user);
struct Unit {   // what a graph records
    std::vector<const LW*> layers;
    int T = 1;
    ArHook ar = nullptr;   // called after the mixer's out projection and after the combine, on bo
    void* user = nullptr;
};

static K::HcFusedArgs hc_args(Dev& d, const LW& w, int half, int T, const float* injp, float* injo, bool q8) {
    K::HcFusedArgs h;
    h.n_embd = N; h.T = T; h.R = d.R; h.R_out = d.R; h.apply = true; h.bo_prev = d.bo; h.inj_prev = injp;
    h.w_norm = w.cm->hn[half]; h.w_down = (const uint16_t*) w.cm->hd[half]; h.w_up = (const uint16_t*) w.cm->hu[half]; h.w_inject = w.cm->hi[half];
    h.eps = EPS; h.lo = d.lo; h.rs = d.rs; h.inject_out = injo; h.mixed = d.mixed; h.xn = d.xn;
    if (q8) h.xq = d.xq;
    return h;
}

static void rec_layer(Dev& d, const Unit& u, const LW& w, int gi, int idx) {
    const Cfg& c = *w.c;
    const int T = u.T;
    cudaStream_t cs = d.cs;
    {   // H1: hc read #1 (q8_1 rows of `mixed` for the projections)
        PdlScope ps(true, true);
        K::hc_fused_read(hc_args(d, w, 0, T, d.inj2, d.inj, true), cs);
    }
    if (!w.qsa) {   // ---- GDN (record_gdn.cpp:66-93, the batch window's in-place split recurrence)
        PdlScope ps(true);
        K::DecRecArgs ra;
        ra.qkv = d.qkv; ra.conv_w = w.conv; ra.x = d.mixed; ra.w_alpha = w.alpha; ra.w_beta = w.beta; ra.dt = w.dt; ra.ssm_a = w.a;
        ra.z = d.z; ra.gamma = w.gamma; ra.h = d.h; ra.gate = d.gate; ra.beta = d.beta; ra.yq = d.xq; ra.y = nullptr;
        ra.C = c.C; ra.n_embd = N; ra.h_k = c.hk; ra.h_v = c.hv; ra.eps = EPS; ra.gate_act = K::GdnGate::Silu;
        ra.o = d.y; ra.single_in_place = true;
        K::dec_gdn_gates(ra, T, d.gab, cs);
        // (record_gdn.cpp:62-66, 84-90: the pair launch where the types and the 16-byte alignment qualify, else two projections)
        if (K::dense_tc_pair_supported(I8, I8, N) && ((uintptr_t) w.qkv & 15) == 0 && ((uintptr_t) w.z & 15) == 0)
            K::dense_tc_pair(I8, w.qkv, d.qkv, c.C, I8, w.z, d.z, c.ZV, d.xq, N, T, cs);
        else { dense_proj(1, w.qkv, d.xq, d.qkv, N, c.C, T, cs); dense_proj(2, w.z, d.xq, d.z, N, c.ZV, T, cs); }
        K::dec_gdn_rec_seg_split(ra, seg_table(d, c, T), (size_t) gi * c.gdn_floats(), T, std::min(T, 8), T, cs, nullptr, 0, 0, d.gab);
        dense_proj(4, w.out, d.xq, d.bo, c.ZV, N, T, cs);
    } else {   // ---- QSA (record_qsa.cpp qsaf_wide branch; q_post / kv_post / append kernels are NOT launched, see NOTES.md)
        const K::QsaShapes s = c.qs(d.ctx);
        cudaEventRecord(d.qev[0], cs);
        for (auto q : d.qs) cudaStreamWaitEvent(q, d.qev[0], 0);
        { PdlScope pz(true, true); K::bf16_gemv_fp32_mmvf_multi(d.mixed, N, w.cm->iq, d.qidx, 512, N, 512, T, d.qs[1]); }
        cudaEventRecord(d.qev[4], d.qs[1]);
        { PdlScope pz(true, true); dense_proj(32, w.v, d.xq, d.z, N, c.nkv * 256, T, d.qs[1]); }
        cudaEventRecord(d.qev[1], d.qs[1]);
        { PdlScope pz(true, true); K::bf16_gemv_fp32_mmvf_multi(d.mixed, N, w.cm->ik, d.idxraw, 128, N, 128, T, d.qs[2]); }
        cudaStreamWaitEvent(d.qs[2], d.qev[4], 0);
        if (!g_no_qsa_core) {
            { PdlScope pb(true); K::qsa_block_scores(w.kv.pooled, w.kv.dead, d.qidx, d.step, T, d.max_blocks, s, d.scores, d.qs[2], -1, true); }
            { PdlScope pt(true); K::qsa_block_topk(d.scores, d.step, T, d.max_blocks, CAP, s, d.sel, d.qs[2]); }
        }
        cudaEventRecord(d.qev[2], d.qs[2]);
        { PdlScope pz(true, true); dense_proj(32, w.k, d.xq, d.y, N, c.nkv * 256, T, d.qs[0]); }
        cudaStreamWaitEvent(d.qs[0], d.qev[1], 0);
        cudaEventRecord(d.qev[3], d.qs[0]);
        { PdlScope pq(true); dense_proj(8, w.q, d.xq, d.qfull, N, c.nh * 512, T, cs); }
        cudaStreamWaitEvent(cs, d.qev[3], 0);
        cudaStreamWaitEvent(cs, d.qev[2], 0);
        K::QsaAttnPools pools;
        pools.k_q = w.kv.kq; pools.v_q = w.kv.vq; pools.k_scale = w.kv.ks; pools.v_scale = w.kv.vs; pools.page_table = w.kv.pt;
        if (!g_no_qsa_core) {
            if (!K::qsa_dec_attn_supported(pools, s)) throw std::runtime_error("qsa_dec_attn_supported refuses the bench's int8 pools / shapes");
            PdlScope pa(true);
            K::qsa_dec_attn(d.qcur, pools, d.sel, d.step, CAP, s, d.attn_scratch, d.attn, T, cs, d.qfull, d.attn32, d.xq);
        } else {   // the merge would have written the gated rows' q8_1: one quantize of the (static) attn32 rows keeps the out projection's input valid
            PdlScope pa(true);
            K::native_quantize_q8_1(d.attn32, d.xq, c.nh * 256, T, cs);
        }
        PdlScope po(true);
        dense_proj(16, w.o, d.xq, d.bo, c.nh * 256, N, T, cs);
    }
    if (u.ar) u.ar(d, d.bo, T, idx * 2, u.user);   // sum point 1: the mixer's out projection into bo_
    {   // H2: hc read #2 folds bo_ (the summed mixer output)
        PdlScope ps(true, u.ar != nullptr);
        K::hc_fused_read(hc_args(d, w, 1, T, d.inj, d.inj2, false), cs);
    }
    // ---- FFN half (record_layer.cpp:362-540, record_moe.cpp:post): router pair GEMV, planned routing, experts, shared expert (side stream), combine
    const bool fused1 = false;   // the fused one-token shared expert (native_shexp_q6k_ok) is Q6_K only: int8 rows take the multi path at every T
    cudaEventRecord(d.fork, cs);
    cudaStreamWaitEvent(d.sh, d.fork, 0);
    {
        PdlScope ps(true, true);
        if (!fused1) K::bf16_gemv_fp32_mmvf_pair(d.mixed, N, w.cm->router, d.lgr, NE, NE, w.cm->gi, d.shg, 1, 1, N, T, cs);
        else K::bf16_gemv_fp32_mmvf_multi(d.mixed, N, w.cm->router, d.lgr, NE, N, NE, T, cs);
        if (!fused1) cudaEventRecord(d.rg, cs);
        K::ResidentPlanArgs pa;   // synthetic top-8 from w.lg (the GEMV above is timed but its logits are not the routing)
        pa.res = d.res; pa.n_expert = NE; pa.cache_base = w.arena; pa.slot_off = nullptr; pa.blob = (long long) w.stride;
        pa.plan = d.plan; pa.capx = 64; pa.plan_err = d.plan_err;
        K::native_router_plan(w.lg, d.ids, d.wts, T, NE, KT, true, pa, cs);
    }
    {
        PdlScope ps(false);
        K::NativeSharedWeights nsw;
        nsw.gate_type = nsw.up_type = nsw.down_type = I8;
        nsw.gate_data = w.sg; nsw.up_data = w.su; nsw.down_data = w.sd; nsw.q8_1 = d.sh_xq;
        K::shared_expert_multi(T, d.mixed, nsw, fused1 ? w.cm->gi : nullptr, d.shgate, d.shup, d.shg, d.shared, N, c.ff, d.sh,
                               fused1 ? nullptr : (void*) d.rg);
        cudaEventRecord(d.join, d.sh);
    }
    {
        PdlScope ps(true);
        if (c.ff == 512) moe_tiles<512>(w, d, T, cs); else moe_tiles<256>(w, d, T, cs);
    }
    cudaStreamWaitEvent(cs, d.join, 0);
    K::native_moe_combine_multi(d.parts, d.wts, d.shared, d.bo, N, KT, T, cs);
    if (u.ar) u.ar(d, d.bo, T, idx * 2 + 1, u.user);   // sum point 2: the combine into bo_
}

static void rec_unit(Dev& d, const Unit& u) {
    ck(cudaMemcpyAsync(d.R, d.R0, (size_t) u.T * D * 4, cudaMemcpyDeviceToDevice, d.cs), "R");   // each replay starts from the same R, bo, inj
    ck(cudaMemsetAsync(d.bo, 0, (size_t) u.T * N * 4, d.cs), "bo");
    ck(cudaMemsetAsync(d.inj, 0, (size_t) u.T * HC * 4, d.cs), "inj");
    ck(cudaMemsetAsync(d.inj2, 0, (size_t) u.T * HC * 4, d.cs), "inj2");
    int gi = 0, idx = 0;
    for (const LW* w : u.layers) { rec_layer(d, u, *w, w->qsa ? 0 : gi, idx++); if (!w->qsa) ++gi; }
}

// ============================================================================ cross-card sum
__device__ __forceinline__ unsigned long long gtimer() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__global__ void tp_epoch(unsigned* e) { ++*e; }   // once per graph replay: every block of every reduction reads a stable epoch
// block b of B: its slice of `in` goes to the PEER's receive buffer (P2P stores), fence, release the peer's flag b; then spin on OWN flag b
// (timeout 200 ms: sets *err and goes on), out = local + received.  Receive buffers alternate by seq parity (the peer may be one reduction ahead).
template<bool BF>
__global__ void __launch_bounds__(256) tp_allreduce(const float* in, float* out, int n, ArCtx c, int idx, int per) {
    const unsigned seq = (__ldcg(c.epoch) - 1) * (unsigned) per + (unsigned) idx + 1;
    const int par = (int) (seq & 1u), b = (int) blockIdx.x, nb = (int) gridDim.x;
    const int n4 = n / 4, per_b = (n4 + nb - 1) / nb, lo = b * per_b, hi = min(n4, lo + per_b);
    for (int i = lo + (int) threadIdx.x; i < hi; i += blockDim.x) {
        const float4 v = reinterpret_cast<const float4*>(in)[i];
        if (BF) {
            const uint2 p = make_uint2((uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(v.x)) | ((uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(v.y)) << 16),
                                       (uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(v.z)) | ((uint32_t) __bfloat16_as_ushort(__float2bfloat16_rn(v.w)) << 16));
            reinterpret_cast<uint2*>(c.peer_recv[par])[i] = p;
        } else {
            reinterpret_cast<float4*>(c.peer_recv[par])[i] = v;
        }
    }
    __threadfence_system();
    __syncthreads();
    __shared__ int s_ok;
    if (threadIdx.x == 0) {
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(c.peer_flag + b), "r"(seq) : "memory");
        const unsigned long long t0 = gtimer();
        unsigned f = 0;
        int ok = 1;
        for (;;) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(f) : "l"(c.flag + b) : "memory");
            if ((int) (f - seq) >= 0) break;
            if (gtimer() - t0 > 200000000ull) { atomicExch(c.err, seq); ok = 0; break; }
        }
        s_ok = ok;
    }
    __syncthreads();
    if (!s_ok) return;
    for (int i = lo + (int) threadIdx.x; i < hi; i += blockDim.x) {
        float4 a = reinterpret_cast<const float4*>(in)[i], r;
        if (BF) {
            const uint2 p = __ldcg(reinterpret_cast<const uint2*>(c.recv[par]) + i);
            r = make_float4(__uint_as_float(p.x << 16), __uint_as_float(p.x & 0xffff0000u), __uint_as_float(p.y << 16), __uint_as_float(p.y & 0xffff0000u));
            a = make_float4(__bfloat162float(__float2bfloat16_rn(a.x)), __bfloat162float(__float2bfloat16_rn(a.y)),
                            __bfloat162float(__float2bfloat16_rn(a.z)), __bfloat162float(__float2bfloat16_rn(a.w)));
        } else {
            r = __ldcg(reinterpret_cast<const float4*>(c.recv[par]) + i);
        }
        reinterpret_cast<float4*>(out)[i] = make_float4(a.x + r.x, a.y + r.y, a.z + r.z, a.w + r.w);
    }
}
__global__ void dummy_kernel(const float4* a, float4* b, size_t n4) {   // memory-bound filler between reductions
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) { float4 v = a[i]; v.x += 1.f; b[i] = v; }
}

struct ArCfg { int B = 8; bool bf = false; };
static void launch_ar(Dev& d, const float* in, float* out, int n, int B, bool bf, int idx, int per, cudaStream_t s) {
    if (bf) tp_allreduce<true><<<B, 256, 0, s>>>(in, out, n, d.ar, idx, per);
    else tp_allreduce<false><<<B, 256, 0, s>>>(in, out, n, d.ar, idx, per);
}
static ArCfg g_ar;   // the TP graph's setting
static void tp_hook(Dev& d, float* bo, int T, int idx, void*) { launch_ar(d, bo, bo, T * N, g_ar.B, g_ar.bf, idx, 32, d.cs); }

static void ar_init(Dev& a, Dev& b) {
    for (Dev* x : {&a, &b}) {
        ck(cudaSetDevice(x->id), "dev");
        for (int i = 0; i < 2; ++i) x->ar.recv[i] = dalloc<float>(TMAX * N);
        x->ar.flag = dalloc<unsigned>(64); x->ar.epoch = dalloc<unsigned>(1); x->ar.err = dalloc<unsigned>(1);
    }
    a.ar.peer_flag = b.ar.flag; b.ar.peer_flag = a.ar.flag;
    for (int i = 0; i < 2; ++i) { a.ar.peer_recv[i] = b.ar.recv[i]; b.ar.peer_recv[i] = a.ar.recv[i]; }
    int ok = 0;
    for (Dev* x : {&a, &b}) {
        ck(cudaSetDevice(x->id), "dev");
        cudaDeviceCanAccessPeer(&ok, x->id, x == &a ? b.id : a.id);
        if (!ok) { std::fprintf(stderr, "no P2P between the cards\n"); std::exit(2); }
        const cudaError_t e = cudaDeviceEnablePeerAccess(x == &a ? b.id : a.id, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) ck(e, "peer access");
        cudaGetLastError();
    }
}

// ============================================================================ graphs and timing
struct G { cudaGraphExec_t ex = nullptr; };
template<class F> static cudaGraphExec_t capture(Dev& d, F&& fn, bool warm = true) {
    ck(cudaSetDevice(d.id), "dev");
    if (warm) { fn(); ck(cudaDeviceSynchronize(), "warm"); }
    cudaGraph_t g;
    ck(cudaStreamBeginCapture(d.cs, cudaStreamCaptureModeGlobal), "capture");
    try { fn(); }
    catch (...) {   // leave the stream out of capture mode so the next graph / part can run
        cudaGraph_t junk = nullptr;
        cudaStreamEndCapture(d.cs, &junk);
        if (junk) cudaGraphDestroy(junk);
        cudaGetLastError();
        throw;
    }
    ck(cudaStreamEndCapture(d.cs, &g), "end capture");
    cudaGraphExec_t ex;
    ck(cudaGraphInstantiate(&ex, g, 0), "instantiate");
    cudaGraphDestroy(g);
    ck(cudaGraphUpload(ex, d.cs), "upload");   // the first launch of two cards' graphs must not be slow: a reduction spins for its peer
    ck(cudaStreamSynchronize(d.cs), "upload sync");
    return ex;
}
static float med(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static float p90(std::vector<float> v) { std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, (size_t) (v.size() * 0.9))]; }
static void time_one(Dev& d, cudaGraphExec_t ex, int reps, std::vector<float>& ms) {
    ck(cudaSetDevice(d.id), "dev");
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i) cudaGraphLaunch(ex, d.cs);
    ck(cudaStreamSynchronize(d.cs), "warm");
    for (int i = 0; i < reps; ++i) {
        cudaEventRecord(a, d.cs);
        cudaGraphLaunch(ex, d.cs);
        cudaEventRecord(b, d.cs);
        ck(cudaEventSynchronize(b), "time");
        float m;
        cudaEventElapsedTime(&m, a, b);
        ms.push_back(m);
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
}
// both cards' graphs back to back from this thread, `reps` times after 3 warm-ups; ms[i]: card i's own graph time per rep
static void run_pair(Dev* dv, cudaGraphExec_t* ex, int reps, std::vector<float>* ms) {
    for (int r = 0; r < reps + 3; ++r) {
        cudaEvent_t e[2][2];
        for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(dv[i].id), "dev"); cudaEventCreate(&e[i][0]); cudaEventCreate(&e[i][1]); }
        for (int i = 0; i < 2; ++i) {
            ck(cudaSetDevice(dv[i].id), "dev");
            cudaEventRecord(e[i][0], dv[i].cs);
            cudaGraphLaunch(ex[i], dv[i].cs);
            cudaEventRecord(e[i][1], dv[i].cs);
        }
        for (int i = 0; i < 2; ++i) {
            ck(cudaEventSynchronize(e[i][1]), "sync");
            float m;
            cudaEventElapsedTime(&m, e[i][0], e[i][1]);
            if (r >= 3) ms[i].push_back(m);
            cudaEventDestroy(e[i][0]); cudaEventDestroy(e[i][1]);
        }
    }
}
static void result(const char* part, const char* variant, int T, const char* dev, const std::vector<float>& ms, const char* extra = "") {
    const bool qsa = std::strcmp(part, "reduce") != 0 && std::strcmp(part, "prefill") != 0;
    std::printf("RESULT part=%s variant=%s%s T=%d dev=%s ms_med=%.4f ms_p90=%.4f %s\n", part, variant, qsa && g_no_qsa_core ? "_noqsa" : "", T, dev, med(ms), p90(ms), extra);
    std::fflush(stdout);
}
static bool finite_dev(const float* d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost), "chk");
    for (float x : h) if (!std::isfinite(x)) return false;
    return true;
}

// ---- part=reduce: N back-to-back reductions per graph, optionally a calibrated ~50 us kernel (skew +-10% between cards) in between
struct Fill { float4 *a = nullptr, *b = nullptr; size_t n4 = 0; };
static Fill make_fill(Dev& d, double target_us, double scale) {
    ck(cudaSetDevice(d.id), "dev");
    Fill f;
    f.a = dalloc<float4>(1 << 20); f.b = dalloc<float4>(1 << 20);   // 16 MB each: past the L2 of one card at the larger sizes
    size_t n4 = 1 << 19;
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int it = 0; it < 4; ++it) {   // converge on target_us * scale
        float ms = 0;
        for (int i = 0; i < 5; ++i) {
            cudaEventRecord(e0, d.cs);
            dummy_kernel<<<256, 256, 0, d.cs>>>(f.a, f.b, n4);
            cudaEventRecord(e1, d.cs);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms, e0, e1);
        }
        n4 = (size_t) std::min<double>(1 << 20, std::max(1024.0, n4 * (target_us * scale) / (ms * 1000.0)));
    }
    f.n4 = n4;
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return f;
}

static void part_reduce(Dev& a, Dev& b, const std::vector<int>& Ts, const std::vector<int>& Bs, int reps) {
    Dev dv_[2] = {a, b};   // (copies: the graphs and buffers are device handles)
    Dev* dv[2] = {&dv_[0], &dv_[1]};
    constexpr int NR = 32;
    Fill fill[2] = {make_fill(a, 50, 0.9), make_fill(b, 50, 1.1)};
    float *in[2], *out[2];
    for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(dv[i]->id), "dev"); in[i] = dalloc<float>(TMAX * N); out[i] = dalloc<float>(TMAX * N); }
    // the fill kernels alone (32 in a graph) per card
    double fill_us[2];
    for (int i = 0; i < 2; ++i) {
        cudaGraphExec_t ex = capture(*dv[i], [&] { for (int r = 0; r < NR; ++r) dummy_kernel<<<256, 256, 0, dv[i]->cs>>>(fill[i].a, fill[i].b, fill[i].n4); });
        std::vector<float> ms;
        time_one(*dv[i], ex, reps, ms);
        fill_us[i] = med(ms) * 1000.0 / NR;
        std::printf("fill dev=%d alone %.2f us per kernel\n", dv[i]->id, fill_us[i]);
    }
    for (int bf = 0; bf < 2; ++bf)
        for (int B : Bs)
            for (int T : Ts) {
                std::vector<float> hin[2];
                for (int i = 0; i < 2; ++i) {
                    hin[i].resize((size_t) T * N);
                    for (size_t k = 0; k < hin[i].size(); ++k) hin[i][k] = (float) ((k * 7 + i * 13) % 97) * 0.37f - 11.f + 1e-3f * (float) i;
                    ck(cudaSetDevice(dv[i]->id), "dev");
                    ck(cudaMemcpy(in[i], hin[i].data(), hin[i].size() * 4, cudaMemcpyHostToDevice), "in");
                }
                for (int withfill = 0; withfill < 2; ++withfill) {
                    cudaGraphExec_t ex[2];
                    for (int i = 0; i < 2; ++i) {
                        Dev& d = *dv[i];
                        ex[i] = capture(d, [&] {
                            tp_epoch<<<1, 1, 0, d.cs>>>(d.ar.epoch);
                            for (int r = 0; r < NR; ++r) {
                                launch_ar(d, in[i], out[i], T * N, B, bf != 0, r, NR, d.cs);
                                if (withfill) dummy_kernel<<<256, 256, 0, d.cs>>>(fill[i].a, fill[i].b, fill[i].n4);
                            }
                        }, false);   // no eager warm-up: it would wait for the peer; the kernels have no lazy state
                    }
                    std::vector<float> ms[2];
                    run_pair(dv_, ex, reps, ms);
                    unsigned err[2] = {0, 0};
                    for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(dv[i]->id), "dev"); ck(cudaMemcpy(&err[i], dv[i]->ar.err, 4, cudaMemcpyDeviceToHost), "err"); }
                    if (err[0] || err[1]) { std::printf("ERROR reduce timeout seq=%u/%u (B=%d T=%d)\n", err[0], err[1], B, T); std::exit(3); }
                    // numerics: both cards hold the same sum
                    bool ok = true;
                    std::vector<float> o[2];
                    for (int i = 0; i < 2; ++i) { o[i].resize((size_t) T * N); ck(cudaSetDevice(dv[i]->id), "dev"); ck(cudaMemcpy(o[i].data(), out[i], o[i].size() * 4, cudaMemcpyDeviceToHost), "out"); }
                    for (size_t k = 0; k < o[0].size(); ++k) {
                        const float x = bf ? bf16_to_f(bf16_of(hin[0][k])) : hin[0][k], y = bf ? bf16_to_f(bf16_of(hin[1][k])) : hin[1][k];
                        if (o[0][k] != x + y || o[1][k] != x + y) { ok = false; break; }
                    }
                    const double us0 = med(ms[0]) * 1000.0 / NR - (withfill ? fill_us[0] : 0), us1 = med(ms[1]) * 1000.0 / NR - (withfill ? fill_us[1] : 0);
                    char var[64], ex_[128];
                    std::snprintf(var, sizeof var, "ar_%s_B%d%s", bf ? "bf16" : "fp32", B, withfill ? "_fill" : "");
                    std::snprintf(ex_, sizeof ex_, "us_per_red=%.2f verify=%s", std::max(us0, us1), ok ? "ok" : "FAIL");
                    result("reduce", var, T, "01", ms[0], ex_);
                    for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(dv[i]->id), "dev"); cudaGraphExecDestroy(ex[i]); }
                    std::printf("TABLE reduce wire=%s B=%d T=%d fill=%d  us/reduction dev0=%.2f dev1=%.2f verify=%s\n", bf ? "bf16" : "fp32", B, T, withfill, us0, us1, ok ? "ok" : "FAIL");
                }
            }
}

// ---- part=prefill: the cross-card sum of one prefill chunk's [C][2048] fp32 partial.  Eager streams and events (prefill is not graph-captured), synthetic data.
// Both cards run every measurement at once; a gate kernel on each card spins on a host flag so both start together, whatever the launch skew.
constexpr int PF_MAXS = 8, PF_SM = 64, PF_HOST_MIB = 128;   // sub-chunks, blocks of the SM-store kernels, size of one host<->device copy
constexpr size_t PF_SPLIT_BYTES = 64u << 20;                // split-K scratch of the GEMM (the engine hands it its dequantization scratch)
namespace i8g = basalt::prefill::i8;

__global__ void pf_gate(const volatile unsigned* g) {   // holds a card's streams until the host has queued both cards' work (5 s cap)
    unsigned long long t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); } while (*g == 0 && t - t0 < 5000000000ull);
}
__device__ __forceinline__ uint2 pf_pack4(float4 v) {
    auto h = [](float x) { return (unsigned) __bfloat16_as_ushort(__float2bfloat16_rn(x)); };
    return make_uint2(h(v.x) | (h(v.y) << 16), h(v.z) | (h(v.w) << 16));
}
__device__ __forceinline__ float4 pf_unpack4(uint2 u) {
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xffff0000u), __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xffff0000u));
}
__global__ void pf_copy32(const float4* in, float4* out, size_t n4) {   // the wire stores of the `sm` mechanism (out: the peer's buffer)
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) out[i] = in[i];
}
__global__ void pf_pack16(const float4* in, uint2* out, size_t n4) {   // fp32 -> bf16 wire: the `ce` pack (out: local) and the `sm` bf16 stores (out: the peer's)
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) out[i] = pf_pack4(in[i]);
}
__global__ void pf_add32(const float4* own, const float4* rx, float4* out, size_t n4) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const float4 a = own[i], b = rx[i];
        out[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}
__global__ void pf_add16(const float4* own, const uint2* rx, float4* out, size_t n4) {   // bf16(own) + bf16(peer): both cards get the same bits
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const float4 a = pf_unpack4(pf_pack4(own[i])), b = pf_unpack4(rx[i]);
        out[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}
static unsigned pf_grid(size_t n4) { return (unsigned) std::min<size_t>((n4 + 255) / 256, 1024); }

struct Pf {   // one card
    int id = 0;
    cudaStream_t gs, xs, as, cs, hs, ds;   // gate, exchange sends, exchange adds, compute, host->device, device->host
    cudaEvent_t t0, sent[PF_MAXS], dx, dc, dh, dd;
    float *own, *out;               // the partial, the sum
    void *rx, *wire;                // where the peer puts its wire data, this card's bf16 pack (`ce`)
    void *hin, *hout, *din, *dout;  // pinned host buffers and device buffers of the host copies
    int8_t* w;                      // int8 weights [kFull.C + kFull.ZV rows][2048] (the GDN qkv + z rows of one full layer) and their row scales
    float* ws;
    void *act, *y, *split;          // activation plane, bf16 outputs, split-K scratch
};
struct PfJob {   // what one repetition runs on both cards, all started together
    int C = 0, S = 0, R = 0;   // rows; sub-chunks (0: no exchange); GEMM runs (0: none)
    bool bf = true, sm = false, host = false;   // bf16 wire; SM stores (else copy engine); 128 MiB H2D + 128 MiB D2H
    int g0 = 0, g1 = 0;        // the GEMM's two segments' rows
};
struct PfT { float x = -1, c = -1, h = -1, d = -1; };   // ms from the start gate to the exchange's last add / the GEMMs' end / the H2D's end / the D2H's end
struct PfV { std::vector<float> x, c, h, d; };

static void pf_init(Pf& p, int id, int cmax, const std::vector<int8_t>& codes, const std::vector<float>& wscale, const std::vector<float>* hin) {
    ck(cudaSetDevice(id), "dev");
    p.id = id;
    for (cudaStream_t* s : {&p.gs, &p.xs, &p.as, &p.cs, &p.hs, &p.ds}) ck(cudaStreamCreateWithFlags(s, cudaStreamNonBlocking), "stream");
    for (cudaEvent_t* e : {&p.t0, &p.dx, &p.dc, &p.dh, &p.dd}) ck(cudaEventCreate(e), "event");
    for (cudaEvent_t& e : p.sent) ck(cudaEventCreate(&e), "event");
    p.own = dalloc<float>((size_t) cmax * N); p.out = dalloc<float>((size_t) cmax * N);
    p.rx = dalloc<float>((size_t) cmax * N); p.wire = dalloc<uint16_t>((size_t) cmax * N);
    if (hin) ck(cudaMemcpy(p.own, hin->data(), hin->size() * 4, cudaMemcpyHostToDevice), "own");
    const size_t hb = (size_t) PF_HOST_MIB << 20, rows = (size_t) kFull.C + kFull.ZV;
    ck(cudaMallocHost(&p.hin, hb), "pinned"); ck(cudaMallocHost(&p.hout, hb), "pinned");
    std::memset(p.hin, 0x5a, hb);
    p.din = dalloc<uint8_t>(hb); p.dout = dalloc<uint8_t>(hb);
    p.w = dalloc<int8_t>(rows * N); p.ws = dalloc<float>(rows);
    p.act = dalloc<uint8_t>(i8g::plane_bytes(cmax, N)); p.y = dalloc<uint16_t>((size_t) cmax * rows); p.split = dalloc<uint8_t>(PF_SPLIT_BYTES);
    ck(cudaMemcpy(p.w, codes.data(), rows * N, cudaMemcpyHostToDevice), "w");
    ck(cudaMemcpy(p.ws, wscale.data(), rows * 4, cudaMemcpyHostToDevice), "w scales");
    ck(cudaMemcpy(p.act, codes.data() + rows * N, (size_t) cmax * N, cudaMemcpyHostToDevice), "act");
}
static void pf_set_act(Pf* p, int C) {   // the activation plane's row scales sit right behind its C rows of codes
    std::vector<float> sc(C);
    for (int i = 0; i < C; ++i) sc[i] = 0.004f * (float) (1 + i % 5);
    for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(p[i].id), "dev"); ck(cudaMemcpy(i8g::plane_scales(p[i].act, C, N), sc.data(), (size_t) C * 4, cudaMemcpyHostToDevice), "act scales"); }
}

static void pf_gemm(Pf& me, int C, int g0, int g1) {   // the engine's gemm_kernel (what Gemm::i8_multi launches after its quantize): two segments in one launch, bf16 outputs
    const i8g::Segment sg[2] = {{me.w, g0, me.y, g0, me.ws}, {me.w + (size_t) kFull.C * N, g1, (char*) me.y + (size_t) C * g0 * 2, g1, me.ws + kFull.C}};
    i8g::gemm_segmented(sg, 2, N, me.act, C, i8g::Epilogue::StoreBF16, me.cs, me.split, PF_SPLIT_BYTES);
}
// phase 1 on a card: the gate, then the sends of every sub-chunk (each recorded as an event the peer's add waits for)
static void pf_send(Pf& me, Pf& peer, const PfJob& j, unsigned* flag) {
    ck(cudaSetDevice(me.id), "dev");
    pf_gate<<<1, 1, 0, me.gs>>>(flag);
    ck(cudaEventRecord(me.t0, me.gs), "t0");
    for (cudaStream_t s : {me.xs, me.as, me.cs, me.hs, me.ds}) ck(cudaStreamWaitEvent(s, me.t0, 0), "gate");
    if (j.S <= 0) return;
    const size_t n = (size_t) (j.C / j.S) * N, n4 = n / 4, esz = j.bf ? 2 : 4;
    for (int s = 0; s < j.S; ++s) {
        const float* src = me.own + s * n;
        char* dst = (char*) peer.rx + s * n * esz;   // the peer's receive buffer, through the peer pointer
        if (j.sm && j.bf) pf_pack16<<<PF_SM, 256, 0, me.xs>>>((const float4*) src, (uint2*) dst, n4);
        else if (j.sm) pf_copy32<<<PF_SM, 256, 0, me.xs>>>((const float4*) src, (float4*) dst, n4);
        else if (j.bf) {
            char* wire = (char*) me.wire + s * n * 2;
            pf_pack16<<<pf_grid(n4), 256, 0, me.xs>>>((const float4*) src, (uint2*) wire, n4);
            ck(cudaMemcpyPeerAsync(dst, peer.id, wire, me.id, n * 2, me.xs), "peer copy");
        } else ck(cudaMemcpyPeerAsync(dst, peer.id, src, me.id, n * 4, me.xs), "peer copy");
        ck(cudaEventRecord(me.sent[s], me.xs), "sent");
    }
}
// phase 2: the adds (each after the peer's send of its sub-chunk), the GEMMs, the host copies
static void pf_rest(Pf& me, Pf& peer, const PfJob& j) {
    ck(cudaSetDevice(me.id), "dev");
    if (j.S > 0) {
        const size_t n = (size_t) (j.C / j.S) * N, n4 = n / 4;
        for (int s = 0; s < j.S; ++s) {
            ck(cudaStreamWaitEvent(me.as, peer.sent[s], 0), "peer sent");
            if (j.bf) pf_add16<<<pf_grid(n4), 256, 0, me.as>>>((const float4*) (me.own + s * n), (const uint2*) me.rx + s * n4, (float4*) (me.out + s * n), n4);
            else pf_add32<<<pf_grid(n4), 256, 0, me.as>>>((const float4*) (me.own + s * n), (const float4*) me.rx + s * n4, (float4*) (me.out + s * n), n4);
        }
        ck(cudaEventRecord(me.dx, me.as), "dx");
    }
    if (j.R > 0) {
        for (int r = 0; r < j.R; ++r) pf_gemm(me, j.C, j.g0, j.g1);
        ck(cudaGetLastError(), "gemm");
        ck(cudaEventRecord(me.dc, me.cs), "dc");
    }
    if (j.host) {
        const size_t hb = (size_t) PF_HOST_MIB << 20;
        ck(cudaMemcpyAsync(me.din, me.hin, hb, cudaMemcpyHostToDevice, me.hs), "h2d");
        ck(cudaEventRecord(me.dh, me.hs), "dh");
        ck(cudaMemcpyAsync(me.hout, me.dout, hb, cudaMemcpyDeviceToHost, me.ds), "d2h");
        ck(cudaEventRecord(me.dd, me.ds), "dd");
    }
}
static void pf_rep(Pf* p, const PfJob& j, unsigned* flag, PfT* t) {
    __atomic_store_n(flag, 0u, __ATOMIC_SEQ_CST);
    pf_send(p[0], p[1], j, flag); pf_send(p[1], p[0], j, flag);   // both cards' sends are queued before either card's adds wait on them
    pf_rest(p[0], p[1], j); pf_rest(p[1], p[0], j);
    __atomic_store_n(flag, 1u, __ATOMIC_SEQ_CST);                 // go
    for (int i = 0; i < 2; ++i) {
        ck(cudaSetDevice(p[i].id), "dev");
        auto ms = [&](cudaEvent_t e) { float m = 0; ck(cudaEventSynchronize(e), "time"); cudaEventElapsedTime(&m, p[i].t0, e); return m; };
        PfT r;
        if (j.S > 0) r.x = ms(p[i].dx);
        if (j.R > 0) r.c = ms(p[i].dc);
        if (j.host) { r.h = ms(p[i].dh); r.d = ms(p[i].dd); }
        ck(cudaDeviceSynchronize(), "sync");
        if (t) t[i] = r;
    }
}
static void pf_run(Pf* p, const PfJob& j, unsigned* flag, int reps, PfV* v) {
    for (int r = 0; r < reps + 3; ++r) {
        PfT t[2];
        pf_rep(p, j, flag, t);
        if (r < 3) continue;
        for (int i = 0; i < 2; ++i) { v[i].x.push_back(t[i].x); v[i].c.push_back(t[i].c); v[i].h.push_back(t[i].h); v[i].d.push_back(t[i].d); }
    }
}
// one sum on both cards against the host's sum of the two partials (fp32: exact; bf16: both partials rounded to bf16)
static bool pf_verify(Pf* p, const std::vector<float>* hin, int C, int S, bool bf, bool sm, unsigned* flag) {
    const size_t n = (size_t) C * N;
    for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(p[i].id), "dev"); ck(cudaMemset(p[i].out, 0xff, n * 4), "poison"); }   // NaN: an add that never ran fails
    PfJob j;
    j.C = C; j.S = S; j.bf = bf; j.sm = sm;
    pf_rep(p, j, flag, nullptr);
    std::vector<float> o(n);
    for (int i = 0; i < 2; ++i) {
        ck(cudaSetDevice(p[i].id), "dev");
        ck(cudaMemcpy(o.data(), p[i].out, n * 4, cudaMemcpyDeviceToHost), "out");
        for (size_t k = 0; k < n; ++k) {
            const float x = hin[0][k], y = hin[1][k];
            if (!(std::fabs(o[k] - (x + y)) <= (bf ? 0.004f * (std::fabs(x) + std::fabs(y)) : 0.f))) return false;
        }
    }
    return true;
}
static float pf_med_max(const std::vector<float>& a, const std::vector<float>& b, std::vector<float>* m = nullptr) {   // median of max(a, b) per rep
    std::vector<float> v(a.size());
    for (size_t k = 0; k < a.size(); ++k) v[k] = std::max(a[k], b[k]);
    if (m) *m = v;
    return med(v);
}

static void part_prefill(Dev& a, Dev& b, const std::vector<int>& rows, const std::vector<int>& subs, int reps) {
    if (rows.empty() || subs.empty()) throw std::runtime_error("--rows and --sub need at least one value");
    int cmax = 4096, smax = 1;
    for (int c : rows) cmax = std::max(cmax, c);
    for (int s : subs) smax = std::max(smax, s);
    for (int s : subs) if (s < 1 || s > PF_MAXS) throw std::runtime_error("--sub values must be 1.." + std::to_string(PF_MAXS));
    for (int c : rows) for (int s : subs) if (c < 128 || c % s != 0) throw std::runtime_error("--rows must be >= 128 and divisible by every --sub");
    const size_t wrows = (size_t) kFull.C + kFull.ZV;
    std::vector<int8_t> codes((wrows + cmax) * N);   // random int8 codes (weights, then the activation plane's): all-zero data would run the GEMM at a lower power
    uint64_t s64 = 0x9e3779b97f4a7c15ull;
    for (auto& c : codes) { s64 ^= s64 << 13; s64 ^= s64 >> 7; s64 ^= s64 << 17; c = (int8_t) ((int) (s64 % 255) - 127); }
    std::vector<float> wscale(wrows);
    for (size_t i = 0; i < wrows; ++i) wscale[i] = 0.002f * (float) (1 + i % 7);
    std::vector<float> hin[2];
    for (int i = 0; i < 2; ++i) {
        hin[i].resize((size_t) cmax * N);
        for (size_t k = 0; k < hin[i].size(); ++k) hin[i][k] = (float) ((k * 7 + i * 13) % 97) * 0.37f - 11.f + 1e-3f * (float) i;
    }
    Pf p[2];
    pf_init(p[0], a.id, cmax, codes, wscale, &hin[0]);
    pf_init(p[1], b.id, cmax, codes, wscale, &hin[1]);
    unsigned* flag = nullptr;
    ck(cudaHostAlloc((void**) &flag, 4, cudaHostAllocPortable | cudaHostAllocMapped), "flag");   // UVA: the same pointer on both cards
    const int g0f = kFull.C, g1f = kFull.ZV, g0 = kHalf.C, g1 = kHalf.ZV;
    std::printf("prefill: N=%d fp32 partial, rows %d max, sub-chunks up to %d, %d SM-store blocks, host copies %d MiB, GEMM half = %d + %d rows of K=%d (full %d + %d)\n",
                N, cmax, smax, PF_SM, PF_HOST_MIB, g0, g1, N, g0f, g1f);
    const char* dn[2] = {"0", "1"};
    pf_set_act(p, rows[0]);   // one GEMM per card first: its first launch loads the kernel (a gate must not spin through that)
    for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(p[i].id), "dev"); pf_gemm(p[i], rows[0], g0, g1); ck(cudaStreamSynchronize(p[i].cs), "gemm warm"); }
    char var[96], extra[400];

    // ---- A: the sum alone (wire x mechanism x sub-chunks), verified once per (C, wire, mechanism) at the largest sub-chunk count
    for (int C : rows)
        for (int bf = 1; bf >= 0; --bf)
            for (int sm = 0; sm < 2; ++sm) {
                const bool ok = pf_verify(p, hin, C, smax, bf != 0, sm != 0, flag);
                for (int S : subs) {
                    PfJob j;
                    j.C = C; j.S = S; j.bf = bf != 0; j.sm = sm != 0;
                    PfV v[2];
                    pf_run(p, j, flag, reps, v);
                    for (int i = 0; i < 2; ++i) {
                        std::snprintf(var, sizeof var, "sum_%s_%s_S%d", bf ? "bf16" : "fp32", sm ? "sm" : "ce", S);
                        std::snprintf(extra, sizeof extra, "S=%d GBps_per_dir=%.2f verify=%s", S, (double) C * N * (bf ? 2 : 4) / 1e9 / (med(v[i].x) / 1e3), ok ? "ok" : "FAIL");
                        result("prefill", var, C, dn[i], v[i].x, extra);
                    }
                }
            }

    // ---- B: contention with 128 MiB H2D + 128 MiB D2H on both cards (bf16, C=4096, S=1)
    for (int sm = 0; sm < 2; ++sm) {
        PfJob jx, jh, jxh;
        jx.C = 4096; jx.S = 1; jx.sm = sm != 0;
        jh.host = true;
        jxh = jx; jxh.host = true;
        PfV vx[2], vh[2], vxh[2];
        pf_run(p, jx, flag, reps, vx); pf_run(p, jh, flag, reps, vh); pf_run(p, jxh, flag, reps, vxh);
        const double gb = (double) (PF_HOST_MIB << 20) / 1e9;
        for (int i = 0; i < 2; ++i) {
            std::snprintf(var, sizeof var, "cont_sum_bf16_%s_S1", sm ? "sm" : "ce");
            std::snprintf(extra, sizeof extra, "sum_alone_ms=%.4f sum_cont_ms=%.4f h2d_alone_ms=%.4f h2d_cont_ms=%.4f d2h_alone_ms=%.4f d2h_cont_ms=%.4f h2d_cont_GBps=%.2f d2h_cont_GBps=%.2f",
                          med(vx[i].x), med(vxh[i].x), med(vh[i].h), med(vxh[i].h), med(vh[i].d), med(vxh[i].d), gb / (med(vxh[i].h) / 1e3), gb / (med(vxh[i].d) / 1e3));
            result("prefill", var, 4096, dn[i], vxh[i].x, extra);
        }
    }

    // ---- C: the sum (bf16) beside the GEMM load, ~10 ms of GEMM runs per C: Tc alone, Tx alone, both together on separate streams
    for (int C : rows) {
        pf_set_act(p, C);
        PfJob jc;
        jc.C = C; jc.R = 1; jc.g0 = g0; jc.g1 = g1;
        PfV v1[2];
        pf_run(p, jc, flag, 10, v1);
        jc.R = std::max(1, std::min(64, (int) std::lround(10.0 / std::max(med(v1[0].c), med(v1[1].c)))));
        PfV vc[2];
        pf_run(p, jc, flag, reps, vc);
        for (int sm = 0; sm < 2; ++sm)
            for (int S : subs) {
                PfJob jx = jc, jb = jc;
                jx.R = 0; jx.S = S; jx.sm = sm != 0;
                jb.S = S; jb.sm = sm != 0;
                PfV vx[2], vb[2];
                pf_run(p, jx, flag, reps, vx);
                pf_run(p, jb, flag, reps, vb);
                for (int i = 0; i < 2; ++i) {
                    std::vector<float> all;
                    const double tboth = pf_med_max(vb[i].x, vb[i].c, &all), tc = med(vc[i].c), tx = med(vx[i].x);
                    std::snprintf(var, sizeof var, "ovl_bf16_%s_S%d", sm ? "sm" : "ce", S);
                    std::snprintf(extra, sizeof extra, "S=%d R=%d Tc=%.4f Tx=%.4f Tboth=%.4f Tc_both=%.4f Tx_both=%.4f slowdown=%.3f hidden=%.3f", S, jc.R, tc, tx, tboth,
                                  med(vb[i].c), med(vb[i].x), med(vb[i].c) / tc, (tc + tx - tboth) / tx);
                    result("prefill", var, C, dn[i], all, extra);
                }
            }
    }

    // ---- D: the same GEMM at N full vs N half (C=4096)
    {
        pf_set_act(p, 4096);
        PfJob jf;
        jf.C = 4096; jf.R = 4; jf.g0 = g0f; jf.g1 = g1f;
        PfJob jh = jf;
        jh.g0 = g0; jh.g1 = g1;
        PfV vf[2], vh[2];
        pf_run(p, jf, flag, reps, vf);
        pf_run(p, jh, flag, reps, vh);
        for (int i = 0; i < 2; ++i) {
            std::snprintf(extra, sizeof extra, "N=%d ms_per_run=%.4f", g0f + g1f, med(vf[i].c) / jf.R);
            result("prefill", "gemm_full", 4096, dn[i], vf[i].c, extra);
            std::snprintf(extra, sizeof extra, "N=%d ms_per_run=%.4f half_over_full=%.3f", g0 + g1, med(vh[i].c) / jh.R, med(vh[i].c) / med(vf[i].c));
            result("prefill", "gemm_half", 4096, dn[i], vh[i].c, extra);
        }
    }
}

// ============================================================================ main
static const char* kUsage =
    "usage: tp_core_bench --pack P [--part layers|reduce|prefill|tp|all, or a list: layers,tp] [--t 1,2,4,8] [--reps 50] [--ctx 8192] [--corr .7]\n"
    "                     [--synth] [--full16] [--no-qsa-core] [--b 4,8,16] [--rows 1024,2048,4096] [--sub 1,2,4,8]\n"
    "  --part reduce and --part prefill need no --pack; prefill (not in `all`) takes --rows (chunk rows C), --sub (sub-chunks S), --reps\n";
static int run(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    std::string pack, part = "all";
    std::vector<int> Ts = {1, 2, 4, 8}, Bs = {4, 8, 16}, Rows = {1024, 2048, 4096}, Subs = {1, 2, 4, 8};
    int reps = 50, ctx = 8192, seed = 7;
    float corr = 0.7f;
    bool synth = false, full16 = false;
    auto list = [](const char* s) { std::vector<int> v; for (const char* p = s; *p;) { v.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p) ++p; } return v; };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto nxt = [&] { return i + 1 < argc ? argv[++i] : (const char*) ""; };
        if (a == "--pack") pack = nxt();
        else if (a == "--part") part = nxt();
        else if (a == "--t") Ts = list(nxt());
        else if (a == "--b") Bs = list(nxt());
        else if (a == "--rows") Rows = list(nxt());
        else if (a == "--sub") Subs = list(nxt());
        else if (a == "--reps") reps = std::atoi(nxt());
        else if (a == "--ctx") ctx = std::atoi(nxt());
        else if (a == "--corr") corr = (float) std::atof(nxt());
        else if (a == "--seed") seed = std::atoi(nxt());
        else if (a == "--synth") synth = true;
        else if (a == "--full16") full16 = true;
        else if (a == "--no-qsa-core") g_no_qsa_core = true;
        else if (a == "--help" || a == "-h") { std::fputs(kUsage, stdout); return 0; }   // before any CUDA call
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 1; }
    }
    for (int t : Ts) if (t < 1 || t > TMAX) { std::fprintf(stderr, "--t values must be 1..%d (a verify window; wider windows add w8a8 launches this bench omits)\n", TMAX); return 1; }
    if (pack.empty() && part.find("reduce") == std::string::npos && part.find("prefill") == std::string::npos) { std::fputs(kUsage, stderr); return 1; }
    bool do_reduce = false, do_layers = false, do_tp = false, do_prefill = false;
    for (const char* q = part.c_str(); *q;) {   // --part: one name or a comma list
        const char* e = std::strchr(q, ',');
        const std::string nm = e ? std::string(q, e) : std::string(q);
        if (nm == "all") do_reduce = do_layers = do_tp = true;
        else if (nm == "reduce") do_reduce = true;
        else if (nm == "prefill") do_prefill = true;
        else if (nm == "layers") do_layers = true;
        else if (nm == "tp") do_tp = true;
        else { std::fprintf(stderr, "unknown --part %s\n", nm.c_str()); return 1; }
        q = e ? e + 1 : q + std::strlen(q);
    }
    if (pack.empty() && (do_layers || do_tp)) { std::fprintf(stderr, "--part layers/tp/all needs --pack\n"); return 1; }
    int nd = 0;
    cudaGetDeviceCount(&nd);
    if (nd < 2) { std::fprintf(stderr, "needs 2 CUDA devices\n"); return 1; }
    basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kA3bShape;   // the engine's load does this from the pack
    if (!K::hc_fused_supported()) { std::fprintf(stderr, "no fused hc read on this device\n"); return 1; }
    int rc = 0;   // != 0 once any part or graph failed; the other parts still run, and every RESULT line is printed (flushed) as its graph finishes
    auto fail = [&](const char* what, int T, const std::exception& e) {
        std::printf("ERROR part=%s T=%d %s\n", what, T, e.what());
        std::fflush(stdout);
        rc = 1;
    };
    Dev dv[2];
    dev_init(dv[0], 0, ctx);
    dev_init(dv[1], 1, ctx);
    ar_init(dv[0], dv[1]);
    std::printf("qsa selection cap %lld (qsa_selection_width(kTopkMaxCells)), ctx %d, qsa core %s\n", (long long) CAP, ctx, g_no_qsa_core ? "OFF (--no-qsa-core)" : "on");
    if (do_reduce) { try { part_reduce(dv[0], dv[1], Ts, Bs, reps); } catch (const std::exception& e) { fail("reduce", 0, e); } }
    if (do_prefill) { try { part_prefill(dv[0], dv[1], Rows, Subs, reps); } catch (const std::exception& e) { fail("prefill", 0, e); } }
    if (!do_layers && !do_tp) return rc;

    // ---- weights.  Layers 12..27 once each from the pack: routed experts real (or --synth), both cards get what they run
    Pack p;
    p.open_pack(pack.c_str());
    std::mt19937 rng(seed);
    std::mt19937_64 rng64(seed);
    std::normal_distribution<float> nrm(0.f, 1.f);
    const size_t fb = expert_bytes(512);
    for (int l = L0; l < L1; ++l) {
        std::vector<uint8_t> raw((size_t) NE * fb);
        if (synth) { for (int e = 0; e < NE; ++e) fill_synth_blob(&raw[(size_t) e * fb], fb, rng64); }
        else for (int e = 0; e < NE; ++e) p.rd(p.sec.at("experts").first + p.eoff[l] + (uint64_t) e * p.blob, &raw[(size_t) e * fb], fb);
        // synthetic routing per layer: rows of one window slot (2 rows) share a base, `corr` of the logit is shared
        std::vector<float> lg(TMAX * NE);
        std::vector<float> base(NE);
        for (int t = 0; t < TMAX; ++t) {
            if (t % 2 == 0) for (auto& x : base) x = nrm(rng);
            for (int e = 0; e < NE; ++e) lg[t * NE + e] = corr * base[e] + (1.f - corr) * nrm(rng);
        }
        for (Dev& d : dv) {
            if (do_layers && ((d.id == 0 && l < 20) || (d.id == 1 && l >= 20) || (full16 && d.id == 0))) d.full[l] = make_lw(d, p, kFull, l, raw, lg, rng, ctx);
            d.half[l] = make_lw(d, p, kHalf, l, raw, lg, rng, ctx);
        }
        std::printf("loaded layer %d\n", l);
    }
    for (Dev& d : dv) { size_t fr = 0, tot = 0; ck(cudaSetDevice(d.id), "dev"); cudaMemGetInfo(&fr, &tot); std::printf("dev %d VRAM used by this process: %.2f GiB\n", d.id, (tot - fr) / 1073741824.0); }

    auto unit_of = [&](Dev& d, bool half, int lo, int hi, int T, ArHook ar) {
        Unit u; u.T = T; u.ar = ar;
        for (int l = lo; l < hi; ++l) u.layers.push_back(half ? &d.half.at(l) : &d.full.at(l));
        return u;
    };
    // per T: table inputs
    struct Row { double full[2] = {0, 0}, half[2] = {0, 0}, full16 = 0, tp = 0; };
    std::map<int, Row> rows;
    if (do_layers) {
        for (int T : Ts) try {
            for (Dev& d : dv) {
                const int lo = d.id == 0 ? 12 : 20;
                const Unit u8 = unit_of(d, false, lo, lo + 8, T, nullptr), uh = unit_of(d, true, L0, L1, T, nullptr);
                std::vector<float> ms;
                cudaGraphExec_t ex = capture(d, [&] { rec_unit(d, u8); });
                time_one(d, ex, reps, ms);
                char dn[8]; std::snprintf(dn, sizeof dn, "%d", d.id);
                result("layers", "FULL8", T, dn, ms, finite_dev(d.R, (size_t) T * D) ? "finite=1" : "finite=0");
                rows[T].full[d.id] = med(ms);
                ck(cudaSetDevice(d.id), "dev"); cudaGraphExecDestroy(ex);
                ms.clear();
                ex = capture(d, [&] { rec_unit(d, uh); });
                time_one(d, ex, reps, ms);
                result("layers", "HALF16", T, dn, ms, finite_dev(d.R, (size_t) T * D) ? "finite=1" : "finite=0");
                rows[T].half[d.id] = med(ms);
                ck(cudaSetDevice(d.id), "dev"); cudaGraphExecDestroy(ex);
                const Unit uh8 = unit_of(d, true, lo, lo + 8, T, nullptr);   // 8 HALF layers for scale
                ms.clear();
                ex = capture(d, [&] { rec_unit(d, uh8); });
                time_one(d, ex, reps, ms);
                result("layers", "HALF8", T, dn, ms);
                ck(cudaSetDevice(d.id), "dev"); cudaGraphExecDestroy(ex);
                if (full16 && d.id == 0) {
                    const Unit u16 = unit_of(d, false, L0, L1, T, nullptr);
                    ms.clear();
                    ex = capture(d, [&] { rec_unit(d, u16); });
                    time_one(d, ex, reps, ms);
                    result("layers", "FULL16", T, dn, ms);
                    rows[T].full16 = med(ms);
                    cudaGraphExecDestroy(ex);
                }
            }
        } catch (const std::exception& e) { fail("layers", T, e); }
    }
    if (do_tp) {
        g_ar = ArCfg{Bs.size() > 1 ? Bs[Bs.size() / 2] : Bs[0], false};
        for (int T : Ts) try {
            cudaGraphExec_t ex[2];
            for (Dev& d : dv) {   // each card: its own copy of the half weights; eager warm-up WITHOUT the reductions, capture with them
                Unit uw = unit_of(d, true, L0, L1, T, nullptr), ur = unit_of(d, true, L0, L1, T, tp_hook);
                ck(cudaSetDevice(d.id), "dev");
                rec_unit(d, uw);
                ck(cudaDeviceSynchronize(), "warm");
                ex[d.id] = capture(d, [&] { tp_epoch<<<1, 1, 0, d.cs>>>(d.ar.epoch); rec_unit(d, ur); }, false);
            }
            std::vector<float> mm[2], ms;
            run_pair(dv, ex, reps, mm);
            for (size_t r = 0; r < mm[0].size(); ++r) ms.push_back(std::max(mm[0][r], mm[1][r]));
            unsigned err[2];
            for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(i), "dev"); ck(cudaMemcpy(&err[i], dv[i].ar.err, 4, cudaMemcpyDeviceToHost), "err"); }
            if (err[0] || err[1]) { std::printf("ERROR tp timeout seq=%u/%u T=%d\n", err[0], err[1], T); std::exit(3); }
            std::vector<float> r0((size_t) T * D), r1((size_t) T * D);
            ck(cudaSetDevice(0), "dev"); ck(cudaMemcpy(r0.data(), dv[0].R, r0.size() * 4, cudaMemcpyDeviceToHost), "R");
            ck(cudaSetDevice(1), "dev"); ck(cudaMemcpy(r1.data(), dv[1].R, r1.size() * 4, cudaMemcpyDeviceToHost), "R");
            const bool same = std::memcmp(r0.data(), r1.data(), r0.size() * 4) == 0;
            bool fin = true;
            for (float x : r0) fin = fin && std::isfinite(x);
            char exs[96];
            std::snprintf(exs, sizeof exs, "cards_equal=%d finite=%d B=%d wire=fp32", same, fin, g_ar.B);
            result("tp", "HALF16_TP", T, "01", ms, exs);
            rows[T].tp = med(ms);
            for (int i = 0; i < 2; ++i) { ck(cudaSetDevice(i), "dev"); cudaGraphExecDestroy(ex[i]); }
        } catch (const std::exception& e) { fail("tp", T, e); }
    }
    // ---- model table
    std::printf("\n  T | today = FULL8(dev0)+FULL8(dev1) | HALF16 one card (dev0/dev1) | TP measured pass | speedup vs today\n");
    for (auto& [T, r] : rows) {
        const double today = r.full[0] + r.full[1];
        if (today > 0 && r.tp > 0)
            std::printf(" %2d | %8.3f + %8.3f = %8.3f ms     | %8.3f / %8.3f ms          | %8.3f ms        | %.2fx\n", T, r.full[0], r.full[1], today,
                        r.half[0], r.half[1], r.tp, today / r.tp);
        else
            std::printf(" %2d | today %.3f ms | HALF16 %.3f / %.3f ms | TP %.3f ms | n/a (run --part all for the comparison)\n", T, today, r.half[0], r.half[1], r.tp);
    }
    return rc;
}

int main(int argc, char** argv) {
    try { return run(argc, argv); }
    catch (const std::exception& e) { std::printf("ERROR setup %s\n", e.what()); return 2; }
}

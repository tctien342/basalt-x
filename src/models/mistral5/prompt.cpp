// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/phase.hpp"

#include "basalt/core/device.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/moe_mxfp8.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <set>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr uint64_t kBlasWorkspace = 32ull << 20;

constexpr int kTypeMxfp4 = 39, kTypeMxfp8 = 46;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// The experts' intermediate rows (fp32, then MXFP8) of P pairs in the Work's region, when it holds them.
uint64_t h_region_bytes(int64_t P, int64_t F) { return ((uint64_t) P * F * 4 + 255) / 256 * 256; }
bool in_region(const Work& w, int64_t P, int64_t F) {
    return w.region_bytes >= h_region_bytes(P, F) + prefill::mxfp8::act_bytes(P, F);
}
// With the fused epilogue only the MXFP8 rows exist.
bool act_in_region(const Work& w, int64_t P, int64_t F) { return w.region_bytes >= prefill::mxfp8::act_bytes(P, F); }

// The up product and the step to the down product's input: fused (relu2 written as MXFP8 planes of `rows` rows by the
// product's epilogue, no FP32 rows), or the FP32 rows h, relu2 and quantize_tokens. The same planes either way.
void up_to_act(prefill::mxfp8::Product up, float* h, int64_t rows, int64_t F, float cap, void* act, bool fuse, cudaStream_t s) {
    if (fuse) {
        up.dst = nullptr;
        up.relu2_cap = cap;
        up.dst_act = act;
        up.dst_act_rows = rows;
        prefill::mxfp8::run(up, s);
        return;
    }
    up.dst = h;
    up.ld_dst = F;
    prefill::mxfp8::run(up, s);
    relu2(h, h, rows * F, cap, s);
    prefill::mxfp8::quantize_tokens(h, rows, F, F, act, s);
}

}  // namespace

PromptPath::PromptPath(Mistral5Model& m) : m_(m), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) cudaStreamSynchronize(copy_);
    free_all();
    for (cudaEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) cudaEventDestroy(e);
    if (io_h_) cudaFreeHost(io_h_);
    if (route_h_) cudaFreeHost(route_h_);
    if (routed_) cudaEventDestroy(routed_);
    if (blk_peer_) {
        const core::OnDevice od(peer_dev_);
        cudaFree(blk_peer_);
    }
    if (ring_) {
        {
            const core::OnDevice od(peer_dev_);
            if (ring_->s) cudaStreamSynchronize(ring_->s), cudaStreamDestroy(ring_->s);
            for (cudaEvent_t e : ring_->ready)
                if (e) cudaEventDestroy(e);
        }
        for (cudaEvent_t e : ring_->freed)
            if (e) cudaEventDestroy(e);
    }
    if (blas_) cublasDestroy((cublasHandle_t) blas_);
    if (copy_) cudaStreamDestroy(copy_);
}

bool PromptPath::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (cudaEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (cudaEventCreateWithFlags(e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (cudaHostAlloc((void**) &io_h_, (size_t) 2 * kMaxChunk * 4, cudaHostAllocDefault) != cudaSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        err = "cannot open cuBLAS for the prompt path";
        return false;
    }
    blas_ = h;
    cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
    mmq_ = std::make_unique<mmq::Context>();
    if (const char* v = std::getenv("MISTRAL5_PROMPT_WARM"); v && std::strcmp(v, "blas") == 0) warm_blas();
    fuse_ = fuse_wanted() && m_.geo().clamp > 0.0f;
    if (fuse_) basalt::log::info("basalt mistral5", "prompt path: relu2 fused into the experts' up product (MISTRAL5_PROMPT_FUSE)");
    if (peer_wanted() && !init_peer(err)) return false;
    return true;
}

bool PromptPath::fuse_wanted() {
    static const bool on = [] {
        const char* v = std::getenv("MISTRAL5_PROMPT_FUSE");
        return v && *v && *v != '0';
    }();
    return on;
}

int PromptPath::ring_wanted() {
    static const int depth = [] {
        const char* v = std::getenv("MISTRAL5_PEER_RING");
        const long d = v ? std::strtol(v, nullptr, 10) : 0;
        return d >= 1 && d <= kRingMax ? (int) d : 0;
    }();
    return depth;
}

bool PromptPath::peer_wanted() {
    static const bool on = [] {
        const char* v = std::getenv("MISTRAL5_PEER_PROMPT");
        return v && *v && *v != '0';
    }();
    return on;
}

// The second card's share of the routed experts: its buffers (the tier opened them at load), its products of a launch, and the
// rates the RAM experts are split by.
bool PromptPath::init_peer(std::string& err) {
    core::ExpertTier* tier = m_.tier();
    share_ = tier->peer_share();
    if (!share_ || tier->peers().size() != 1) {
        basalt::log::warn("basalt mistral5", "MISTRAL5_PEER_PROMPT: %s, the experts stay on the main card",
                          share_ ? "more than one second card" : "no second card with a prompt share");
        share_ = nullptr;
        return true;
    }
    int main_dev = 0;
    cudaGetDevice(&main_dev);
    peer_dev_ = tier->peers()[0]->device();
    link_main_ = core::device_rates(main_dev).link_bytes;
    link_peer_ = core::device_rates(peer_dev_).link_bytes;
    // The second card's percent of the RAM experts: 50 by default (pf4 window, 2026-12-18, with the gateless fix: 50 % read
    // 64K at 1,657 tok/s and 4K at 1,373 against 65 %'s 1,537 / 1,259; pf3: 80 % 1,406 at 64K). MISTRAL5_PEER_TAKE=P
    // (0-100) sets it; anything else keeps 50.
    long take = 50;
    if (const char* t = std::getenv("MISTRAL5_PEER_TAKE")) {
        const long p = std::strtol(t, nullptr, 10);
        if (p >= 0 && p <= 100) take = p;
    }
    take_ = (int) take;
    link_main_ = (double) (100 - take), link_peer_ = (double) take;
    const Geometry& g = m_.geo();
    const int F = g.n_ff_exp, LT = g.n_latent;
    const float clamp = g.clamp;
    const size_t blob_bytes = (size_t) m_.pack().experts[0].blob_bytes;
    const size_t stride = (size_t) m_.stage_slot() + kShareTail;
    // the experts are gateless (n_ff up rows, then the down rows), as the main card's tables in begin() read them
    bk::NativeExpertLayout xl = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(xl, clamp);
    if (xl.bytes > blob_bytes) {
        err = "the second card's expert layout does not fit the pack's blob";
        return false;
    }
    const size_t down_off = xl.down_off;
    {
        const core::OnDevice od(peer_dev_);
        if (cudaMalloc((void**) &blk_peer_, 64 * sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError();
            blk_peer_ = nullptr;
            err = "no device memory on the second card for the prompt's launch plan";
            return false;
        }
    }
    if (cudaEventCreateWithFlags(&routed_, cudaEventDisableTiming) != cudaSuccess ||
        cudaHostAlloc((void**) &route_h_, ((size_t) g.n_expert + 1 + 2 * (size_t) kMaxChunk * g.n_used) * 4, cudaHostAllocDefault) !=
            cudaSuccess) {
        cudaGetLastError();
        route_h_ = nullptr;
        err = "cannot pin the prompt's routing";
        return false;
    }
    lay_.blob_bytes = blob_bytes;
    lay_.stride = stride;
    int32_t* blk = blk_peer_;
    const int group = prefill::PeerShare::Dims().launch_experts;
    auto zeroed = std::make_shared<std::set<const uint8_t*>>();
    // The second card's products of one launch: the same W4A8 kernels as the main card's, up (relu2) and down, the experts read
    // in place from the staged group.
    const bool fuse = fuse_;
    lay_.run_launch = [=](const prefill::PeerShare::Launch& l, void* stream) {
        const cudaStream_t s = (cudaStream_t) stream;
        if (zeroed->insert(l.stage).second)   // the products read a little past a blob: the tails of a staged group are zero
            for (int j = 0; j < group; ++j)
                cudaMemsetAsync((uint8_t*) l.stage + (size_t) j * stride + blob_bytes, 0, stride - blob_bytes, s);
        prefill::mxfp8::plan_blocks(l.bounds, l.n, blk, s);
        prefill::mxfp8::Product up;
        up.base = l.stage + (size_t) l.q0 * stride;
        up.stride = stride;
        up.w_rows = F;
        up.w_cols = LT;
        up.n = l.n;
        up.act = l.act;
        up.act_rows = l.n_tokens;
        up.bounds = l.bounds;
        up.blk_off = blk;
        up.blocks = prefill::mxfp8::max_blocks(l.rows, l.n);
        up.ids = l.tok;
        up.w_mxfp4 = true;
        up_to_act(up, l.gu, l.rows, F, clamp, l.hq, fuse, s);
        prefill::mxfp8::Product dn = up;
        dn.w_off = down_off;
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.act = l.hq;
        dn.act_rows = l.rows;
        dn.ids = nullptr;
        dn.dst = l.out;
        dn.ld_dst = LT;
        prefill::mxfp8::run(dn, s);
    };
    if (const int depth = ring_wanted()) {
        auto ring = std::make_shared<Ring>();
        ring->depth = depth;
        ring->blob_bytes = blob_bytes;
        bool ok = true;
        {
            const core::OnDevice od(peer_dev_);
            ok = cudaStreamCreateWithFlags(&ring->s, cudaStreamNonBlocking) == cudaSuccess;
            for (int b = 0; b < depth && ok; ++b) ok = cudaEventCreateWithFlags(&ring->ready[b], cudaEventDisableTiming) == cudaSuccess;
        }
        for (int b = 0; b < depth && ok; ++b) ok = cudaEventCreateWithFlags(&ring->freed[b], cudaEventDisableTiming) == cudaSuccess;
        ring_ = ring;   // the destructor frees what was made
        if (!ok) {
            cudaGetLastError();
            err = "cannot create the second card's ring stream and events";
            return false;
        }
        // A group's copies into the share's staging, as the share makes them (blob i at stage + i stride), a ring expert's
        // once its buffer's copies landed.
        lay_.stage = [ring, stride, blob_bytes](const std::vector<std::pair<const uint8_t*, bool>>& blobs, uint8_t* stage, void* stream) {
            const cudaStream_t s = (cudaStream_t) stream;
            unsigned waited = 0;
            for (size_t i = 0; i < blobs.size(); ++i) {
                if (blobs[i].second) {
                    const auto it = ring->buf_of.find(blobs[i].first);
                    if (it != ring->buf_of.end() && !(waited >> it->second & 1u)) {
                        cudaStreamWaitEvent(s, ring->ready[it->second], 0);
                        waited |= 1u << it->second;
                    }
                }
                cudaMemcpyAsync(stage + stride * i, blobs[i].first, blob_bytes,
                                blobs[i].second ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, s);
            }
        };
    }
    peer_ = true;
    basalt::log::info("basalt mistral5", "prompt path: the experts split between the cards (second card %d takes %d %% of the RAM experts%s)",
                      peer_dev_, take_, ring_ ? ", copied ahead into a ring" : "");
    return true;
}

// MISTRAL5_PROMPT_WARM=blas (default off): cuBLAS's first product in the process pays its one-time cost here at load, not in
// the first prompt's first DeltaProduct layer (pf4, the phase recorder: 6.96 s in that layer, ~45 ms for each later product
// shape cuBLAS had not run): the path's BF16 products' shapes, at a narrow and a wide chunk, on zeroed scratch.
void PromptPath::warm_blas() {
    const Geometry& g = m_.geo();
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t E = g.n_embd, LT = g.n_latent, abw = (int64_t) g.gdp.heads * (1 + g.gdp.n), R = 8192;
    const int64_t N = std::max({abw, LT, E}), K = std::max(E, LT);
    void *w = nullptr, *x = nullptr, *y = nullptr, *ws = nullptr;
    const bool ok = cudaMalloc(&w, (size_t) N * K * 2) == cudaSuccess && cudaMalloc(&x, (size_t) R * K * 2) == cudaSuccess &&
                    cudaMalloc(&y, (size_t) R * N * 4) == cudaSuccess && cudaMalloc(&ws, kBlasWorkspace) == cudaSuccess;
    if (ok) {
        cudaMemsetAsync(w, 0, (size_t) N * K * 2, copy_);
        cudaMemsetAsync(x, 0, (size_t) R * K * 2, copy_);
        const cublasHandle_t h = (cublasHandle_t) blas_;
        cublasSetStream(h, copy_);
        cublasSetWorkspace(h, ws, kBlasWorkspace);
        const float one = 1.0f, zero = 0.0f;
        const int64_t shapes[3][2] = {{abw, E}, {LT, E}, {E, LT}};
        for (const int rows : {kMinChunk, (int) R})
            for (const auto& s : shapes)
                cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) s[0], rows, (int) s[1], &one, w, CUDA_R_16BF, (int) s[1], x, CUDA_R_16BF,
                             (int) s[1], &zero, y, CUDA_R_32F, (int) s[0], CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        cudaStreamSynchronize(copy_);
    }
    cudaGetLastError();
    for (void* p : {w, x, y, ws})
        if (p) cudaFree(p);
    if (!ok) {
        basalt::log::warn("basalt mistral5", "MISTRAL5_PROMPT_WARM=blas: no device memory for the scratch, cuBLAS not warmed");
        return;
    }
    basalt::log::info("basalt mistral5", "prompt path: cuBLAS warmed in %.2f s (MISTRAL5_PROMPT_WARM=blas)",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

// Which card computes which experts of MoE layer `l`, from where its copies are now (prompt_split.hpp).
SplitPlan PromptPath::plan_layer(int l, bool all_off) const {
    core::ExpertTier* tier = m_.tier();
    const int NE = m_.geo().n_expert;
    std::vector<uint8_t> on_main((size_t) NE), on_peer((size_t) NE), readable((size_t) NE);
    for (int e = 0; e < NE; ++e) {
        const core::ExpertTier::Source src = tier->locate(l, e);
        on_main[(size_t) e] = !all_off && src.dev != nullptr;
        on_peer[(size_t) e] = src.peer != nullptr;
        readable[(size_t) e] = src.pinned != nullptr;
    }
    return plan_split(on_main, on_peer, link_main_, link_peer_, -1, &readable);
}

// The second card's tier lends its last slots for the read: `depth` buffers of a little more than the most a layer could
// stage there (its share when the main card has lent every copy, as a wide read makes it; and the lent experts become RAM
// experts, of which the card takes its share). A layer's staged experts past the ring's n are copied by the share as before.
bool PromptPath::ring_open(std::string& err) {
    Ring& r = *ring_;
    core::PeerExperts* pe = m_.tier()->peers()[0].get();
    const int NL = m_.geo().n_moe;
    int n0 = 0;
    for (int l = 0; l < NL; ++l) n0 = std::max(n0, plan_layer(l, true).peer_stage);
    const int64_t slots = pe->cache().slots();
    const int n = (int) std::min<int64_t>(n0 + n0 / 12 + 2, slots / 3 / r.depth);
    if (n0 == 0 || n <= 0) return true;
    pe->apply_pending(true);
    const int32_t first = (int32_t) (slots - (int64_t) r.depth * n);
    if (!pe->lend(first, r.lent, err)) return false;
    {
        const core::OnDevice od(peer_dev_);
        if (cudaDeviceSynchronize() != cudaSuccess) {   // the card's last reads of the lent slots
            err = "the second card failed before its ring";
            return false;
        }
    }
    r.slot.resize((size_t) r.depth * n);
    r.buf_of.clear();
    for (int j = 0; j < r.depth * n; ++j) {
        r.slot[(size_t) j] = pe->cache().device_slot(first + j);
        r.buf_of[r.slot[(size_t) j]] = j / n;
    }
    r.n = n;
    basalt::log::info("basalt mistral5", "prompt path: the second card lends %d slots (%d experts lent) for a ring of %d layers x %d experts",
                      r.depth * n, (int) r.lent.size(), r.depth, n);
    return true;
}

// The ring's slots back to the second card's tier, their experts copied back from RAM (before the tables are placed again).
bool PromptPath::ring_close(std::string& err) {
    if (!ring_) return true;
    Ring& r = *ring_;
    r.n = 0;
    r.slot.clear();
    r.buf_of.clear();
    if (r.lent.empty()) return true;
    core::PeerExperts* pe = m_.tier()->peers()[0].get();
    {
        const core::OnDevice od(peer_dev_);
        cudaStreamSynchronize(r.s);
    }
    return pe->give_back(r.lent, err) && pe->give_back_wait(r.lent, err);
}

// Layer l's ring copies on the second card, once the layer that last read its buffer has joined.
void PromptPath::ring_issue(int l) {
    Ring& r = *ring_;
    const SplitPlan& sp = split_[(size_t) l];
    const int b = l % r.depth, p0 = sp.main_experts() + sp.peer_res;
    core::ExpertTier* tier = m_.tier();
    const size_t bytes = (size_t) m_.pack().experts[(size_t) l].blob_bytes;
    const core::OnDevice od(peer_dev_);
    cudaStreamWaitEvent(r.s, r.freed[b], 0);
    for (int k = 0; k < std::min(r.n, sp.peer_stage); ++k)
        if (const uint8_t* host = tier->locate(l, sp.order[(size_t) (p0 + k)]).pinned)
            cudaMemcpyAsync((void*) r.slot[(size_t) b * r.n + k], host, std::min(bytes, r.blob_bytes), cudaMemcpyHostToDevice, r.s);
    cudaEventRecord(r.ready[b], r.s);
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::work_bytes(int rows) const {
    const Geometry& g = m_.geo();
    const int64_t R = rows, P = R * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>({g.n_ff, F, (int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd});
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, rows, m_.context(), nullptr, &sum);
    sum += std::max(mmq::q8_bytes(R, wide), prefill::mxfp8::act_bytes(R, wide));
    sum += (uint64_t) (P + 2) * 4 + bk::moe_sort_scratch((int) P, g.n_expert) + (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4;
    sum += prefill::mxfp8::act_bytes(R, LT) + (uint64_t) (g.n_expert + 1) * 4;
    if (fuse_) {
        if (!act_in_region(w, P, F)) sum += prefill::mxfp8::act_bytes(P, F);
    } else if (!in_region(w, P, F)) {
        sum += prefill::mxfp8::act_bytes(P, F) + (uint64_t) P * F * 4;
    }
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    sum += (uint64_t) R * g.n_embd * 2 + kBlasWorkspace;
    if (peer_) sum += (uint64_t) P * 4 + (uint64_t) P * LT * 4 + (uint64_t) g.n_moe * g.n_expert * 4;   // ids, the second card's rows, ranks
    return sum + 32 * kMiB;   // the allocations' granules
}

bool PromptPath::alloc_all(std::string& err) {
    const Geometry& g = m_.geo();
    const int64_t R = rows_, P = R * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>({g.n_ff, F, (int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd});
    bool ok = work_layout(*w_, g, rows_, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return core::device_take(bufs_, b, ok); };
    xq_ = a(std::max(mmq::q8_bytes(R, wide), prefill::mxfp8::act_bytes(R, wide)));
    iota_ = (int32_t*) a((size_t) P * 4);
    bounds1_ = (int32_t*) a(8);
    sort_scr_ = a(bk::moe_sort_scratch((int) P, g.n_expert));
    bounds_ = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    tok_ = (int32_t*) a((size_t) P * 4), dst_ = (int32_t*) a((size_t) P * 4), exp_ = (int32_t*) a((size_t) P * 4);
    xq_lat_ = a(prefill::mxfp8::act_bytes(R, LT));
    blk_ = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    if (peer_) {
        ids_r_ = (int32_t*) a((size_t) P * 4);
        peer_rows_ = (float*) a((size_t) P * LT * 4);
        rank_ = (int32_t*) a((size_t) g.n_moe * g.n_expert * 4);
    }
    if (fuse_) {   // no FP32 rows: the MXFP8 rows in the mixer's region when they fit
        h_ = nullptr;
        xq_h_ = act_in_region(*w_, P, F) ? (uint8_t*) w_->region : a(prefill::mxfp8::act_bytes(P, F));
    } else if (in_region(*w_, P, F)) {   // the experts' rows in the mixer's region: the mixer runs after them
        h_ = (float*) w_->region;
        xq_h_ = (uint8_t*) w_->region + h_region_bytes(P, F);
    } else {
        xq_h_ = a(prefill::mxfp8::act_bytes(P, F));
        h_ = (float*) a((size_t) P * F * 4);
    }
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    xb_ = (uint16_t*) a((size_t) R * g.n_embd * 2);
    blas_ws_ = a(kBlasWorkspace);
    if (!ok) {
        cudaGetLastError();
        free_all();
        err = "out of device memory for the prompt path's buffers";
        return false;
    }
    std::vector<int32_t> iota((size_t) P);
    std::iota(iota.begin(), iota.end(), 0);
    cudaMemcpy(iota_, iota.data(), iota.size() * 4, cudaMemcpyHostToDevice);
    return true;
}

void PromptPath::free_all() {
    for (void* p : bufs_) cudaFree(p);
    bufs_.clear();
    if (staging_) cudaFree(staging_);
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
}

bool PromptPath::begin(cudaStream_t st, int rows, std::string& err) {
    // the buffers' rows: the read's, in steps of kMinChunk, at most kMaxChunk
    if (!began_) fit_ = kMaxChunk;   // a fresh read tries the widest buffers again
    const int want = std::min(fit_, (std::max(rows, 1) + kMinChunk - 1) / kMinChunk * kMinChunk);
    if (began_ && rows_ >= want) return true;
    if (began_ && !end(st, err)) return false;
    rows_ = want;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (cudaStreamSynchronize(st) != cudaSuccess || !m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    if (ring_ && ring_->lent.empty() && !ring_open(err)) {
        std::string e2;
        ring_close(e2);
        return false;
    }
    // the experts off the card that the main card stages: all of them, or (the cards' split) its share
    const auto most_off = [&] {
        int most = 0;
        if (peer_) split_.assign((size_t) NL, SplitPlan{});
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            if (peer_) {
                split_[(size_t) l] = plan_layer(l);
                n = split_[(size_t) l].main_stage;
            } else {
                for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            }
            most = std::max(most, n);
        }
        return most;
    };
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    uint64_t own = work_bytes(rows_) + kMargin;
    int most = most_off();
    for (int round = 0;; ++round) {
        M5_PHASE_HOST(pf_lend);   // a round of the room: the card's free memory, the tier's lend
        const uint64_t need = own + 2 * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        cudaMemGetInfo(&free_b, &total_b);
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        basalt::log::info("basalt mistral5", "prompt path: %d rows want %llu MiB (buffers %llu, staging %d experts) of %llu MiB free above the floor",
                          rows_, (unsigned long long) (need >> 20), (unsigned long long) (own >> 20), most,
                          (unsigned long long) (avail >> 20));
        if (avail >= need) break;
        // lending takes slots from every layer, so the staging grows by about two slots for each one a layer gives up
        const uint64_t short_b = need - avail, ask = need + short_b / 4 + 2 * short_b / (uint64_t) NL;
        const bool lent = round < 8 && tier->partial_lend() && tier->lend(ask);
        if (!lent && rows_ > kMinChunk) {   // narrower buffers: more chunks, each with the same copies
            rows_ = fit_ = std::max(kMinChunk, rows_ / 2);
            basalt::log::info("basalt mistral5", "prompt path: chunks of %d rows (the card is %llu MiB short for wider)", rows_,
                              (unsigned long long) (short_b >> 20));
            own = work_bytes(rows_) + kMargin;
            round = -1;
            continue;
        }
        if (!lent) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            tier->reclaim(err, true);
            tier->grow();
            m_.experts()->prompt_begin(st, err);
            err = "no room on the card for the prompt path (" + std::to_string(short_b >> 20) + " MiB short)";
            return false;
        }
        tier->settle();
        most = most_off();
    }
    if (!m_.experts()->prompt_begin(st, err) || cudaStreamSynchronize(st) != cudaSuccess) return false;
    if (!alloc_all(err)) return false;
    stage_n_ = most;
    if (most > 0) {
        const size_t bytes = 2 * (size_t) most * slot + 4096;   // zeroed past the last blob: the products read past it
        if (cudaMalloc((void**) &staging_, bytes) != cudaSuccess || cudaMemset(staging_, 0, bytes) != cudaSuccess) {
            cudaGetLastError();
            staging_ = nullptr;
            free_all();
            err = "no device memory for the prompt's staging of the experts off the card (" + std::to_string(bytes >> 20) + " MiB)";
            return false;
        }
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    std::vector<int32_t> rank_h(peer_ ? (size_t) NL * NE : 0);
    for (int l = 0; l < NL && peer_; ++l) {   // the cards' split: the tables in its order, the main card's experts first
        const SplitPlan& sp = split_[(size_t) l];
        if (sp.main_stage > stage_n_) {
            free_all();
            err = "the cards' split changed while the prompt path opened";
            return false;
        }
        int k = 0;
        for (int i = 0; i < NE; ++i) {
            const int e = sp.order[(size_t) i];
            rank_h[(size_t) l * NE + e] = i;
            const uint8_t* dev = nullptr;
            if (i < sp.main_res) {
                dev = tier->locate(l, e).dev;
            } else if (i < sp.main_experts()) {
                dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                ram_[(size_t) l].push_back({k++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes});
            }
            up[(size_t) l * NE + i] = dev;
            dn[(size_t) l * NE + i] = dev ? dev + L.down_off : nullptr;
        }
    }
    for (int l = 0; l < NL && !peer_; ++l) {
        int k = 0;
        for (int e = 0; e < NE; ++e) {
            const core::ExpertTier::Source src = tier->locate(l, e);
            const uint8_t* dev = src.dev;
            if (!dev) {
                dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                const uint8_t* from = src.peer ? src.peer : tier->host_blob(l, e);
                ram_[(size_t) l].push_back({k++, from, m_.pack().experts[(size_t) l].blob_bytes});
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    cudaMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), cudaMemcpyHostToDevice, st);
    if (peer_) {
        cudaMemcpyAsync(rank_, rank_h.data(), rank_h.size() * 4, cudaMemcpyHostToDevice, st);
        int mr = 0, ms = 0, pr = 0, ps = 0;
        for (const SplitPlan& sp : split_) {
            mr += sp.main_res, ms += sp.main_stage, pr += sp.peer_res, ps += sp.peer_stage;
        }
        basalt::log::info("basalt mistral5", "prompt path: per layer the main card %d in place + %d staged, the second card %d in place + %d staged (RAM)",
                          mr / NL, ms / NL, pr / NL, ps / NL);
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) {
        free_all();
        err = "cannot write the prompt's expert tables";
        return false;
    }
    began_ = true;
    return true;
}

bool PromptPath::end(cudaStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    cudaStreamSynchronize(st);
    cudaStreamSynchronize(copy_);
    free_all();
    if (!ring_close(err)) return false;
    core::ExpertTier* tier = m_.tier();
    if (!tier->reclaim(err, true)) return false;
    tier->grow();
    return m_.experts()->prompt_begin(st, err) && cudaStreamSynchronize(st) == cudaSuccess;
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, cudaStream_t st) {
    cudaEventSynchronize(staged_);
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kMaxChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    cudaMemcpyAsync(w.io, io_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(w.io + w.R, io_h_ + kMaxChunk, (size_t) rows * 4, cudaMemcpyHostToDevice, st);
    cudaEventRecord(staged_, st);
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    cudaStreamWaitEvent(copy_, done_[b], 0);
    M5_PHASE(pf_stage_h2d, copy_);   // the layer's copies of the experts off the card (bytes in the counter of the same id)
    for (const Staged& x : ram_[(size_t) l]) {
        cudaMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x.k) * slot, x.host, x.bytes, cudaMemcpyDefault, copy_);
        M5_COUNT(pf_stage_h2d, x.bytes);
    }
    cudaEventRecord(copied_[b], copy_);
}

void PromptPath::start(cudaStream_t st) {
    if (ring_ && ring_->n > 0)
        for (int l = 0; l < std::min(ring_->depth, m_.geo().n_moe); ++l) ring_issue(l);
    if (!staging_) return;
    cudaEventRecord(done_[0], st);   // the chunk before's last reads of the staging come first
    cudaEventRecord(done_[1], st);
    for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue(l);
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, cudaStream_t st) {
    if (loaded_.insert({kTypeMxfp8, m.rows}).second) mmq::load(kTypeMxfp8, m.rows);
    const int32_t b[2] = {0, rows};
    cudaMemcpyAsync(bounds1_, b, 8, cudaMemcpyHostToDevice, st);   // pageable: copied before the call returns
    mmq::quantize(x, nullptr, xq_, kTypeMxfp8, m.K, m.K, rows, st);
    mmq::Product p;
    p.w = m.w;
    p.type = kTypeMxfp8;
    p.w_rows = m.rows;
    p.w_cols = m.K;
    p.expert_bytes = 0;
    p.n = 1;
    p.xq = xq_;
    p.bounds = bounds1_;
    p.ids = iota_;
    p.total_rows = rows;
    p.max_rows = rows;
    p.dst = y;
    p.ld_dst = m.rows;
    mmq_->run(p, st);
}

void PromptPath::bf16(const uint16_t* w, int64_t n_out, int64_t K, const float* x, int rows, float* y, int64_t ld_y,
                      cudaStream_t st) {
    if (K > m_.geo().n_embd) throw std::runtime_error("mistral5 prompt bf16: K past the model width");
    bk::f32_to_bf16_bulk(x, xb_, (int64_t) rows * K, st);
    const cublasHandle_t h = (cublasHandle_t) blas_;
    cublasSetStream(h, st);
    cublasSetWorkspace(h, blas_ws_, kBlasWorkspace);
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t e = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n_out, rows, (int) K, &one, w, CUDA_R_16BF, (int) K,
                                          xb_, CUDA_R_16BF, (int) K, &zero, y, CUDA_R_32F, (int) ld_y, CUBLAS_COMPUTE_32F,
                                          CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("mistral5 prompt bf16: cuBLAS status " + std::to_string((int) e));
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    if (peer_) return experts_peer(l, lat, ids, rows, out, st);
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp, P = rows * k;
    bk::moe_sort(ids, rows, k, NE, sort_scr_, bounds_, tok_, dst_, exp_, st);
    prefill::mxfp8::plan_blocks(bounds_, NE, blk_, st);
    prefill::mxfp8::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
    {
        M5_PHASE(pf_expert_gemm, st);   // the main card's expert products
        prefill::mxfp8::Product up;   // W4A8: the experts' MXFP4 codes widened to E4M3 on the FP8 block-scaled MMA
        up.blobs = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
        up.w_rows = F;
        up.w_cols = LT;
        up.n = NE;
        up.act = xq_lat_;
        up.act_rows = rows;
        up.bounds = bounds_;
        up.blk_off = blk_;
        up.blocks = prefill::mxfp8::max_blocks(P, NE);
        up.ids = tok_;
        up.w_mxfp4 = true;
        up_to_act(up, h_, P, F, g.clamp, xq_h_, fuse_, st);
        prefill::mxfp8::Product dn = up;
        dn.blobs = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE);
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.act = xq_h_;
        dn.act_rows = P;
        dn.ids = nullptr;
        dn.dst_ids = dst_;
        dn.dst = out;
        dn.ld_dst = LT;
        prefill::mxfp8::run(dn, st);
    }
    if (staging_) {   // the buffer is free for the layer after the next
        cudaEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

// The cards' split of one layer (prompt_split.hpp): the router's ids go through the split's order, so the main card's experts
// are the first ones of the sort and the second card's rows one block at its end. The routing comes to the host (the share
// builds its launches from it); the second card's rows are on their way while the main card runs its experts, and land
// in the pairs' places after them. Each row is the same product as on one card, so the sums are the same bits.
void PromptPath::experts_peer(int l, const float* lat, const int32_t* ids, int rows, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp, P = rows * k;
    const SplitPlan& sp = split_[(size_t) l];
    const int me = sp.main_experts();
    const bool ringed = ring_ && ring_->n > 0;
    remap_i32(ids, rank_ + (size_t) l * NE, P, ids_r_, st);
    bk::moe_sort(ids_r_, rows, k, NE, sort_scr_, bounds_, tok_, dst_, exp_, st);
    prefill::mxfp8::plan_blocks(bounds_, me, blk_, st);
    prefill::mxfp8::quantize_tokens(lat, rows, LT, LT, xq_lat_, st);
    int32_t* bnd = route_h_;
    int32_t* tok_h = route_h_ + NE + 1;
    int32_t* dst_h = tok_h + P;
    cudaMemcpyAsync(bnd, bounds_, (size_t) (NE + 1) * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(tok_h, tok_, (size_t) P * 4, cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(dst_h, dst_, (size_t) P * 4, cudaMemcpyDeviceToHost, st);
    cudaEventRecord(routed_, st);
    cudaEventSynchronize(routed_);
    const int mrows = bnd[me], prows = bnd[NE] - mrows;
    std::string err;
    if (prows > 0) {   // the second card's experts, in the sort's order, those with rows
        core::ExpertTier* tier = m_.tier();
        std::vector<prefill::PeerShare::Expert> ex;
        for (int i = me; i < NE; ++i) {
            if (bnd[i + 1] == bnd[i]) continue;
            const core::ExpertTier::Source src = tier->locate(l, sp.order[(size_t) i]);
            prefill::PeerShare::Expert x;
            x.on_peer = i < me + sp.peer_res;
            x.blob = x.on_peer ? src.peer : src.pinned;
            if (const int q = i - me - sp.peer_res; !x.on_peer && ringed && q < ring_->n && src.pinned) {
                x.blob = ring_->slot[(size_t) (l % ring_->depth) * ring_->n + q];   // copied ahead (ring_issue)
                x.on_peer = true;
            }
            x.tok = tok_h + bnd[i];
            x.n = bnd[i + 1] - bnd[i];
            ex.push_back(x);
        }
        lay_.x_planes = xq_lat_;
        lay_.x_bytes = prefill::mxfp8::act_bytes(rows, LT);
        M5_PHASE_HOST(pf_peer_launch);   // the host's part of the second card's launch (its table, its staging queued)
        if (!share_->run(lay_, lat, rows, ex, peer_rows_, st, err)) throw std::runtime_error("mistral5 prompt peer share: " + err);
    }
    if (staging_) cudaStreamWaitEvent(st, copied_[l & 1], 0);
    if (mrows > 0) {   // the main card's experts
        M5_PHASE(pf_expert_gemm, st);
        prefill::mxfp8::Product up;
        up.blobs = reinterpret_cast<const unsigned long long*>(up_ptrs_ + (size_t) l * NE);
        up.w_rows = F;
        up.w_cols = LT;
        up.n = me;
        up.act = xq_lat_;
        up.act_rows = rows;
        up.bounds = bounds_;
        up.blk_off = blk_;
        up.blocks = prefill::mxfp8::max_blocks(mrows, me);
        up.ids = tok_;
        up.w_mxfp4 = true;
        up_to_act(up, h_, mrows, F, g.clamp, xq_h_, fuse_, st);
        prefill::mxfp8::Product dn = up;
        dn.blobs = reinterpret_cast<const unsigned long long*>(dn_ptrs_ + (size_t) l * NE);
        dn.w_rows = LT;
        dn.w_cols = F;
        dn.act = xq_h_;
        dn.act_rows = mrows;
        dn.ids = nullptr;
        dn.dst_ids = dst_;
        dn.dst = out;
        dn.ld_dst = LT;
        prefill::mxfp8::run(dn, st);
    }
    if (prows > 0) {
        M5_PHASE(pf_peer_join, st);   // the main stream waiting for the second card's rows, and their scatter
        if (!share_->join(st, err)) throw std::runtime_error("mistral5 prompt peer share: " + err);
        bk::scatter_rows_f32(peer_rows_, out, dst_ + mrows, prows, LT, st);
    }
    if (ringed) {   // the buffer is free for the layer `depth` on
        cudaEventRecord(ring_->freed[l % ring_->depth], st);
        if (l + ring_->depth < g.n_moe) ring_issue(l + ring_->depth);
    }
    if (staging_) {   // the buffer is free for the layer after the next
        cudaEventRecord(done_[l & 1], st);
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

}  // namespace basalt::models::mistral5

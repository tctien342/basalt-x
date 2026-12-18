// src/models/mistral5/session_topk.cpp - DIAGNOSTIC, env-gated, default off: a dump of the indexer's top-k position lists.
//
//   MISTRAL5_TOPK_LOG=<path>      append binary records of every sparse-attention layer's selection to the file
//   MISTRAL5_TOPK_LOG_MB=<n>      cap on the file (default 512 MiB); past it nothing more is written (one line on stderr)
//   MISTRAL5_TOPK_ROWS=all        decode windows: log every row (default: row 0 of each window)
//   MISTRAL5_TOPK_LOG_PREFILL=1   also prompt chunks: the rows whose position is a multiple of 256
//
// File: 16-byte header {char magic[8]="M5TOPK01"; u32 top_k; u32 n_layers}, then records
//   {i64 step; i64 pos; i32 layer_flags; i32 n; i32 positions[n]}   (layer_flags: bits 0-7 the layer's index among the
//   sparse-attention layers, bit 8 set for a prompt chunk row). `step` counts decode windows (a prompt row carries the
//   number of windows so far). A row whose position has top_k keys or fewer selects them all and is not logged.
// Cost when off: one null-pointer test per attention layer; no buffer, no copy, no graph node.
#include "models/mistral5/session_internal.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::models::mistral5 {

struct TopkLog {
    FILE* f = nullptr;
    size_t cap = 0, written = 0;
    bool all_rows = false, prefill = false, full = false;
    int top_k = 0, n_layers = 0;
    int32_t* stage = nullptr;     // pinned [n_layers][kRows][top_k]: the last window's selections
    int32_t* pstage = nullptr;    // pinned [kPSlots][top_k]: a prompt chunk's sampled rows
    int64_t step = 0, pos0 = 0;   // windows so far; the prompt chunk's first position
    struct Ent {
        int layer;
        int64_t pos;
    };
    std::vector<Ent> pent;        // the prompt chunk's sampled rows, in pstage order
    static constexpr int kPSlots = 16384 / 256 * 8 + 64;   // chunk <= 16384 rows, one in 256, 8+ layers
};

void Session::topk_init() {
    const char* path = std::getenv("MISTRAL5_TOPK_LOG");
    if (!path || !*path) return;
    auto t = std::make_unique<TopkLog>();
    t->top_k = g_.top_k;
    t->n_layers = (int) caches_.size();
    const char* mb = std::getenv("MISTRAL5_TOPK_LOG_MB");
    t->cap = (size_t) ((mb && std::atoll(mb) > 0) ? std::atoll(mb) : 512) << 20;
    const char* rows = std::getenv("MISTRAL5_TOPK_ROWS");
    t->all_rows = rows && std::strcmp(rows, "all") == 0;
    const char* pf = std::getenv("MISTRAL5_TOPK_LOG_PREFILL");
    t->prefill = pf && std::strcmp(pf, "1") == 0;
    t->f = std::fopen(path, "ab");
    if (!t->f) {
        std::fprintf(stderr, "mistral5 topk: cannot open %s\n", path);
        return;
    }
    if (cudaMallocHost((void**) &t->stage, (size_t) t->n_layers * kRows * t->top_k * 4) != cudaSuccess) return;
    if (t->prefill && cudaMallocHost((void**) &t->pstage, (size_t) TopkLog::kPSlots * t->top_k * 4) != cudaSuccess) return;
    std::fseek(t->f, 0, SEEK_END);
    if (std::ftell(t->f) == 0) {
        const uint32_t h[2] = {(uint32_t) t->top_k, (uint32_t) t->n_layers};
        std::fwrite("M5TOPK01", 1, 8, t->f);
        std::fwrite(h, 4, 2, t->f);
        std::fflush(t->f);
    }
    std::fprintf(stderr, "mistral5 topk: logging to %s (cap %zu MiB, rows %s, prefill %d)\n", path, t->cap >> 20,
                 t->all_rows ? "all" : "row0", (int) t->prefill);
    tk_ = t.release();
}

void Session::topk_close() {
    if (!tk_) return;
    if (tk_->f) std::fclose(tk_->f);
    if (tk_->stage) cudaFreeHost(tk_->stage);
    if (tk_->pstage) cudaFreeHost(tk_->pstage);
    delete tk_;
    tk_ = nullptr;
}

// After idx_topk of a pass (rows r0..r0+n of `rows`) of sparse-attention layer `layer`: the selections to the pinned stage.
void Session::topk_note(const int32_t* sel, int layer, int r0, int n, int rows) {
    TopkLog& t = *tk_;
    if (rows <= kRows) {   // a decode window (inside its graph too: a plain copy node)
        cudaMemcpyAsync(t.stage + ((size_t) layer * kRows + r0) * t.top_k, sel, (size_t) n * t.top_k * 4, cudaMemcpyDeviceToHost,
                        stream_);
    } else if (t.pstage) {
        for (int i = 0; i < n; ++i) {
            const int64_t p = t.pos0 + r0 + i;
            if (p % 256 != 0 || p + 1 <= t.top_k || t.pent.size() >= (size_t) TopkLog::kPSlots) continue;
            cudaMemcpyAsync(t.pstage + t.pent.size() * t.top_k, sel + (size_t) i * t.top_k, (size_t) t.top_k * 4,
                            cudaMemcpyDeviceToHost, stream_);
            t.pent.push_back({layer, p});
        }
    }
}

static void put(TopkLog& t, int64_t step, int64_t pos, int32_t lf, const int32_t* p) {
    const size_t bytes = 24 + (size_t) t.top_k * 4;
    if (t.written + bytes > t.cap) {
        if (!t.full) std::fprintf(stderr, "mistral5 topk: file cap reached, logging stops\n");
        t.full = true;
        return;
    }
    const int32_t n = t.top_k;
    std::fwrite(&step, 8, 1, t.f);
    std::fwrite(&pos, 8, 1, t.f);
    std::fwrite(&lf, 4, 1, t.f);
    std::fwrite(&n, 4, 1, t.f);
    std::fwrite(p, 4, (size_t) t.top_k, t.f);
    t.written += bytes;
}

// A decode window's selections (its graph has run): the stage to the file after the stream is done.
void Session::topk_window(int64_t pos0, int rows) {
    TopkLog& t = *tk_;
    if (!t.f) return;
    cudaStreamSynchronize(stream_);
    for (int r = 0; r < (t.all_rows ? rows : 1); ++r) {
        if (pos0 + r + 1 <= t.top_k) continue;
        for (int l = 0; l < t.n_layers; ++l) put(t, t.step, pos0 + r, l, t.stage + ((size_t) l * kRows + r) * t.top_k);
    }
    std::fflush(t.f);
    ++t.step;
}

void Session::topk_chunk_begin(int64_t pos0) {
    tk_->pos0 = pos0;
    tk_->pent.clear();
}

// A prompt chunk's sampled rows (its body has been queued): to the file after the stream is done.
void Session::topk_chunk_end() {
    TopkLog& t = *tk_;
    if (!t.f || t.pent.empty()) return;
    cudaStreamSynchronize(stream_);
    for (size_t i = 0; i < t.pent.size(); ++i) put(t, t.step, t.pent[i].pos, t.pent[i].layer | 0x100, t.pstage + i * t.top_k);
    std::fflush(t.f);
    t.pent.clear();
}

}  // namespace basalt::models::mistral5

// src/models/mistral5/session_state.cpp - a Mistral 5 session's conversation as the engine keeps it: the running state at a
// position (a checkpoint: prompt-cache, turn and tail checkpoints, the rewind of a cancelled read), the positional cells below
// a position (a conversation parked to RAM or disk), and the notes embedding's private pass.
//
// All of it is the Session's own (no model-global state): a session per slot carries it over.
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/checkpoint_regions.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/embed_pool.hpp"
#include "models/mistral5/prompt.hpp"
#include "models/mistral5/state_layout.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <functional>

namespace basalt::models::mistral5 {

namespace {

// MISTRAL5_STATE_HASH=1: a 64-bit digest of the running state (and of the cells) at a checkpoint's save and restore and around EMB, in
// the log, so a test can tell "the state differs" from "the numerics differ" (the prompt path's lend and take-back moves which experts
// sit on the card, and an expert off the card is computed on the CPU: two runs of one prompt then differ in the last bits with the state
// equal; the digest is placement-independent: the prompt path reads every expert from the same bytes).
bool state_hash_on() {
    static const bool on = [] {
        const char* v = std::getenv("MISTRAL5_STATE_HASH");
        return v && v[0] == '1';
    }();
    return on;
}

// Moves bytes [at, at + n) of a sparse-attention layer's rows by position (kTierRowBytes a position, as a parked conversation holds them)
// between a buffer's chunk and the host KV pool: whole rows straight, a row cut by the chunk's edge through a copy of it.
template <bool Out>
bool pool_span(HostKvPool& pool, int slot, int layer, size_t at, size_t n, uint8_t* chunk) {
    constexpr size_t R = kTierRowBytes;
    uint8_t row[R];
    for (size_t done = 0; done < n;) {
        const int64_t p = (int64_t) ((at + done) / R);
        const size_t off = (at + done) % R;
        if (off == 0 && n - done >= R) {
            const size_t rows = (n - done) / R;
            if (!(Out ? pool.copy_out(slot, layer, p, (int64_t) rows, chunk + done) : pool.copy_in(slot, layer, p, (int64_t) rows, chunk + done)))
                return false;
            done += rows * R;
            continue;
        }
        const size_t take = std::min(R - off, n - done);
        if (!pool.copy_out(slot, layer, p, 1, row)) return false;
        if (Out) {
            std::memcpy(chunk + done, row + off, take);
        } else {
            std::memcpy(row + off, chunk + done, take);
            if (!pool.copy_in(slot, layer, p, 1, row)) return false;
        }
        done += take;
    }
    return true;
}

uint64_t digest_dev(uint64_t h, const void* dev, size_t bytes) {
    constexpr size_t kPiece = 32u << 20;
    std::vector<uint64_t> buf(kPiece / 8);
    for (size_t at = 0; at < bytes; at += kPiece) {
        const size_t n = std::min(kPiece, bytes - at);
        if (cudaMemcpy(buf.data(), (const uint8_t*) dev + at, n, cudaMemcpyDeviceToHost) != cudaSuccess) {
            cudaGetLastError();
            return h ^ 0xBADull;
        }
        for (size_t i = 0; i < (n + 7) / 8; ++i) h = (h ^ buf[i]) * 1099511628211ull;
    }
    return h;
}

}  // namespace

// ---- the running state ----------------------------------------------------------------------------------------------------
//
// What a checkpoint at `pos` holds is what the next window reads and cannot be rewound: the kept DeltaProduct states (gs_),
// their convolution histories (gconv_), and the final state of the row before the MTP's next one (h_last_), with the head's
// mtp_next_. The wide residual's streams, the window's records (gs_win_, rec_*), tap_ and the logits are a window's own: a
// window starts from the embedding and reads nothing of the last one but the kept state, so they are not kept.
// The caches (the attention's rows and indexer keys, the MTP block's) are positional: a row below `pos` is the conversation's
// as long as the tokens below it are, a row from `pos` on is written again before it is read (every attention row reads the
// keys 0..its position only, idx_scores/idx_topk/sdsa_attend: pos[r] + 1), so a checkpoint restored beside a longer
// conversation with the same first `pos` tokens needs none of them. The MTP block's rows below mtp_next_ are written, those
// from it on are written by settle() or the next prompt chunk before they are read.

size_t Session::running_bytes() const { return running_state_bytes(g_); }

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& s) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative checkpoint position"};
    if (save && synth_) return {model::Status::Refused, "mistral5: a synthetic conversation (MISTRAL5_DIAG_KV_FILL) is not kept"};
    s.regions.clear();
    s.peer_regions.clear();
    s.further.clear();
    s.peer_stream = nullptr;
    s.peer_device = -1;
    s.stream = stream_;
    if (snap_pos_ >= 0 && pos == snap_pos_) {   // a read's mark that the read went past (PrefillRequest::mark): its kept state
        if (save) {
            quiesce();
            StateHead h;
            h.mtp_next = snap_mtp_next_;
            h.has_mtp = m_.mtp() ? 1 : 0;
            put_state_head(s.head, h);
            if (state_hash_on()) {
                cudaStreamSynchronize(stream_);
                uint64_t d = 1469598103934665603ull;
                d = digest_dev(d, snap_gs_, gdp_state_floats(g_) * sizeof(float));
                d = digest_dev(d, snap_conv_, gdp_conv_floats(g_) * sizeof(float));
                if (m_.mtp() && snap_mtp_next_ > 0) d = digest_dev(d, snap_h_, (size_t) g_.n_embd * sizeof(float));
                basalt::log::info("basalt mistral5", "state hash: checkpoint saved at %lld: %016llx (mtp_next %lld, the read's mark)",
                                  (long long) pos, (unsigned long long) d, (long long) snap_mtp_next_);
            }
        } else {
            s.head.assign(kStateHeadBytes, 0);
        }
        s.regions.push_back({snap_gs_, gdp_state_floats(g_) * sizeof(float)});
        s.regions.push_back({snap_conv_, gdp_conv_floats(g_) * sizeof(float)});
        s.regions.push_back({snap_h_, (size_t) g_.n_embd * sizeof(float)});
        return {};
    }
    if (save) {
        // the kept state moves on to `pos` (the last window's first rows, the MTP's rows up to it), then it is what the
        // regions hold
        if (stale_) return stale();
        std::string err;
        quiesce();   // (settle writes the MTP block's rows: another slot's drafter chain must be done with the doorbell)
        if (pos == 0 || !settle(pos, err)) return {model::Status::Error, "mistral5: no checkpoint at " + std::to_string((long long) pos) + (err.empty() ? "" : ": " + err)};
        StateHead h;
        h.mtp_next = mtp_next_;
        h.has_mtp = m_.mtp() ? 1 : 0;
        put_state_head(s.head, h);
        if (state_hash_on()) {
            cudaStreamSynchronize(stream_);
            uint64_t d = 1469598103934665603ull;
            d = digest_dev(d, gs_, gdp_state_floats(g_) * sizeof(float));
            d = digest_dev(d, gconv_, gdp_conv_floats(g_) * sizeof(float));
            if (m_.mtp() && mtp_next_ > 0) d = digest_dev(d, h_last_, (size_t) g_.n_embd * sizeof(float));
            basalt::log::info("basalt mistral5", "state hash: checkpoint saved at %lld: %016llx (mtp_next %lld)", (long long) pos,
                              (unsigned long long) d, (long long) mtp_next_);
        }
    } else {
        s.head.assign(kStateHeadBytes, 0);
    }
    s.regions.push_back({gs_, gdp_state_floats(g_) * sizeof(float)});
    s.regions.push_back({gconv_, gdp_conv_floats(g_) * sizeof(float)});
    s.regions.push_back({h_last_, (size_t) g_.n_embd * sizeof(float)});
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    if (pos < 0 || pos > m_.context()) return {model::Status::Error, "mistral5: a restored position outside the context"};
    const StateHead h = get_state_head(head);
    if (h.has_mtp != (m_.mtp() ? 1 : 0)) return {model::Status::Error, "mistral5: a checkpoint of a session with another MTP setting"};
    if (h.mtp_next < 0 || h.mtp_next > pos) return {model::Status::Error, "mistral5: a checkpoint's MTP position is past it"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the copies of a restore failed"};
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = h.mtp_next;
    stale_ = false;
    synth_ = false;
    snap_pos_ = -1;
    head_rows_ = 0;
    ds_.pending = 0;
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    if (state_hash_on()) {
        uint64_t d = 1469598103934665603ull;
        d = digest_dev(d, gs_, gdp_state_floats(g_) * sizeof(float));
        d = digest_dev(d, gconv_, gdp_conv_floats(g_) * sizeof(float));
        if (m_.mtp() && mtp_next_ > 0) d = digest_dev(d, h_last_, (size_t) g_.n_embd * sizeof(float));
        basalt::log::info("basalt mistral5", "state hash: checkpoint restored at %lld: %016llx (mtp_next %lld)", (long long) pos,
                          (unsigned long long) d, (long long) mtp_next_);
    }
    return {};
}

// ---- the parked cells -----------------------------------------------------------------------------------------------------
//
// One ConversationKv a sparse-attention layer (the MTP block's last): `k` its rows by position (kv_row_bytes), `v` its indexer
// keys (kIdxRowBytes), a page a position, no pooled rows.

size_t Session::cells_bytes(int64_t positions) const {
    return positions <= 0 ? 0 : (size_t) positions * cell_bytes_a_position(g_, m_.kv_fmt(), m_.mtp() != nullptr);
}

namespace {

struct CellLayer {
    const SdsaCache* c;
    KvFmt fmt;
};

}  // namespace

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    kv.clear();
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (positions == 0) return {};
    if (synth_) return {model::Status::Refused, "mistral5: a synthetic conversation (MISTRAL5_DIAG_KV_FILL) is not kept"};
    std::string err;
    if (lent_ > 0 && !unlend(err)) return {model::Status::Refused, "mistral5: " + err};   // (the cells are on the shelf: back them first)
    if (elastic_ && positions > backed_) return {model::Status::Error, "mistral5: the cells to save are not backed"};
    if (stale_) return stale();
    quiesce();
    if (win_rows_ > 0 && !settle(positions, err)) return {model::Status::Error, "mistral5: " + err};   // (the checkpoint's save settled it)
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the window before a save failed"};
    std::vector<CellLayer> layers;
    for (const SdsaCache& c : caches_) layers.push_back({&c, m_.kv_fmt()});
    if (m_.mtp()) layers.push_back({&mtp_cache_, KvFmt::Bf16});
    const auto down = [](const uint8_t* dev, core::ConversationBuffer& to) {
        return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
            return core::device_copy(p, dev + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        });
    };
    KvTier* const kt = m_.kv_tier();
    for (size_t li = 0; li < layers.size(); ++li) {
        const CellLayer& l = layers[li];
        const bool tiered = li < caches_.size() && tier_layer((int) li) >= 0;   // its rows are in the host pool
        core::ConversationKv k;
        k.format = cell_format(l.fmt);
        k.page_size = 1;
        k.cells = positions;
        k.heads = 1;
        k.head_dim = kSdsaHeadDim;
        k.idx_dim = kIdxDim;
        k.k.resize_for_overwrite((size_t) positions * kv_row_bytes(l.fmt));
        k.v.resize_for_overwrite((size_t) positions * kIdxRowBytes);
        const bool rows_ok = tiered ? k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) { return pool_span<true>(kt->pool(), id_, (int) li, at, n, p); })
                                    : down(l.c->kv, k.k);
        if (!rows_ok || !down(l.c->idx, k.v)) return {model::Status::Error, "mistral5: reading a cache back failed"};
        kv.push_back(std::move(k));
    }
    return {};
}

bool Session::upload_cells(const std::vector<core::ConversationKv>& kv, int64_t positions, std::string& err) {
    const size_t want = caches_.size() + (m_.mtp() ? 1 : 0);
    if (kv.size() != want) {
        err = "a parked conversation has other caches";
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the window before a restore failed";
        return false;
    }
    const auto up = [](uint8_t* dev, const core::ConversationBuffer& from) {
        return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t at) {
            return core::device_copy(dev + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        });
    };
    KvTier* const kt = m_.kv_tier();
    for (size_t i = 0; i < want; ++i) {
        const bool mtp = i >= caches_.size();
        const bool tiered = !mtp && tier_layer((int) i) >= 0;   // its rows go to the host pool
        const SdsaCache& c = mtp ? mtp_cache_ : caches_[i];
        const KvFmt fmt = mtp ? KvFmt::Bf16 : m_.kv_fmt();
        const core::ConversationKv& k = kv[i];
        if (k.format != cell_format(fmt) || k.page_size != 1 || k.cells != positions || k.pooled_rows != 0 ||
            k.k.size() != (size_t) positions * kv_row_bytes(fmt) || k.v.size() != (size_t) positions * kIdxRowBytes) {
            err = "a parked conversation has other caches";
            return false;
        }
        const bool rows_ok = tiered ? k.k.visit(0, k.k.size(), [&](const uint8_t* p, size_t n, size_t at) {
                                 return pool_span<false>(kt->pool(), id_, (int) i, at, n, const_cast<uint8_t*>(p));
                             })
                                    : up(c.kv, k.k);
        if (!rows_ok || !up(c.idx, k.v)) {
            err = "writing a cache back failed";
            return false;
        }
    }
    if (kt) kt->refill(id_, positions, stream_);   // the hit caches forgotten and filled (the sinks and the ring) from the pool's rows
    return true;
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    const size_t want = caches_.size() + (m_.mtp() ? 1 : 0);
    if (positions == 0) return {};
    if (kv.size() != want) return {model::Status::Error, "mistral5: a parked conversation has other caches"};
    std::string err;
    stale_ = true;   // the state's restore (running_restored) says the conversation stands again
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    if (lent_ > 0) {   // a conversation of this slot is on the shelf: the restored one replaces it
        shelf_.clear();
        shelf_.shrink_to_fit();
        lent_ = 0;
    }
    if (!grow_positions(positions, err)) return {model::Status::Refused, "mistral5: " + err};
    if (!upload_cells(kv, positions, err)) return {model::Status::Error, "mistral5: " + err};
    synth_ = false;
    return {};
}

// ---- MISTRAL5_DIAG_KV_FILL: synthetic rows, a decode measurement at long context without reading its prompt ------------------

int diag_fill_token() {
    static const int t = [] {
        const char* v = std::getenv("MISTRAL5_DIAG_KV_FILL");
        if (!v || !*v) return -1;
        char* e = nullptr;
        const long n = std::strtol(v, &e, 10);
        return *e == 0 && n >= 0 && n < (1L << 30) ? (int) n : -1;
    }();
    return t;
}

namespace {

uint64_t mix64(uint64_t x) {   // splitmix64's finalizer
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// `rows` rows of `bytes` from position p0 of cache `layer`: codes that are finite as FP8 E4M3 (exponent field 0, 2, 4 or 6: |x| < 1) and
// small as int8, BF16 values of 2^-7 .. 2^-5, and every row's trailing FP32 scales (FP8/int8 rows: 4, indexer keys: 1) 1/16.
void synth_rows(uint8_t* out, size_t bytes, int scales, bool bf16, int layer, int64_t p0, int64_t rows, uint64_t seed) {
    const size_t codes = bytes - (size_t) scales * 4;
    for (int64_t r = 0; r < rows; ++r) {
        uint8_t* row = out + (size_t) r * bytes;
        uint64_t s = mix64(seed ^ ((uint64_t) layer << 48) ^ (uint64_t) (p0 + r));
        for (size_t i = 0; i < codes; i += 8) {
            s = mix64(s);
            uint64_t w = s;
            if (bf16) {   // 4 values a word: sign, exponent 120 .. 122, mantissa
                uint64_t m = 0;
                for (int k = 0; k < 4; ++k) {
                    const uint64_t b = (w >> (16 * k)) & 0xffff;
                    m |= ((b & 0x807f) | ((0x78 + ((b >> 7) % 3)) << 7)) << (16 * k);
                }
                w = m;
            } else {
                w &= 0xb7b7b7b7b7b7b7b7ull;
            }
            std::memcpy(row + i, &w, std::min<size_t>(8, codes - i));
        }
        const float sc = 1.0f / 16.0f;
        for (int k = 0; k < scales; ++k) std::memcpy(row + codes + 4 * (size_t) k, &sc, 4);
    }
}

}  // namespace

bool Session::diag_fill(int64_t pos0, int n, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    const int64_t p1 = pos0 + n;
    if (n <= 0 || p1 > m_.context() || (elastic_ && p1 > backed_)) {
        err = "diag kv fill: positions not backed";
        return false;
    }
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "diag kv fill: the window before it failed";
        return false;
    }
    KvTier* const kt = m_.kv_tier();
    const size_t layers = caches_.size() + (m_.mtp() ? 1 : 0);
    const uint64_t seed = 0x6d356e6b76ull ^ (uint64_t) diag_fill_token();
    constexpr int64_t kStep = 4096;   // positions a host buffer
    std::vector<uint8_t> buf;
    for (size_t i = 0; i < layers; ++i) {
        const bool mtp = i >= caches_.size();
        const SdsaCache& c = mtp ? mtp_cache_ : caches_[i];
        const KvFmt fmt = mtp ? KvFmt::Bf16 : m_.kv_fmt();
        const bool tiered = !mtp && tier_layer((int) i) >= 0;   // its rows go to the host pool
        const size_t rb = kv_row_bytes(fmt);
        for (int64_t p = pos0; p < p1; p += kStep) {
            const int64_t m = std::min(kStep, p1 - p);
            buf.resize((size_t) m * rb);
            synth_rows(buf.data(), rb, fmt == KvFmt::Bf16 ? 0 : 4, fmt == KvFmt::Bf16, (int) i, p, m, seed);
            const bool rows_ok = tiered ? kt->pool().copy_in(id_, (int) i, p, m, buf.data())
                                        : core::device_copy(c.kv + (size_t) p * rb, buf.data(), buf.size(), cudaMemcpyHostToDevice) == cudaSuccess;
            buf.resize((size_t) m * kIdxRowBytes);
            synth_rows(buf.data(), kIdxRowBytes, 1, false, 64 + (int) i, p, m, seed);
            if (!rows_ok || core::device_copy(c.idx + (size_t) p * kIdxRowBytes, buf.data(), buf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "diag kv fill: writing a cache failed";
                return false;
            }
        }
    }
    if (kt) kt->refill(id_, p1, stream_);   // the hit caches forgotten and filled (the sinks and the ring) from the pool's rows
    if (m_.mtp()) {   // the MTP block's rows below p1 - 1 are written; the row before it (h_last_) a zero state
        cudaMemsetAsync(h_last_, 0, (size_t) g_.n_embd * 4, stream_);
        mtp_next_ = p1 - 1;
    }
    win_pos_ = p1;
    win_rows_ = 0;
    synth_ = true;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "diag kv fill: the hit caches' refill failed";
        return false;
    }
    basalt::log::info("basalt mistral5", "diag kv fill (slot %d): %lld positions in %.0f ms", id_, (long long) p1,
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return true;
}

// ---- EMB: the notes' embeddings --------------------------------------------------------------------------------------------
//
// `layer` L (1 .. embed_info().layers, 0 = the last): the hidden state after the first L BLOCKS of the forward, read through
// the output norm like the last one. A block is a mixer (a DeltaProduct or a sparse attention) with its shortcut MoE, or a dense
// MLP: the pattern's 72 sublayers are 44 blocks, so layers = 44. Each text is read from an EMPTY sequence on the prompt path
// into private scratch (its own DeltaProduct states and attention caches: the conversation's are swapped out of the members
// the forward reads for the pass and put back after), without the MTP block, and its rows are pooled (last or mean) and
// L2-normalised on the host.

bool Session::embed_info(EmbedInfo& info) const {
    if (m_.flags().embed_batch <= 0 || emb_gs_ == nullptr) return false;
    info.batch = (int) m_.flags().embed_batch;
    info.cap = std::min<int64_t>(m_.flags().embed_cap, kEmbedMaxCap);
    info.dim = g_.n_embd;
    info.layers = (int) m_.blocks().size();
    info.tag = emb_tag_;
    return true;
}

// The kept state at a read's mark (PrefillRequest::mark), allocated at the first mark.
bool Session::snap_alloc(std::string& err) {
    if (snap_gs_ && snap_conv_ && snap_h_) return true;
    bool ok = true;
    snap_gs_ = (float*) alloc(gdp_state_floats(g_) * sizeof(float), ok);
    snap_conv_ = (float*) alloc(gdp_conv_floats(g_) * sizeof(float), ok);
    snap_h_ = (float*) alloc((size_t) g_.n_embd * sizeof(float), ok);
    if (!ok) {
        cudaGetLastError();
        snap_gs_ = snap_conv_ = snap_h_ = nullptr;
        err = "out of device memory for the running state at a read's mark";
        return false;
    }
    return true;
}

// The live state, settled at the mark (a read in windows stops there), as the mark's.
bool Session::snap_live(std::string& err) {
    if (!snap_alloc(err)) return false;
    cudaMemcpyAsync(snap_gs_, gs_, gdp_state_floats(g_) * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    cudaMemcpyAsync(snap_conv_, gconv_, gdp_conv_floats(g_) * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    cudaMemcpyAsync(snap_h_, h_last_, (size_t) g_.n_embd * sizeof(float), cudaMemcpyDeviceToDevice, stream_);
    snap_mtp_next_ = mtp_next_;
    snap_pos_ = mark_;
    return true;
}

bool Session::embed_init(std::string& err) {
    if (m_.flags().embed_batch <= 0 || id_ != 0) return true;   // the engine runs EMB on slot 0's session only (embed_command.cpp), between windows: one scratch
    const int64_t cap = std::min<int64_t>(m_.flags().embed_cap, kEmbedMaxCap);
    const int64_t pos = embed_positions(cap);
    bool ok = true;
    emb_gs_ = (float*) alloc(gdp_state_floats(g_) * sizeof(float), ok);
    emb_gconv_ = (float*) alloc(gdp_conv_floats(g_) * sizeof(float), ok);
    emb_caches_.assign(caches_.size(), SdsaCache{});
    for (SdsaCache& c : emb_caches_) {
        c.fmt = m_.kv_fmt();
        c.kv = (uint8_t*) alloc((size_t) pos * kv_row_bytes(c.fmt), ok);
        c.idx = (uint8_t*) alloc((size_t) pos * kIdxRowBytes, ok);
        if (c.kv) cudaMemsetAsync(c.kv, 0, (size_t) pos * kv_row_bytes(c.fmt), stream_);
        if (c.idx) cudaMemsetAsync(c.idx, 0, (size_t) pos * kIdxRowBytes, stream_);
    }
    if (!ok) {
        cudaGetLastError();
        emb_gs_ = nullptr;
        err = "out of device memory for the embedding scratch";
        return false;
    }
    char tag[24];
    std::snprintf(tag, sizeof tag, "%016llx", (unsigned long long) core::conversation_store_hash_file(m_.pack().file.path(), 1));
    emb_tag_ = tag;
    basalt::log::info("basalt mistral5", "EMB on: up to %lld texts of %lld tokens, dim %d, %d layers (blocks), pack %s, %.0f MiB of scratch",
                      (long long) m_.flags().embed_batch, (long long) cap, g_.n_embd, (int) m_.blocks().size(), emb_tag_.c_str(),
                      (double) embed_scratch_bytes(g_, m_.kv_fmt(), cap) / (1024.0 * 1024.0));
    return true;
}

model::Result Session::embed(const std::vector<std::vector<int32_t>>& texts, int layer, bool mean, const std::function<bool()>& stop,
                             std::vector<float>& out) {
    if (!emb_gs_) return {model::Status::NotImplemented, "mistral5: the engine runs without --embed-batch"};
    quiesce();   // (another slot's drafter chain still on the doorbell)
    const int64_t cap = std::min<int64_t>(m_.flags().embed_cap, kEmbedMaxCap);
    std::vector<int64_t> lens;
    for (const auto& t : texts) lens.push_back((int64_t) t.size());
    std::string err;
    if (!embed_fits(lens, m_.flags().embed_batch, cap, err)) return {model::Status::Error, "mistral5: " + err};
    const int blocks = (int) m_.blocks().size();
    if (layer < 0 || layer > blocks) return {model::Status::Error, "mistral5: layer " + std::to_string(layer) + " is outside 0.." + std::to_string(blocks)};
    for (const auto& t : texts)
        for (const int32_t id : t)
            if (id < 0 || id >= g_.n_vocab) return {model::Status::Error, "mistral5: a token id is outside the vocabulary"};
    // the conversation stays as it is: what the pass changes (the members the forward reads, the window's position) is put back
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    // (MISTRAL5_STATE_HASH: the live state's digest before and after, kept cells included: EMB must not touch them)
    const auto live_digest = [&] {
        uint64_t d = 1469598103934665603ull;
        d = digest_dev(d, gs_, gdp_state_floats(g_) * sizeof(float));
        d = digest_dev(d, gconv_, gdp_conv_floats(g_) * sizeof(float));
        if (m_.mtp() && mtp_next_ > 0) d = digest_dev(d, h_last_, (size_t) g_.n_embd * sizeof(float));
        {
            const int64_t cells = std::min<int64_t>(win_pos_, elastic_ ? backed_ : m_.context());
            for (size_t l = 0; l < caches_.size(); ++l) {
                const SdsaCache& c = caches_[l];
                if (tier_layer((int) l) < 0) d = digest_dev(d, c.kv, (size_t) cells * kv_row_bytes(c.fmt));   // (a tier's rows are the pool's: its hit cache is not the conversation)
                d = digest_dev(d, c.idx, (size_t) cells * kIdxRowBytes);
            }
            if (m_.mtp() && mtp_cache_.kv) {
                const int64_t mc = std::min<int64_t>(mtp_next_, cells);
                d = digest_dev(d, mtp_cache_.kv, (size_t) mc * kv_row_bytes(KvFmt::Bf16));
                d = digest_dev(d, mtp_cache_.idx, (size_t) mc * kIdxRowBytes);
            }
        }
        return d;
    };
    const uint64_t before = state_hash_on() ? live_digest() : 0;
    struct Saved {
        float *gs, *gconv;
        std::vector<SdsaCache> caches;
        int64_t win_pos;
        int win_rows, cut;
        bool no_mtp;
    } const saved{gs_, gconv_, caches_, win_pos_, win_rows_, cut_blocks_, no_mtp_};
    gs_ = emb_gs_;
    gconv_ = emb_gconv_;
    caches_ = emb_caches_;
    no_mtp_ = true;
    cut_blocks_ = layer == 0 || layer == blocks ? -1 : layer;
    const auto restore = [&] {
        cudaStreamSynchronize(stream_);
        gs_ = saved.gs, gconv_ = saved.gconv, caches_ = saved.caches;
        win_pos_ = saved.win_pos, win_rows_ = saved.win_rows;
        cut_blocks_ = saved.cut, no_mtp_ = saved.no_mtp;
    };
    const int E = g_.n_embd;
    out.assign(texts.size() * (size_t) E, 0.0f);
    model::Result res;
    for (size_t i = 0; i < texts.size() && res.ok(); ++i) {
        if (!embed_text(texts[i], mean, stop, out.data() + i * (size_t) E, err)) res = {model::Status::Error, "mistral5: " + err};
    }
    restore();
    std::string e2;
    if (!prompt_end(e2) && res.ok()) res = {model::Status::Error, "mistral5: " + e2};   // the tier's room back
    if (state_hash_on()) {
        const uint64_t after = live_digest();
        basalt::log::info("basalt mistral5", "state hash: embed live state before %016llx after %016llx at %lld positions (%s)",
                          (unsigned long long) before, (unsigned long long) after, (long long) win_pos_, before == after ? "same" : "DIFFERENT");
    }
    return res;
}

// One text from an empty sequence into `out` (n_embd floats): its rows in chunks of the prompt path (at least kEmbedMinRows
// each: the text padded with its last token, the pad's rows not pooled), the hidden rows pooled.
bool Session::embed_text(const std::vector<int32_t>& text, bool mean, const std::function<bool()>& stop, float* out, std::string& err) {
    const int E = g_.n_embd;
    const int n = (int) text.size();
    const int total = std::max(n, kEmbedMinRows);
    std::vector<int32_t> ids(text);
    ids.resize((size_t) total, text.back());
    cudaMemsetAsync(gs_, 0, gdp_state_floats(g_) * sizeof(float), stream_);
    cudaMemsetAsync(gconv_, 0, gdp_conv_floats(g_) * sizeof(float), stream_);
    std::vector<float> host;   // the pooled rows: all of the text's with `mean`, else its last
    if (mean) host.resize((size_t) n * E);
    else host.resize((size_t) E);
    int done = 0;
    while (done < total) {
        if (stop && stop()) {
            err = "EMB stopped";
            return false;
        }
        int rows = total - done;
        if (!prompt_->begin(stream_, rows, err)) return false;
        const int room = prompt_->chunk_rows();
        if (room < 2 * kEmbedMinRows) {
            err = "the prompt path's buffers are too narrow for a text";
            return false;
        }
        rows = std::min(rows, room);
        if (total - done - rows > 0 && total - done - rows < kEmbedMinRows) rows -= kEmbedMinRows - (total - done - rows);   // no short tail
        const int32_t* tok = ids.data() + done;
        if (!chunk(tok, nullptr, rows, done, err)) return false;
        Work& w = prompt_->work();
        // the chunk's rows of the text (not the pad's): to the host
        const int from = mean ? 0 : n - 1, to = std::min(done + rows, n);
        for (int r = std::max(from, done); r < to; ++r) {
            float* dst = host.data() + (mean ? (size_t) r * E : 0);
            if (cudaMemcpyAsync(dst, w.hn + (size_t) (r - done) * E, (size_t) E * sizeof(float), cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
                err = "copying a hidden row failed";
                return false;
            }
        }
        if (cudaStreamSynchronize(stream_) != cudaSuccess) {
            err = std::string("the embedding pass failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        done += rows;
    }
    if (!embed_pool(host.data(), mean ? n : 1, E, mean, out)) {
        err = "a degenerate vector";
        return false;
    }
    return true;
}

}  // namespace basalt::models::mistral5

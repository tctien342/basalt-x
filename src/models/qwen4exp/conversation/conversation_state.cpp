#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "conversation_checked.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <future>
#include <limits>

namespace basalt::core {
namespace {
using conversation_detail::add;
using conversation_detail::product;

std::array<int64_t, 18> geometry_key(const ModelGeometry& g) {
    return {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
            g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
            g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
            g.hc, g.hc_lr, g.n_expert, g.n_ff};
}

bool fail(std::string& error, const char* message) {
    error = std::string("conversation snapshot: ") + message;
    return false;
}

constexpr size_t snapshot_lanes = 4;
constexpr size_t fresh_capture_lanes = 12;

template <class Work>
bool run_snapshot_lanes(int device, size_t lanes, Work&& work, std::string& error) {
    std::array<std::string, fresh_capture_lanes> errors;
    std::array<std::future<bool>, fresh_capture_lanes - 1> workers;
    for (size_t i = 1; i < lanes; ++i)
        workers[i - 1] = std::async([&, i] {
            if (cudaSetDevice(device) != cudaSuccess) {
                errors[i] = "conversation snapshot: cannot select the layer copy device";
                return false;
            }
            return work(i, errors[i]);
        });
    bool ok = work(0, errors[0]);
    for (size_t i = 1; i < lanes; ++i) ok = workers[i - 1].get() && ok;
    if (!ok) {
        for (auto& e : errors) {
            if (e.empty() || e == kCaptureInterrupted) continue;
            error = std::move(e);
            return false;
        }
        if (std::find(errors.begin(), errors.end(), kCaptureInterrupted) != errors.end())
            error = kCaptureInterrupted;
    }
    return ok;
}

bool sync(std::string& error) {
    const auto status = cudaDeviceSynchronize();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot synchronize: ") + cudaGetErrorString(status);
    return false;
}

bool copy(void* dst, const void* src, size_t bytes, std::string& error) {
    if (!bytes) return true;
    if (!dst || !src) return fail(error, "missing running-state buffer");
    const auto status = cudaMemcpy(dst, src, bytes, cudaMemcpyDefault);
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot running-state copy: ") + cudaGetErrorString(status);
    return false;
}

// The session's carve: `qsa_states` keeps global ordinals and holds the owned ones
// [qsa_ord0, qsa_ord0 + qsa_alloc); `gdn_state` holds `gdn_alloc` rows. A whole-model session owns every layer.
size_t owned_qsa(const SessionState& ss) { return (size_t) std::max<int64_t>(ss.qsa_alloc, 0); }
const QsaState& owned(const SessionState& ss, size_t j) { return ss.qsa_states[(size_t) ss.qsa_ord0 + j]; }

bool image_keys(const std::vector<ConversationImageKey>& images, size_t tokens) {
    int64_t previous = -1;
    for (const auto& image : images) {
        if (image.start <= previous || image.start < 0 || (uint64_t) image.start >= tokens) return false;
        previous = image.start;
    }
    return true;
}

bool checkpoint_targets(const SessionState& ss, const ModelGeometry& g, size_t tokens,
                        ConversationStateSizes& z, std::string& error) {
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0 || tokens > (uint64_t) ss.max_cells || (z.gdn && !ss.gdn_state) ||
        (owned_qsa(ss) && !ss.qsa_states)) return fail(error, "invalid session running-state targets");
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        const auto block = basalt::kernels::qsa_real_shapes().idx_block;
        size_t pooled_bytes = 0;
        if (!st.idx_tail || !st.idx_dead || !st.idx_block_pos || !st.idx_pooled ||
            st.max_cells < 0 || tokens > (uint64_t) st.max_cells ||
            (tokens && tokens / (uint64_t) block >= (uint64_t) std::max<int64_t>(0, st.idx_pooled_rows)) ||
            !product(pooled_bytes, {tokens / (uint64_t) block + 1, (uint64_t) g.idx_key_dim, sizeof(float)}))
            return fail(error, "invalid indexer running-state target");
    }
    return true;
}

bool view_validate(const ConversationView& view, const SessionState& ss,
                   const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, view.ids.size(), z, error)) return false;
    if (view.ids.empty() || !image_keys(view.images, view.ids.size()) ||
        std::any_of(view.ids.begin(), view.ids.end(), [](int32_t id) { return id < 0; }))
        return fail(error, "invalid live token/image metadata");
    for (const auto& c : view.checkpoints) {
        if (!c.stage_parts.empty() || c.ids.empty() || c.ids.size() > view.ids.size() ||
            !std::equal(c.ids.begin(), c.ids.end(), view.ids.begin()))
            return fail(error, "checkpoint is not a live token prefix");
        if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
        size_t image = 0;
        for (const auto& key : view.images) {
            if ((uint64_t) key.start >= c.ids.size()) break;
            if (image >= c.imgs.size() || !(c.imgs[image++] == key))
                return fail(error, "checkpoint image identity differs");
        }
        if (image != c.imgs.size()) return fail(error, "checkpoint image prefix differs");
    }
    return true;
}

bool metadata_bytes(const ConversationCheckpoint& c, size_t& total) {
    size_t ids = 0, images = 0;
    if (!product(ids, {c.ids.size(), sizeof(int32_t)}) ||
        !product(images, {c.imgs.size(), sizeof(ConversationImageKey)})) return false;
    for (size_t n : {ids, images, c.state_a.size(), c.state_b.size(), c.state_c.size(), c.state_d.size(), c.state_e.size()})
        if (!add(total, n)) return false;
    return true;
}
} // namespace

bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& z, std::string& error) {
    z = {};
    const auto key = geometry_key(g);
    for (size_t i = 0; i < key.size(); ++i)
        if (key[i] < 0 || (i != 1 && key[i] == 0)) return fail(error, "invalid model geometry");
    size_t recurrence = 0, convolution = 0;
    if (!product(recurrence, {(uint64_t) g.ssm_state_size, (uint64_t) g.ssm_v_heads, (uint64_t) g.ssm_state_size}) ||
        !product(convolution, {(uint64_t) g.ssm_conv_channels, (uint64_t) (g.ssm_d_conv - 1)}) ||
        !add(recurrence, convolution) ||
        !product(z.gdn, {(uint64_t) g.n_gdn_layers(), recurrence, sizeof(float)}) ||
        !product(z.ple, {basalt::kernels::NG_HIST, basalt::kernels::NG_HC_DIM, sizeof(float)}) ||
        !product(z.tail, {(uint64_t) (basalt::kernels::qsa_real_shapes().idx_block - 1),
                          (uint64_t) g.idx_key_dim, sizeof(float)}) ||
        !product(z.dead, {(uint64_t) g.idx_key_dim, sizeof(float)}))
        return fail(error, "running-state byte count overflow");
    z.block_pos = sizeof(int32_t);
    size_t total = 0;
    if (!product(total, {(uint64_t) g.n_qsa_layers(), z.tail}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.dead}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.block_pos}))
        return fail(error, "indexer byte count overflow");
    return true;
}

bool conversation_session_sizes(const ModelGeometry& g, const SessionState& ss, ConversationStateSizes& z,
                                std::string& error) {
    if (!conversation_state_sizes(g, z, error)) return false;
    const int64_t n_gdn = g.n_gdn_layers(), n_qsa = g.n_qsa_layers();
    if (ss.gdn_alloc < 0 || ss.gdn_alloc > n_gdn || ss.qsa_ord0 < 0 || ss.qsa_alloc < 0 ||
        ss.qsa_ord0 > n_qsa || ss.qsa_alloc > n_qsa - ss.qsa_ord0)
        return fail(error, "invalid session layer carve");
    // z.gdn is n_gdn whole rows; the session holds gdn_alloc of them (all of them for the default full range)
    z.gdn = n_gdn > 0 ? z.gdn / (size_t) n_gdn * (size_t) ss.gdn_alloc : 0;
    return true;
}

bool conversation_checkpoint_validate(const ConversationCheckpoint& c, const SessionState& ss,
                                      const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (c.state_a.size() != z.gdn || c.state_b.size() != (ss.ple_hist ? z.ple : 0) ||
        c.state_c.size() != layers * z.tail || c.state_d.size() != layers * z.dead ||
        c.state_e.size() != layers * z.block_pos || !image_keys(c.imgs, c.ids.size()))
        return fail(error, "invalid checkpoint running-state payload");
    return true;
}

bool conversation_checkpoint_save(ConversationCheckpoint& c, const SessionState& ss,
                                  const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss);
    c.state_a.resize(z.gdn); c.state_b.resize(ss.ple_hist ? z.ple : 0);
    c.state_c.resize(layers * z.tail); c.state_d.resize(layers * z.dead); c.state_e.resize(layers * z.block_pos);
    if (!copy(c.state_a.data(), ss.gdn_state, c.state_a.size(), error) ||
        !copy(c.state_b.data(), ss.ple_hist, c.state_b.size(), error)) return false;
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        if (!copy(c.state_c.data() + j * z.tail, st.idx_tail, z.tail, error) ||
            !copy(c.state_d.data() + j * z.dead, st.idx_dead, z.dead, error) ||
            !copy(c.state_e.data() + j * z.block_pos, st.idx_block_pos, z.block_pos, error)) return false;
    }
    return true;
}

bool conversation_checkpoint_save_layers(ConversationCheckpoint& c, const SessionState& part, const ModelGeometry& g,
                                         int64_t layer_lo, int64_t layer_hi, std::string& error) {
    ConversationStateSizes z;
    if (!conversation_state_sizes(g, z, error)) return false;
    const int64_t I = std::max<int64_t>(g.qsa_interval, 1);
    const int64_t g0 = layer_lo - layer_lo / I, g1 = layer_hi - layer_hi / I;   // the range's GDN ordinals
    const int64_t q0 = layer_lo / I, q1 = layer_hi / I;                         // and its QSA ones
    const size_t n_qsa = (size_t) g.n_qsa_layers();
    if (layer_lo < 0 || layer_hi > g.n_layers || layer_lo >= layer_hi || c.state_a.size() != z.gdn ||
        c.state_c.size() != n_qsa * z.tail || c.state_d.size() != n_qsa * z.dead || c.state_e.size() != n_qsa * z.block_pos ||
        g0 < part.gdn_ord0 || g1 > part.gdn_ord0 + part.gdn_alloc || q0 < part.qsa_ord0 ||
        q1 > part.qsa_ord0 + part.qsa_alloc || (q1 > q0 && !part.qsa_states))
        return fail(error, "a layer range's running state outside the checkpoint or the session");
    const size_t row = g.n_gdn_layers() > 0 ? z.gdn / (size_t) g.n_gdn_layers() : 0;
    if (g1 > g0 && !copy(c.state_a.data() + (size_t) g0 * row,
                         reinterpret_cast<const uint8_t*>(part.gdn_state) + (size_t) (g0 - part.gdn_ord0) * row,
                         (size_t) (g1 - g0) * row, error))
        return false;
    for (int64_t q = q0; q < q1; ++q) {
        const QsaState& st = part.qsa_states[q];
        if (!copy(c.state_c.data() + (size_t) q * z.tail, st.idx_tail, z.tail, error) ||
            !copy(c.state_d.data() + (size_t) q * z.dead, st.idx_dead, z.dead, error) ||
            !copy(c.state_e.data() + (size_t) q * z.block_pos, st.idx_block_pos, z.block_pos, error))
            return false;
    }
    return true;
}

ConversationCheckpointDeferral::~ConversationCheckpointDeferral() {
    if (worker_.joinable()) worker_.join();
    if (stream_) cudaStreamDestroy(static_cast<cudaStream_t>(stream_));
    if (spare_) cudaFree(spare_);
}

bool ConversationCheckpointDeferral::reserve(size_t bytes, std::string& error) {
    if (spare_ || !bytes) return true;
    cudaStream_t s = nullptr;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        return fail(error, "cannot create the deferred checkpoint stream");
    }
    if (cudaMalloc(&spare_, bytes) != cudaSuccess) {
        cudaGetLastError();
        spare_ = nullptr;
        cudaStreamDestroy(s);
        return fail(error, "cannot allocate the deferred checkpoint buffer");
    }
    stream_ = s;
    cap_ = bytes;
    return true;
}

bool ConversationCheckpointDeferral::save(ConversationCheckpoint& c, const SessionState& ss,
                                          const ModelGeometry& g, std::string& error) {
    if (dst_ && !finish(error)) return false;
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    if (!spare_ || z.gdn > cap_ || !z.gdn) return conversation_checkpoint_save(c, ss, g, error);
    const size_t layers = owned_qsa(ss);
    c.state_a.resize(z.gdn); c.state_b.resize(ss.ple_hist ? z.ple : 0);
    c.state_c.resize(layers * z.tail); c.state_d.resize(layers * z.dead); c.state_e.resize(layers * z.block_pos);
    if (!copy(spare_, ss.gdn_state, z.gdn, error) ||
        !copy(c.state_b.data(), ss.ple_hist, c.state_b.size(), error)) return false;
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        if (!copy(c.state_c.data() + j * z.tail, st.idx_tail, z.tail, error) ||
            !copy(c.state_d.data() + j * z.dead, st.idx_dead, z.dead, error) ||
            !copy(c.state_e.data() + j * z.block_pos, st.idx_block_pos, z.block_pos, error)) return false;
    }
    int dev = 0;
    cudaGetDevice(&dev);
    dst_ = c.state_a.data();
    status_ = cudaSuccess;
    worker_ = std::thread([this, dev, n = z.gdn] {
        cudaSetDevice(dev);
        auto s = static_cast<cudaStream_t>(stream_);
        int st = cudaMemcpyAsync(const_cast<void*>(dst_), spare_, n, cudaMemcpyDeviceToHost, s);
        if (st == cudaSuccess) st = cudaStreamSynchronize(s);
        status_ = st;
    });
    return true;
}

bool ConversationCheckpointDeferral::finish(std::string& error) {
    if (worker_.joinable()) worker_.join();
    dst_ = nullptr;
    if (status_ == cudaSuccess) return true;
    error = std::string("conversation checkpoint deferred copy: ") + cudaGetErrorString((cudaError_t) status_);
    status_ = cudaSuccess;
    return false;
}

bool conversation_checkpoint_restore(const ConversationCheckpoint& c, SessionState& ss,
                                     const ModelGeometry& g, std::string& error) {
    if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (!copy(ss.gdn_state, c.state_a.data(), c.state_a.size(), error) ||
        !copy(ss.ple_hist, c.state_b.data(), c.state_b.size(), error)) return false;
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        if (!copy(st.idx_tail, c.state_c.data() + j * z.tail, z.tail, error) ||
            !copy(st.idx_dead, c.state_d.data() + j * z.dead, z.dead, error) ||
            !copy(st.idx_block_pos, c.state_e.data() + j * z.block_pos, z.block_pos, error)) return false;
        if (!c.ids.empty()) {
            const size_t row = c.ids.size() / basalt::kernels::qsa_real_shapes().idx_block;
            if (!copy(st.idx_pooled + row * g.idx_key_dim, c.state_d.data() + j * z.dead, z.dead, error)) return false;
        }
    }
    const size_t tokens = c.ids.size();
    ss.ple_prev[0] = tokens >= 2 ? c.ids[tokens - 2] : -1;
    ss.ple_prev[1] = tokens >= 1 ? c.ids[tokens - 1] : -1;
    return sync(error);
}

bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss,
                                 const ModelGeometry& g, const QsaState* draft, size_t& bytes, std::string& error) {
    bytes = 0;
    if (!view_validate(view, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    size_t ids = 0, images = 0, checkpoints = 0, layers = 0, tails = 0, dead = 0, positions = 0;
    const auto qsa = (uint64_t) owned_qsa(ss);
    if (!product(ids, {view.ids.size(), sizeof(int32_t)}) ||
        !product(images, {view.images.size(), sizeof(ConversationImageKey)}) ||
        !product(checkpoints, {view.checkpoints.size(), sizeof(ConversationCheckpoint)}) ||
        !product(layers, {qsa + (draft ? 1 : 0), sizeof(ConversationKv)}) ||
        !product(tails, {qsa, z.tail}) || !product(dead, {qsa, z.dead}) ||
        !product(positions, {qsa, z.block_pos})) return fail(error, "snapshot metadata byte count overflow");
    for (size_t n : {ids, images, checkpoints, layers, tails, dead, positions, z.gdn, ss.ple_hist ? z.ple : 0})
        if (!add(bytes, n)) return fail(error, "snapshot byte count overflow");
    for (const auto& c : view.checkpoints)
        if (!metadata_bytes(c, bytes)) return fail(error, "checkpoint byte count overflow");
    const int64_t upto = (int64_t) view.ids.size(); // view_validate bounds this by signed max_cells
    for (uint64_t i = 0; i < qsa + (draft ? 1 : 0); ++i) {
        const auto& st = i == qsa ? *draft : owned(ss, (size_t) i);
        const size_t n = conversation_kv_bytes(st, g, upto, i != qsa);
        if (!n || !add(bytes, n)) return fail(error, "invalid or overflowing K/V byte estimate");
    }
    return true;
}

bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g,
                                         const QsaState* draft, size_t& bytes, std::string& error) {
    if (!conversation_snapshot_bytes(view, ss, g, draft, bytes, error)) return false;
    if (reuse.kv.empty()) return true;
    const size_t layers = owned_qsa(ss) + (draft ? 1 : 0);
    if (reuse.kv.size() != layers || reuse.unchanged_tokens < 0 ||
        reuse.unchanged_tokens > reuse.captured_tokens || reuse.unchanged_tokens > int64_t(view.ids.size()))
        return fail(error, "invalid retained K/V prefix");
    for (size_t i = 0; i < layers; ++i) {
        const bool index = i < owned_qsa(ss);
        const auto& st = index ? owned(ss, i) : *draft;
        if (!conversation_kv_validate(reuse.kv[i], st, g, reuse.captured_tokens, index, error)) return false;
        const size_t fresh = conversation_kv_bytes(st, g, int64_t(view.ids.size()), index);
        size_t retained = 0;
        if (!conversation_kv_capture_bytes(reuse.kv[i], st, g, int64_t(view.ids.size()), index, retained, error)) return false;
        bytes -= fresh;
        if (!add(bytes, retained)) return fail(error, "retained K/V allocation overflow");
    }
    size_t directory = 0;
    if (!product(directory, {reuse.kv.capacity() - layers, sizeof(ConversationKv)}) || !add(bytes, directory))
        return fail(error, "retained K/V directory overflow");
    return true;
}

bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& ss, const ModelGeometry& g,
                                const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes,
                                const ConversationCaptureStop* stop) {
    size_t estimate = 0;
    if (conversation_capture_interrupted(stop, error) ||
        !conversation_snapshot_capture_bytes(reuse, view, ss, g, draft, estimate, error) ||
        !sync(error) || conversation_capture_interrupted(stop, error)) return false;
    // Build into a new object so a failure cannot publish a partial snapshot.
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    captured.cvec = view.cvec;
    if (stop) {
        captured.checkpoints.reserve(view.checkpoints.size());
        for (const auto& checkpoint : view.checkpoints) {
            if (conversation_capture_interrupted(stop, error)) return false;
            captured.checkpoints.push_back(checkpoint);
        }
    } else {
        captured.checkpoints = view.checkpoints;
    }
    const bool fresh_backing = reuse.kv.empty();
    const int64_t unchanged = fresh_backing ? 0 : reuse.unchanged_tokens;
    captured.kv = std::move(reuse.kv);
    const size_t layers = owned_qsa(ss);
    captured.kv.resize(layers + (draft ? 1 : 0));
    if (conversation_capture_interrupted(stop, error) ||
        !conversation_checkpoint_save(captured.live, ss, g, error)) return false;
    const int64_t upto = (int64_t) view.ids.size();
    auto save_layers = [&](size_t begin, size_t step, std::string& e, size_t* reused) {
        for (size_t j = begin; j < layers; j += step)
            if (!conversation_kv_save(captured.kv[j], owned(ss, j), g, upto, true, e,
                                      unchanged, reused, stop)) return false;
        return true;
    };
    int device = -1;
    if (layers >= snapshot_lanes && upto >= 32768 && exp_flag("park_parallel_copy") != 0 &&
        cudaGetDevice(&device) == cudaSuccess) {
        // Each lane owns different destination layers. The save's device fence ran before any lane started.
        const bool wider = fresh_backing && layers >= fresh_capture_lanes && exp_flag("park_capture_lanes12") != 0;
        const size_t lanes = wider ? fresh_capture_lanes : snapshot_lanes;
        std::array<size_t, fresh_capture_lanes> reuse_counts{};
        if (!run_snapshot_lanes(device, lanes, [&](size_t i, std::string& e) {
                return save_layers(i, lanes, e, &reuse_counts[i]);
            }, error)) return false;
        if (reused_bytes) for (size_t n : reuse_counts) *reused_bytes += n;
        static std::array<std::atomic<bool>, 2> noted{};
        if (!noted[wider].exchange(true))
            basalt::log::info("basalt serve", "parallel parked KV capture using %zu lanes", lanes);
    } else if (!save_layers(0, 1, error, reused_bytes)) {
        return false;
    }
    // The draft's final cell may not have been computed when the output cap was
    // reached. Refresh that page even when the main prefix continued unchanged.
    if (draft && !conversation_kv_save(captured.kv.back(), *draft, g, upto, false, error,
                                       std::max<int64_t>(0, unchanged - 1), reused_bytes, stop)) return false;
    if (conversation_capture_interrupted(stop, error)) return false;
    image = std::move(captured);
    return true;
}

bool conversation_snapshot_seal_shared(ConversationSharedSnapshot& job, SavedConversation&& chain,
                                       const SessionState& ss, const ModelGeometry& g,
                                       const QsaState* draft, std::string& error, bool frozen_index, int64_t draft_prefix) {
    const ConversationView view{chain.live.ids, chain.live.imgs, chain.checkpoints, chain.cvec};
    size_t estimate = 0;
    const size_t layers = owned_qsa(ss);
    if (layers == 0 || !chain.kv.empty() || !chain.stage_images.empty())
        return fail(error, "conversation snapshot: invalid chain for shared capture");
    if (!conversation_snapshot_bytes(view, ss, g, draft, estimate, error) || !sync(error)) return false;
    const auto& first = owned(ss, 0);
    const int64_t page_cells = basalt::kernels::qsa_real_shapes().page_size;
    const int64_t upto = static_cast<int64_t>(chain.live.ids.size());
    const size_t pages = static_cast<size_t>(upto / page_cells + (upto % page_cells != 0));
    if (!pages || !first.host_page_ids || pages > first.host_page_count)
        return fail(error, "conversation snapshot: missing frozen page directory");
    ConversationSharedSnapshot pending;
    if (frozen_index && cudaGetDevice(&pending.index_device) != cudaSuccess)
        return fail(error, "cannot identify the frozen index device");
    pending.pages.assign(first.host_page_ids, first.host_page_ids + pages);
    pending.sources.resize(layers);
    pending.image = std::move(chain);
    auto& image = pending.image;
    image.geometry = geometry_key(g);
    image.layer_lo = ss.layer_lo;
    image.layer_hi = ss.layer_hi;
    image.kv.resize(layers + (draft ? 1 : 0));
    if (!conversation_checkpoint_save(image.live, ss, g, error)) return false;
    if (draft && !conversation_kv_seal_shared_draft(image.kv.back(), pending.draft_tail,
                                                   *draft, g, upto, draft_prefix, error)) return false;
    for (size_t i = 0; i < layers; ++i)
        if (!conversation_kv_seal_shared(image.kv[i], pending.sources[i], owned(ss, i), g,
                                        upto, pending.pages, error, frozen_index)) return false;
    job = std::move(pending);
    return true;
}

bool conversation_snapshot_read_shared_index(ConversationSharedSnapshot& job, std::string& error) {
    if (job.index_device < 0) return true;
    if (job.sources.empty() || job.sources.size() > job.image.kv.size())
        return fail(error, "invalid frozen index layers");
    for (size_t i = 0; i < job.sources.size(); ++i) {
        const auto& source = job.sources[i];
        if (!source.pooled || !source.pooled_bytes) return fail(error, "missing frozen index rows");
        job.image.kv[i].pooled.resize_for_overwrite(source.pooled_bytes);
    }
    const OnDevice device(job.index_device);
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess || current != job.index_device)
        return fail(error, "cannot select the frozen index device");
    cudaStream_t stream = nullptr;
    auto status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (status != cudaSuccess) return fail(error, cudaGetErrorString(status));
    for (size_t i = 0; i < job.sources.size() && status == cudaSuccess; ++i) {
        const auto& source = job.sources[i];
        auto& pooled = job.image.kv[i].pooled;
        const bool submitted = pooled.visit(0, source.pooled_bytes, [&](uint8_t* dst, size_t count, size_t offset) {
            status = cudaMemcpyAsync(dst, static_cast<const uint8_t*>(source.pooled) + offset, count,
                                     cudaMemcpyDeviceToHost, stream);
            return status == cudaSuccess;
        });
        if (!submitted && status == cudaSuccess) status = cudaErrorInvalidValue;
    }
    // Drain any copies already submitted even if a later submission failed.
    const auto synchronized = cudaStreamSynchronize(stream);
    const auto destroyed = cudaStreamDestroy(stream);
    if (status == cudaSuccess) status = synchronized;
    if (status == cudaSuccess) status = destroyed;
    if (status != cudaSuccess) return fail(error, cudaGetErrorString(status));
    job.index_device = -1;
    return true;
}

bool conversation_snapshot_seal_shared_suffix(ConversationSharedSnapshot& job, size_t prefix_pages,
                                              std::string& error) {
    if (job.sources.empty() || job.sources.size() > job.image.kv.size() || !prefix_pages ||
        prefix_pages >= job.pages.size() || job.index_device >= 0 || job.draft_tail.end_cell)
        return fail(error, "conversation snapshot: invalid shared rewind seal");
    for (size_t i = 0; i < job.sources.size(); ++i)
        if (!conversation_kv_copy_shared_pages(job.image.kv[i], job.sources[i], job.pages,
                                               prefix_pages, job.pages.size(), error)) return false;
    job.prefix_to_copy = prefix_pages;
    return true;
}

bool conversation_snapshot_finish_shared(SavedConversation& result, ConversationSharedSnapshot&& job,
                                         std::string& error, const ConversationCaptureStop* stop) {
    if (job.sources.empty() || job.sources.size() > job.image.kv.size())
        return fail(error, "conversation snapshot: invalid frozen capture");
    if (job.index_device >= 0 || job.draft_tail.end_cell)
        return fail(error, "frozen index or draft copy has not completed");
    const size_t end = job.prefix_to_copy ? job.prefix_to_copy : job.pages.size();
    for (size_t i = 0; i < job.sources.size(); ++i)
        if (!conversation_kv_copy_shared_pages(job.image.kv[i], job.sources[i], job.pages, 0, end, error, stop))
            return false;
    if (conversation_capture_interrupted(stop, error)) return false;
    result = std::move(job.image);
    return true;
}

bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error) {
    if (!image.live.stage_parts.empty())
        return fail(error, "a running checkpoint's stage parts belong in the stage images, not in live.stage_parts");
    if (image.geometry != geometry_key(g)) return fail(error, "incompatible runtime geometry");
    // an image holds exactly one carve's running state and K/V: same layer range or nothing
    if (image.layer_lo != ss.layer_lo || image.layer_hi != ss.layer_hi)
        return fail(error, "snapshot from another session layer range");
    const ConversationView view{image.live.ids, image.live.imgs, image.checkpoints, image.cvec};
    if (!view_validate(view, ss, g, error) || !conversation_checkpoint_validate(image.live, ss, g, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (image.kv.size() != layers + (draft ? 1 : 0)) return fail(error, "invalid K/V layer count");
    const int64_t upto = (int64_t) image.live.ids.size();
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_validate(image.kv[j], owned(ss, j), g, upto, true, error)) return false;
    return !draft || conversation_kv_validate(image.kv.back(), *draft, g, upto, false, error);
}

bool conversation_snapshot_trim_to_checkpoint(SavedConversation& image, const SessionState& ss,
                                              const ModelGeometry& g, const QsaState* draft,
                                              int64_t upto, std::string& error) {
    if (!image.stage_images.empty() || !conversation_snapshot_validate(image, ss, g, draft, error)) return false;
    const auto checkpoint = std::find_if(image.checkpoints.begin(), image.checkpoints.end(),
        [upto](const auto& c) { return (int64_t) c.ids.size() == upto; });
    if (checkpoint == image.checkpoints.end()) return fail(error, "no saved running state at the selected prefix");
    const size_t layers = owned_qsa(ss);
    for (size_t i = 0; i < layers; ++i)
        if (!conversation_detail::trim_kv(image.kv[i], owned(ss, i), g, upto, true, error)) return false;
    if (draft && !conversation_detail::trim_kv(image.kv.back(), *draft, g, upto, false, error)) return false;
    image.live = *checkpoint;
    image.checkpoints.erase(std::remove_if(image.checkpoints.begin(), image.checkpoints.end(),
        [upto](const auto& c) { return (int64_t) c.ids.size() > upto; }), image.checkpoints.end());
    return true;
}

ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error) {
    if (!conversation_snapshot_validate(image, ss, g, draft, error)) return ConversationRestore::invalid;
    if (!sync(error)) return ConversationRestore::transfer_failed;
    const int64_t upto = (int64_t) image.live.ids.size();
    const size_t layers = owned_qsa(ss);
    int device = -1;
    const bool parallel = layers >= snapshot_lanes && upto >= 32768 &&
        exp_flag("park_parallel_restore") != 0 && cudaGetDevice(&device) == cudaSuccess;
    if (parallel) {
        constexpr size_t shared_restore_lanes = 8;
        const bool wider = layers >= shared_restore_lanes && exp_flag("park_shared_restore8") != 0 &&
            std::any_of(image.kv.begin(), image.kv.begin() + layers, [](const ConversationKv& layer) {
                return layer.bytes(true) < layer.bytes();
            });
        const size_t lanes = wider ? shared_restore_lanes : snapshot_lanes;
        bool copied = false;
        try {
            copied = run_snapshot_lanes(device, lanes, [&](size_t i, std::string& e) {
                for (size_t j = i; j < layers; j += lanes)
                    if (!conversation_detail::restore_kv(image.kv[j], owned(ss, j), g, upto, true, true, e))
                        return false;
                return true;
            }, error);
        } catch (const std::exception& e) {
            error = std::string("conversation snapshot restore worker: ") + e.what();
        }
        // The worker streams and the authoritative host writes must finish before restoring running state.
        std::string sync_error;
        if (!sync(sync_error)) {
            if (copied) error = std::move(sync_error);
            return ConversationRestore::transfer_failed;
        }
        if (!copied) return ConversationRestore::transfer_failed;
        static std::atomic<bool> noted{false};
        if (wider || !noted.exchange(true))
            basalt::log::info("basalt serve", "parallel parked KV restore using %zu lanes", lanes);
    } else {
        for (size_t j = 0; j < layers; ++j)
            if (!conversation_kv_restore(image.kv[j], owned(ss, j), g, upto, true, error))
                return ConversationRestore::transfer_failed;
    }
    if ((draft && !conversation_kv_restore(image.kv.back(), *draft, g, upto, false, error)) ||
        !conversation_checkpoint_restore(image.live, ss, g, error)) return ConversationRestore::transfer_failed;
    return ConversationRestore::restored;
}

// the draft layer's K/V included (the stage that owns the draft head, or no layer split)
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                 const QsaState& draft, size_t& bytes, std::string& error) {
    return conversation_snapshot_bytes(view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g, const QsaState& draft,
                                         size_t& bytes, std::string& error) {
    return conversation_snapshot_capture_bytes(reuse, view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& ss,
                                const ModelGeometry& g, const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes) {
    return conversation_snapshot_save(image, view, ss, g, &draft, error, std::move(reuse), reused_bytes);
}
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss, const ModelGeometry& g,
                                    const QsaState& draft, std::string& error) {
    // the whole-session form: a layer split's image (stage images) is restored stage by stage, never through here
    if (!image.stage_images.empty()) return fail(error, "a layer split's image restored as a single session");
    return conversation_snapshot_validate(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState& draft, std::string& error) {
    return conversation_snapshot_restore(image, ss, g, &draft, error);
}
} // namespace basalt::core

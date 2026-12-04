// Host-only validation fixtures. CUDA is linked but must never be initialized:
// invalid restores must return before the first CUDA call or destination write.
#include <algorithm>
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <cstring>

#if defined(CONVERSATION_TEST_TRANSFERS)
// GNU/ELF link wrapping exercises the actual restore control flow without
// initializing CUDA or deliberately poisoning a real device context. This is
// host-backend fault injection, not a claim of hardware-failure recovery.
namespace {
int copy_calls = 0, sync_calls = 0, fail_copy = 0, fail_sync = 0;
size_t copied_bytes = 0;
}
extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    if (++copy_calls == fail_copy) return cudaErrorInvalidValue;
    copied_bytes += n;
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaDeviceSynchronize() {
    return ++sync_calls == fail_sync ? cudaErrorUnknown : cudaSuccess;
}
extern "C" cudaError_t __wrap_cudaGetLastError() { return cudaSuccess; }
#endif

using namespace basalt::core;
namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
struct Pools {
    QsaState st;
    std::array<std::vector<uint8_t>, 8> data;
    Pools(const ModelGeometry& g, int format) {
        st.max_cells = 96; st.n_pages = st.n_slots = 24; st.idx_pooled_rows = 26;
        st.kv_int8 = format == 1; st.kv_q4 = format == 2;
        const size_t per = format == 2 ? basalt::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                                      : g.head_dim * (format == 1 ? 1 : 2);
        data[0].resize(96 * g.n_head_kv * per, 0xa5); data[1] = data[0];
        data[2].resize(format == 1 ? 96 * g.n_head_kv * (g.head_dim / 64) * 2 : 0, 0xa5); data[3] = data[2];
        data[4].resize(26 * g.idx_key_dim * 4, 0xa5);
        data[5].resize(3 * g.idx_key_dim * 4, 0xa5);
        data[6].resize(g.idx_key_dim * 4, 0xa5); data[7].assign(4, 0xa5);
        if (format == 2) { st.k_q4 = data[0].data(); st.v_q4 = data[1].data(); }
        else if (format == 1) {
            st.k_q = (int8_t*) data[0].data(); st.v_q = (int8_t*) data[1].data();
            st.k_scale = (uint16_t*) data[2].data(); st.v_scale = (uint16_t*) data[3].data();
        } else { st.k_pool = (uint16_t*) data[0].data(); st.v_pool = (uint16_t*) data[1].data(); }
        st.idx_pooled = (float*) data[4].data(); st.idx_tail = (float*) data[5].data();
        st.idx_dead = (float*) data[6].data(); st.idx_block_pos = (int32_t*) data[7].data();
    }
    ConversationKv image(const ModelGeometry& g, bool index) const {
        ConversationKv k;
        k.format = qsa_kv_format(st); k.cells = 12; k.page_size = 4;
        k.heads = g.n_head_kv; k.head_dim = g.head_dim; k.idx_dim = g.idx_key_dim;
        k.pooled_rows = index ? 3 : 0;
        k.k.resize(data[0].size() / 8, 13); k.v = k.k;
        k.k_scale.resize(data[2].size() / 8, 13); k.v_scale = k.k_scale;
        k.pooled.resize(k.pooled_rows * g.idx_key_dim * 4, 13);
        return k;
    }
};

void fixture(int format, int experts, bool zero_qsa, bool ple) {
    ModelGeometry g;
    g.n_layers = zero_qsa ? 3 : 8; g.n_expert = experts;
    g.ssm_state_size = 2; g.ssm_v_heads = 2; g.ssm_conv_channels = 8;
    g.n_head_kv = 1; g.head_dim = 64; g.idx_key_dim = 8;
    std::string error;
    ConversationStateSizes z;
    check(conversation_state_sizes(g, z, error), "checked canonical/pruned/zero-QSA sizing");
    Pools first(g, format), last(g, format), draft(g, format);
    std::array<QsaState, 2> layers{first.st, last.st};
    std::vector<uint8_t> gdn(z.gdn, 0xa5), history(ple ? z.ple : 0, 0xa5);
    SessionState ss;
    ss.max_cells = 96; ss.gdn_state = (float*) gdn.data();
    // the whole-model carve, as session_init leaves a one-GPU session
    ss.layer_hi = g.n_layers; ss.gdn_alloc = g.n_gdn_layers(); ss.qsa_alloc = g.n_qsa_layers();
    ss.ple_hist = ple ? (float*) history.data() : nullptr;
    ss.qsa_states = zero_qsa ? nullptr : layers.data();
    SavedConversation image;
    image.geometry = {g.n_embd,g.n_layers,g.qsa_interval,g.ssm_state_size,g.ssm_k_heads,g.ssm_v_heads,
                      g.ssm_d_conv,g.ssm_conv_channels,g.ssm_value_dim,g.n_head,g.n_head_kv,g.head_dim,
                      g.idx_q_heads,g.idx_key_dim,g.hc,g.hc_lr,g.n_expert,g.n_ff};
    image.layer_hi = g.n_layers;
    auto checkpoint = [&](size_t tokens) {
        ConversationCheckpoint c;
        c.ids.resize(tokens);
        for (size_t i = 0; i < tokens; ++i) c.ids[i] = (int32_t) i + 1;
        c.imgs = {{1, 44}};
        c.state_a.resize(z.gdn, 13); c.state_b.resize(ple ? z.ple : 0, 13);
        c.state_c.resize(g.n_qsa_layers() * z.tail, 13); c.state_d.resize(g.n_qsa_layers() * z.dead, 13);
        c.state_e.resize(g.n_qsa_layers() * z.block_pos, 13);
        return c;
    };
    image.live = checkpoint(9); image.checkpoints.push_back(checkpoint(5));
    image.kv.reserve((size_t) g.n_qsa_layers() + 1);
    if (!zero_qsa) { image.kv.push_back(first.image(g, true)); image.kv.push_back(last.image(g, true)); }
    image.kv.push_back(draft.image(g, false));
    check(conversation_snapshot_validate(image, ss, g, draft.st, error), "complete image validates without CUDA");
    size_t estimate = 0;
    check(conversation_snapshot_bytes({image.live.ids,image.live.imgs,image.checkpoints,true},ss,g,draft.st,estimate,error),
          "capture estimate works without CUDA");
    check(estimate == image.bytes(), "estimate covers checkpoint/indexer/spare payloads");
    auto unchanged = [&] {
        auto pristine = [](const auto& bytes) { return std::all_of(bytes.begin(),bytes.end(),[](uint8_t b){return b==0xa5;}); };
        if (!pristine(gdn) || !pristine(history) || ss.ple_prev[0] != -1 || ss.ple_prev[1] != -1) return false;
        for (const auto* p : {&first,&last,&draft}) for (const auto& bytes : p->data) if (!pristine(bytes)) return false;
        return true;
    };
    {
        auto prefix = image;
        check(!conversation_snapshot_trim_to_checkpoint(prefix,ss,g,&draft.st,6,error) &&
              prefix.live.ids.size()==9, "reject a cut without exact checkpoint state before mutation");
        check(conversation_snapshot_trim_to_checkpoint(prefix,ss,g,&draft.st,5,error),
              "select the shorter cached checkpoint");
        check(prefix.live.ids == image.checkpoints[0].ids && prefix.live.state_a == image.checkpoints[0].state_a,
              "trimmed running state belongs to the selected prefix");
        check(prefix.kv.size()==image.kv.size() &&
              std::all_of(prefix.kv.begin(),prefix.kv.end(),[](const auto& layer) { return layer.cells==8; }),
              "trim all target and draft payloads at the rounded page boundary");
        check(conversation_snapshot_validate(prefix,ss,g,draft.st,error) &&
              image.live.ids.size()==9 && image.kv.front().cells==12,
              "trimmed image validates and the source copy is unchanged");
        check(unchanged(), "trimming a host image did not modify destination state");
    }
    auto reject = [&](const std::function<void(SavedConversation&)>& mutate, const char* label) {
        auto bad = image; mutate(bad);
        check(conversation_snapshot_restore(bad,ss,g,draft.st,error) == ConversationRestore::invalid,label);
        check(unchanged(), "invalid restore did not touch any layer or running-state buffer");
    };
    reject([](auto& s){s.kv.back().k.pop_back();}, "late draft corruption rejected before first layer write");
    reject([](auto& s){s.geometry[16] = 128;}, "different expert geometry rejected");
    reject([](auto& s){s.live.stage_parts.emplace_back();}, "layer-split live state rejected before writes");
    reject([](auto& s){s.checkpoints[0].stage_parts.emplace_back();}, "layer-split checkpoint rejected before writes");
    reject([](auto& s){s.kv.pop_back();}, "missing KV layer rejected");
    reject([](auto& s){s.live.state_a.pop_back();}, "bad live recurrence rejected");
    reject([](auto& s){s.checkpoints.back().state_a.pop_back();}, "bad retained checkpoint rejected");
    reject([](auto& s){s.checkpoints.back().ids[0] = 99;}, "foreign checkpoint prefix rejected");
    reject([](auto& s){s.checkpoints.back().imgs[0].hash++;}, "foreign checkpoint image rejected");
    reject([](auto& s){s.live.imgs[0].start = -1;}, "negative image position rejected");
    reject([](auto& s){s.live.ids[0] = -1;}, "negative live token rejected");
    reject([](auto& s){s.live.state_b.push_back(0);}, "PLE size/enabled mismatch rejected");
    reject([](auto& s){s.live.state_c.push_back(0);}, "tail size/zero-QSA mismatch rejected");
    if (!zero_qsa) {
        reject([](auto& s){s.kv[1].pooled.pop_back();}, "late indexer spare row corruption rejected");
        reject([](auto& s){s.live.state_d.pop_back();}, "missing indexer spare key rejected");
        reject([](auto& s){s.live.state_e.pop_back();}, "missing indexer metadata rejected");
        ss.qsa_states = nullptr;
        check(!conversation_snapshot_validate(image,ss,g,draft.st,error), "missing QSA targets rejected");
        ss.qsa_states = layers.data();
        reject([](auto& s){s.layer_lo = 4;}, "snapshot from another layer range rejected");
        // The carve: a split stage owning layers [4, 8) holds GDN rows 3..5 and QSA ordinal 1 only
        SessionState stage = ss;
        stage.layer_lo = 4; stage.gdn_alloc = 3; stage.qsa_ord0 = 1; stage.qsa_alloc = 1;
        ConversationStateSizes zs;
        check(conversation_session_sizes(g,stage,zs,error) && zs.gdn == z.gdn / 6 * 3 && zs.tail == z.tail,
              "carved session sizes cover the owned rows only");
        check(!conversation_checkpoint_validate(image.live,stage,g,error), "whole-model checkpoint rejected by a carve");
        ConversationCheckpoint part = image.live;
        part.state_a.resize(zs.gdn); part.state_c.resize(zs.tail); part.state_d.resize(zs.dead);
        part.state_e.resize(zs.block_pos);
        check(conversation_checkpoint_validate(part,stage,g,error), "carve-sized checkpoint validates");
        check(!conversation_snapshot_validate(image,stage,g,draft.st,error), "whole-model snapshot rejected by a carve");
        stage.qsa_alloc = 2;
        check(!conversation_session_sizes(g,stage,zs,error), "carve past the last QSA ordinal rejected");
        stage.qsa_alloc = 1; stage.gdn_alloc = 7;
        check(!conversation_session_sizes(g,stage,zs,error), "carve past the GDN rows rejected");
    }
    auto bad_geometry = g; bad_geometry.ssm_state_size = std::numeric_limits<int64_t>::max();
    check(!conversation_state_sizes(bad_geometry,z,error), "running-state arithmetic overflow rejected");
    bad_geometry = g; bad_geometry.qsa_interval = 0;
    check(!conversation_state_sizes(bad_geometry,z,error), "zero layer interval rejected before division");
    bad_geometry = g; bad_geometry.n_head_kv = std::numeric_limits<int64_t>::max();
    check(conversation_kv_bytes(draft.st,bad_geometry,9,false)==0, "KV byte overflow rejected");
#if defined(CONVERSATION_TEST_TRANSFERS)
    auto reset = [&] {
        for (auto* p : {&first,&last,&draft}) for (auto& bytes : p->data) std::fill(bytes.begin(),bytes.end(),0xa5);
        std::fill(gdn.begin(),gdn.end(),0xa5); std::fill(history.begin(),history.end(),0xa5);
        ss.ple_prev[0] = ss.ple_prev[1] = -1;
        copy_calls = sync_calls = fail_copy = fail_sync = 0;
    };
    reset(); fail_sync = 1;
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::transfer_failed,
          "pre-transfer CUDA synchronization failure is fatal");
    check(copy_calls==0 && unchanged(), "pre-sync failure did not mutate state");
    reset(); fail_copy = 1;
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::transfer_failed,
          "first CUDA transfer failure is fatal");
    check(unchanged(), "first-copy failure did not mutate state");
    reset(); fail_copy = 2;
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::transfer_failed,
          "partial CUDA transfer failure is fatal, not an invalid-image fallback");
    check(!unchanged(), "fault fixture genuinely produced partial state");
    reset(); fail_sync = 2;
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::transfer_failed,
          "post-transfer CUDA synchronization failure is fatal");
    check(copy_calls>0 && !unchanged(), "post-sync failure occurred after state writes");
    reset();
    check(conversation_snapshot_restore(image,ss,g,draft.st,error)==ConversationRestore::restored,
          "injected host transfer backend completes a valid restore");
    auto same=[](const auto& a,const auto& b){ return std::equal(a.begin(),a.end(),b.begin(),b.end()); };
    check(same(gdn,image.live.state_a) && same(history,image.live.state_b) && ss.ple_prev[0]==8 && ss.ple_prev[1]==9,
          "successful restore publishes correct running state and PLE window");
    uint64_t fingerprint = 0;
    check(conversation_kv_verify(image.kv.back(),draft.st,g,9,false,fingerprint,error), "read-back verifies complete draft payload");
    draft.data[0][0] ^= 1;
    check(!conversation_kv_verify(image.kv.back(),draft.st,g,9,false,fingerprint,error), "read-back detects corrupted draft byte");
    draft.data[0][0] ^= 1;
    fail_copy = copy_calls + 1;
    check(!conversation_kv_verify(image.kv.back(),draft.st,g,9,false,fingerprint,error), "read-back transfer failure is not a successful fingerprint");
    reset(); copied_bytes = 0;
    const ConversationView view{image.live.ids,image.live.imgs,image.checkpoints,true};
    SavedConversation full,incremental;
    check(conversation_snapshot_save(full,view,ss,g,draft.st,error), "full capture through host transfer backend");
    const size_t full_copies = copied_bytes;
    ConversationKvReuse reuse{full.kv,9,9,{}};
    size_t peak = 0, reused = 0;
    check(conversation_snapshot_capture_bytes(reuse,view,ss,g,draft.st,peak,error), "incremental capture admission without transfers");
    copied_bytes = 0;
    const bool saved_incrementally = conversation_snapshot_save(incremental,view,ss,g,draft.st,error,std::move(reuse),&reused);
    if (!saved_incrementally) std::fprintf(stderr,"capture error: %s\n",error.c_str());
    check(saved_incrementally, "incremental capture through host backend");
    check(reused > 0 && copied_bytes + reused == full_copies, "reused byte count measures transfers actually omitted");
    check(incremental.bytes() <= peak && incremental.live.state_a == full.live.state_a, "running state refreshed within admitted allocation");
    for (size_t i=0;i<full.kv.size();++i)
        check(incremental.kv[i].k==full.kv[i].k && incremental.kv[i].v==full.kv[i].v &&
              incremental.kv[i].k_scale==full.kv[i].k_scale && incremental.kv[i].v_scale==full.kv[i].v_scale &&
              incremental.kv[i].pooled==full.kv[i].pooled, "incremental and full capture agree across every payload");
    reuse = {full.kv,9,9,{}};
    reuse.kv.back().k.pop_back();
    copy_calls = sync_calls = 0;
    check(!conversation_snapshot_capture_bytes(reuse,view,ss,g,draft.st,peak,error), "malformed retained draft rejected before admission");
    check(!copy_calls && !sync_calls, "invalid retained storage performs no CUDA calls");
    reuse = {full.kv,9,9,{}};
    fail_copy = copy_calls + 1;
    SavedConversation unpublished;
    check(!conversation_snapshot_save(unpublished,view,ss,g,draft.st,error,std::move(reuse)), "incremental capture copy failure is reported");
    check(unpublished.kv.empty() && unpublished.live.ids.empty(), "failed incremental capture cannot publish a partial image");
    for (bool retained : {false, true}) {
        ConversationKvReuse candidate;
        if (retained) {
            candidate.unchanged_tokens = 9;
            candidate.captured_tokens = 9;
            for (const auto& layer : full.kv) candidate.kv.push_back(layer.shared_copy());
        }
        reset();
        const ConversationCaptureStop input = [&] { return copy_calls > 0; };
        check(!conversation_snapshot_save(unpublished, view, ss, g, &draft.st, error,
                                          std::move(candidate), nullptr, &input) && error == kCaptureInterrupted,
              "incoming work interrupts either kind of idle capture after a transfer");
        check(copy_calls > 0 && unpublished.kv.empty() && unpublished.live.ids.empty(),
              "interrupted capture cannot publish a partial image");
        check(full.kv.back().k == incremental.kv.back().k, "old committed payload remains valid");
    }
#endif
}
#if defined(CONVERSATION_TEST_TRANSFERS)
void mapped_int8_capture() {
    ModelGeometry g;
    g.n_head_kv = 1;
    g.head_dim = 64;
    Pools source(g, 1);
    auto& st = source.st;
    st.kv_int8 = st.kv_rot = true;
    st.kv_mode = 1;
    st.host.k_q = st.k_q;
    st.host.v_q = st.v_q;
    st.host.k_scale = st.k_scale;
    st.host.v_scale = st.v_scale;
    int32_t device_mapping[3] = {8, 2, 3};
    const uint32_t pages[3] = {8, 2, 3};
    st.host.fp16_host_pages = device_mapping;
    st.host_page_ids = pages;
    st.host_page_count = 3;
    st.host_pool_pages = st.n_pages;
    int32_t guard = 0;   // only capture and read-back run here, with host CUDA wrappers
    st.map.n_blocks = st.n_pages;
    st.map.n_slots = st.n_slots;
    st.map.page_table = st.map.slot_block = st.map.slot_stamp = st.map.slot_ref = &guard;
    st.map.ctl = st.map.miss_block = st.map.miss_slot = &guard;
    for (size_t part = 0; part < 4; ++part) {
        const size_t page_bytes = source.data[part].size() / st.n_pages;
        for (int64_t page = 0; page < st.n_pages; ++page)
            std::fill_n(source.data[part].data() + page * page_bytes, page_bytes, uint8_t(32 * part + page));
    }
    std::string error;
    ConversationKv image;
    check(conversation_kv_save(image, st, g, 9, false, error), "capture rotated INT8 host pages");
    check(image.format == qsa_kv_format(st) + 16, "keep rotated snapshot format");
    const auto first_copy = copy_calls;
    const ConversationCaptureStop input = [&] { return copy_calls > first_copy; };
    ConversationKv partial;
    check(!conversation_kv_save(partial, st, g, 9, false, error, 0, nullptr, &input) &&
          error == kCaptureInterrupted && copy_calls == first_copy + 1,
          "incoming work stops a fragmented mapped copy between physical runs");
    const std::array<const ConversationBuffer*, 4> buffers = {&image.k, &image.v, &image.k_scale, &image.v_scale};
    for (size_t part = 0; part < buffers.size(); ++part) {
        const auto& buffer = *buffers[part];
        const size_t page_bytes = buffer.size() / 3;
        std::vector<uint8_t> bytes(page_bytes);
        for (size_t i = 0; i < 3; ++i) {
            check(buffer.read(bytes.data(), i * page_bytes, page_bytes), "read saved K/V page");
            check(std::all_of(bytes.begin(), bytes.end(), [&](uint8_t b) { return b == 32 * part + pages[i]; }),
                  "page translation preserves each INT8 payload");
        }
    }
    uint64_t fingerprint = 0;
    check(conversation_kv_verify(image, st, g, 9, false, fingerprint, error), "verify mapped INT8 data and scales");
    st.shared_residency = true;
    const auto cow_copy_calls = copy_calls;
    check(conversation_kv_copy_page(st, g, pages[0], 5, error), "detach one physical INT8 page for a partial rewind");
    check(copy_calls - cow_copy_calls == 4, "detach only the K/V codes and scales for one page");
    for (size_t part = 0; part < 4; ++part) {
        const size_t page_bytes = source.data[part].size() / st.n_pages;
        const auto src = source.data[part].data() + pages[0] * page_bytes;
        const auto dst = source.data[part].data() + 5 * page_bytes;
        check(std::all_of(src, src + page_bytes, [&](uint8_t b) { return b == 32 * part + pages[0]; }) &&
              std::equal(src, src + page_bytes, dst), "copy the complete boundary and preserve the donor bytes");
    }

    Pools recipient(g, 1);
    auto to = st;
    to.idx_pooled = recipient.st.idx_pooled;
    std::fill(source.data[4].begin(), source.data[4].end(), 0x7f);
    const auto alias_copy_calls = copy_calls;
    const auto alias_bytes = copied_bytes;
    check(conversation_kv_copy(st, to, g, 8, true, error), "restore a full physical prefix shared by both slots");
    check(copy_calls - alias_copy_calls == 1 && copied_bytes - alias_bytes > 0 &&
          std::equal(source.data[4].begin(), source.data[4].begin() + (copied_bytes - alias_bytes),
                     recipient.data[4].begin()), "copy private pooled rows without copying or invalidating shared payload");

    ConversationSharedSnapshot rewind;
    rewind.pages.assign(std::begin(pages), std::end(pages));
    rewind.sources.resize(1);
    rewind.image.kv.resize(1);
    for (size_t part = 0; part < 4; ++part) {
        rewind.sources[0].host[part] = source.data[part].data();
        rewind.sources[0].logical_bytes[part] = buffers[part]->size();
    }
    check(!conversation_snapshot_seal_shared_suffix(rewind, 0, error), "reject an empty deferred prefix");
    check(conversation_snapshot_seal_shared_suffix(rewind, 1, error), "seal the boundary and mutable tail");
    for (size_t part = 0; part < 4; ++part) {
        const auto page_bytes = buffers[part]->size() / 3;
        for (auto page : {pages[1], pages[2]})
            std::fill_n(source.data[part].begin() + page * page_bytes, page_bytes, 0xee);
    }
    SavedConversation sealed;
    check(conversation_snapshot_finish_shared(sealed, std::move(rewind), error),
          "finish only the immutable mapped prefix");
    const auto& layer = sealed.kv[0];
    const std::array<const ConversationBuffer*, 4> sealed_planes = {&layer.k, &layer.v, &layer.k_scale, &layer.v_scale};
    for (size_t part = 0; part < 4; ++part) {
        const size_t page_bytes = sealed_planes[part]->size() / 3;
        std::vector<uint8_t> bytes(page_bytes);
        for (size_t page = 0; page < 3; ++page) {
            check(sealed_planes[part]->read(bytes.data(), page * page_bytes, page_bytes), "read two-phase captured page");
            check(std::all_of(bytes.begin(), bytes.end(), [&](uint8_t b) { return b == 32 * part + pages[page]; }),
                  "both phases preserve the outgoing bytes after the boundary is overwritten");
        }
    }

    st.host.v_scale = nullptr;
    check(!conversation_kv_save(image, st, g, 9, false, error), "refuse a missing shared INT8 scale buffer");
}
#endif

}

int main() {
    for (int format : {0,1,2}) for (int experts : {256,512})
        for (bool zero_qsa : {false,true}) for (bool ple : {false,true}) fixture(format,experts,zero_qsa,ple);
#if defined(CONVERSATION_TEST_TRANSFERS)
    mapped_int8_capture();
#endif
    std::printf("conversation_validation_test: %d host-only checks passed\n", checks);
}

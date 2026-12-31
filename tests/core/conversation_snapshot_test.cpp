#include <algorithm>
#include "basalt/core/conversation_store.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/qwen4exp/decode/conversation_snapshot.hpp"
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/session.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/system.hpp"
#include <cuda_runtime.h>

#include <array>
#include <span>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace basalt::core;
using namespace basalt::kernels;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); }
}
struct Fixture {
    ModelGeometry g;
    QsaState state;
    std::vector<void*> device, host;
    std::array<void*,5> sources{};
    std::array<size_t,5> sizes{};

    template<class T> void alloc(T*& p, size_t n, bool pinned = false) {
        if (!n) return;
        void* raw = nullptr;
        if (pinned) {
            cuda_check(cudaHostAlloc(&raw, n, cudaHostAllocMapped));
            host.push_back(raw);
            void* mapped = nullptr;
            cuda_check(cudaHostGetDevicePointer(&mapped, raw, 0));
            p = static_cast<T*>(mapped);
        } else {
            cuda_check(cudaMalloc(&raw, n)); device.push_back(raw); p = static_cast<T*>(raw);
        }
    }
    Fixture(int fmt, int mode, int pages = 24) {
        auto& st = state;
        st.kv_mode = mode; st.kv_int8 = fmt==kKvInt8; st.kv_q4 = fmt==kKvQ4; st.kv_fp4 = fmt==kKvQ4; st.kv_hybrid = fmt==3;
        st.kv_k8v5 = fmt==5;
        st.n_pages = pages; st.n_slots = mode ? 4 : st.n_pages;
        st.max_cells = st.n_pages * 4; st.idx_pooled_rows = mode==2 ? 2 : st.max_cells/4+2;
        const size_t per = fmt==kKvQ4 ? kv_q4_bytes_per_head((int)g.head_dim) : g.head_dim*((st.kv_int8 || st.kv_hybrid) ? 1:2);
        const size_t rows = st.max_cells*g.n_head_kv, slot_rows = st.n_slots*4*g.n_head_kv;
        sizes = {rows*per, rows*per, fmt==kKvInt8 ? rows*(g.head_dim/64)*2:0,
                 fmt==kKvInt8 ? rows*(g.head_dim/64)*2:0, (size_t)st.idx_pooled_rows*g.idx_key_dim*2};
        if (fmt==3) {
            sizes = {rows*per, rows*kv_q4_bytes_per_head((int)g.head_dim), rows*(g.head_dim/64)*2, 0,
                     (size_t)st.idx_pooled_rows*g.idx_key_dim*2};
            alloc(st.k_q,sizes[0]); alloc(st.v_q4,sizes[1]); alloc(st.k_scale,sizes[2]);
            sources[0]=st.k_q; sources[1]=st.v_q4; sources[2]=st.k_scale;
        } else if (fmt==5) {
            sizes = {rows*kv_k8v5_key_bytes_per_head(g.head_dim), rows*kv_k8v5_value_bytes_per_head(g.head_dim), 0, 0,
                     (size_t)st.idx_pooled_rows*g.idx_key_dim*2};
            alloc(st.k_q80,sizes[0]); alloc(st.v_q51,sizes[1]);
            sources[0]=st.k_q80; sources[1]=st.v_q51;
        } else if (fmt==kKvQ4) {
            alloc(st.k_q4,slot_rows*per); alloc(st.v_q4,slot_rows*per);
            if (mode) {alloc(st.host.k_q4,sizes[0],true); alloc(st.host.v_q4,sizes[1],true);}
            sources[0]=mode?st.host.k_q4:st.k_q4; sources[1]=mode?st.host.v_q4:st.v_q4;
        } else if (fmt==kKvInt8) {
            alloc(st.k_q,slot_rows*per); alloc(st.v_q,slot_rows*per);
            alloc(st.k_scale,slot_rows*(g.head_dim/64)*2); alloc(st.v_scale,slot_rows*(g.head_dim/64)*2);
            if (mode) {
                alloc(st.host.k_q,sizes[0],true); alloc(st.host.v_q,sizes[1],true);
                alloc(st.host.k_scale,sizes[2],true); alloc(st.host.v_scale,sizes[3],true);
            }
            sources[0]=mode?st.host.k_q:st.k_q; sources[1]=mode?st.host.v_q:st.v_q;
            sources[2]=mode?st.host.k_scale:st.k_scale; sources[3]=mode?st.host.v_scale:st.v_scale;
        } else {
            alloc(st.k_pool,slot_rows*per); alloc(st.v_pool,slot_rows*per);
            if (mode) {alloc(st.host.k_pool,sizes[0],true); alloc(st.host.v_pool,sizes[1],true);}
            sources[0]=mode?st.host.k_pool:st.k_pool; sources[1]=mode?st.host.v_pool:st.v_pool;
        }
        alloc(st.idx_pooled,sizes[4]); st.idx_pooled_stride=g.idx_key_dim; sources[4]=st.idx_pooled;
        alloc(st.page_table,st.n_pages*4);
        if (mode==1) {
            auto& m=st.map;
            m.page_table=st.page_table; m.n_blocks=st.n_pages; m.n_slots=st.n_slots;
            alloc(m.slot_block,st.n_slots*4); alloc(m.slot_stamp,st.n_slots*4); alloc(m.slot_ref,st.n_slots*4);
            alloc(m.miss_block,st.n_slots*4); alloc(m.miss_slot,st.n_slots*4); alloc(m.ctl,kKvCtlInts*4);
        } else if (mode==2) {
            kv_ring_table(st.page_table,st.n_pages,st.n_slots,nullptr);
        }
    }
    void fill(uint8_t salt) {
        for (size_t i=0;i<sources.size();++i) {
            std::vector<uint8_t> data(sizes[i]);
            for (size_t j=0;j<data.size();++j) data[j]=(uint8_t)(salt+i*31+j*7+j/257);
            if (!data.empty()) cuda_check(cudaMemcpy(sources[i],data.data(),data.size(),cudaMemcpyDefault));
        }
    }
    void fill_after(uint8_t salt, int64_t first_dirty) {
        for (size_t i=0;i<sources.size();++i) {
            const size_t offset = i == 4 ? size_t(first_dirty/4)*g.idx_key_dim*2
                                         : (sizes[i]/size_t(state.max_cells))*size_t((first_dirty/4)*4);
            if (sizes[i] > offset)
                cuda_check(cudaMemset(static_cast<uint8_t*>(sources[i])+offset, salt, sizes[i]-offset));
        }
    }
    ~Fixture() { for (void* p:device) cudaFree(p); for (void* p:host) cudaFreeHost(p); }
};
bool equal(const ConversationKv& a,const ConversationKv& b) {
    return a.k==b.k && a.v==b.v && a.k_scale==b.k_scale && a.v_scale==b.v_scale && a.pooled==b.pooled;
}

// every file of a directory, by name; the directory is removed
std::map<std::string, std::vector<uint8_t>> take_dir(const std::string& dir) {
    std::map<std::string, std::vector<uint8_t>> out;
    std::vector<basalt::platform::DirFile> files;
    if (!basalt::platform::list_files(dir, files)) return out;
    for (const auto& f : files) {
        std::vector<uint8_t>& b = out[f.name];
        b.resize((size_t) f.bytes);
        std::FILE* fp = basalt::platform::open_file_utf8(dir + "/" + f.name, "rb");
        if (!fp || std::fread(b.data(), 1, b.size(), fp) != b.size()) b.clear();
        if (fp) std::fclose(fp);
        basalt::platform::remove_file(dir + "/" + f.name);
    }
    basalt::platform::remove_file(dir);
    return out;
}

// A buffer whose last pages are kept apart in a ring (a draft store over the working state): every read gives the
// ring's bytes for those pages and the buffer's for the rest, whatever the read's bounds.
void ring_pages() {
    constexpr uint64_t kPageBytes = 96;
    constexpr int64_t kPages = 20, kRing = 6;
    std::vector<uint8_t> flat((size_t) (kPages * kPageBytes));
    for (size_t i = 0; i < flat.size(); ++i) flat[i] = (uint8_t) (i * 7 + 1);
    void *base_dev = nullptr, *ring_dev = nullptr;
    cuda_check(cudaMalloc(&base_dev, flat.size()));
    cuda_check(cudaMalloc(&ring_dev, (size_t) (kRing * kPageBytes)));
    cuda_check(cudaMemcpy(base_dev, flat.data(), flat.size(), cudaMemcpyHostToDevice));
    const uint8_t* base_p = static_cast<const uint8_t*>(base_dev);
    for (const auto& [first, last] : std::vector<std::pair<int64_t, int64_t>>{{11, 17}, {14, 20}, {0, 6}, {3, 5},
                                                                               {9, 9}, {16, 22}}) {
        std::vector<uint8_t> ring((size_t) (kRing * kPageBytes), 0xEE), want = flat;
        for (int64_t p = first; p < last; ++p)
            for (uint64_t w = 0; w < kPageBytes; ++w) {
                const uint8_t v = (uint8_t) (p * 31 + w * 3 + 5);
                ring[(size_t) ((uint64_t) (p % kRing) * kPageBytes + w)] = v;
                if (p < kPages) want[(size_t) ((uint64_t) p * kPageBytes + w)] = v;
            }
        cuda_check(cudaMemcpy(ring_dev, ring.data(), ring.size(), cudaMemcpyHostToDevice));
        int base_reads = 0;
        ConversationBytes base;
        base.size = flat.size();
        base.read = [&, base_p](uint64_t o, uint8_t* d, uint64_t n) {
            ++base_reads;
            return cudaMemcpy(d, base_p + o, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        };
        const ConversationBytes over = conversation_bytes_over_ring(base, ring_dev, kPageBytes, kPageBytes, kRing, first, last);
        check(over.size == flat.size(), "a ring's pages leave the buffer's size");
        for (uint64_t step : {(uint64_t) flat.size(), (uint64_t) 1, (uint64_t) 37, kPageBytes, kPageBytes * kRing + 11}) {
            std::vector<uint8_t> got(flat.size(), 0);
            bool ok = true;
            for (uint64_t o = 0; o < got.size(); o += step)
                ok = ok && over.read(o, got.data() + o, std::min<uint64_t>(step, got.size() - o));
            check(ok && got == want, "a store's ring pages read over the working state's");
        }
        base_reads = 0;
        if (last > first && last <= kPages) {
            std::vector<uint8_t> got((size_t) ((last - first) * kPageBytes));
            check(over.read((uint64_t) first * kPageBytes, got.data(), got.size()) && base_reads == 0 &&
                  std::equal(got.begin(), got.end(), want.begin() + (std::ptrdiff_t) (first * kPageBytes)),
                  "pages the ring holds are read from it alone");
        }
    }
    cuda_check(cudaFree(base_dev));
    cuda_check(cudaFree(ring_dev));
}

// K/V layers held in RAM given to a sink as a disk read would: pieces that end mid-page
class ImageKvRead final : public ConversationKvRead {
public:
    explicit ImageKvRead(const std::vector<ConversationKv>& kv) : kv_(kv) {}
    size_t layers() const override { return kv_.size(); }
    uint64_t bytes(size_t layer, int part) const override { return buffer(layer, part).size(); }
    bool read(const ConversationKvSink& sink, std::string& error) override {
        std::vector<uint8_t> piece;
        for (size_t j = 0; j < kv_.size(); ++j)
            for (int i = 0; i < 5; ++i) {
                const ConversationBuffer& b = buffer(j, i);
                for (uint64_t o = 0, step = 65543; o < b.size(); o += step) {
                    const uint64_t n = std::min<uint64_t>(step, b.size() - o);
                    piece.resize(n);
                    if (!b.read(piece.data(), o, n) || !sink(j, i, o, piece.data(), n)) {
                        error = "a piece was not taken";
                        return false;
                    }
                }
            }
        return true;
    }

private:
    const ConversationBuffer& buffer(size_t j, int i) const {
        const ConversationKv& k = kv_[j];
        return i == 0 ? k.k : i == 1 ? k.v : i == 2 ? k.k_scale : i == 3 ? k.v_scale : k.pooled;
    }
    const std::vector<ConversationKv>& kv_;
};

// A session of a server on one GPU (elastic KV): its layers' pool arrays share one range, each array's pages page_mul
// pages apart. Read as a source, every layer gives what a save copies; restored from K/V left in files, every layer
// gets back what was saved and no layer's pages land in another's.
void grouped_streams(bool int8) {
    const ModelGeometry g;
    const int64_t K = 10, cells = 2600, upto = 2302;
    std::string err;
    qsa_set_kv_int8(int8);
    qsa_set_kv_elastic(4096);
    SessionState ss;
    void* sb = nullptr;
    cuda_check(cudaMalloc(&sb, session_bytes(g, cells, K)));
    check(session_init(g, cells, K, sb, ss) > 0, "an elastic session");
    qsa_set_kv_elastic(0);
    qsa_set_kv_int8(false);
    const QsaState& primary = ss.qsa_states[ss.qsa_primary()];
    check(primary.kv_group != nullptr && primary.page_mul > 1, "its layers' pages share one range");
    std::vector<ConversationKvTarget> targets;
    for (int64_t j = 0; j < ss.qsa_alloc; ++j) targets.push_back({&ss.qsa_states[ss.qsa_ord0 + j], true});
    std::mt19937_64 rng(11);
    // every layer's K/V made new bytes through the whole-image restore; what a save gives back then
    const auto scramble = [&] {
        std::vector<ConversationKv> saved(targets.size());
        for (size_t j = 0; j < targets.size(); ++j) {
            ConversationKv image;
            check(conversation_kv_save(image, *targets[j].state, g, upto, true, err), "save a layer");
            for (ConversationBuffer* b : {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled})
                b->visit(0, b->size(), [&](uint8_t* p, size_t n, size_t) {
                    for (size_t x = 0; x < n; ++x) p[x] = (uint8_t) rng();
                    return true;
                });
            check(conversation_kv_restore(image, *targets[j].state, g, upto, true, err), "restore a layer");
        }
        cuda_check(cudaDeviceSynchronize());
        for (size_t j = 0; j < targets.size(); ++j)
            check(conversation_kv_save(saved[j], *targets[j].state, g, upto, true, err), "save it back");
        return saved;
    };
    const std::vector<ConversationKv> a = scramble();
    for (size_t j = 0; j < targets.size(); ++j) {
        ConversationKvSource src;
        check(conversation_kv_source(src, *targets[j].state, g, upto, true, err), "a layer as a source");
        const ConversationBuffer* want[5] = {&a[j].k, &a[j].v, &a[j].k_scale, &a[j].v_scale, &a[j].pooled};
        for (size_t i = 0; i < 5; ++i) {
            std::vector<uint8_t> got(src.parts[i].size), expected(want[i]->size());
            bool ok = got.size() == expected.size() && want[i]->read(expected.data(), 0, expected.size());
            for (uint64_t o = 0, step = 65543; ok && o < got.size(); o += step)
                ok = src.parts[i].read(o, got.data() + o, std::min<uint64_t>(step, got.size() - o));
            check(ok && got == expected, "a grouped layer read as a source gives what a save copies");
        }
    }
    (void) scramble();
    ImageKvRead kv(a);
    check(conversation_kv_restore(kv, targets, g, upto, err), "restore every layer from K/V left in files");
    for (size_t j = 0; j < targets.size(); ++j) {
        ConversationKv back;
        check(conversation_kv_save(back, *targets[j].state, g, upto, true, err) && equal(back, a[j]),
              "each grouped layer restored from the files holds its own pages");
    }
    session_release(ss);
    cuda_check(cudaFree(sb));
}

void full_session(int fmt, int mode, int experts) {
    Fixture main(fmt,mode), draft((fmt==3||fmt==5)?kKvInt8:fmt,2);
    auto& g=main.g;
    g.n_layers=4; g.n_expert=experts;
    g.ssm_state_size=2; g.ssm_v_heads=2; g.ssm_conv_channels=8;
    SessionState ss;
    ss.max_cells=96; ss.qsa_states=&main.state;
    ss.layer_hi=g.n_layers; ss.gdn_alloc=g.n_gdn_layers(); ss.qsa_alloc=g.n_qsa_layers();   // the whole-model carve
    std::string err;
    ConversationStateSizes sizes;
    check(conversation_state_sizes(g,sizes,err),"whole-session geometry sizes");
    main.alloc(ss.gdn_state,sizes.gdn); main.alloc(ss.ple_hist,sizes.ple);
    main.alloc(main.state.idx_tail,sizes.tail); main.alloc(main.state.idx_dead,sizes.dead);
    main.alloc(main.state.idx_block_pos,sizes.block_pos);
    std::vector<int32_t> ids(65);
    for (size_t i=0;i<ids.size();++i) ids[i]=(int32_t)i+1;
    std::vector<ConversationImageKey> images;
    std::vector<ConversationCheckpoint> checkpoints;
    auto fill=[&](uint8_t salt) {
        main.fill(salt); draft.fill(salt);
        for (const auto& [p,n] : std::vector<std::pair<void*,size_t>>{
                 {ss.gdn_state,sizes.gdn},{ss.ple_hist,sizes.ple},{main.state.idx_tail,sizes.tail},
                 {main.state.idx_dead,sizes.dead},{main.state.idx_block_pos,sizes.block_pos}})
            cuda_check(cudaMemset(p,salt,n));
        // A real indexer maintains its spare pooled row as a copy of idx_dead.
        cuda_check(cudaMemcpy(main.state.idx_pooled+(ids.size()/4)*g.idx_key_dim,
                              main.state.idx_dead,sizes.dead,cudaMemcpyDeviceToDevice));
        cuda_check(cudaDeviceSynchronize());
    };
    fill(13);
    ConversationCheckpoint checkpoint;
    checkpoint.ids.assign(ids.begin(),ids.begin()+3);
    check(conversation_checkpoint_save(checkpoint,ss,g,err),"save complete running checkpoint");
    {   // a deferred save equals the plain one, though the device state changes right after it is issued
        CheckpointDeferral deferral;
        check(deferral.reserve(conversation_checkpoint_bytes(ss,g),err),"reserve the deferred checkpoint buffer");
        ConversationCheckpoint deferred;
        deferred.ids=checkpoint.ids;
        check(conversation_checkpoint_save_deferred(deferral,deferred,ss,g,err) && deferral.pending()==deferred.state_a.data(),"issue deferred checkpoint save");
        cuda_check(cudaMemset(ss.gdn_state,0x5a,sizes.gdn));
        cuda_check(cudaDeviceSynchronize());
        check(deferral.finish(err) && deferral.pending()==nullptr,"finish deferred checkpoint save");
        check(deferred.state_a.size()==checkpoint.state_a.size() &&
              std::equal(deferred.state_a.begin(),deferred.state_a.end(),checkpoint.state_a.begin()) &&
              std::equal(deferred.state_b.begin(),deferred.state_b.end(),checkpoint.state_b.begin()) &&
              std::equal(deferred.state_c.begin(),deferred.state_c.end(),checkpoint.state_c.begin()) &&
              std::equal(deferred.state_d.begin(),deferred.state_d.end(),checkpoint.state_d.begin()) &&
              std::equal(deferred.state_e.begin(),deferred.state_e.end(),checkpoint.state_e.begin()),
              "deferred checkpoint bytes match the plain save");
        cuda_check(cudaMemset(ss.gdn_state,13,sizes.gdn));
        cuda_check(cudaDeviceSynchronize());
    }
    checkpoint.used = 17;
    checkpoints.push_back(std::move(checkpoint));
    const ConversationView view{ids,images,checkpoints,0};
    SavedConversation a,b,restored;
    check(conversation_snapshot_save(a,view,ss,g,draft.state,err),"capture complete A");
    check(a.checkpoints[0].used == 17,"upstream checkpoint LRU stamp survives capture");
    fill(177);
    check(conversation_snapshot_save(b,view,ss,g,draft.state,err),"capture complete B");
    check(a.live.state_d!=b.live.state_d,"different opening-state spare keys in regression fixture");
    auto bad=a; bad.kv.back().k.pop_back();
    check(conversation_snapshot_restore(bad,ss,g,draft.state,err)==ConversationRestore::invalid,
          "reject invalid late draft before any main-layer write");
    check(conversation_snapshot_save(restored,view,ss,g,draft.state,err),"capture B after refused restore");
    check(restored.live.state_a==b.live.state_a && restored.live.state_d==b.live.state_d &&
          equal(restored.kv[0],b.kv[0]) && equal(restored.kv[1],b.kv[1]),"refusal preserves all tested state");
    check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore complete A");
    check(conversation_snapshot_save(restored,view,ss,g,draft.state,err),"capture restored A");
    check(restored.live.state_a==a.live.state_a && restored.live.state_b==a.live.state_b && restored.live.state_c==a.live.state_c &&
          restored.live.state_d==a.live.state_d && restored.live.state_e==a.live.state_e &&
          equal(restored.kv[0],a.kv[0]) && equal(restored.kv[1],a.kv[1]),"whole-session A/B/A exactness including spare key");
    check(ss.ple_prev[0]==64 && ss.ple_prev[1]==65,"PLE token window reconstructed");
    for (bool with_checks : {false,true}) {   // written from the session: the files of the queued capture; read back
        // whole, and with the K/V left in its files and restored from them: the state of the whole capture
        const std::vector<ConversationCheckpoint> none;   // no checkpoint: the live state is stored
        auto disk_checks=checkpoints;
        disk_checks.push_back(a.live);
        const ConversationView flat{ids,images,with_checks?disk_checks:none,0};
        SavedConversation whole;
        check(conversation_snapshot_save(whole,flat,ss,g,draft.state,err),"capture A for the disk tier");
        const std::string base=basalt::platform::temp_dir()+"/basalt-snapshot-disk-"+
            std::to_string((long long)basalt::platform::process_id())+"-"+std::to_string(fmt)+std::to_string(mode)+
            std::to_string(experts);
        {
            ConversationStore queued,direct;
            queued.set_row_cells(qsa_real_shapes().idx_block);
            direct.set_row_cells(qsa_real_shapes().idx_block);
            check(queued.open(base+"-q",9,1ull<<30,err) && direct.open(base+"-d",9,1ull<<30,err),"open two stores");
            check(queued.put(SavedConversation(whole),1ull<<30),"queue the captured image");
            queued.flush();
            ConversationSource src;
            check(conversation_snapshot_source(src,flat,ss,g,&draft.state,err),"the session as a source");
            check(src.ids==&flat.ids && src.checkpoints.size()==flat.checkpoints.size() &&
                  (src.checkpoints.empty() || src.checkpoints[0]==&flat.checkpoints[0]),
                  "the source borrows tokens and checkpoints");
            check(src.bytes()>0 && direct.write(src,err),"write from the session");
            check(direct.queued_bytes()==0,"a write from the session queues no image");
            std::vector<int32_t> p=ids; p.push_back(1);
            const auto m=direct.best(p.data(),p.size(),images, 0);
            check(m.tokens==(int64_t)ids.size(),"the written conversation matches");
            SavedConversation loaded;
            check(direct.load(m,loaded,err),"whole-image read of the session's write");
            check(conversation_snapshot_restore(b,ss,g,draft.state,err)==ConversationRestore::restored,"restore B over it");
            check(conversation_snapshot_restore(loaded,ss,g,draft.state,err)==ConversationRestore::restored,
                  "restore the session's write through the whole-image read");
            SavedConversation part;
            std::unique_ptr<ConversationKvRead> kv;
            check(direct.load(m,part,err,&kv) && kv && part.kv.size()==whole.kv.size() && part.kv[0].k.empty(),
                  "read the state, the K/V left in its files");
            check(!conversation_snapshot_validate(part,ss,g,nullptr,err,kv.get()),
                  "an image with a draft layer in its files is refused without a draft");
            check(conversation_snapshot_restore(b,ss,g,draft.state,err)==ConversationRestore::restored,"restore B over it");
            check(conversation_snapshot_restore(part,ss,g,&draft.state,err,kv.get())==ConversationRestore::restored,
                  "restore A with its K/V from the files");
            SavedConversation back;
            check(conversation_snapshot_save(back,flat,ss,g,draft.state,err),"capture the restored state");
            bool same=back.kv.size()==whole.kv.size() && back.live.state_a==whole.live.state_a &&
                      back.live.state_b==whole.live.state_b && back.live.state_c==whole.live.state_c &&
                      back.live.state_d==whole.live.state_d && back.live.state_e==whole.live.state_e;
            for (size_t i=0;same && i<back.kv.size();++i) same=equal(back.kv[i],whole.kv[i]);
            check(same,"the K/V and state restored from the files equal the whole capture, draft included");
            uint64_t fingerprint=0;
            check(conversation_kv_verify(whole.kv.back(),draft.state,g,(int64_t)ids.size(),false,fingerprint,err),
                  "the draft ring's resident pages refilled from the restored pool");
        }
        const auto qf=take_dir(base+"-q"),df=take_dir(base+"-d");
        check(!qf.empty() && qf==df,"the session's write leaves the queued capture's files byte for byte");
    }
    for (int64_t dirty : {65, 3, 0}) {
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore growth fixture base");
        ConversationKvReuse reuse{a.kv,65,dirty,{}};
        const uint8_t* original = nullptr;
        reuse.kv[0].k.visit(0,1,[&](const uint8_t* p,size_t,size_t){original=p;return true;});
        main.fill_after(91,dirty); draft.fill_after(91,std::max<int64_t>(0,dirty-1));
        cuda_check(cudaMemset(ss.gdn_state,91,sizes.gdn));
        ids.resize(70);
        for (size_t i=65;i<ids.size();++i) ids[i]=int32_t(i+1);
        cuda_check(cudaMemcpy(main.state.idx_pooled+(ids.size()/4)*g.idx_key_dim,
                              main.state.idx_dead,sizes.dead,cudaMemcpyDeviceToDevice));
        SavedConversation fresh,incremental;
        check(conversation_snapshot_save(fresh,view,ss,g,draft.state,err),"full capture reference after growth or rewind");
        size_t peak=0,reused=0;
        check(conversation_snapshot_capture_bytes(reuse,view,ss,g,draft.state,peak,err),"admit incremental capture peak");
        check(conversation_snapshot_save(incremental,view,ss,g,draft.state,err,std::move(reuse),&reused),"capture with retained pages");
        check(incremental.bytes() <= peak,"incremental allocation stays within admitted bound");
        check(incremental.live.state_a==fresh.live.state_a && incremental.live.state_b==fresh.live.state_b &&
              incremental.live.state_d==fresh.live.state_d && equal(incremental.kv[0],fresh.kv[0]) &&
              equal(incremental.kv[1],fresh.kv[1]),"incremental capture equals full capture after growth or rewind");
        check((dirty>=4)==(reused>0),"only complete unchanged pages or rows are retained");
        incremental.kv[0].k.visit(0,1,[&](const uint8_t* p,size_t,size_t){
            check(p==original,"growth never reallocates the retained payload");return true;
        });
        check(conversation_snapshot_restore(incremental,ss,g,draft.state,err)==ConversationRestore::restored,"restore segmented incremental snapshot");
        uint64_t fingerprint=0;
        check(conversation_kv_verify(incremental.kv.back(),draft.state,g,70,false,fingerprint,err),"incremental draft authoritative and ring read-back");
        ids.resize(65);
    }
    {
        // a layer split's later stage: the same image WITHOUT the draft layer's K/V (draft == nullptr)
        check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore A before stage images");
        size_t with_draft=0,without=0;
        check(conversation_snapshot_bytes(view,ss,g,draft.state,with_draft,err) &&
              conversation_snapshot_bytes(view,ss,g,nullptr,without,err) && without<with_draft,
              "a stage image's estimate leaves the draft out");
        SavedConversation stage,stage_b,stage_back;
        check(conversation_snapshot_save(stage,view,ss,g,nullptr,err),"capture a stage image");
        check(stage.kv.size()==a.kv.size()-1 && equal(stage.kv[0],a.kv[0]) && stage.live.state_a==a.live.state_a,
              "a stage image holds the session's own layers, no draft");
        check(stage.bytes()<a.bytes(),"a stage image is smaller by the draft ring");
        check(conversation_snapshot_validate(stage,ss,g,nullptr,err),"validate a stage image without a draft");
        check(!conversation_snapshot_validate(stage,ss,g,draft.state,err),"a stage image is refused where a draft is expected");
        check(!conversation_snapshot_validate(a,ss,g,nullptr,err),"an image with a draft is refused where none is expected");
        fill(201);
        check(conversation_snapshot_save(stage_b,view,ss,g,nullptr,err),"capture another stage state");
        check(conversation_snapshot_restore(a,ss,g,nullptr,err)==ConversationRestore::invalid,
              "restoring a draft image as a stage image is refused before any write");
        check(conversation_snapshot_save(stage_back,view,ss,g,nullptr,err) && stage_back.live.state_a==stage_b.live.state_a &&
              equal(stage_back.kv[0],stage_b.kv[0]),"the refusal left the stage untouched");
        check(conversation_snapshot_restore(stage,ss,g,nullptr,err)==ConversationRestore::restored,"restore a stage image");
        check(conversation_snapshot_save(stage_back,view,ss,g,nullptr,err) && stage_back.live.state_a==stage.live.state_a &&
              stage_back.live.state_d==stage.live.state_d && equal(stage_back.kv[0],stage.kv[0]),"stage A/B/A exactness");
        // its retained K/V: the next park copies only what changed, and equals a full capture
        ConversationKvReuse reuse{stage.kv,65,65,{}};
        SavedConversation fresh,incremental;
        size_t peak=0,reused=0;
        check(conversation_snapshot_save(fresh,view,ss,g,nullptr,err),"full stage capture reference");
        check(conversation_snapshot_capture_bytes(reuse,view,ss,g,nullptr,peak,err),"admit an incremental stage capture");
        check(conversation_snapshot_save(incremental,view,ss,g,nullptr,err,std::move(reuse),&reused),"incremental stage capture");
        check(reused>0 && incremental.bytes()<=peak && equal(incremental.kv[0],fresh.kv[0]) &&
              incremental.live.state_a==fresh.live.state_a,"an incremental stage capture reuses pages and equals a full one");
        SavedConversation split_image=stage;
        split_image.stage_images.push_back(stage);
        check(!conversation_snapshot_validate(split_image,ss,g,draft.state,err),
              "a layer split's image is refused by the whole-session form");
        ConversationKvReuse wrong{a.kv,65,65,{}};
        check(!conversation_snapshot_capture_bytes(wrong,view,ss,g,nullptr,peak,err),"a draft image's K/V is not a stage's reuse");
    }
    check(conversation_snapshot_restore(a,ss,g,draft.state,err)==ConversationRestore::restored,"restore A after stage images");
    check(conversation_checkpoint_restore(a.checkpoints[0],ss,g,err),"restore early running checkpoint");
    std::vector<uint8_t> spare(sizes.dead);
    cuda_check(cudaMemcpy(spare.data(),main.state.idx_pooled,sizes.dead,cudaMemcpyDeviceToHost));
    check(std::equal(spare.begin(),spare.end(),a.checkpoints[0].state_d.begin(),a.checkpoints[0].state_d.end()),"checkpoint rebuilds spare row over a later completed block");
    check(ss.ple_prev[0]==2 && ss.ple_prev[1]==3,"checkpoint PLE token window");
}

void mapped_host_snapshot(int fmt) {
    const bool int8 = fmt == kKvInt8;
    Fixture src(fmt,1), dst(fmt,1), linear(fmt,1);
    auto& g = src.g;
    const auto shapes = qsa_real_shapes();
    // the pool arrays: K and V, and for INT8 their scales; `row` is a cell's bytes in one head of an array
    const size_t planes = int8 ? 4 : 2;
    const auto row_of = [&](size_t plane) { return int8 ? (plane < 2 ? size_t(g.head_dim) : size_t(g.head_dim / 64) * 2)
                                                        : size_t(g.head_dim) * sizeof(uint16_t); };
    const auto page_of = [&](size_t plane) { return row_of(plane) * shapes.page_size * g.n_head_kv; };
    const size_t row = row_of(0), page = page_of(0);
    constexpr int64_t start = 5, end = 13;
    std::array<int32_t,4> a{7,2,3,11}, b{3,9,10,1};
    int32_t* src_pages = nullptr;
    int32_t* dst_pages = nullptr;
    const size_t table_bytes = size_t(src.state.n_pages) * sizeof(int32_t);
    src.alloc(src_pages, table_bytes); dst.alloc(dst_pages, table_bytes);
    cuda_check(cudaMemset(src_pages, 0xff, table_bytes));
    cuda_check(cudaMemset(dst_pages, 0xff, table_bytes));
    src.state.host.host_pages = src_pages;
    dst.state.host.host_pages = dst_pages;
    // Four logical pages can name any of the 24 allocated physical pages.
    for (auto* f : {&src, &dst}) {
        f->state.host_n_pages = f->state.n_pages;
        f->state.n_pages = 4;
        f->state.max_cells = 16;
        f->state.map.n_blocks = 4;
    }
    cuda_check(cudaMemcpy(src_pages, a.data(), sizeof(a), cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(dst_pages, b.data(), sizeof(b), cudaMemcpyHostToDevice));
    src.fill(17); linear.fill(17); dst.fill(91);
    const auto seed = [&](size_t block, size_t live, uint8_t salt) {
        for (size_t plane = 0; plane < planes; ++plane) {
            const size_t pb = page_of(plane), rb = row_of(plane);
            std::vector<uint8_t> clean(pb, 0), dirty(pb, 0xee);
            for (size_t h = 0; h < size_t(g.n_head_kv); ++h) {
                const size_t off = h * shapes.page_size * rb;
                for (size_t j = 0; j < live * rb; ++j)
                    dirty[off+j] = clean[off+j] = uint8_t(salt + plane*31 + h*13 + j/17);
            }
            cuda_check(cudaMemcpy(static_cast<uint8_t*>(src.sources[plane]) + a[block]*pb,
                                  dirty.data(), pb, cudaMemcpyDefault));
            cuda_check(cudaMemcpy(static_cast<uint8_t*>(linear.sources[plane]) + block*pb,
                                  clean.data(), pb, cudaMemcpyDefault));
        }
    };

    seed(0,4,9); seed(1,1,15);
    cuda_check(cudaDeviceSynchronize());
    ConversationKv image, expected;
    // Force the segmented buffer to split inside a K head's tail and a V head's live row.
    image.k.resize(page + row + 17);
    image.v.resize(page + 4*row + 29);
    if (int8) { image.k_scale.resize(page_of(2) + row_of(2) + 3); image.v_scale.resize(page_of(3) + 2*row_of(3) + 5); }
    std::string err;
    check(conversation_kv_save(image,src.state,g,start,true,err),"save sparse mapped prefix");
    check(conversation_kv_save(expected,linear.state,g,start,true,err) && equal(image,expected),
          "mapped image uses legacy logical layout and zeros each head's dirty tail");

    seed(1,4,43); seed(2,4,67); seed(3,1,81);
    const size_t idx_row = g.idx_key_dim * sizeof(uint16_t);   // the pooled keys are fp16 bits
    for (auto* f : {&src, &linear})
        cuda_check(cudaMemset(f->state.idx_pooled + g.idx_key_dim, 0x5b, 3*idx_row));
    cuda_check(cudaDeviceSynchronize());
    size_t reused = 0;
    check(conversation_kv_save(image,src.state,g,end,true,err,start,&reused)
          && reused == 2*page + (int8 ? 2*page_of(2) : 0) + idx_row,"retain only unchanged full pages and completed indexer rows");
    check(conversation_kv_save(expected,linear.state,g,end,true,err) && equal(image,expected),
          "incremental mapped save recopies partial page and moving spare row");

    auto physical = dst.state;
    physical.host.host_pages = nullptr;
    physical.n_pages = physical.host_n_pages;
    physical.max_cells = physical.n_pages * shapes.page_size;
    physical.map.n_blocks = physical.n_pages;
    ConversationKv before, after;
    check(conversation_kv_save(before,physical,g,physical.max_cells,true,err),"capture destination sentinel");
    for (int32_t bad : {-1, int32_t(dst.state.host_n_pages)}) {
        cuda_check(cudaMemcpy(dst_pages + 3, &bad, sizeof(bad), cudaMemcpyHostToDevice));
        check(!conversation_kv_restore(image,dst.state,g,end,true,err),"reject invalid final mapped page before writes");
    }
    cuda_check(cudaMemcpy(dst_pages, b.data(), sizeof(b), cudaMemcpyHostToDevice));
    check(!conversation_kv_copy(src.state,dst.state,g,end,true,err),"reject mapped direct copy before writes");
    check(conversation_kv_save(after,physical,g,physical.max_cells,true,err) && equal(before,after),
          "invalid mapped restore and direct copy leave every destination plane unchanged");

    check(conversation_kv_restore(image,dst.state,g,end,true,err),"restore into a different slot's map");
    cuda_check(cudaDeviceSynchronize());
    uint64_t mapped_hash = 0, linear_hash = 0;
    check(conversation_kv_verify(image,dst.state,g,end,true,mapped_hash,err)
          && conversation_kv_verify(expected,linear.state,g,end,true,linear_hash,err)
          && mapped_hash == linear_hash,"verify restored mapped image and fingerprint logical bytes");
    check(conversation_kv_save(after,physical,g,physical.max_cells,true,err),"inspect physical destination pages");
    std::vector<uint8_t> got(page), want(page);
    std::vector<decltype(&ConversationKv::k)> checked = {&ConversationKv::k, &ConversationKv::v};
    if (int8) { checked.push_back(&ConversationKv::k_scale); checked.push_back(&ConversationKv::v_scale); }
    for (size_t pi = 0; pi < checked.size(); ++pi) {
        const auto plane = checked[pi];
        const size_t pb = page_of(pi);
        got.assign(pb, 0); want.assign(pb, 0);
        for (int32_t id = 0; id < physical.n_pages; ++id) {
            const auto it = std::find(b.begin(), b.end(), id);
            const auto& ref = it == b.end() ? before.*plane : image.*plane;
            const size_t logical = it == b.end() ? size_t(id) : size_t(it - b.begin());
            check((after.*plane).read(got.data(), size_t(id)*pb, pb) &&
                  ref.read(want.data(), logical*pb, pb) && got == want,
                  "restore writes exactly the leased physical pages");
        }
    }
}

// Planes of several huge pages, which several threads copy in parts: random bytes, the leased pages in random order, the last cells
// in the middle of a page. Saved, and saved again after a restore into other pages, against the pool's own bytes.
void wide_host_snapshot() {
    constexpr int kPages = 4096;
    Fixture src(kKvInt8,1,kPages), dst(kKvInt8,1,kPages);
    auto& g = src.g;
    const int64_t end = int64_t(kPages - 1) * 4 - 3;   // one live cell in its last page
    std::mt19937 rng(48);
    const size_t table_bytes = size_t(kPages) * sizeof(int32_t);
    std::array<std::vector<int32_t>,2> order;
    std::array<Fixture*,2> both{&src,&dst};
    for (size_t f = 0; f < 2; ++f) {
        order[f].resize(kPages);
        for (int i = 0; i < kPages; ++i) order[f][size_t(i)] = i;
        std::shuffle(order[f].begin(), order[f].end(), rng);
        int32_t* pages = nullptr;
        both[f]->alloc(pages, table_bytes);
        cuda_check(cudaMemcpy(pages, order[f].data(), table_bytes, cudaMemcpyHostToDevice));
        both[f]->state.host.host_pages = pages;
        both[f]->state.host_n_pages = kPages;
        both[f]->fill(uint8_t(31 + f));
    }
    std::array<std::vector<uint8_t>,4> pool;
    for (size_t i = 0; i < 4; ++i) {
        pool[i].resize(src.sizes[i]);
        for (uint8_t& b : pool[i]) b = uint8_t(rng());
        cuda_check(cudaMemcpy(src.sources[i], pool[i].data(), pool[i].size(), cudaMemcpyDefault));
    }
    cuda_check(cudaDeviceSynchronize());
    std::string err;
    ConversationKv image, back;
    check(conversation_kv_save(image,src.state,g,end,true,err),"save wide mapped planes");
    const std::array<const ConversationBuffer*,4> saved = {&image.k, &image.v, &image.k_scale, &image.v_scale};
    check(image.k.size() > (size_t(4) << 20),"the wide planes span several huge pages");
    const size_t last = size_t((end - 1) / 4), heads = size_t(g.n_head_kv);
    for (size_t i = 0; i < 4; ++i) {
        const size_t page = src.sizes[i] / size_t(kPages), row = page / heads / 4;
        std::vector<uint8_t> want((last + 1) * page), got(want.size());
        for (size_t p = 0; p <= last; ++p)
            std::copy_n(pool[i].begin() + ptrdiff_t(size_t(order[0][p]) * page), page, want.begin() + ptrdiff_t(p * page));
        for (size_t h = 0; h < heads; ++h)
            std::fill_n(want.begin() + ptrdiff_t(last * page + h * 4 * row + row), 3 * row, uint8_t(0));
        check(saved[i]->size() == want.size() && saved[i]->read(got.data(), 0, got.size()) && got == want,
              "every part of a wide plane is copied to its place");
    }
    check(conversation_kv_restore(image,dst.state,g,end,true,err),"restore wide mapped planes");
    cuda_check(cudaDeviceSynchronize());
    check(conversation_kv_save(back,dst.state,g,end,true,err) && equal(image,back),"wide planes come back from other pages");
}

// The prompt split's stage copies cells between its own state and a slot's leased pool pages (qsa_state_copy_cells with the lease's
// page ids): leased pages a -> plain host planes, then plain -> leased pages b, each compared by the logical image.
void leased_cell_copy(int fmt) {
    Fixture src(fmt,1), mid(fmt,1), dst(fmt,1);
    auto& g = src.g;
    std::array<int32_t,4> a{7,2,3,11}, b{3,9,10,1};
    int32_t* src_pages = nullptr;
    int32_t* dst_pages = nullptr;
    const size_t table_bytes = size_t(src.state.n_pages) * sizeof(int32_t);
    src.alloc(src_pages, table_bytes); dst.alloc(dst_pages, table_bytes);
    cuda_check(cudaMemset(src_pages, 0xff, table_bytes));
    cuda_check(cudaMemset(dst_pages, 0xff, table_bytes));
    src.state.host.host_pages = src_pages;
    dst.state.host.host_pages = dst_pages;
    for (auto* f : {&src, &dst}) {
        f->state.host_n_pages = f->state.n_pages;
        f->state.n_pages = 4;
        f->state.max_cells = 16;
        f->state.map.n_blocks = 4;
    }
    cuda_check(cudaMemcpy(src_pages, a.data(), sizeof(a), cudaMemcpyHostToDevice));
    cuda_check(cudaMemcpy(dst_pages, b.data(), sizeof(b), cudaMemcpyHostToDevice));
    std::string err0;
    // the copy also moves the indexer's spare key, raw tail and block position: the fixtures need them, as a real state has
    ConversationStateSizes zs;
    check(conversation_state_sizes(g, zs, err0), "running-state sizes of the fixture geometry");
    for (auto* f : {&src, &mid, &dst}) {
        f->alloc(f->state.idx_tail, zs.tail);
        f->alloc(f->state.idx_dead, zs.dead);
        f->alloc(f->state.idx_block_pos, zs.block_pos);
        cuda_check(cudaMemset(f->state.idx_tail, 0, zs.tail));
        cuda_check(cudaMemset(f->state.idx_dead, 0, zs.dead));
        cuda_check(cudaMemset(f->state.idx_block_pos, 0, zs.block_pos));
    }
    src.fill(17); mid.fill(5); dst.fill(91);
    cuda_check(cudaDeviceSynchronize());
    const auto copy = [](void* d, const void* s, uint64_t n) { return cudaMemcpy(d, s, (size_t) n, cudaMemcpyDefault) == cudaSuccess; };
    std::string err;
    check(!qsa_state_copy_cells(mid.state, src.state, g, 0, 16, copy, err),"a leased state without its page ids is refused");
    check(qsa_state_copy_cells(mid.state, src.state, g, 0, 16, copy, err, {}, {}, std::span<const int32_t>(a)),"leased pages to plain host planes");
    cuda_check(cudaDeviceSynchronize());
    ConversationKv want, got;
    check(conversation_kv_save(want,src.state,g,16,true,err) && conversation_kv_save(got,mid.state,g,16,true,err) && equal(want,got),
          "the plain planes hold the leased pages' cells, in logical order");
    check(qsa_state_copy_cells(dst.state, mid.state, g, 0, 16, copy, err, {}, std::span<const int32_t>(b), {}),"plain host planes to other leased pages");
    cuda_check(cudaDeviceSynchronize());
    ConversationKv back;
    check(conversation_kv_save(back,dst.state,g,16,true,err) && equal(want,back),"the second lease holds the same cells at its own physical pages");
}

// An elastic state backs a prefix of its cells: a snapshot longer than that is refused, not copied past it.
void elastic_backing() {
    KvArena arena;
    std::string err;
    constexpr int64_t kMiB = 1 << 20;
    if (!arena.open({(uint64_t) kMiB}, 24, 4, err)) {
        std::printf("elastic backing: skipped (%s)\n", err.c_str());
        return;
    }
    check(arena.map(4, err) && arena.cells() >= 4 && arena.cells() < 65,"back a short prefix");
    Fixture f(kKvInt8,0);
    f.fill(13);
    cuda_check(cudaDeviceSynchronize());
    ConversationKv image;
    check(conversation_kv_save(image,f.state,f.g,65,true,err),"snapshot a long conversation");
    f.state.kv_arena=&arena;
    check(!conversation_kv_restore(image,f.state,f.g,65,true,err) && err.find("backed")!=std::string::npos,
          "restore past the backed cells is refused");
    ConversationKv again;
    check(!conversation_kv_save(again,f.state,f.g,65,true,err),"save past the backed cells is refused");
    check(arena.map(65,err) && conversation_kv_restore(image,f.state,f.g,65,true,err),"restore once the cells are backed");
    check(conversation_kv_restore(image,f.state,f.g,3,true,err)==false,"a shorter extent than the image is incompatible");
    f.state.kv_arena=nullptr;
}
}

int main() {
    int devices=0;
    if (cudaGetDeviceCount(&devices)!=cudaSuccess || !devices) return 77;
    elastic_backing();
    mapped_host_snapshot(kKvF16);
    mapped_host_snapshot(kKvInt8);
    wide_host_snapshot();
    leased_cell_copy(kKvF16);
    leased_cell_copy(kKvInt8);
    ring_pages();
    grouped_streams(false);
    grouped_streams(true);
    for (int fmt : std::array<int,5>{kKvF16,kKvInt8,kKvQ4,3,5}) for (int mode : {0,1,2}) {
        if ((fmt==3 || fmt==5) && mode!=0) continue;
        Fixture f(fmt,mode);
        if (fmt==3 || fmt==5) {
            std::string err;
            ConversationKv invalid;
            for (int unsupported : {1,2}) {
                f.state.kv_mode=unsupported;
                check(conversation_kv_bytes(f.state,f.g,9,true)==0,"hybrid streaming/ring rejected without block-mover abort");
                check(!conversation_kv_save(invalid,f.state,f.g,9,true,err),"hybrid streaming/ring capture fails closed");
            }
            f.state.kv_mode=0;
        }
        {
            std::string err;
            ConversationKv invalid;
            for (const int64_t bad : {-1LL, 97LL, (long long) std::numeric_limits<int64_t>::max()}) {
                check(!conversation_kv_save(invalid,f.state,f.g,bad,mode!=2,err),"reject invalid save extent before allocation");
                check(!conversation_kv_restore(invalid,f.state,f.g,bad,mode!=2,err),"reject invalid restore extent before copying");
                check(conversation_kv_bytes(f.state,f.g,bad,mode!=2)==0,"invalid extent cannot overflow byte estimate");
            }
        }
        for (int64_t upto : {0,1,3,4,5,63,64,65,96}) {
            const bool index=mode!=2;
            std::string err;
            f.fill(13);
            ConversationKv a,b,restored;
            cuda_check(cudaDeviceSynchronize());
            auto beats = progress().beats.load();
            check(conversation_kv_save(a,f.state,f.g,upto,index,err),"save A");
            check(!upto || progress().beats.load() > beats + 1,"save reports progress across KV buffers");
            check(a.bytes()==conversation_kv_bytes(f.state,f.g,upto,index),"size estimate equals snapshot payload");
            f.fill(177);
            check(conversation_kv_save(b,f.state,f.g,upto,index,err),"save B");
            check(upto==0 || !equal(a,b),"fixture changes state");
            beats = progress().beats.load();
            check(conversation_kv_restore(a,f.state,f.g,upto,index,err),"restore A over B");
            check(!upto || progress().beats.load() > beats + 1,"restore reports progress across KV buffers");
            cuda_check(cudaDeviceSynchronize());
            check(conversation_kv_save(restored,f.state,f.g,upto,index,err),"read back restored A");
            check(equal(a,restored),"A/B/A byte-exact K/V and indexer state");
            uint64_t fingerprint = 0;
            check(conversation_kv_verify(a,f.state,f.g,upto,index,fingerprint,err),"verify restored authoritative and resident bytes without rewriting them");
            {
                Fixture h(fmt,mode);   // another session of the same layout: A copied into it on the device
                h.fill(177);
                cuda_check(cudaDeviceSynchronize());
                check(conversation_kv_copy(f.state,h.state,f.g,upto,index,err),"copy A into another session");
                cuda_check(cudaDeviceSynchronize());
                ConversationKv copied;
                check(conversation_kv_save(copied,h.state,h.g,upto,index,err),"read back the copy");
                check(equal(a,copied),"device copy byte-exact K/V and indexer state");
                uint64_t copied_fp = 0;
                check(conversation_kv_verify(a,h.state,h.g,upto,index,copied_fp,err),"verify the copy's authoritative and resident bytes");
            }
            if (mode==1) {
                std::vector<int32_t> table((size_t)f.state.n_pages);
                cuda_check(cudaMemcpy(table.data(),f.state.page_table,table.size()*4,cudaMemcpyDeviceToHost));
                check(std::all_of(table.begin(),table.end(),[](int32_t x){return x==-1;}),"stale VRAM pages invalidated");
            }
            if (mode==2 && upto>0) {
                const auto s=qsa_real_shapes();
                const int64_t b1=(upto+s.page_size-1)/s.page_size,b0=std::max<int64_t>(0,b1-f.state.n_slots);
                const size_t block=kv_block_bytes(s,fmt)/2;
                // Codes and scales are separate in INT8; check code bytes here.
                const size_t code_block=fmt==kKvInt8 ? s.page_size*s.n_head_kv*s.head_dim : block;
                const void* slots=fmt==kKvQ4?(void*)f.state.k_q4:fmt==kKvInt8?(void*)f.state.k_q:(void*)f.state.k_pool;
                std::vector<uint8_t> got(code_block);
                for (int64_t page=b0;page<b1;++page) {
                    cuda_check(cudaMemcpy(got.data(),(const uint8_t*)slots+(page%f.state.n_slots)*code_block,code_block,cudaMemcpyDeviceToHost));
                    std::vector<uint8_t> expected(code_block);
                    check(a.k.read(expected.data(), page*code_block, code_block),"read segmented expected draft page");
                    check(got == expected,"draft ring contains restored pages");
                }
            }
            auto bad=a; bad.head_dim++;
            check(!conversation_kv_restore(bad,f.state,f.g,upto,index,err),"reject incompatible geometry");
            if (fmt==kKvInt8) {
                // INT8 K/V saved through the Hadamard rotation (KV_ROT=1) never restores into a state
                // without it, nor the reverse
                f.state.kv_rot=true;
                ConversationKv rotated;
                check(conversation_kv_save(rotated,f.state,f.g,upto,index,err),"save rotated INT8");
                check(!conversation_kv_restore(a,f.state,f.g,upto,index,err),"unrotated image into a rotated state rejected");
                f.state.kv_rot=false;
                check(!conversation_kv_restore(rotated,f.state,f.g,upto,index,err),"rotated image into an unrotated state rejected");
                check(conversation_kv_restore(a,f.state,f.g,upto,index,err),"unrotated image still restores");
            }
            if (!a.k.empty()) {
                bad=a; bad.k.pop_back();
                check(!conversation_kv_restore(bad,f.state,f.g,upto,index,err),"reject malformed payload");
            }
        }
    }
    for (int fmt : {kKvF16,kKvInt8,kKvQ4}) for (int mode : {0,1}) for (int experts : {256,512})
        full_session(fmt,mode,experts);
    for (int experts : {256,512}) {
        full_session(3,0,experts);
        full_session(5,0,experts);
    }
    std::printf("conversation_snapshot_test: %d checks passed\n",checks);
}

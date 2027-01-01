#pragma once

#include "common.hpp"
#include "cpu_warm.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include <vector>

namespace basalt::core {

// the MoE tail (dec_moe.hpp): planned on CUDA0 from device residency tables, the peer card served from mapped rings
// by one persistent kernel per window, the CPU pool by the host loop (only its own entries).
struct DecMoe {
    int64_t rings = 0;                       ///< rings per window (one per layer)
    int32_t* res0 = nullptr;                 ///< CUDA0: [n_layers * n_expert] CUDA0 slot or -1 (host_res mirrored)
    int32_t* res1 = nullptr;                 ///< CUDA0: the same for the peer's slots
    std::vector<int32_t> shadow0, shadow1;   ///< what res0 / res1 hold
    CpuWarm* warm = nullptr;                 ///< the CPU tier's warm-up (null: off)
    basalt::kernels::DmPlan* plan = nullptr;
    unsigned int* ctr = nullptr;
    unsigned long long* slot_off = nullptr;  ///< CUDA0's per-slot offsets (null: slot * blob)
    int vram = -1;   // the VRAM share's kernels (dec_moe_vram's kind; -1 grouped)
    void* vscr = nullptr;                    ///< its gate/up rows
    void* xq_pub = nullptr;   // the side stream's q8_1 rows for the ring
    unsigned int* vsync = nullptr;           ///< its counters
    unsigned long long* wstat = nullptr;   // the per-layer wait counters (device), with --wait-stats
    unsigned long long* ptab0 = nullptr;   // [n_layers * n_expert] CUDA0 blob address or 0
    unsigned int* pub = nullptr;           // [rings][4] the FFN read's counts for the ring's block (HcFusedArgs::pub_ctr)
    unsigned int* cseen = nullptr;         // dec_moe_combine's cpu_seen
    uint32_t* h_cw = nullptr; uint32_t* m_cw = nullptr;   ///< mapped: the CPU pool's word per finished row (dec_moe_combine's cpu_words)
    unsigned long long* route_counts = nullptr;   // [8] what the opt-in routing changes did (route_report); null: none on
    // [rings + 1]: per layer the last adaptive round whose copies into its slots are in, then the round the window's
    // gate/up launches wait for (DmGlueArgs::landed)
    unsigned int* landed = nullptr;
    uint32_t* landed_pin = nullptr;        // pinned: the need copies' sources, a ring of kPinSlots
    int landed_i = 0;
    int64_t wstat_windows = 0, wstat_t = 0;
    // mapped: per ring header, FFN input and q8_1 rows; [0] the peer's ring, [16] its done ring, [32] its abort
    // record (kDmDiagWords); the peer's rows
    basalt::kernels::DmRing* h_ring = nullptr; basalt::kernels::DmRing* m_ring = nullptr;
    float* h_x = nullptr; float* m_x = nullptr;
    int32_t* h_wish = nullptr; int32_t* m_wish = nullptr;   ///< per ring kDmCap: route_swap's `wish`, of the rows with a route prior
    float* h_pw = nullptr; float* m_pw = nullptr;   ///< per ring kDmCap: the picks' weights, for the Q2_0 copies (null without them)
    uint8_t* h_xq = nullptr; uint8_t* m_xq = nullptr;
    uint8_t* h_xh = nullptr; uint8_t* m_xh = nullptr;   ///< the peers' f16 rows when they run the tensor-core experts (ptile)
    uint32_t* h_w = nullptr; uint32_t* m_w = nullptr;
    float* h_rows = nullptr; float* m_rows = nullptr;
    /// routed-expert LoRA (dec_moe.hpp DmXl; allocated by dm_xl_alloc when an expert adapter is registered): CUDA0's dy rows and
    /// scratch (device), the peer cards' and the CPU pool's dy rows (mapped; [kDmCap][n_embd] floats), the first peer's scratch (z, xh).
    float* xl_dy0 = nullptr;
    float* xl_zh0 = nullptr;
    float* xl_zhp = nullptr;
    float* h_xl_dy = nullptr;
    /// the slice heat counted in device memory of each computing card (DmXl::hdev; slot 0 CUDA0, then the first peer, then the further
    /// peers): copied to pinned memory every few windows and added to the pool's mapped counters (Verifier::xl_heat_tick)
    struct XlHeat {
        int dev = -1;
        uint32_t* d = nullptr;       ///< device [n]
        uint32_t* h = nullptr;       ///< pinned staging [n]
        cudaEvent_t ev = nullptr;
        size_t n = 0;
        bool pending = false;        ///< a copy is in flight (its event not seen yet)
        bool dirty = false;          ///< expert-adapter windows ran since the last copy
        int since = 0;               ///< windows since the last copy
    };
    std::vector<XlHeat> xl_heat;
    cudaStream_t xl_aux = nullptr;   ///< CUDA0's down-delta kernel of the hook runs here (--exp xl_fork, default on): forked and joined with the two events
    cudaEvent_t xl_ev_fork = nullptr, xl_ev_join = nullptr;
    uint32_t xl_flags = 0;           ///< DmXl::flags of every window (--exp xl_group / xl_heat / xl_ablate), read once
    bool tag = false;       ///< the combine polls the peer's rows (each dword not yet written holds the tag word)
    bool tags = false;      ///< the combine waits for the CPU pool's word itself: no wait launch (without --wait-stats)
    size_t rows_words = 0;
    bool tag_dirty = false; ///< a released window may have left written rows behind
    size_t x_stride = 0, xq_stride = 0, xh_stride = 0;      ///< per ring, floats / bytes / bytes
    // the peer card
    int pdev = -1;
    cudaStream_t ps = nullptr;
    unsigned long long* ptab = nullptr;      ///< [n_layers * n_expert] blob address or 0
    basalt::kernels::NativeExpertLayout* lay = nullptr;
    void* pscr = nullptr;
    unsigned int* parr = nullptr;
    int pblocks = 0;
    int8_t* rq = nullptr;   ///< the warm-up's predictor: every layer's router in int8, one scale per 32 values (rs)
    float* rs = nullptr;
    bool pq2 = false;   // a layer's gate/up is Q2_0: the peer kernel's Q2_0 build
    bool ptile = false; // every layer is NVFP4 on the tiles and every peer card runs them: the peers' rows are f16 and their kernel the tile build
    bool pexl = false;  // a layer is EXL3/STQ: the peers run the EXL3 product over float rows and its scratch
    bool peer_live = false;                  ///< a peer window was launched and not yet waited for
    // --exp peer_stamps=1 (st_log) or Verifier::stamp_windows: the peer window's stamps (DmPeerArgs::stamps_m, [2 * rings][8]) and their sums since the last
    // log line: [0] idle (the last ring's end to the doorbell), [1] the rows' fetch, [2] grouping, [3] the experts (to done)
    unsigned long long* h_st = nullptr; unsigned long long* m_st = nullptr;
    bool st_log = false;
    // --exp dm_numa=1: the buffers placed on a node (mapped_node): their lengths, 0 for a cudaHostAlloc'ed one
    size_t numa_ring = 0, numa_xq = 0, numa_w = 0, numa_rows = 0;
    double st_ns[4] = {};
    int64_t st_windows = 0, st_rings = 0, st_served = 0, st_tok = 0, st_peer = 0;
    /// a further peer card: its own residency, ring, doorbell and done word ([0], [16], [32] of h_w as the first's)
    /// and its own persistent window; the FFN input's q8_1 rows and the rows it writes are the first peer's.  With
    /// further peers the combine ends its row poll on the first peer's word 60, raised only by a release.
    struct XPeer {
        PeerExperts* peer = nullptr;
        int dev = -1;
        cudaStream_t ps = nullptr;
        int32_t* res = nullptr;                  ///< CUDA0: [n_layers * n_expert] its slot or -1
        std::vector<int32_t> shadow;             ///< what res holds
        unsigned long long* ptab = nullptr;      ///< its card: blob address or 0
        basalt::kernels::NativeExpertLayout* lay = nullptr;
        void* pscr = nullptr;
        unsigned int* parr = nullptr;
        float* xl_zh = nullptr;                  ///< routed-expert LoRA scratch of its card (dm_xl_alloc)
        int pblocks = 0;
        int8_t* rq = nullptr;
        float* rs = nullptr;
        basalt::kernels::DmRing* h_ring = nullptr; basalt::kernels::DmRing* m_ring = nullptr;
        uint32_t* h_w = nullptr; uint32_t* m_w = nullptr;
        bool live = false;
    };
    std::vector<XPeer> xp;
    // pinned staging of the residency uploads: the copies take their source from here, so the call does
    // not wait for the stream; a ring of slots, each reused only after the window's stream sync
    uint8_t* pin = nullptr;
    size_t pin_stride = 0;
    int pin_i = 0;
    static constexpr int kPinSlots = 8;
    std::vector<uint32_t> put_i;             ///< dm_sync: the peer entries that changed
};

}  // namespace basalt::core

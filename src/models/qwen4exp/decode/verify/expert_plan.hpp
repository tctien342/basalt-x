#pragma once

#include "common.hpp"
#include "cpu_warm.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "pcie_cost.hpp"
#include "cold_stage_policy.hpp"
#include <array>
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
    unsigned int* cseen = nullptr;         // the combine's last ring whose CPU word it saw (dec_moe_combine's cpu_seen)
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
    uint8_t* h_xq = nullptr; uint8_t* m_xq = nullptr;
    uint32_t* h_w = nullptr; uint32_t* m_w = nullptr;
    float* h_rows = nullptr; float* m_rows = nullptr;
    float* peer_device_rows = nullptr;   ///< optional peer-write arena on the verifier device
    bool tag = false;       ///< the combine polls the peer's rows (each dword not yet written holds the tag word)
    bool tags = false;      ///< the combine waits for the CPU pool's word itself: no wait launch (without --wait-stats)
    size_t rows_words = 0;
    bool tag_dirty = false; ///< a released window may have left written rows behind
    size_t x_stride = 0, xq_stride = 0;      ///< per ring, floats / bytes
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
    bool peer_live = false;                  ///< a peer window was launched and not yet waited for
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
        int pblocks = 0;
        int8_t* rq = nullptr;
        float* rs = nullptr;
        basalt::kernels::DmRing* h_ring = nullptr; basalt::kernels::DmRing* m_ring = nullptr;
        uint32_t* h_w = nullptr; uint32_t* m_w = nullptr;
        bool live = false;
    };
    std::vector<XPeer> xp;
    // the staged share (a card without peers): every expert's host-RAM address (device alias) or 0, its host copy and
    // the source's places it was read at, the staged count per count of distinct CPU misses, the copy's own stream
    unsigned long long* stage_src = nullptr;
    unsigned long long* stage_host = nullptr;
    uint64_t stage_gen = 0;
    int32_t* stage_k = nullptr;
    cudaStream_t st_s = nullptr;
    cudaEvent_t st_fork = nullptr, st_join = nullptr;
    int64_t stage_stride = 0;
    int stage_blocks = 0;
    bool stage_tune = false;
    int stage_cap = 0, stage_rows = 0;
    uint64_t stage_reference_bytes = 0, stage_last_placement = 0;
    uint64_t stage_placement_changes = 0, stage_shape_resets = 0;
    std::array<uint64_t, (size_t) PcieBudget::count> stage_decisions{};
    double stage_bandwidth = 0.0;
    unsigned long long* h_stage_timing = nullptr;
    unsigned long long* m_stage_timing = nullptr;
    std::vector<double> stage_cpu_us;
    std::vector<PcieLayerCost> stage_cost;
    std::vector<int> stage_misses, stage_seen;
    std::vector<int32_t> stage_table, stage_next;
    struct ColdShape {
        int layer = -1, misses = 0;
        uint64_t key = 0, placement = 0, used = 0;
        ColdStageMix mix{};
        ColdStageCost cost{};
        ColdStageTrial trial{};
        bool sampled = false;
        std::vector<ColdStageEvidence> evidence;
        uint64_t next_probe_tick = 0;
        double shadow_local_ref = 0;
    };
    std::array<ColdShape, 16> cold_shapes{};
    std::vector<ColdStageMix> cold_mix;
    std::vector<ColdStageCost> cold_cost;
    ColdShape* cold_shape = nullptr;
    uint64_t cold_tick = 0;
    bool cold_freeze = false;
    double cold_cap = 0, cold_join = 0;
    int cold_rejected = 0;
    uint64_t cold_valid_windows = 0, cold_nominations = 0, cold_comparable = 0, cold_starts = 0, cold_first_poll = 0;
    uint64_t cold_dual_layers = 0, cold_dual_main_bytes = 0, cold_dual_peer_bytes = 0;
    uint64_t cold_total_main_bytes = 0, cold_total_peer_bytes = 0, cold_total_misses = 0;
    double cold_dual_join_us = 0;
    struct ColdDecisionSample {
        uint64_t tick, shape;
        double incumbent_us, swap_us, proposal_us, gap_ms;
        double measured_layer_us, ref_layer_us, measured_window_us, ref_window_us, ref_gap_ms;
        int layer, misses, decision, main, peer;
        unsigned before, after, cooldown;
        bool early_ack, service;
        int reason;
        bool requested, realized, comparable;
    };
    bool cold_trace_decision = false;
    int cold_candidate_layer = -1;
    struct ColdEvidenceSample {
        uint64_t tick, shape, generation;
        int misses, eligible, rows, baseline, proposed_main, proposed_peer;
        unsigned retained, votes;
    };
    std::vector<ColdEvidenceSample> cold_evidence_samples;
    struct ColdLayerSample {
        uint64_t epoch, route_hash, work_hash, main_bytes, peer_bytes;
        double main_us, peer_us, join_us, overlap_lb_us, span_ub_us, model_gain_us;
        int rows, misses;
    };
    int cold_measure_layer = -1;
    int cold_probe_min_groups = 1;
    uint64_t cold_probe_layer_mask = 0; // immutable after resource setup (captured eligibility)
    bool cold_probe_scope_capture = false; // diagnostic: skip peer route scan on excluded layers
    bool cold_probe_layer_selected(int64_t layer) const {
        return layer >= 0 && layer < 48 && ((cold_probe_layer_mask >> layer) & 1u);
    }
    uint64_t cold_path_mask = 0; // diagnostic timing selection
    bool cold_path_hold_peer = false; // mode 4: mask the assignment bit, keep resources and graph
    uint64_t cold_path_candidate_layers = 0;
    struct ColdPathSample {
        uint64_t epoch, work, main_bytes, peer_bytes;
        int layer, rows;
        double join_us, cpu_us, after_publish_us;
    };
    struct ColdPathWindow {
        uint64_t epoch, work, bytes, misses;
        double wall_us, tail_us;
    };
    std::vector<ColdPathSample> cold_path_samples;
    std::vector<ColdPathWindow> cold_path_windows;
    std::array<double, 48> cold_after_publish_us{};
    double cold_path_wall_us = 0, cold_path_tail_us = 0;
    size_t cold_path_dropped = 0;
    std::vector<ColdLayerSample> cold_layer_samples;
    std::array<ColdDecisionSample, 48> cold_trace{};
    size_t cold_trace_size = 0;
    size_t cold_trace_dropped = 0;
    uint32_t cold_window = 0;
    unsigned long long *cold_peer_lookup = nullptr, *cold_peer_src = nullptr, *cold_peer_timing = nullptr;
    uint32_t* cold_peer_bytes = nullptr;
    uint8_t* cold_peer_buf = nullptr;
    size_t cold_peer_capacity = 0;
    float* cold_fp32_rows = nullptr;      // direct peer-write, compact one row per batch token
    void* cold_audit_result = nullptr;    // primary snapshot of peer output at the join
    int cold_audit_layer = -1;
    bool cold_audited = false;
    std::vector<unsigned long long> cold_aliases;
    int cold_mode = 0;
    int stage_min = 0;   // the fewest distinct CPU misses a layer stages a share of
    // pinned staging of the residency uploads: the copies take their source from here, so the call does
    // not wait for the stream; a ring of slots, each reused only after the window's stream sync
    uint8_t* pin = nullptr;
    size_t pin_stride = 0;
    int pin_i = 0;
    static constexpr int kPinSlots = 8;
    std::vector<uint32_t> put_i;             ///< dm_sync: the peer entries that changed
};

}  // namespace basalt::core

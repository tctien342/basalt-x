// include/basalt/models/qwen4exp/kernels/tp_sum.hpp - the cross-card sum of tensor parallelism: after a mixer out-projection or a MoE
// combine each of the two cards holds a partial [rows][width] fp32 result, and both need `own + peer` (bit-identical on both).
//
// Decode (rows <= 8, inside a captured graph): `tp_sum_rows` stores the card's partial through P2P into the peer's receive buffer,
// releases a per-block flag in the peer's memory, spins on its own flag and adds.  `tp_sum_epoch` runs once at the start of every
// graph replay.  Every reduction of a replay has a sequence number (epoch * per + idx), which picks one of two receive buffers (the
// peer may be one reduction ahead) and is the value the flags carry.  Both cards must replay equally often and make the same calls
// in the same order.  A peer that never arrives is given up on after 200 ms (`err` = the sequence number, the output is not written);
// after an error the pair must be freed and initialized again.
//
// Prefill (a chunk of up to thousands of rows, eager streams, bf16 wire): the same sum through the copy engines, so it overlaps a
// GEMM without taking SMs.  `tp_sum_chunk_send` packs the partial to bf16 and copies it in S sub-chunks to the peer, `tp_sum_chunk_add`
// writes out = bf16(own) + bf16(peer) once the sub-chunk has arrived.  The host must queue the send of BOTH cards before the add of
// either (the add waits on the peer's event of this call), and call chunk n of both cards before chunk n + 1 of either.
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <string>

namespace basalt::kernels {

constexpr int kTpSumMaxBlocks = 64;   ///< flags per card: the most blocks one decode sum may use
constexpr int kTpSumMaxSub = 8;       ///< the most sub-chunks of a prefill sum

enum class TpSumWire : int { F32 = 0, BF16 = 1 };   ///< decode wire: BF16 rounds both cards' partials, so both still get identical bits

/// One card's end of the pair.  POD: passed by value to the kernels; the prefill members are host-side handles.
struct TpSumSide {
    int dev = -1, peer_dev = -1;
    TpSumWire wire = TpSumWire::F32;
    int max_rows = 0, width = 0;                 ///< decode capacity: rows <= max_rows, width <= width (n = rows * width, n % 4 == 0)
    void* recv[2] = {nullptr, nullptr};          ///< this card's receive buffers (by sequence parity), own VRAM
    void* peer_recv[2] = {nullptr, nullptr};     ///< the peer's, P2P pointers
    unsigned* flag = nullptr;                    ///< [kTpSumMaxBlocks] set by the peer
    unsigned* peer_flag = nullptr;               ///< the peer's, set by this card
    unsigned* epoch = nullptr;                   ///< device counter, +1 per graph replay
    unsigned* err = nullptr;                     ///< device: 0, or the sequence number of the sum that timed out
    // prefill (max_chunk_rows == 0: none)
    int max_chunk_rows = 0;
    void* chunk_wire = nullptr;                  ///< this card's bf16 pack [max_chunk_rows][width]
    void* chunk_rx = nullptr;                    ///< the peer's pack lands here
    void* peer_chunk_rx = nullptr;               ///< the peer's, P2P pointer
    cudaStream_t copy = nullptr;                 ///< pack + peer copies
    cudaEvent_t ready = nullptr;                 ///< the partial is complete (recorded on the caller's stream)
    cudaEvent_t sent[kTpSumMaxSub] = {};         ///< sub-chunk k is packed and in the peer's buffer (recorded on `copy`)
    cudaEvent_t done = nullptr;                  ///< the adds are through with `chunk_rx` and `chunk_wire` (recorded on the add stream)
    cudaEvent_t peer_sent[kTpSumMaxSub] = {};    ///< the peer's `sent` and `done`: events of the other device, waited on across devices
    cudaEvent_t peer_done = nullptr;
};

/// Enables peer access both ways (an already enabled one is fine), allocates and zeroes both ends.  `max_chunk_rows` > 0 also
/// sets up the prefill path.  False with `err` filled (no P2P, out of memory, ...), and nothing left allocated.
bool tp_sum_init(TpSumSide& a, TpSumSide& b, int dev_a, int dev_b, int max_rows, int width, TpSumWire wire, int max_chunk_rows,
                 std::string& err);
/// Frees both ends.  The caller has synchronized the streams that use them.
void tp_sum_free(TpSumSide& a, TpSumSide& b);

/// Graph-capturable.  First launch of every replay.
void tp_sum_epoch(const TpSumSide& s, cudaStream_t stream);
/// out = partial + the peer's partial, both [rows][width] fp32 (out == partial is fine).  This is sum `idx` of `per` in the replay;
/// `blocks` <= kTpSumMaxBlocks.  Graph-capturable.  Throws std::invalid_argument on a size that does not fit.
void tp_sum_rows(const TpSumSide& s, const float* partial, float* out, int rows, int width, int idx, int per, int blocks,
                 cudaStream_t stream);
/// 0 = no sum has timed out.  Reads device memory: synchronize the stream first.
unsigned tp_sum_error(const TpSumSide& s);

/// Prefill phase 1 on one card: `stream` holds the producer of `partial` [rows][width] fp32; its work so far is waited for on the copy
/// stream, which packs and sends `sub` sub-chunks (rows / sub rows each, the last one shorter).
void tp_sum_chunk_send(TpSumSide& s, const float* partial, int rows, int width, int sub, cudaStream_t stream);
/// Prefill phase 2 on one card, after the send of BOTH cards: on `stream`, out = bf16(own) + bf16(peer) per sub-chunk as it arrives
/// (out == the partial is fine).  `stream` may be a side stream that overlaps the compute; `done` marks its end.
void tp_sum_chunk_add(TpSumSide& s, float* out, int rows, int width, int sub, cudaStream_t stream);

}   // namespace basalt::kernels

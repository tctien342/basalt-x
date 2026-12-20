// src/models/qwen4exp/kernels/lora_arena_internal.hpp - what lora.cu (the adapters' tables) takes from lora_arena.cu (the arena's granules).
// Private to the kernels folder; the arena's public API is include/basalt/models/qwen4exp/arena.hpp and kernels/lora.hpp.
#pragma once

#include <cstdint>
#include <string>

namespace basalt::kernels::arena_detail {

bool on(int dev);                    ///< the arena of `dev` is carved
uint64_t free_bytes(int dev);        ///< its free granules, in bytes
/// Takes one free granule and maps it at `va` (readable/writable by `dev`, the current device): its handle in `h`; false when none is free or
/// the map fails (nothing taken).
bool take_map(int dev, uint8_t* va, unsigned long long& h);
/// A pooled granule `h`, already unmapped by the caller, goes back on the free list.
void give(int dev, unsigned long long h);
/// A piece of `bytes` the start mapped outside the arena was freed: its pages become granules of the arena again (the device is current).
void regrow(int dev, uint64_t bytes);
/// Holds the arena of `dev`: `held` bytes of pinned tables are already mapped and count in it; `want` is the size asked.  Total bytes (0 on failure).
uint64_t carve(int dev, uint64_t held, uint64_t want, std::string& err);

}  // namespace basalt::kernels::arena_detail

# Qwen4Exp prefill

`qsa.cpp` stages the streamed prefix via `kv_stage_from_host` before `kv_append` updates the host mirror, resident GPU slots and prefill staging. `kernels_body.inc` uses the optional FP16 host table only for host writes; the staging pool remains in logical order. Shared FP16 split selects first, copies only the selected historical pages into a compact stage, and appends the chunk to fixed stage slots and the authoritative host lease. The stage uses dead score scratch for its lookup table; oversized page unions retry as smaller whole-query tiles.

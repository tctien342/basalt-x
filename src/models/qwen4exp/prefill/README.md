# Qwen4Exp prefill

`qsa.cpp` stages the streamed prefix via `kv_stage_from_host` before `kv_append` updates the host mirror, resident GPU slots and prefill staging. `kernels_body.inc` uses the optional FP16 host table only for host writes; the staging pool remains in logical order.

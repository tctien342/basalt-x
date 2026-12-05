# Qwen4Exp CUDA kernels

`kv_stream.cu` resolves sparse QSA page selections, then stages misses from pinned host memory. `kv_stream_resolve_seg` runs one map per segment and copies FP16 or INT8 pages using the same byte layouts as solo resolve. It depends on the slot descriptors in `basalt/models/qwen4exp/kernels` and mutates GPU staging slots and residency counters; resident slots are skipped.

Shared split prefill marks the selected historical-page union, compacts it and stages from the resident cache or the FP16 host lease. It leaves selector IDs and the resident map unchanged. FP16 miss copies and plain/fused appends use the optional `KvHostPools::host_pages` table at the host boundary only. GPU slot residency stays logical, and ring transfers stay identity-only.

`lora.cu` applies LoRA head (lm_head) adapters unmerged, per verify row: one mapped u32 mask per row selects the adapters, so a captured window serves any mix of adapters and leaves rows without one bit-identical. Its tables are uploaded once on the head's device (`lora_head_replicate`). Layer adapter kinds are listed but not run in this build.

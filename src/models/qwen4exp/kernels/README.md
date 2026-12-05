# Qwen4Exp CUDA kernels

`kv_stream.cu` resolves sparse QSA page selections, then stages misses from pinned host memory. `kv_stream_resolve_seg` runs one map per segment and copies FP16 or INT8 pages using the same byte layouts as solo resolve. It depends on the slot descriptors in `basalt/models/qwen4exp/kernels` and mutates GPU staging slots and residency counters; resident slots are skipped.

Shared split prefill marks the selected historical-page union, compacts it and stages from the resident cache or the FP16 host lease. It leaves selector IDs and the resident map unchanged. FP16 miss copies and plain/fused appends use the optional `KvHostPools::host_pages` table at the host boundary only. GPU slot residency stays logical, and ring transfers stay identity-only.

`lora.cu` applies LoRA adapters unmerged: `lora_apply(kind, layer, x, ...)` adds each row's adapters of one module (y += scale B A x) after its projection. One mapped u32 mask per row (a verify window) or one uniform mask (a prefill chunk) selects the adapters, so a captured window serves any mix and leaves rows without one bit-identical. Inputs are FP32, FP16 (prefill) or silu(gate)*up (the shared expert's down). The head is the module (0, -1). Tables are uploaded once per device: the head's (`lora_head_replicate`) and each stage's layers (`lora_layer_replicate`). in_proj_a/b are refused by the file parser.

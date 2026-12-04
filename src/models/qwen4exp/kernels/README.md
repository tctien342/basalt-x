# Qwen4Exp CUDA kernels

`kv_stream.cu` resolves sparse QSA page selections, then stages misses from pinned host memory. `kv_stream_resolve_seg` runs one map per segment and copies FP16 or INT8 pages using the same byte layouts as solo resolve. It depends on the slot descriptors in `basalt/models/qwen4exp/kernels` and mutates GPU staging slots and residency counters; resident slots are skipped.

FP16 miss copies and plain/fused appends use the optional `KvHostPools::host_pages` table at the host boundary only. GPU slot residency stays logical, and ring transfers stay identity-only.

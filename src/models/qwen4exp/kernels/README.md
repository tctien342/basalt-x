# Qwen4Exp CUDA kernels

`kv_stream.cu` resolves sparse QSA page selections, then stages misses from pinned host memory. `kv_stream_resolve_seg` runs one map per segment and copies FP16 or INT8 pages using the same byte layouts as solo resolve. It depends on the slot descriptors in `basalt/models/qwen4exp/kernels` and mutates GPU staging slots and residency counters; resident slots are skipped.

# Qwen4Exp GPU kernel tests

`kv_stream_parity` constructs synthetic host and device KV pools, resolves sparse selections, checks bytes in GPU staging and verifies attention against resident and solo references. The segmented cases cover Flash-Next INT8 and Qwen4-35B-A3B FP16. Running it uses CUDA and allocates VRAM and pinned RAM, but reads no model.

A focused FP16 case checks cross-page writes and solo/segmented miss copies against identity backing, as well as prefill staging in logical order.

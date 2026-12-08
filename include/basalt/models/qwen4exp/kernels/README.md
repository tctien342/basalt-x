# Qwen4Exp kernel interfaces

`kv_stream.hpp` describes the private GPU residency map and the pinned host K/V view. Its optional device-side FP16 host page table translates logical blocks only for host reads and writes; null means identity.

`qsa.hpp`'s `QsaIndexerBuffers`, `QsaSegSlot`, `QsaDecKvPost` and `QsaCommitLayer` carry the indexer's `dead` and `pooled` keys as `uint16_t*` (fp16 bits); `tail` stays `float*`. `idx_key4` widens four stored keys on the device.

`cvec.hpp`'s ucen projection (`bo -= 1.5 B (B^T bo)`, per request, one flag byte per row) takes its layer range and width from the artifact upload: Qwen4 8..33 x 2048, Flash-Next every layer x 2560 (the artifact has one row set per model layer, else the 26 Qwen4 rows). On Flash-Next the same table also projects the text token-embedding rows (before the stream broadcast; decode `record_inputs.cpp`, prefill `inputs.cpp`, never the picture rows) and the PLE value rows (layer 1's basis, before the gate and norm, which are not linear in it; decode `record_inputs.cpp`/`record_layer.cpp`, prefill `ple.cpp`/`multi.cpp`). The token-by-token PLE block refuses a ucen request. MTP and block-drafter embeddings are not projected. Where the artifact does not cover layer 0 or 1 those calls do nothing.

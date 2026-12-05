# Qwen4Exp kernel interfaces

`kv_stream.hpp` describes the private GPU residency map and the pinned host K/V view. Its optional device-side FP16 host page table translates logical blocks only for host reads and writes; null means identity.

`qsa.hpp`'s `QsaIndexerBuffers`, `QsaSegSlot`, `QsaDecKvPost` and `QsaCommitLayer` carry the indexer's `dead` and `pooled` keys as `uint16_t*` (fp16 bits); `tail` stays `float*`. `idx_key4` widens four stored keys on the device.

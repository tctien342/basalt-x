# Qwen4Exp kernel interfaces

`kv_stream.hpp` describes the private GPU residency map and the pinned host K/V view. Its optional device-side FP16 host page table translates logical blocks only for host reads and writes; null means identity.

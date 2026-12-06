# Qwen4Exp decode state

`session.hpp` declares slot state. `shared_kv_pages.hpp` tracks exclusive host page leases; the caller must fence CUDA use before freeing pages.

`expert_ff_slice.hpp` (host only) cuts a routed expert's NVFP4 blob into its two ff halves, a blob of width ff / 2 with the same tail, for the decode tiles at ff 256 when two cards split a layer's experts.

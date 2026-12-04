# Qwen4Exp decode state

`session.hpp` declares slot state. `shared_kv_pages.hpp` tracks exclusive host page leases; the caller must fence CUDA use before freeing pages.

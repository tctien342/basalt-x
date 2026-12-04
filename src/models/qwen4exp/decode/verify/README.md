# Qwen4Exp verifier and window capture

`batch_sessions.cpp` binds per-slot QSA state; `record_qsa.cpp` records segmented append, sparse selection, residency fill, and attention. It depends on native QSA kernels and uses one KV format per attention launch. For streamed FP16, append writes the authoritative host copy and any hot GPU page before resolve/attention. Session state and residency maps remain slot-owned.

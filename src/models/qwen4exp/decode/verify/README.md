# Qwen4Exp verifier and window capture

`batch_sessions.cpp` binds per-slot QSA state; `record_qsa.cpp` records segmented append, sparse selection, residency fill, and attention. It depends on native QSA kernels and uses one KV format per attention launch. For streamed FP16, append writes the authoritative host copy and any hot GPU page before resolve/attention. Session state and residency maps remain slot-owned.

LoRA head adapters: on the head's stage, each window row carries its slot's adapter mask (`lora_rows_h_`, mapped), and `record_head` adds the rows' head deltas after the head and before the recorded pick. A row with a head adapter takes the exact head: `head_keep()` is 0 for it, and the q6k value-screened head is skipped when head adapters are loaded. `head_exact_again()` reapplies the delta.

# Qwen4Exp conversation snapshots

`conversation_snapshot.cpp` saves and restores logical FP16 K/V from slot-owned or leased host pages. Callers fence GPU work and retain the lease until transfer completes.

A QSA layer's saved pooled rows and the running state's spare key (`dead`) are fp16 bits (two bytes per element, the raw tail stays f32). Stored conversation files carry `kConversationFormat` 3 (`include/basalt/core/conversation_store.hpp`); a format-2 file, whose pooled keys are f32, fails the header check and is dropped, never read.

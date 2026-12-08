# Qwen4Exp conversation snapshots

`conversation_snapshot.cpp` saves and restores logical FP16 or INT8 K/V from slot-owned or leased host pages. A leased (mapped) INT8 state moves four arrays through the lease table: K and V codes and their scales, each with its own head and live-tail byte measure. Callers fence GPU work and retain the lease until transfer completes.

A QSA layer's saved pooled rows and the running state's spare key (`dead`) are fp16 bits (two bytes per element, the raw tail stays f32). Stored conversation files carry `kConversationFormat` 3 (`include/basalt/core/conversation_store.hpp`); a format-2 file, whose pooled keys are f32, fails the header check and is dropped, never read.

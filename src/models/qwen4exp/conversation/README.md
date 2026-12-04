# Qwen4Exp conversation snapshots

`conversation_snapshot.cpp` saves and restores logical FP16 K/V from slot-owned or leased host pages. Callers fence GPU work and retain the lease until transfer completes.

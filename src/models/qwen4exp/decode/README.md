# Qwen4Exp decode state implementation

`session.cpp` initializes slot-owned CUDA tables; `layer.cpp` binds borrowed FP16 host planes. The primary slot owns the lease. Later split stages have independent device tables with the same IDs; all must publish before any stage can consume a new extent. Slot teardown never frees the common backing. The CPU lease charges the full logical extent; physical page refs and provisional remap pins are counted separately. Extents cannot change while a pin is pending, and a pin is consumed only after publication or released after a proven rollback. The allocator alone does not enable shared-prefix restores.

A QSA state's `idx_pooled` and `idx_dead` are fp16 bits: `qsa_state_bytes`/`qsa_state_init` size a pooled row at `idx_dim * 2` bytes (arena pages, copies and zeroing included), while `idx_tail` stays f32. The overlapped-window snapshot (`verify/pipeline.cpp`) copies a pooled row as `idx_dim / 2` words.

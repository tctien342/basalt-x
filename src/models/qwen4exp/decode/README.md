# Qwen4Exp decode state implementation

`session.cpp` initializes slot-owned CUDA tables; `layer.cpp` binds borrowed FP16 host planes. The primary slot owns the lease. Later split stages have independent device tables with the same IDs; all must publish before any stage can consume a new extent. Slot teardown never frees the common backing.

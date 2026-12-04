# Qwen4Exp decode state implementation

`session.cpp` initializes slot-owned CUDA tables; `layer.cpp` binds borrowed FP16 host planes. Slot teardown never frees the common backing.

# Qwen4Exp decode state implementation

`session.cpp` initializes slot-owned CUDA tables; `layer.cpp` binds borrowed FP16 host planes. The session's page table must fit the shared allocator. Slot teardown never frees the common backing.

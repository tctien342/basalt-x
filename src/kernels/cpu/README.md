# CPU kernels and the expert pool

Computes the experts no GPU holds: gate and up rows, SwiGLU, the re-quantized intermediate, down rows, several tokens at once.

- `pool.cpp` (threads, batches, tasks), `pool_native.cpp` (one task of an expert), `pool_groups.cpp` (the pool split by L3 groups or NUMA nodes, reading ahead into the caches). Interface and ownership: `include/basalt/kernels/cpu/pool.hpp`. One batch at a time; decode uses the `start_/finish_split_multi_native` pair.
- A batch split by groups cuts an expert into `kTasksPerThreadAvx2` tasks a thread over the whole batch.
- `announce_rows`: each finished row sets a word (see `src/models/qwen4exp/decode/README.md`).
- `native_expert.cpp` picks the row kernel by the blob's format and the CPU; `<format>_<isa>.cpp` with `<format>_<isa>_rows.inc` hold them.
- Sums: every kernel sums the codes' products exactly in integers. A token's result never depends on the other tokens of the batch, on the cut of the rows or on the thread.

Tests: `tests/kernels/cpu/` (`nvfp4_cpu_rows_test`, `pool_native_test`, `pool_stress`).

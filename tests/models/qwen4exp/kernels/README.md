# Qwen4Exp GPU kernel tests

`kv_stream_parity` constructs synthetic host and device KV pools, resolves sparse selections, checks bytes in GPU staging and verifies attention against resident and solo references. The segmented cases cover Flash-Next INT8 and Qwen4-35B-A3B FP16. Running it uses CUDA and allocates VRAM and pinned RAM, but reads no model.

A focused FP16 case checks cross-page writes and solo/segmented miss copies against identity backing, as well as prefill staging in logical order.

`idx_f16_overlap` selects the top 512 blocks of random indexer-shaped data (or keys from `--keys FILE`) with f32 keys on the host and with fp16 keys through `qsa_block_scores`, at 128K, 256K and 512K cells, and prints the overlap per size. With `--selftest` (the ctest entry) it runs one small size and fails only if the kernel's fp16 scores disagree with the host's. The QSA parity tests hold the indexer's keys as fp16 bits: the reference rounds its pooled keys the same way (bit-exact where the arithmetic is, half an fp16 ulp plus 1e-6 of the rope terms for the rotated pooled rows of `qsa_parity`).

`dense_tc_parity` checks `dense_tc` against `native_mmvq` and its column contract on random blocks (no model, GPU). `--bench` times the projections as L2-cold graphs; `--bench-pf` times a layer of [L2 prefetch of MB of its weights, idle, a 6 MB read, GDN pair or QSA q projection at T = 1..8] for MB 0..28 and prints the saving against no prefetch (`--pf-idle US` sets the idle, default 90); `--pf-ncu MB T` runs one cold layer eagerly so ncu can read the projection's L2 hit rate. Both skip the parity checks.

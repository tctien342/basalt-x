# Qwen4Exp GPU kernel tests

`kv_stream_parity` constructs synthetic host and device KV pools, resolves sparse selections, checks bytes in GPU staging and verifies attention against resident and solo references. The segmented cases cover Flash-Next INT8 and Qwen4-35B-A3B FP16. Running it uses CUDA and allocates VRAM and pinned RAM, but reads no model.

A focused FP16 case checks cross-page writes and solo/segmented miss copies against identity backing, as well as prefill staging in logical order.

`idx_f16_overlap` selects the top 512 blocks of random indexer-shaped data (or keys from `--keys FILE`) with f32 keys on the host and with fp16 keys through `qsa_block_scores`, at 128K, 256K and 512K cells, and prints the overlap per size. With `--selftest` (the ctest entry) it runs one small size and fails only if the kernel's fp16 scores disagree with the host's. The QSA parity tests hold the indexer's keys as fp16 bits: the reference rounds its pooled keys the same way (bit-exact where the arithmetic is, half an fp16 ulp plus 1e-6 of the rope terms for the rotated pooled rows of `qsa_parity`).

`expert_ff_slice_parity` runs the routed-expert decode tiles at ff 512 on synthetic NVFP4 experts and at ff 256 on each expert's two halves (`decode/expert_ff_slice.hpp`), for 1 to 128 token rows, and checks that the halves' partial outputs add up to the whole expert's (relative to max |full| < 1e-3) and that each half's SwiGLU output is bitwise the whole's rows; one card, exits 77 without a GPU. `../expert_ff_slice_test.cpp` checks the slicer alone on the host (no CUDA).

`tp_sum_parity` (needs two GPUs with P2P, exit 77 otherwise; `tp_sum_parity [DEV_A DEV_B]`) checks `tp_sum.hpp` bitwise: decode sums (1-8 rows, fp32 and bf16 wire, 4 and 8 blocks) in a captured graph of 32 chained sums replayed 1000 times on both cards at once against the host's same-order arithmetic, the 200 ms timeout with the peer absent, and prefill chunks (1024, 4096 and 1000 rows, 1, 8 and 3 sub-chunks, also in place) through the copy engines. One `RESULT` line per case with microseconds per decode sum or milliseconds per chunk.

# MTP draft layer (`MtpDrafter`)

The model's one multi-token-prediction layer on the GPU: it turns a verify window's final residual rows into draft tokens
(`draft`, `draft_seq`) and keeps its own K/V cache of every prompt cell (`prefill`, `catch_up`, `defer_rows`). Public API:
`include/basalt/models/qwen4exp/decode/mtp.hpp`. Built into `model_qwen4exp`; loaded from `load/sessions.cpp`.

## Structure

| File | Content |
|---|---|
| `load.cpp`, `tensors.cpp` | `load`: weights, K/V state, scratch buffers (one `Bump` arena); tensor lookup, `plan_bytes` |
| `head.cpp`, `context.cpp` | `bind` (main model's embedding / head, row relay), the draft head and its vocabulary subset |
| `forward.cpp` | `record_forward(T, step_row0)`: the layer for T rows. `step_row0 < 0` is the K/V-only layer (prompt cells), `>= 0` the full layer (one row, draft) |
| `graphs.cpp` | CUDA graph capture: prompt graphs (`prefill_dev_exec_[T]`), round graphs, chain steps |
| `prefill.cpp` | `prefill` / `prefill_cur`: a prompt's rows into the K/V cache |
| `draft.cpp`, `conditional.cpp`, `branches.cpp` | rounds and the chain, conditional-node graphs, second-stream branches |
| `stores.cpp`, `batching.cpp` | one K/V store per batch slot; `draft_seq`, `catch_up`, `defer_rows` per sequence |

## Prompt batches (`prefill`, `catch_up`)

`prefill_cur` (via `prefill_batches`) writes the K/V of the cells `[cell0, cell0 + n)` in full batches of `kMtpCatchRows`
(64, `mtp.hpp`) rows while that many remain, and the rest in batches of `min(8, remaining)` (`kVerifySegMaxT`, the old size):
one graph launch per batch, so only the shapes T = 1..8 and 64 are ever captured (lazily, on first use). n = 300 is
64,64,64,64,8,8,8,8,8,4; a 4096-token chunk is 64 launches (it was 512 with 8-row batches). Every batch starts at a multiple
of 8 and a full one at a multiple of 64, so none straddles the end of a 256-row relay block. Draft rounds and the chain are
unchanged: the full layer still runs one row, a round's catch-up at most `max_t` rows.

- The K/V-only layer is row-independent: every kernel on its path gives a row the same bits whatever the batch's row count
  (`native_mmvq` tiles its columns by 8 inside, `fused_gr_read_multi` / `hc8_gr_read_multi` tile by 8 tokens, the quantize,
  RMS norm, embedding gather, broadcast add and `qsa_dec_kv_post` work per row). A cell written by a 64-row graph is
  therefore byte-identical to the one an 8-row graph writes.
- The buffers that path touches (`tok_`, `step_`, `pos_`, `Rin_`, `R_`, `emb_`, `en_`, `e2_`, `hn_`, `h2_`, `mixed_`, `inj_`,
  `lo_`, `rs_`, `xn_`, `xq_`, `kcur_`, `vcur_`) hold `max(max_t, kMtpCatchRows)` rows; `load()` logs what that adds once.
  The rest (query, attention, MoE, head) stay at `max_t` rows.
- A cell below `first_needed` (the attention window can never reach it again) is skipped per batch, so a windowed
  main-sequence prompt may write up to 63 more such cells than with 8-row batches. They are never read.

## Row memory (`R_rows`)

`prefill` / `catch_up` read the residual rows (`hc * n_embd` floats each) from the drafter's GPU, another GPU (a layer
split's last stage; blocks of `kRelayRows` come over into `relay_`), or portable pinned host memory
(`cudaHostAllocPortable`). Both copies use `cudaMemcpyDefault`, so the runtime tells them apart; pageable host memory is not
supported (an async copy from it is not ordered with the stream). The rows must stay valid until the call returns (it
synchronizes the stream at the end).

## Test

`tests/models/qwen4exp/mtp_plan_bytes_test.cpp` (CPU): the load's byte plan. There is no GPU test of the prompt batches yet:
the drafter is built only through the whole engine load (shape and rope globals, `Loader` / `LoadPlan`, `WeightTable`,
`NativeHead`, `session_init`, `bind`), which a standalone test cannot reproduce in a few hundred lines.

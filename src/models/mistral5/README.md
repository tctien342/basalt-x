# src/models/mistral5 - Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview)

Purpose: the model adapter, loader and session of Mistral 5 Nano: 72 sublayers (32 gated DeltaProduct, 8 sparse MQA attention
with an FP8 indexer, 28 MoE with 512 latent experts, 4 dense MLP) on a wide residual of three streams, an MTP block, and an
embedded Pixtral encoder. One card holds the dense weights, the caches and the expert copies the tier keeps; the experts
all live in RAM (core::ExpertTier), a second card (`--gpu-mode peer`) holds more copies.

## Structure

| file | what |
| --- | --- |
| `adapter.cpp`, `meta.hpp` | registration, metadata checks, tokenizer/tool/reply forms, `--kv`, `--spec` default |
| `pack.cpp/.hpp` | the .basalt pack: geometry (`Geometry::blocks`: a mixer with its shortcut MoE, or a dense MLP), tensor table |
| `model.cpp/.hpp` | `Mistral5Model`: weights, the context sized from what they leave, the expert tier |
| `session*.cpp`, `session_internal.hpp` | `Session`: caches, DeltaProduct states, the forward (`session_forward.cpp`), decode windows, MTP, prompt chunks |
| `prompt.cpp/.hpp` | the prompt path: chunks of up to 16,384 rows on the tensor cores, experts staged from RAM |
| `session_state.cpp` | checkpoints (`running_*`), parked cells (`*_cells`) and EMB, below |
| `state_layout.hpp`, `embed_pool.hpp` | the sizes of those and EMB's host arithmetic, pure (CPU-tested by `state_test.cpp`) |
| `experts.cpp/.hpp`, `vision.*`, `kernels/` | the experts' tier hand-off, the picture encoder, the CUDA kernels |

Dependencies: `core::ExpertTier`, `core::ElasticArray` (elastic KV), `model::ModelSession` (include/basalt/model/adapter.hpp).
Entry points: `make_adapter()` (adapter.cpp), `make_session()` (session.cpp). The model serves ONE session today (solo, no batch
slots); the session code is written per `Session` (no model-global conversation state) so a session per slot carries over.

## The conversation as the engine keeps it (session_state.cpp)

**Running state (a checkpoint, `running_bytes/running_state/running_restored`).** At position `pos` what cannot be rewound is
the kept DeltaProduct state `gs_` (32 layers x 24 heads x 64 x 128 fp32, 24 MiB), the convolution histories `gconv_` (3 taps x
16,896 columns x 32 layers, 6.2 MiB) and `h_last_` (12 KiB: the final state of row `mtp_next_ - 1`, the MTP block's next
input), plus the host head of 16 bytes: `{mtp_next_, has_mtp}`. A checkpoint is 30.2 MiB. A save settles the session to `pos`
first (`settle`: the last window's kept rows into `gs_`/`gconv_`, the MTP's rows up to it); it refuses at 0 and while a failed
read left the state unknown (`stale_`). A restore resets `win_pos_ = pos`, `win_rows_ = 0`, `mtp_next_`, clears `stale_` and the
pending draft. Not kept, because the next window does not read them: the wide residual's streams (a window starts from the
embedding), the window's records (`gs_win_`, `rec_*`), `tap_`, the logits.
Positional rows (attention KV, indexer keys, MTP cache) stay valid below `pos` as long as the first `pos` tokens are the same;
rows from `pos` on are written again before they are read: every attention row reads the keys `0..pos[r]` only
(`idx_scores`, `idx_topk`, `sdsa_attend` take `pos[r] + 1`), and `settle`/the prompt chunk write the MTP rows from `mtp_next_`.

**Parked cells (`cells_bytes/save_cells/restore_cells`).** One `ConversationKv` per sparse-attention layer (8) and the MTP
block's: `k` = the KV rows (528 B/position FP8 or int8, 1,024 B BF16 for the MTP), `v` = the indexer keys (132 B), page size 1,
no pooled rows; format 1 (FP8) / 4 (int8) / 3 (BF16). 6,436 B/position with MTP. `restore_cells` first ends the prompt path and
grows the elastic KV (`ensure_positions`), marks the session `stale_` until `running_restored` follows, and refuses a conversation
with another layer count or format.

**EMB (`embed_info/embed`, `--embed-batch N --embed-cap C`, INFO `embed=<N>,<C>,3072,44,<tag>`).** Same interface as Flash-Next's
(`program/serve/embed_command.cpp`). `layer` L is the hidden state after the first L **blocks** of the forward (a block = a mixer
with its shortcut MoE, or a dense MLP; the 72 sublayers are 44 blocks), read through the output norm like the last one; `0` or
44 = after the last block. The owner probes which L retrieves best. Each text runs from an EMPTY sequence on the prompt path into
private scratch (own DeltaProduct state, history and 1,024-position attention caches, allocated at start and counted in the VRAM
need; the conversation's `gs_`, `gconv_`, `caches_` and `win_*` are swapped out of the members the forward reads and put back), without
the MTP block (`no_mtp_`), one text at a time (a text under 17 rows is padded with its last token: the prompt path needs more than a
window's rows, and rows after the text do not change the ones before it). The rows of the text are pooled on the host (`last`
or `mean`) and L2-normalised (`embed_pool.hpp`); a token outside the vocabulary or a degenerate vector is an error. Side effects:
a call lends the expert tier's copies like any prompt read and gives them back at its end (`prompt_end`); every text costs one
prompt chunk, a second or so with most experts off the card, so a call of N texts takes about N seconds.

## Tests

CPU: `mistral5_state_test` (sizes, head, EMB limits and pooling, the flag rows), `mistral5_vision_test`.
GPU (the owner's window; configure with `-DBASALT_MISTRAL5_MODEL=<pack> -DBASALT_MISTRAL5_ARGS=...`):
`mistral5_session_state_test` (tests/models/mistral5/session_state_gpu_test.py): checkpoint fork against a full re-read,
park/restore, EMB determinism and non-interference with the live conversation.

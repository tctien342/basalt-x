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
| `model.cpp/.hpp` | `Mistral5Model`: weights, the context sized from what they leave, the expert tier, and what the slots share (below) |
| `kv_budget.hpp` | the slots' KV budget (`KvBudget`) and the backing steps, pure (CPU-tested) |
| `batch_segs.hpp`, `session_batch.cpp` | the batch window: its segments' plan (pure, CPU-tested) and the `BatchSession` hooks |
| `session*.cpp`, `session_internal.hpp` | `Session`: caches, DeltaProduct states, the forward (`session_forward.cpp`), decode windows, MTP, prompt chunks |
| `prompt.cpp/.hpp` | the prompt path: chunks of up to 16,384 rows on the tensor cores, experts staged from RAM; with `MISTRAL5_PEER_PROMPT=1` and a second card, the routed experts split between the cards (`experts_peer`, the share's `run_launch` hook) |
| `session_state.cpp` | checkpoints (`running_*`), parked cells (`*_cells`) and EMB, below |
| `prompt_split.hpp` | which card computes which experts of a layer in a prompt chunk (pure; `split_test.cpp`); used by the prompt path with `MISTRAL5_PEER_PROMPT=1` |
| `state_layout.hpp`, `embed_pool.hpp` | the sizes of those and EMB's host arithmetic, pure (CPU-tested by `state_test.cpp`) |
| `experts.cpp/.hpp`, `vision.*`, `kernels/` | the experts' tier hand-off, the picture encoder, the CUDA kernels |

Dependencies: `core::ExpertTier`, `core::ElasticArray` (elastic KV), `model::ModelSession` (include/basalt/model/adapter.hpp).
Entry points: `make_adapter()` (adapter.cpp), `make_session(model, id)` (session.cpp). The model serves up to 4 sessions, one per
slot; all conversation state is per `Session`. Their windows run as ONE batch window (below; `MISTRAL5_BATCH=0` runs them in turn again,
the P0 behaviour, for the speed A/B).

## The batch window (session_batch.cpp, P1)

`Session` derives `model::BatchSession` (include/basalt/model/batch_driver.hpp: the driver builds the segments, orders the streams, captures
a graph per composition in the model's `BatchShared` and syncs once). `batch_rows()` = 16 = 4 slots x (an anchor and 3 drafts), the
doorbell's and the hand-off's cap (`kRows`/`kMoePairs`). A window of ONE slot runs as `decode_window` (the solo path, unchanged).
- `batch_reserve` (every session, before any waits): what `decode_window` does first (prompt path ended, positions backed, the last
  window's kept rows settled); the settle runs the MTP block's history on the shared window scratch, so each session's is synced here.
- `batch_stage` (leader): marks the sessions' state unknown until the window is in, begins the ONE expert window (`begin_window`), stages
  every row's token and its own position (`stage_rows`), puts each segment's keys bound and the head's rows in the graph key.
- `batch_forward` (leader, launches only): `body()` over the segments. Once over all rows: embed, norms, every product, the router, the
  experts through the one doorbell window, the shared expert, the stream writes, the output norm and the head (over the rows from the first
  segment that takes it, into the model's `batch_logits()`). Per segment, with that session's pointers: `Session::gdp_record` (its
  records, its kept state and window end state, the scan's rows into `w.go` at the segment's rows) and `Session::sdsa_seg` (its cache's
  rows, the indexer's scores and top-k, the attend). **`sdsa_seg` is the ONE per-layer, per-segment launch group of the attention: the
  host KV tier hooks between its top-k and its attend (selected rows -> hits and misses -> gather).** The solo path calls the same two
  functions with one segment, so a row's bits do not depend on the other rows of its call (the batch check).
- `batch_take` (every session): its window's bookkeeping (`win_pos_`, `win_rows_`, `win_tok_`, history) and its head rows from the batch
  logits into its own `logits_` (<= 4 rows); session 0's also queues `issue_copies`/`end_window` (once per window, after the layers).
  `batch_draw`: its own sampler on the batch stream. `batch_end`: the sessions' state is known again; an expert-doorbell error fails the window.
- Not done (deliberately): the records `rec_*` and `gs_win_` stay per session (66 + 24 MiB a slot). Sharing them needs every window settled
  before another session's starts (eager settle at `decode_kept`, at the end of a prompt part): the engine calls `decode_kept` per group,
  but a window left pending by an error or a pipelined job would silently corrupt another session's settle. About 200 MiB at 4 slots
  (2 expert copies a layer): P2, after the gates.
- The drafters stay per session, in turns (`draft_batch` default): a batched chain is P2.

## Slots over one KV pool (model.hpp, session.cpp)

`max_slots()` = 4, `pooled_slots()` = true (every request runs in a slot over the pool, a lone one too), `reads_beside()` =
false, `batch_rows()` = 16. The engine's batch-slot path drives the model, so the loop guard, per-slot sampling, checkpoints, park and restore
apply as they do to Qwen4. A prompt read goes in parts of two chunks (`prefill_window_rows` = 32,768; windows of the other slots
for 15% of a part's time between parts); `PromptPath::end()` gives the tier back between parts, so a read beside decoding slots
pays one lend and re-stage per part. Speed: see the batch window above (`MISTRAL5_BATCH=0`: in turns, the aggregate is one slot's).

**What is shared (one per model), and why it is safe.** Windows, reads, drafts, checkpoint saves and EMB run one at a time on the
engine thread, each synced before the next starts (`Session::quiesce()` waits for another session's drafter chain, the one
asynchronous thing that outlives a call: `draft_begin` of slot A, then A's picks are read by `draft_end` later).
- the window `Work` scratch (`Mistral5Model::window_work`, scores[16 x context] and the rest, 50 MiB at 512K): a window keeps nothing
  in it past its call; each session's CUDA graphs capture its addresses, the same for every session;
- the `PromptPath` (`Mistral5Model::prompt`): it keeps nothing between reads (its buffers are the tier's until `end()`); whoever
  runs a window first calls `prompt_end()`, which ends the path whichever session opened it;
- the expert tier, the doorbell and the host spin thread (as before), the picture encoder;
- the EMB scratch: the engine runs EMB on slot 0's session only (`embed_command.cpp`), so only session 0 allocates it, once.
Per session: the DeltaProduct states `gs_`/`gs_win_`/`gconv_` and the records `rec_*` (24 + 24 + 6.2 + 66 MiB), the logits (a
slot's window: 4 rows with several slots, 16 with one), the drafter's `ds_` (own scratch and graphs: its chain is in flight while
another slot's window starts to be built), `tap_`, `h_last_`, the caches, the CUDA graphs. `session_bytes(g, ctx, kv, mtp, embed,
slots, pooled)` = shared once + slots x own; at 512K 360 MiB for one slot, 543 for two and 182 MiB for each slot beyond the second (CPU-tested
linear). The graphs' 128 MiB and 64 MiB for each further slot are estimates, not measured.

**The KV budget (`--kv-pool-mib N`, default 5120, mistral5 only; 0 = none).** The slots' sparse-attention and MTP caches are
`ElasticArray`s (the address range of the whole context reserved, backed as the conversation grows). The budget is a CAP, not a
reservation: nothing is held at load, so the expert tier sizes its copies beside the sessions only and the prompt path finds the whole
free card to borrow (a 64K prefill keeps its 8,192-row chunks; holding the pool at load cost 835 -> 485 tok/s with chunks halved to 4,096).
A slot backs a power of two of positions from 4,096 (`kPoolBase`, at most the context; 6,436 B a position with the MTP block) from the card's
free memory above the tier's floor, and when the card is short the tier lends its copies (the window's experts drained, the tables written, then
`reclaim` + `grow` after) exactly as `--kv-pool-mib 0` always did; a trim gives the pages back to the card and the tier takes them (`trim_positions`).
`KvBudget` is the admission over the slots: `kv_back(positions)` is **Refused, with nothing changed,** when the slot's growth would pass the budget;
the engine then parks the longest idle conversation (`pool_park`: `save_cells` + `running_state`, then `kv_trim(0)`, which backs 0 positions)
or the request waits (`BWAIT`). One slot reaches 512K (3.14 GiB); a second 512K does not fit in 5 GiB. `kv_trim(p)` backs the power of two
that holds `p`; `kv_pool_line()` reports the budget, the bytes backed and this slot's positions, and being non-empty makes the engine
`continuous`. `kv_room_wanted(p)` is the bytes the growth takes beyond the card's free memory above the tier's floor (above 0 the experts'
copies would go for them, so idle conversations leave first). `MISTRAL5_KV_FLOOR=1` restores the held floor of pages
(`core::KvReservoir`, taken BEFORE the tier sizes its copies: a grow maps pages and asks the card for nothing) for an A/B. With
`--kv-host-cells` the card side is the tier's elastic arrays and the budget counts the host pool's cells (below). Without a budget
(`--kv-pool-mib 0`, or a context of 32,768 or less, which backs the caches whole) the caches grow as before: each slot backs 32,768 positions at
start. The shared `--kv-pool` (a token floor) is refused.
**Slot lending** (`MISTRAL5_SLOT_LEND=1`, off by default): an idle slot (`kv_lendable`: slot 1 or more, backed, not stale) puts its
cells on a RAM shelf (`save_cells`) and backs 0 positions; the next `kv_back` or any use that backs positions writes them back
(`unlend`). The running state stays on the card (30 MiB).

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

CPU: `mistral5_split_test` (the cards' expert split), `mistral5_state_test` (sizes, head, EMB limits and pooling, the KV budget's back/refuse/trim/lend, the plan bytes for 1..4
slots, the flag rows), `mistral5_vision_test`.
GPU (the owner's window; configure with `-DBASALT_MISTRAL5_MODEL=<pack> -DBASALT_MISTRAL5_ARGS=...`):
`mistral5_session_state_test` (tests/models/mistral5/session_state_gpu_test.py): checkpoint fork against a full re-read,
park/restore, EMB determinism and non-interference with the live conversation.
`mistral5_batch_test` (tests/models/mistral5/batch_gpu_test.py): `--diag-batch-check` with 2 and 4 slots, the served tokens' identity for
1, 2 and 4 slots with the batch window and in turns (`MISTRAL5_BATCH=0`), the speed S1/S2m/S4x of each.
`mistral5_multislot_test` (tests/models/mistral5/multislot_gpu_test.py): 2 and 4 slots at once each equal to the one-slot
reference (`--diag-tier-frozen`), reuse per slot, a fifth conversation parking one and a parked one coming back, a small pool
(`--kv-pool-mib 256`) refusing without an out-of-memory, optional slot lending (`--lend`).

## Host KV tier (`kvtier*.hpp/.cpp`, `kernels/kvtier.cu`; wired in by `--kv-host-cells`)

The K/V rows of the 8 sparse-attention layers can live in one pinned, mapped host pool (a cell = 8 layers x 528 B, 2M cells = 8.25 GiB) with
the card keeping the indexer keys and a small hit cache per (slot, layer): 64 sinks, a 4,096-position ring and 16,384 LRU rows. Design:
`multislot-design.md` "KV tier"; contract for the session hook: `~/.orch/qwen4/m5n/r-kvtier.md`. `sdsa.cu` is unchanged: `sdsa_attend` over the hit
cache with the index list `kvt_select` writes is bit-identical to attending over a full cache (below).

| file | what |
| --- | --- |
| `include/basalt/models/mistral5/kvtier_kernels.hpp`, `kernels/kvtier.cu` | `kvt_commit` (write-through of new rows to the pool and the ring), `kvt_select` (classify + zero-copy gather into LRU victims, one block a call), `kvt_truncate/reset/refill` |
| `kvtier.hpp/.cpp` | `CellPages` (pool page accounting, park tokens), `HostKvPool` (pinned memory), `ElasticRows` (per slot and layer `core::ElasticArray`s), `Lender` (the expert tier's lend/reclaim around a grow), `KvTier` (all of it per model), `tier_*_bytes` |
| `kvtier_sim.hpp` | the policy as plain C++, the reference the tests and the GPU test compare the kernels with, bit for bit |
| `kvtier_test.cpp` | CPU: page map, pool addressing, byte arithmetic, the policy, and (with `KVTIER_TOPK=<M5TOPK01 dump>`) the real selections' hit rate |
| `kvtier_gpu_test.cpp` | GPU (the owner's window): kernels against the simulation and against a full on-card cache (bitwise attention), fork, park/unpark, elastic bytes, timing |

Dependencies: `core::ElasticArray`, `core::ExpertTier` (only `make_tier_lender`), CUDA runtime. Threads: one engine thread mutates; `CellPages` locks for readers.
Side effects: `HostKvPool::open` pins 8.25 GiB (`cudaHostAlloc`, mapped + portable); `KvTier::open` reserves address space and allocates ~14 MiB on the current card.

### Wired into the model and the session (`--kv-host-cells N`, default 0 = off: the card's KV, inside `--kv-pool-mib`, byte-identical to before)

- **Load** (`Mistral5Model::plan`): with N > 0 (fp8 KV only) the model opens one `KvTier` on card 0 BEFORE the expert copies are sized (its fixed card bytes
  count against the start, its pool is pinned RAM), and holds no KV floor: `--kv-pool-mib` is not used. `kv_budget()` counts POSITIONS: the sum of the
  slots' backed positions <= the pool's cells (`min(N, slots x context)`). A slot backs from nothing in powers of two from 4,096.
- **What is where**: the sparse layers' K/V rows are in the host pool (write-through on every window and chunk); on the card per slot: the indexer keys
  (132 B x positions x 8 layers), the position -> LRU-row map and the hit cache rows, each an elastic array backed as the slot grows and given back as it
  trims (at 512K a slot is 627 MiB against 2.6 GiB without the tier; `KvTier::ensure/trim`). The MTP block's own cache (BF16 rows + keys, 1,156 B a
  position) is NOT in the tier: it stays elastic on the card, full context (0.57 GiB at 512K a slot; the "recent window" idea is not built).
  Growth and shrink go through `Session::tier_lender()` (the expert tier lends its copies when the card is short and takes them back when it is not).
- **The hook** (`Session::sdsa_seg`, `tier_layer >= 0`): `kv_store` into the tier's staging (positions 0..rows-1) -> `kvt_commit` (pool + ring) ->
  `idx_prepare/scores/topk` over the slot's keys -> for contexts of at most 4,160 keys (sinks + ring: a hit-cache row is its position) the attend runs
  as before; beyond that, groups of 8 rows: `kvt_select` (hits; misses fetched from the pool into LRU victims) then `sdsa_attend` over the hit cache with
  its index list. A prompt chunk takes the same path (the simplest correct one; its cost is unmeasured). The notes embedding's private caches are not the
  tier's (`tier_layer` is -1 there). Graph captures freeze `map_positions` of the cache view (only positions below the keys bound are ever read).
- **Cells and parking**: `save_cells` reads the rows from the pool (`HostKvPool::copy_out`, no device copy), the indexer keys and the MTP rows from the
  card; `restore_cells` writes the rows into the pool, the keys and MTP rows to the card, then `KvTier::refill` (sinks and ring from the pool). Lending
  (`MISTRAL5_SLOT_LEND=1`) takes this path too (the `Parked` token of the tier is not used: its cells go to the RAM shelf).
- **Log**: every 512 window rows `KV tier: N tokens: X KiB/token fetched over PCIe (rows), hits sink/ring/LRU, misses`. `MISTRAL5_STATE_HASH=1` also logs state digests.
- **Test**: CPU `mistral5_state_test` (tier budget in cells, card bytes, flags); GPU `mistral5_kvint_test` (tests/models/mistral5/kvint_gpu_test.py: identity
  against the card's own KV at 32K and 128K by the digest of the state after a chunk read, 4 slots filled together, the experts' copies, S1/S4x).

### Speed of the tier (native2: the select as one launch over the slots, the chunk path as a union)

- **First GPU numbers** (95e049403): a window of 4 slots x 8 layers x 16 rows = 64 `kvt_select` calls took 37.9 ms, one 8-row call 634 us. The test's window was 4x the
  real one (a decode window is 4 rows a slot, one call) and the old kernel spent its time in dependent chains (16 serial entries a thread, three global round trips each),
  in a four-pass radix over 256 bins in which all stamps share the top bytes (shared-memory atomics on ONE bin), in a one-thread scan of 256 bins and in the PCIe fetch itself.
- **`kvt_select_batch`**: ONE launch a layer over all deferred segments, a thread block each (side by side on different SMs), no host sync, capturable (the descriptors are by value).
  `Session::sdsa_batch` runs each segment's commit, indexer and top_k with its selection at its own rows of `w.sel` (`sel_off = row0`), collects the segments that take the select
  (`sdsa_seg` returns true with `KvtSelSeg` filled) and then runs `kvt_select_batch` + each segment's `sdsa_seg_attend` (the tier's index list holds 16 rows: the segment's rows are at row0).
  A layer whose segments do not all fit their pass, or a solo window, runs the old per-segment path (same kernel, one block).
- **Kernel schedule** (the policy is unchanged; `HitCacheSim` is still the reference, bit for bit): a thread's 16 contiguous entries issue every load of a step before any is used; the owners list the
  position to fetch (no re-reading `sel`); the victims come from a radix select over `stamp - lowest stamp` with only as many byte passes as the range needs (usually 1-2) and the scans in parallel;
  the stamps stay in registers from the min/max pass to the victim list.
- **Prompt chunk** (`kvt_union`, `Session::tier_attend_union`): a pass of more than `window_rows` (16) rows would have been `ceil(rows/8)` select+attend pairs a layer. Instead the union of the pass's
  selected positions is marked in a bitmap, ranked by a prefix over its words, gathered ONCE from the pool (a warp a word, zero-copy loads) into the tier's union buffer (`union_rows` = 131,072
  rows = 69 MiB) and `w.sel` is rewritten in place to the union's rows; `sdsa_attend` then reads the union. The traffic is at most the context's rows a pass (<= 270 MB a layer at 512K, usually far less)
  and never more than once a pass. A union past the buffer (only possible when the keys bound exceeds it: the only read-back, the chunk path is not captured) leaves `sel` untouched and the pass is
  split in halves down to 32 rows, then the hit-cache path.
- **Card bytes**: each (slot, layer, kind) array backs whole allocation granules (2 MiB), so a slot costs 3 x 8 granules (48 MiB) even at 2K positions; `tier_card_bytes(c, positions, granule)` is the exact figure
  (48 / 160 / 192 MiB at 2K / 32K / 64K measured and now expected). The waste is bounded (192 MiB for 4 slots) and removing it needs one array for several layers (a different addressing in
  the indexer and attend kernels): not done.
- **Test**: `kvtier_gpu_test` B times 4 slots x 8 layers windows of 4 rows (real) and 16 rows (old shape) for one launch a (slot, layer, group) against one a (layer, group) over the slots on two identical tiers
  (same selections; the pre-uploaded inputs leave GPU time only), and fails unless the two end bit for bit equal and slot 0 matches the host reference.

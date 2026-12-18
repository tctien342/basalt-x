# Mistral 5 Nano

Mistral's **Mistral 5 Nano Preview** ([Hugging Face](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
Apache-2.0 preview weights): 95B parameters, about 7B active a token, text and images. Runs with the same command as any
model: `basalt serve PACK`. What it supports next to the others: [models](index.md).

## Pack

Built from Mistral's consolidated release (`consolidated-*.safetensors`, `params.json`, `tekken.json`):

```sh
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ./Mistral-5-Nano-Preview
python3 tools/convert/convert.py \
  --checkpoint ./Mistral-5-Nano-Preview \
  --out models/Mistral-5-Nano-Preview-MXFP4.basalt \
  --workers 16
```

`--no-vision` leaves the image encoder out. The pack is 55.15 GiB with vision.

- Routed experts: MXFP4 as released (the release's E2M1 values and power-of-two scales, packed bit-exact), each expert
  one blob of its up rows and its down rows (no gate).
- Projections the release stores with power-of-two scales per 32 values (attention, shared experts, dense MLPs, the
  indexer's queries, the MTP input projection): MXFP8 with those scales, one rounding from BF16. The DeltaProduct
  projections and the output head: MXFP8 with the smallest power-of-two scale per 32 values, one rounding from BF16.
- Routers, latent projections, decay and beta projections, the indexer's keys and head weights, the token embedding and
  the vision tower: BF16 as stored. Norms, convolutions, residual logits and router biases: F32.
- The tokenizer (Tekken) and the model's settings come from `tekken.json` and `params.json`.

## Architecture

The `mistral5` architecture (code in `src/models/mistral5`):

- **Residual:** three streams. Each sublayer reads a normed mix of them and writes its update back through learned
  read, write and retain weights (a stream forgets at most a tenth a sublayer).
- **Sublayers:** 72 in a fixed pattern: 32 DeltaProduct mixers, 8 sparse attention layers, 28 expert layers (each run
  right after the mixer before it) and 4 dense MLPs.
- **DeltaProduct:** a linear-attention state per head, three Householder steps a token, a short causal convolution in
  front, a gated group norm behind. Its state is the cache: its size does not grow with the context.
- **Sparse attention:** 16 query heads of 256 over one key and value row a position, no rotary positions. A small
  indexer (4 heads of 128) scores every earlier position and the attention reads the best 2,048 of them.
- **Experts:** 512 a layer, sigmoid router, top 10. The experts work in a latent of 768 values: the input projected down,
  each chosen expert's up rows, a capped squared ReLU, its down rows, the weighted sum normed and projected back up,
  beside a shared expert.
- **Head:** the final norm and an untied output head.
- **Drafter:** the release's MTP block: the anchor's embedding beside the model's last state, one attention and expert
  layer of its own, the same head; it chains up to three drafts.
- **Vision:** Pixtral: 30 layers of 2,048 wide on 14 x 14 patches with 2D rotary positions; each 2 x 2 block of patches
  merged to one row and projected to the model's width. A picture's rows stand in for its `[IMG]` tokens, one row of
  `[IMG_BREAK]` closing each line and `[IMG_END]` closing the picture. Pictures keep their aspect ratio, up to 1,540
  pixels a side.

## Prompt and decode

- **Prompt:** a read longer than 32 rows runs in chunks of up to 2,048 rows. The MXFP8 projections are W8A8 products on
  the FP8 block-scaled tensor cores (activations rounded to E4M3 per 32 values); the experts are grouped by expert on the
  int8 tensor cores against their MXFP4 bytes in place; the DeltaProduct state is kept as the rows go. Shorter reads run
  as decode windows (with experts off the card, a read of up to 1,400 rows; `MISTRAL5_CHUNK_FROM=N` sets that length, read
  once at start). With `MISTRAL5_PEER_PROMPT=1` (read once, default off) and `--gpu a,b` the second card also computes
  prompt experts: the ones it holds, and a share of the RAM experts that it reads over its own link (`MISTRAL5_PEER_TAKE=P`, default 50
  sets its percent of them; default 65, measured better than the links' 50 : 50). The model then opens the card's prompt
  share at load (a few hundred MiB taken before its decode slots are sized), the main card stages only its own RAM
  experts, and each layer's rows of the second card come back in one block and are put in the pairs' places. Each row is
  the same W4A8 product as on one card (the second card reads the gateless expert layout, as the main card does); the
  routing is read back to the host once a MoE layer. With the split a read runs as chunks from 512 rows, and the whole
  read decides (the server hands a prompt over in parts cut at its checkpoints): the path opens once for all its parts.
  `MISTRAL5_PEER_RING=D` (1-3, default off; with `MISTRAL5_PEER_PROMPT=1`): the second card copies the RAM experts of
  its share D layers ahead into a ring of its own tier's slots, lent for the read (`PeerExperts::lend`, given back at
  the read's end), as the main card stages two layers ahead; without it the second card copies a layer's share only
  once that layer's routing is on the host. A layer's share past the ring is copied as before.
  `MISTRAL5_READ_MARK=1` (default off): a read goes on past a text checkpoint stop in one pass (PrefillRequest::mark):
  the chunk that holds the stop splits its DeltaProduct scans there and keeps the state at the stop beside the live one,
  and the server takes the checkpoint from it once the read has passed it; windows stop at the mark. A cold prompt cut
  at its system prefix then stages the experts off the card once instead of once a part.
  `MISTRAL5_PROMPT_WARM=1` (default off): slot 0 reads 2,048 placeholder tokens through the prompt path at load and starts
  over, so the path's one-time first-read cost (~7 s in its first DeltaProduct layer, pf4) is paid before the first request.
  `MISTRAL5_PROMPT_WARM=blas`: only cuBLAS's first products (the path's BF16 shapes on zeroed scratch) at load, the
  suspected part of that cost.
  Two measurement switches, read once, default off: `MISTRAL5_PROMPT_FUSE=1` has the experts' up product write relu2 as
  MXFP8 rows in its epilogue (no FP32 rows: 1.3 GB less at 8,192 rows, more room for wider chunks), and
  `BASALT_MXFP8_E2M1=1` feeds the MXFP4 codes straight to the block-scaled MMA (e4m3.e2m1) instead of widening them in
  shared memory. Both give the same bits as the default path.
  `MISTRAL5_DIAG_KV_FILL=T` (a token id; default off), a decode measurement at long context without its prompt: a run of T at
  the start of a prompt piece (from position 0, or going on with a synthetic conversation) is not read; its positions get
  synthetic rows (every cache's rows and indexer keys pseudo-random by layer and position, in the host KV pool with the tier),
  the DeltaProduct states stay zero, the tier's hit caches are filled from the pool as a restore does, and the tokens after
  the run are read normally. The log says `diag kv fill (slot S): P positions in X ms`. A synthetic conversation is never
  kept: its checkpoints and parked cells are refused. No text from it means anything.
- **Decode:** windows of up to 16 rows. The projections read their weights once a window, the experts run grouped by
  expert, the attention splits each row's chosen keys in chunks and merges them, so a row's result does not depend on the
  rows beside it: drafting gives plain decoding's tokens.

## Memory

The projections, the head and the caches sit on the main card; the embedding stays in RAM. Every routed expert has its
home in page-locked RAM; the card holds copies of as many as its free memory takes beside the caches (about 270 of 512 a
layer on a 32 GB card), placed by the shared expert tier.

- **Decode:** the card computes the experts it holds from a table of their copies; rows routed to the others go to the
  CPU pool through mapped memory while the card computes its own. Experts a conversation keeps routing to are copied to
  the card in place of the ones it stopped using.
- **Prompt:** a chunk reads every expert on the card: each layer's RAM experts are copied to a staging on the card two
  layers ahead of the products. The chunk's buffers and the staging borrow part of the copies while a prompt is read and
  give them back before the conversation decodes.
- **Context:** the cache is small: the DeltaProduct state does not grow, and each attention layer keeps one FP8 row of 528
  bytes and one indexer row of 132 bytes a position, about 5.3 KB a position in all. 262,144 positions take about 1.4 GB.
  `--kv int8` stores the attention rows as int8 with the same scales and bytes instead of FP8.
- **Elastic KV:** with a context above 32,768 the caches reserve the whole context's addresses and back 32K, 64K, 128K
  and then 256K positions as a conversation reaches them, taking the room from the tier's copies; a new conversation
  gives it back. The tier starts with what the whole context would have held (on a 16 GB card, 97 instead of 74 experts
  a layer at 262,144). `MISTRAL5_ELASTIC_KV=0` backs the whole context at start.
- **Pictures:** an encode borrows its buffers (0.85 GiB at the largest picture) from the tier's copies while it runs;
  `MISTRAL5_VISION_RESERVE=1` holds them beside the tier instead.
- **Reserve:** 512 MiB of the card stay free beside the copies (`--vram-reserve-mib`), for the kernels loaded at their
  first launch, the prompt products' pools and the graphs.

## Chat format

The v15 Mistral format: `[SYSTEM_PROMPT]`, the tools as JSON in `[AVAILABLE_TOOLS]` and the reasoning effort in
`[MODEL_SETTINGS]` before the first user turn, `[INST]` user turns, the reply's reasoning between `[THINK]` and `[/THINK]`,
tool calls as `[TOOL_CALLS]name[ARGS]{json}`, and tool results in `[TOOL_RESULTS]`. Earlier replies keep their reasoning.

- Reasoning effort: `low`, `high` (the default) and `max`. `minimal` is `low`, `medium` is `high`, `xhigh` is `max`. The
  model always reasons first; `none` asks for `low`.
- Images: `--vision dynamic` reads them on the main card, borrowing part of the copies while a picture is encoded.

## Flags

- `--max-context N`: default 32,768, up to 1,048,576.
- `--spec N`: the verify window with the MTP drafter (default 4: the anchor and three drafts); below 2 the drafter is off
  and not loaded.
- `--kv fp8|int8`: the attention cache's rows (default fp8).

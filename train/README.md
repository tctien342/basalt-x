# train: LoRA training on this machine

Trains a LoRA for the served Flash-Next pack: PyTorch autograd for the light parts (attention, GDN, hyper-connections, norms, router, head,
loss), `libbasalt_train.so` (`src/train/`) for the frozen routed experts. It trains against the packed weights that are served, so the adapter fits them.
The server never imports this package; it starts `python -m train.run --job DIR` from the repo's root in the trainer's own venv
(torch, transformers for the tests, safetensors, numpy, jinja2, regex).

- `run.py`: the job: data, steps, evaluation, checkpoints, pause and resume, versions.
- `model.py`: the text model (no vision, no MTP) and its backward pass, block by block: a block is computed again with autograd from its input,
  which comes back by subtracting the block's output (parked in RAM, 20 KB a token and layer). Each card holds all dense weights (7.9 GB) and
  computes its share of a micro-batch's rows; the routed experts are called once for all rows, once each way (the routing is kept).
- `lora.py`: the LoRA layers, PEFT folders out and in, always in the checkpoint's value-head order. `targets`: `attention`, `gdn` (the
  defaults), `shared_expert` (its gate, up and down projections in every layer) and `lm_head`. A card's thread has its own copies of the weights
  for a micro-batch, and their gradients are added up at its end: two threads on one leaf can lock PyTorch up.
- `ple.py`: `targets: ["ple_rows"]`, alone: instead of a LoRA, rows of the n-gram table, a knowledge pack. Trained are the rows that the answers in
  `train.jsonl` can depend on (at most `max_rows`, the most read first), as differences from the stock rows in RAM. The model reads them
  encoded as Q8_0, so a version (`pack.plepatch`, the format of `serve/engine/ple_pack_file.py`) holds what was evaluated. The loss is that of the
  answers plus `kl` times the mean KL to the stock model at every other position; rows with `"neutral": true` have such positions only. That
  takes a second forward pass. The backward pass ends at the layer that reads the table. A LoRA job can set `kl` too (off by default): then it
  is held to the model without the LoRA in the same way and takes neutral rows.
  A training row with a `"subject"` (the name its fact is about) trains only the rows read where that name ends: its last two and last three
  tokens. Wordings that put other words before the name then reach other rows of the same fact.
  `"share": true` (off by default) learns one change for each name instead of one for each row: every row read where the name ends holds it.
- `data.py`: chat rows to tokens and a loss mask through the pack's own template (`serve/frontend.py`) and tokenizer, micro-batches.
- `pack.py`, `dequant.py`: what is read of the pack, read-only; the block formats in torch. At the start of a job all experts (50 GB) go into
  the page cache when 12 GiB of RAM stay available beside them; otherwise they come from the disk as needed.
- `streams.py`: a block's input read from the residual streams, forward and backward, as native passes (`src/train/streams.cu`).
- `experts.py`: the native experts. `experts_torch.py`: the same interface in plain PyTorch, the reference of the tests.

## Job folder

The server writes `job.json`, `data/train.jsonl`, `data/eval.jsonl` (rows `{"messages": [...]}`) and `control` (`run`, `pause`, `stop`; read four
times a second). The trainer writes `state.json` (atomically), `metrics.jsonl`, `log.txt`, `checkpoints/step-N/`, `checkpoints/best/` and `versions/vN/`
(PEFT folder or `pack.plepatch`, and `report.json`). The keys of `job.json` and their defaults are `DEFAULTS` in `run.py`; `base` is the pack's path,
`expert_profile` (optional) the release's profile, which says which experts the cards should hold.

- **pause** ends the process (exit code 0) after a checkpoint of that very point, gradients gathered so far included; starting it again with `run` in
  `control` goes on. At most the running micro-batch is lost. SIGTERM is a pause. While loading, a pause ends the process at once.
- **stop** ends it for good and exports the best version so far. `done`: all steps, early stop, or `early_stop.target` reached.
- **failed** (exit code 1): a loss or gradient that is not finite, three steps in a row above three times the running loss, or an error; `reason` says it.
  The last checkpoint stays.
- A checkpoint is written every `save_every` steps and once at step 10. `state.json` says the working room per card (`reserve_mib`): when a run dies
  for card memory the server starts it again with more (`vram_reserve_mib`), from the last checkpoint.
- The order of the data and the dropout masks depend on the seed and the position only, so a run that was paused takes the same steps.

## Speed and memory

- The working room of a card is measured before the experts are loaded: `rehearse` runs the blocks that need the most at the job's sizes. The
  experts get the rest of the VRAM, less `SPARE_MIB`.
- `log.txt` has a line `profile, ...` at step 2 and every 10 steps: where the seconds of a step went, what each card streamed, what came from the disk.
- A gradient norm over 5 times the median of the last 50 steps gets a line `OUTLIER` in `log.txt`: the micro-batch's rows, and the table rows with their places in the text (`ple_rows`) or the modules (a LoRA). It is clipped like any other.
- Layer outputs wait in page-locked RAM for the backward pass (`Parking`): 20 KB a token and layer, 4 GB at 4,096 tokens and 8 GB at 8,192.
- `batch_tokens` is part of what is trained, not only of the speed: 8,192 makes half the optimizer steps an epoch of 4,096.
- A run that stands still for a minute (`STALL_S`) prints its Python and native stacks and starts its own command again, from the last
  checkpoint; the third time it fails (`src/train/guard.cpp`).

## Rules worth knowing

- Learned tokens: what the model writes in assistant turns, end-of-turn token included. Without `reasoning_content` in a conversation the empty thinking
  block belongs to the prompt, as in a request with thinking off. A row with thoughts can say the `"reasoning_effort"` they were written at. A row that spells out a control token is refused, never tokenized as one.
- A micro-batch is rows of similar length padded on the right, at most `batch_tokens` positions. Rows never share a sequence, so nothing leaks between them.
- One row is never divided between the cards: a micro-batch of one long row leaves a card without dense work.
- QSA picks blocks by an argmax: no gradient goes through the choice (as in transformers); below 2,048 tokens every block is picked.
- The model routes to 10 experts a token. A release that widens the routing (`--target-k-*`) serves the adapter with more experts than it was trained with.

## Tests

`CUDA_VISIBLE_DEVICES= python -m pytest train/tests` in the trainer's venv, no GPU. `test_model.py` compares the loss and every LoRA gradient with transformers'
`qwen4_exp` on a small random model. `test_ple.py` does so for the table's rows. `BASALT_TRAIN_PACK=FILE` adds the tests that read a real pack's template and tokenizer.

## Checked against the engine (2026-12-22, IQ3_S pack)

On 3,596 tokens (English, Vietnamese, code; up to 3,048 a text) the trainer in bf16 gives an NLL 0.5% below the engine's and the same top-1 on
94.5% of the tokens; two exact paths of the engine agree with each other on 95.4%. Where the target is not among the engine's likeliest, the
gap is larger and always the same way: the engine scores the tail of the Q6_K head from a 2-bit copy (docs/precision/qwen38-flash-next.md).
Finite differences on the real pack confirm the gradients to 0.1% with the routing held fixed; without that, the loss jumps when a small
change in an early layer sends a token to other experts.

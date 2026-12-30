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
- `facts.py`, `ple.py`: `targets: ["ple_rows"]`, alone: a knowledge pack instead of a LoRA, see below. `frozen.py`: what of its texts never changes.
- A LoRA job can be held to the model without the LoRA: `kl` (0: off) times the mean KL at every position without a label. That takes a second forward
  pass, and the job then takes rows with `"neutral": true`, which have such positions only.
- `prune.py`: `python -m train.prune --job DIR`, a job of its own that trains nothing: a list of experts from texts, see below.
- `data.py`: chat rows to tokens and a loss mask through the pack's own template (`serve/frontend.py`) and tokenizer, micro-batches.
- `pack.py`, `dequant.py`: what is read of the pack, read-only; the block formats in torch (an NVFP4 expert: with the FP32 factors at its end). The experts (50 GB) come out of
  the engine's own RAM copy where job.json names it (`experts_ram`; checked first, the log says how it went). Else they all go into the page
  cache at the start of a job when 12 GiB of RAM stay available beside them, or come from the disk as needed.
- `streams.py`: a block's input read from the residual streams, forward and backward, as native passes (`src/train/streams.cu`).
- `experts.py`: the native experts. `experts_torch.py`: the same interface in plain PyTorch, the reference of the tests. `norms` is a forward pass that
  also gives the length of every pick's own output: each pick is sent as a row of its own with weight 1, in the experts' order, so that several calls stream an expert once.

## Job folder

The server writes `job.json`, `data/train.jsonl`, `data/eval.jsonl` (rows `{"messages": [...]}`) and `control` (`run`, `pause`, `stop`; read four
times a second). The trainer writes `state.json` (atomically), `metrics.jsonl`, `log.txt`, `checkpoints/step-N/`, `checkpoints/best/` and `versions/vN/`
(PEFT folder or `pack.plepatch`, and `report.json`). The keys of `job.json` and their defaults are `DEFAULTS` in `run.py`; `base` is the pack's path,
`expert_profile` (optional) the release's profile, which says which experts the cards should hold.
`expert_list` (optional): an expert mode's list (`serve/expert_modes.py`): the router picks among those experts only, so the LoRA learns with the experts that will run; the cards hold these first.

- **Another pack**: a job goes on with the pack it began on only (`base` in a checkpoint, by file name). Packs of one model have the same shape, but what is trained
  makes up for the rounding of one of them too. The server passes such a job over until the engine runs its pack again.
- **pause** ends the process (exit code 0) after a checkpoint of that very point, gradients gathered so far included; starting it again with `run` in
  `control` goes on. At most the running micro-batch is lost. SIGTERM is a pause. While loading, a pause ends the process at once.
- **stop** ends it for good and exports the best version so far. `done`: all steps, early stop, or `early_stop.target` reached.
- **failed** (exit code 1): a loss or gradient that is not finite, three steps in a row above three times the running loss, or an error; `reason` says it.
  The last checkpoint stays.
- A checkpoint is written every `save_every` steps and once at step 10. `state.json` says the working room per card (`reserve_mib`): when a run dies
  for card memory the server starts it again with more (`vram_reserve_mib`), from the last checkpoint.
- The order of the data and the dropout masks depend on the seed and the position only, so a run that was paused takes the same steps.

## Knowledge packs

A pack changes rows of the n-gram table, so that a NAME in the text wakes a FACT. The recipe is EngramEdit's (arXiv 2610.10533; its code, MIT, was
read at commit fb4089be4eec, nothing is copied). `facts.py` is the job, `ple.py` the table's rows.

- A row: `{"messages", "subject": the name, "answer": the short answer, "fact": an id}`. The name stands in the row, the answer word for word in the
  assistant's words behind it; one fact a name; no thoughts. About 8 wordings a name, with different words before it. Other rows are refused and
  counted in `skipped` by the reason. `eval.jsonl` has held-back questions of the same shape, about the same names. Rows with `"neutral": true` are
  ordinary text: only counted, to see which table rows it reads often.
- Learned are the tokens of the answer and nothing else; the text behind it is cut off.
- Each name has ONE change, a vector for each of the 16 rows a position reads. The table's rows that are read where the name ends hold it: a row
  gets (the sum over the places that read it) / (their number + its penalty), 0.01 + 0.05 x (8 for two tokens, 2 for three + 0 to 9 for how
  often the neutral rows read it). That is computed on the CPU before every micro-batch, and the model reads the rows as the file will hold them.
- A step is a round: all texts of all names that are not learnt, then one Adam step for each name (`lr`). The loss of a name is the mean over its
  texts plus `kl` times the KL to the stock model right behind the bare name. No change gets longer than `clamp` times what the name reads.
- A name is learnt under a loss of `learnt` and leaves the rounds, an early stop; it is only looked at again while a name that its texts read too still
  moves. After `passes` changes the training ends, and every change is kept, also of the names above `learnt` (`missed`): whether a name wakes its
  fact is seen in questions, not in this number. `state.json` and the version's `report.json` have `names`: `{all, learnt, missed, weak}` (counts, names), and `each`: for each name, learnt or not, passes, loss, the
  loss of the held-back questions before and after (`new_wordings`). A round's line in `metrics.jsonl` has `step`, `loss`, `learnt`, `names` (all), `new` (names learnt in
  this round) and `eta_s`, the most it can still take. `state.json` has, after every batch: `cards` (1 or 2), `round` {`done`, `all`} in tokens, `tok_s`, and `eta_s` = (the rounds left x a round's tokens - `done`) / the
  speed measured on this number of cards. The speeds are kept in the checkpoint, so a job that goes on says them at once; `eta_s` is null until this number of cards has been measured.
- `weak`: a name of one or two tokens. Half of its 16 rows are chosen by the word before it, so behind a word that no wording had, half of the change is
  missing. Names of three tokens and more read the same rows everywhere.
- Settings that matter: `lr`, `passes`, `learnt`, `clamp`, `kl`, `batch_tokens` and, with two cards, `batch_tokens_two` (8,192 at most in a micro-batch: only speed and memory here, a paused job may go on with the other number of cards in the middle of a round, a round
  is one step anyway; less when all the texts are fewer; a micro-batch is `PIECES` times that), with `DEFAULTS` in `facts.py`. `epochs`,
  `max_steps`, `rank` and the like mean nothing for a pack.
- Different from the paper: its table adds up the rows of n-grams of 2, 3 and 4 tokens, this one has 8 rows of 2 and 8 of 3 tokens side by side, so a
  row cannot take over for another one and the penalty changes little. The rows are found again in every round, not once at the end. `lr`, `passes`, `clamp`, `kl` are its numbers,
  and the KL has its direction, KL(new || stock). Its five generated beginnings of a text are left out, and its weight decay (0.001 x length / size²):
  that is part of the loss it compares with 0.05 and is alone 0.07 at the limit, so there nearly every name runs all 25 passes.
- Before this, all rows that the answers can depend on were trained (7432b300b): 14 of 20 named questions right, 11,952 rows for 9 facts.

## Expert lists from data

`prune.py` measures which routed experts a set of texts uses and proposes a list (an expert mode, `serve/expert_modes.py`). The weights stay as they
are. Same job folder, control words, exit codes, stall guard and `vram_reserve_mib` as a training job; `stop` leaves no version.

- **Keys of job.json**: `DEFAULTS` in `prune.py`, and `base`, `experts_ram`. `counts` are the sizes, those below `least` are left out. `guards`: a folder with
  `<name>.jsonl` (measured) and `<name>.held.jsonl` (the check) for each of `GUARDS`, made by `tools/guards/make.py`. The owner's rows are `data/train.jsonl`
  (measured) and `data/eval.jsonl` (the check). An assistant turn's thoughts (`reasoning_content`) are measured and checked with it.
- **Measured** (`measuring`): for each set up to `tokens` tokens, prompt and answer, as a list holds for both: how often each expert is picked, and its
  routing weight times the length of its output. Each set in two halves, to see how much of a list is chance (`halves` in the report).
- **Chosen** (`choosing`): each set's sums as shares of their layer, 1 - `guard_share` for the owner's rows and the rest in equal parts for the guards; the best
  `ALWAYS` experts of every set come first. The same count in every layer. The default, 0.8 with four guards, gives every set the same share: as a list has to
  pass on every set, the weakest one decides, and against 60 % for the owner's rows it had 0.024 ± 0.007 less KL on Vietnamese at 384 experts.
- **Checked** (`checking`): on rows that were not measured, at the answers' tokens only: KL(all experts || list) and how often the likeliest token is the same,
  for every count and set, with their standard errors (`kl_error`, `top1_error`; rows are independent, a row's tokens are not). Up to `CHECK_ANSWERS` answer
  tokens or `CHECK_TOKENS` tokens a set. The proposal is the smallest count inside `LIMITS` on every set whose larger ones are too; none: `proposed` is null, there is no
  `experts.json`, and the job is `done` all the same.
- A micro-batch is `PIECES` times `batch_tokens`, as for a pack. The working room is rehearsed forward only.
- `sums.npz` in the job folder is written after every micro-batch: a pause, a crash or a run out of card memory loses at most the running one.
  It is refused when the texts, the counts or the model changed; the server takes it away before a new run.
- `state.json`: `progress` {`done`, `all`} in tokens the model reads in the whole job (the check reads a text once for every list and once without), `eta_s`.
- Sizes, measured on 2026-12-26 with the guards and 384 experts: a list from 32K tokens a set is as good as one from 64K (KL differs by less than its
  error on four of five sets, by 0.005 on tools). A check of 10 to 15 rows a set is too small: knowledge had KL 0.138 on the first 1,600 tokens and 0.084 on 4,100.
- `LIMITS` lie between what is known to be good and bad, no closer: the live lists that got 1 and 2 of 6 Vietnamese facts right have KL 4.4 and 1.7 there. No
  list with a KL near 0.1 has been tried on questions yet. One of 384 with 0.059 on Vietnamese wrote 24 of 24 Vietnamese pages whole and passed as many code tasks as all experts
  within the noise (136 and 145 of 180), but wrote no faster in one chat (+3 %, 95 %: -3 to +10; 2026-12-31).
- What it cannot see: rare names, invented facts and pictures. A list is to be tried on the engine before it is trusted.

## Speed and memory

- **A pack's frozen positions** (`frozen.py`): in a text everything before the first table row that moves is the same in every round, as the model is
  causal. The first micro-batch that has a text computes it whole; what later positions read of the frozen ones (each layer's input of attention or GDN, 0.5 MB a
  position, texts that begin alike share them) then stays in RAM, and later rounds compute only the rest, with no gradient further back. A text's last token
  is never computed. Rows from 2,052 tokens on, where QSA chooses blocks, and what does not leave 16 GiB of RAM free, are computed whole.
  The store is not saved: after a pause each text is whole once more.
- **A pack's micro-batch goes through in pieces** (`PIECES`): `batch_tokens` is what the cards compute at once; four times that share one call of the
  experts a layer, whose streaming costs nearly the same for any number of rows.
- What the head reads behind the bare names in the stock model is computed once a job (`held.safetensors` in its folder).
- The working room of a card is measured before the experts are loaded: `rehearse` runs the blocks that need the most at the job's sizes. The
  experts get the rest of the VRAM, less `SPARE_MIB`.
- While PyTorch computes, the experts of the next layer are streamed ahead (`src/train/README.md`): about 0.2 GiB a card, room for 96 experts,
  which `Experts.room()` counts, so the plan of the card memory leaves it free and that many fewer experts stay resident.
- A micro-batch of up to 1,024 padded positions (`ONE_CARD`) has all its rows on the first card, the experts still on both: issuing the kernels takes
  longer than computing them there. The working room counts it.
- `log.txt` has a line `profile, ...` at step 2 and every 10 steps: where the seconds of a step went, what each card streamed, what came from the disk.
- A LoRA's gradient norm over 5 times the median of the last 50 steps gets a line `OUTLIER` in `log.txt`: the micro-batch's rows and the modules. It is clipped like any other.
- Layer outputs wait in page-locked RAM for the backward pass (`Parking`): 20 KB a token and layer, 4 GB at 4,096 tokens and 8 GB at 8,192.
- `batch_tokens` is part of what is trained, not only of the speed: 8,192 makes half the optimizer steps an epoch of 4,096.
- A run that stands still for a minute (`STALL_S`) prints its Python and native stacks and starts its own command again, from the last
  checkpoint; the third time it fails (`src/train/guard.cpp`).

## Rules worth knowing

- Learned tokens: what the model writes in assistant turns, end-of-turn token included. Without `reasoning_content` in a conversation the empty thinking
  block belongs to the prompt, as in a request with thinking off. A row with thoughts can say the `"reasoning_effort"` they were written at. A row that spells out a control token is refused, never tokenized as one.
- No job takes a row with this server's own additions to a prompt in it: the block of the owner's notes, a note's id, a call of the helper tool. Texts made
  here for training are to be asked with `"tool_choice": "none"`, which leaves them out. A thought that only paraphrases a note is not recognised.
- A micro-batch is rows of similar length padded on the right, at most `batch_tokens` positions. Rows never share a sequence, so nothing leaks between them.
- One row is never divided between the cards: a micro-batch of one long row leaves a card without dense work.
- QSA picks blocks by an argmax: no gradient goes through the choice (as in transformers); below 2,048 tokens every block is picked.
- The model routes to 10 experts a token. A release that widens the routing (`--target-k-*`) serves the adapter with more experts than it was trained with.

## Tests

`CUDA_VISIBLE_DEVICES= python -m pytest train/tests` in the trainer's venv, no GPU. `test_model.py` compares the loss and every LoRA gradient with transformers'
`qwen4_exp` on a small random model. `test_ple.py` does so for the table's rows, `test_facts.py` runs small pack jobs. A `timeout` around the tests pauses the job that runs (SIGTERM is a pause). `BASALT_TRAIN_PACK=FILE` adds the tests that read a real pack's template and tokenizer.

## Checked against the engine (2026-12-22, IQ3_S pack)

On 3,596 tokens (English, Vietnamese, code; up to 3,048 a text) the trainer in bf16 gives an NLL 0.5% below the engine's and the same top-1 on
94.5% of the tokens; two exact paths of the engine agree with each other on 95.4%. Where the target is not among the engine's likeliest, the
gap is larger and always the same way: the engine scores the tail of the Q6_K head from a 2-bit copy (docs/precision/qwen38-flash-next.md).
Finite differences on the real pack confirm the gradients to 0.1% with the routing held fixed; without that, the loss jumps when a small
change in an early layer sends a token to other experts.

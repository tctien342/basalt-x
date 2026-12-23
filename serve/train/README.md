# serve/train: LoRA training jobs

The server side of training on this machine: the jobs, their data, when the trainer may have the cards, the test of
each result and its way into the LoRA library. The trainer itself is `train/` (repo root, its own venv); nothing here
imports torch. On only with `--train` (serve.json `"server": {"train": {}}`); off, `GET /v1/train` says so.

## Files

- `manager.py` (`TrainCenter`): every operation of the pages; job verbs, upload and preparation (background),
  test set, evaluation, versions and publishing. `serve/api/train.py` is its HTTP face.
- `runner.py`: the one thread that owns the trainer process and the card hand-over; the night window.
- `loan.py` (`Loan`): the second card on loan to a knowledge pack's job: the engine's `PEER` lines, and where the card is.
- `store.py`: `<path>/jobs.sqlite` (job documents, queue order, window) and `<path>/jobs/<id>/` (the job folder of the
  trainer's contract, `train/README.md`); the settings of the window and of the lent card (`queue_settings`).
- `settings.py`: every setting of a job in one list (`SETTINGS`: key, label, help, type, range, default, group). The defaults,
  the checks, the page's fields and the chat's `get_training_options` all come from it: a new setting is one entry there.
- `data.py`: Hugging Face import and uploads to `data/raw.jsonl`, mapping to chat rows, checks, the train/eval split.
  Also the reads of the hub: the pinned revision, the card, its stated columns and rows.
  `read_parquet.py` runs as `python -I` in the trainer's venv (pyarrow is only there).
- `sources.py`: a set of 1-8 datasets (`data.source` `mix`): the hub search, the check of each source, its filtered rows in
  `data/source-<key>.jsonl` (kept while the source stays the same), and `provenance` for the test report.
- The rows of `synthetic` and the test questions are written by who was chosen for `train-rows` and `train-prompts` (`../helper.py`; default: the judge); the job keeps the rows' model as `written_by`.
- `origin.py`: how a dataset's rows were made, read from its name, tags and card by patterns: `human`, `model`, `mixed` or
  `unknown`, with the sentence it rests on.
- `evaluate.py`: the test prompts, the blind judge, the regression set.
- `../hf.py`: the `hf-token` (`<path>/secrets.json`, mode 0600). Written through POST, never answered; sent only to
  `https://huggingface.co`, never after a redirect elsewhere.
- `../engine/lora_trained.py`: `LoraLibrary.add_trained` (source type `trained`).

## Settings

`GET /v1/train/defaults` answers the list as `settings` (the rank's maximum lowered to what the engine can load). A job stores its settings
nested as the trainer reads them; requests may write `early_stop.patience` for `early_stop: {patience}` and send only what changes.
`targets` is one or more of `attention`, `gdn` (the default), `shared_expert`, `lm_head`, the names the trainer takes.

- `POST jobs/<id>/edit {config}` saves, `POST jobs/<id>/check {config}` only answers `{config, plan}`. Both refuse (400, `errors` by key)
  a value out of its range, a longest example over the batch, a rank over the engine's cap (`--lora-r-cap`, halved because two
  modules share an input, less what the base alias's adapters take) and `lm_head` when one of those adapters has it already. With `init_from`
  a missing version is refused, and so are targets or a rank other than the version was trained with (the trainer could not load it); a
  version whose report does not say is left to the trainer. Another alpha is accepted: it rescales what the version learned. A value that stays as it
  was is not checked again, so a stored job keeps what it has. A run that has begun keeps its settings until it is stopped.
- `start`, `queue` and a `resume` that begins a new run check all the settings again (400, the same `errors`), before anything is queued and the
  engine asked to sleep; so does `check`. A run that goes on from its checkpoint is not checked. A version that a queued run starts from cannot be deleted.
- `plan` (also in the job detail): `{parts, steps, tokens, seconds, tok_s, warnings:[{key, message}]}`. Steps assume batches 88 % full (the
  two real runs of 2026-12-22 had 87 and 88 %), the time the speed that the present trainer measured last (kept with a checksum of its code, else the usual 200 tokens a second); checks, pauses and the test are not in it. It warns about a warm-up,
  check or save interval that is not shorter than the run, `lm_head`, a batch larger than any run here has finished with, and a longest example that is
  not the one the data was prepared for.
- A version's `trained: {config, parts}` is read from the trainer's `report.json`: what it was trained with, whatever the job says now.

## Where rows may come from

Every import stores the dataset's commit, licence and origin; the page and the test report show them. A dataset whose
name, tags or card says it was made with Claude is refused (sets and single imports), and a row whose own `model`-like
column names Claude is left out. A card that only mentions Claude, an unknown origin and other models are shown, not
refused. The reading is a pattern match on a stranger's text: it can miss a card that says it in other words.
A set downloads at most 1 GiB a source (its first files that fit), decided from the sizes before the download, and takes
the first rows that fit the filters up to `limit`. Rows sent in `rows` are taken as written by the served model in the
chat (`data/written.jsonl`): marked synthetic, never held out.

## The cards

One trainer at a time. A knowledge pack's job takes one card and the engine stays awake ("The lent card" below). For every other job every engine goes into the deep sleep (`ServiceLoad.sleep(deep=True)`, the engine's
`SLEEP DEEP`: it gives its VRAM and much of its RAM back and its cached conversations go to disk; the experts' RAM copy
stays when there is room, so the wake need not read it; 12 GiB of RAM must stay free after it). `experts_ram` in job.json is
that copy (INFO `experts_fd`): the trainer reads the experts from it, asleep or lent, and from the pack where there is none. A request that arrives meanwhile turns the engine back before the driver has moved its state. Anything
that needs the engine again (a request, `/sleep` from outside, `/unload`, a library change) goes through
`Runner.vacate` first (`service.gpu_tenant`): `control` = pause, wait until the parked state fits back, kill after
10 s (at once while the trainer loads). The request is then served by the usual wake. Requests with `x-session-id`
`basalt-train` (the evaluation) or `basalt-canary` (the library) are not the owner's traffic.

- "Start now" / "resume": after 5 quiet seconds. Interrupted by a request: again after `idle_min` (default 10) idle.
- "Queue": in its order (`Store.line`), a paused job at its place; a pack goes behind the last pack and before the adapters (`_enqueue`), "Start now" before all, and the order set by hand stands. Only inside the window (default 23:00-07:00 Asia/Ho_Chi_Minh); paused at its end.
- Waits also for: the notes dream or curator, a library operation, an external `/sleep`, the GPU
  lock `/root/Strata/qwen4-gpu.lock`, and for night jobs `/root/Strata/fn-quiet`. A due dream pauses the run.
- After a server restart a running job is paused and goes on by the same rules.
- A trainer that runs out of card memory does not end the job: it starts again from the last checkpoint with 1,536 MiB
  more working room (`vram_reserve_mib`), at most 3 times; `why`, `log.txt` and the journal say so.

### The lent card

A pack's job (`store.is_pack`) runs beside the engine when that is the only one loaded and lends its second card (INFO `peer_lend=1`): `PEER LEND`, then the
trainer with that card alone (`CUDA_VISIBLE_DEVICES`), batches of 2,048 tokens and 12 GiB of RAM available. Else it takes the cards as an adapter's job does.
A sleeping engine is woken for it. Two settings of the server (`SERVER_SETTINGS`; in the `window` object, changed at any time):

| | `on_request: pause` (default) | `on_request: keep` |
|---|---|---|
| one chat | the job pauses, the card goes home while the answer already runs | runs beside the job, answers about 40 % slower (57 tok/s against 96, gpu/110), the job as fast as alone |
| two requests at once, 8,192 or more tokens to read, a picture | the job pauses | the job pauses |
| goes on | after `resume_after_s` (60) without a request | the same |

- A long prompt and a picture wait until the card is home, at most 25 s (`Runner.before_read`, `whole_engine`); all else starts at once on the main card. A
  parked conversation counts with all its tokens there: the bridge does not know how much of it the engine finds again.
- The trainer saves its place in the round and ends; its exit frees the card. One that still loads is killed at once: it has nothing to save.
- The card does not come back in 30 s: `/health` says so in `note`, answers go on from the main card, and the engine starts again once it is idle.
- A sleep, an unload or a library change brings the card home first (`_bring_home`).
- The page reads `runner.card` (`engine`, `lent`, `returning`; null: not for lending now), `runner.waits` (`chat`: paused for a request, goes on by itself;
  `night`: waits for its window; else null) and `runner.job`, which stays while the job is paused for a chat. A job's `hold` is `chat` for every pause that a request caused.

## States

`draft` → `preparing` → `ready` → (`queued` →) `running` → `evaluating` → `done`; `pausing`/`paused`, `stopped`,
`failed`. Each finished or stopped run adds `versions/vN`. Publishing adds (or updates) one adapter per job, status
`testing` behind a hidden alias; an older version publishes the same way (roll back). An update keeps the adapter's
testing or live status and reads its targets, rank and layers again; its description is the job's, cut to the
library's 500 characters.

## Knowledge packs

A job whose `data.source` is `knowledge` (`TrainCenter.create_pack`, from `../knowledge`) has `{"targets": ["ple_rows"]}` as its whole config: the trainer takes its own defaults. Its rows and settings are not edited here, it has
no test set and no evaluation. `versions/vN/pack.plepatch` goes into the pack library (`../engine/ple_packs.py`) with the `names` of `report.json` as its tests: "testing", on at no alias; an alias that has an older version of it on keeps
that one. When that fails, `why` says so and `publish` tries again. A job of a pack that still waits takes newer rows and keeps its place. `PACK_S` (`settings.py`) is the time told before a start; None until it is measured.

## HTTP

Routes in `serve/api/train.py`. Job detail: `{id, name, about, state, mode, progress, versions:[{v, created, step,
eval_loss, adapter_state, trained, report}], adapter, why, config, plan, data:{source, repo, config, split, revision, file, columns,
mapping, mapping_guess, rows, train, eval, max_len, tokens, train_tokens, histogram:[[upper, rows]], issues:[{level, message,
count}], preview, licence, origin}, prompts:[{prompt, rubric}], metrics:{train:[[step,loss,lr,grad]], eval:[[step,loss]]}, trainer
(state.json), log_tail}`. A set has `data.source` `mix` and `data.sources:[{repo, revision, config, split, mapping, limit,
filters:{min_chars, max_chars, language, where:{column: value}}, licence, origin:{kind, models, quote, claude}, available,
bytes, files:[read, all], read, kept, dropped:{why: rows}, train, eval}]`; `POST /v1/train/sets/plan` answers the same
sources before anything is kept, and names every bad one in `errors` (`sources[1]`). Publishing answers 202 with the summary and the library's `operation`.

## Tests

`serve/tests/test_train.py` (a fake trainer, `train/fake_run.py`, in its own process), `test_train_settings.py`, `test_train_library.py`,
`test_train_sources.py` (sets, search and origins against a fake hub), `test_train_loan.py` (the lent card: a stand-in engine and trainer).
The real hand-over needs the GPU: it is not covered by them.

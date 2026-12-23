# serve/train: LoRA training jobs

The server side of training on this machine: the jobs, their data, when the trainer may have the cards, the test of
each result and its way into the LoRA library. The trainer itself is `train/` (repo root, its own venv); nothing here
imports torch. On only with `--train` (serve.json `"server": {"train": {}}`); off, `GET /v1/train` says so.

## Files

- `manager.py` (`TrainCenter`): every operation of the pages; job verbs, upload and preparation (background),
  test set, evaluation, versions and publishing. `serve/api/train.py` is its HTTP face.
- `runner.py`: the one thread that owns the trainer process and the card hand-over; the night window.
- `store.py`: `<path>/jobs.sqlite` (job documents, queue order, window) and `<path>/jobs/<id>/` (the job folder of the
  trainer's contract, `train/README.md`); settings ranges.
- `data.py`: Hugging Face import and uploads to `data/raw.jsonl`, mapping to chat rows, checks, the train/eval split.
  Also the reads of the hub: the pinned revision, the card, its stated columns and rows.
  `read_parquet.py` runs as `python -I` in the trainer's venv (pyarrow is only there).
- `sources.py`: a set of 1-8 datasets (`data.source` `mix`): the hub search, the check of each source, its filtered rows in
  `data/source-<key>.jsonl` (kept while the source stays the same), and `provenance` for the test report.
- `origin.py`: how a dataset's rows were made, read from its name, tags and card by patterns: `human`, `model`, `mixed` or
  `unknown`, with the sentence it rests on.
- `evaluate.py`: the test prompts, the blind judge, the regression set.
- `../hf.py`: the `hf-token` (`<path>/secrets.json`, mode 0600). Written through POST, never answered; sent only to
  `https://huggingface.co`, never after a redirect elsewhere.
- `../engine/lora_trained.py`: `LoraLibrary.add_trained` (source type `trained`).

## Where rows may come from

Every import stores the dataset's commit, licence and origin; the page and the test report show them. A dataset whose
name, tags or card says it was made with Claude is refused (sets and single imports), and a row whose own `model`-like
column names Claude is left out. A card that only mentions Claude, an unknown origin and other models are shown, not
refused. The reading is a pattern match on a stranger's text: it can miss a card that says it in other words.
A set downloads at most 1 GiB a source (its first files that fit), decided from the sizes before the download, and takes
the first rows that fit the filters up to `limit`. Rows sent in `rows` are taken as written by the served model in the
chat (`data/written.jsonl`): marked synthetic, never held out.

## The cards

One trainer at a time. To start, every engine sleeps (`ServiceLoad.sleep`; 12 GiB of RAM must stay free). Anything
that needs the engine again (a request, `/sleep` from outside, `/unload`, a library change) goes through
`Runner.vacate` first (`service.gpu_tenant`): `control` = pause, wait until the parked state fits back, kill after
10 s (at once while the trainer loads). The request is then served by the usual wake. Requests with `x-session-id`
`basalt-train` (the evaluation) or `basalt-canary` (the library) are not the owner's traffic.

- "Start now" / "resume": after 5 quiet seconds. Interrupted by a request: again after `idle_min` (default 10) idle.
- "Queue": in order, only inside the window (default 23:00-07:00 Asia/Ho_Chi_Minh); paused at its end.
- Waits also for: the notes dream or curator, a library operation, an external `/sleep`, the GPU
  lock `/root/Strata/qwen4-gpu.lock`, and for night jobs `/root/Strata/fn-quiet`. A due dream pauses the run.
- After a server restart a running job is paused and goes on by the same rules.
- A trainer that runs out of card memory does not end the job: it starts again from the last checkpoint with 1,536 MiB
  more working room (`vram_reserve_mib`), at most 3 times; `why`, `log.txt` and the journal say so.

## States

`draft` → `preparing` → `ready` → (`queued` →) `running` → `evaluating` → `done`; `pausing`/`paused`, `stopped`,
`failed`. Each finished or stopped run adds `versions/vN`. Publishing adds (or updates) one adapter per job, status
`testing` behind a hidden alias; an older version publishes the same way (roll back). An update keeps the adapter's
testing or live status and reads its targets, rank and layers again; its description is the job's, cut to the
library's 500 characters.

## HTTP

Routes in `serve/api/train.py`. Job detail: `{id, name, about, state, mode, progress, versions:[{v, created, step,
eval_loss, adapter_state, report}], adapter, why, config, data:{source, repo, config, split, revision, file, columns,
mapping, mapping_guess, rows, train, eval, tokens, train_tokens, histogram:[[upper, rows]], issues:[{level, message,
count}], preview, licence, origin}, prompts:[{prompt, rubric}], metrics:{train:[[step,loss,lr,grad]], eval:[[step,loss]]}, trainer
(state.json), log_tail}`. A set has `data.source` `mix` and `data.sources:[{repo, revision, config, split, mapping, limit,
filters:{min_chars, max_chars, language, where:{column: value}}, licence, origin:{kind, models, quote, claude}, available,
bytes, files:[read, all], read, kept, dropped:{why: rows}, train, eval}]`; `POST /v1/train/sets/plan` answers the same
sources before anything is kept, and names every bad one in `errors` (`sources[1]`). Publishing answers 202 with the summary and the library's `operation`.

## Tests

`serve/tests/test_train.py` (a fake trainer, `train/fake_run.py`, in its own process), `test_train_library.py`,
`test_train_sources.py` (sets, search and origins against a fake hub).
The real hand-over needs the GPU: it is not covered by them.

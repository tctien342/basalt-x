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
- `../aside.py`: the steps that go over all rows (storing an upload or a dataset, a source, the script with its order and checks, checks and split; a knowledge source's dataset too) run in a process of their own,
  because Python in the server would hold up the chats' streams. The server downloads the files one by one (the token stays with it), answers `ask()` and shows how far it is; rows stay in files. The process ends with its step, when it is stopped, and with the server.
- `sources.py`: a set of 1-8 datasets (`data.source` `mix`): the hub search, the check of each source, its filtered rows in
  `data/source-<key>.jsonl` (kept while the source stays the same), and `provenance` for the test report.
- `../prepare.py`: the owner's script instead of a mapping (below). `data/made.jsonl` holds what it made of `raw.jsonl`, with `made.json` (script, limit, the raw file): the same is not run again. In a set each dataset may have its own, and one more chain (`data["script"]`, place `{for: "lora", job}`) goes over the merged rows of all: chats with their dataset's name in the column `source`, which a row must keep, since licence, origin and counts hang on it. Which models answered in the rows is counted for each dataset. It stays when the set's datasets are changed.
- The rows of `synthetic` and the test questions are written by who was chosen for `train-rows` and `train-prompts` (`../helper.py`; default: the judge); the job keeps the rows' model as `written_by`.
- `origin.py`: how a dataset's rows were made, read from its name, tags and card by patterns: `human`, `model`, `mixed` or
  `unknown`, with the sentence it rests on.
- `evaluate.py`: the test prompts, the blind judge (who was chosen for `train-judge`), the regression set; for an expert list also the faults that need no judge.
- `answers.py`: the answers that the model writes itself for an expert list's job (below).
- `../tokens.py`: the owner's tokens (`<path>/secrets.json`, mode 0600), written through POST, never answered. `../hf.py` sends the
  `hf-token` only to `https://huggingface.co`, never after a redirect elsewhere.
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

## Code blocks that prepare rows (`serve/blocks.py`, `prepare.py`, `ready.py`)

A script is a chain of blocks: `{"blocks": [{"id", "name", "text", "sha", "workers", "batch"?, "asks"?, "off"?}], "sha", "read"?}`. The one text of before (`{"text", "sha", "workers", "asks"?}`) is read as a chain of one block with the same checksum, so nothing is done anew for it.
A block has `def prepare(row)`, which gets a row as a dict, or `def prepare_rows(rows)`, which gets `batch` rows together (0: all of them, in one process); either returns None (left out), a dict or a list of dicts. What the last block gives is learnt from: here `{"messages"}` or `{"text"}`, or columns whose names say what they are; for a knowledge source see `../knowledge/README.md`. No imports beyond the standard library, numpy, sympy and mpmath.
At most 20 blocks. The checksum of the chain is made from what works (texts, order, batch, `read`), not from names, processes or limits. `read` is the most rows taken from the source.

- **Where it runs:** the jail of `serve/sandbox.py` (own user, no network, no host files), with limits of its own (`jail`): 512 MiB and one CPU a worker, the lowest CPU weight and `nice 19`. Only on a server started with `--mini-tools-python`, as root; otherwise the page says so.
- **Speed:** rows flow through all blocks at once. Each block has worker processes (1-24, default 8, 48 for the chain) that stay for the whole run and take chunks of at most 64 rows. A JSON line each way; `print` goes to stderr. Results come in the order of the rows; nothing is shared between rows on purpose, and a worker may be started anew at any time.
  What hands out the chunks is a process of its own (`../aside.py`); only a try and the pages of a source (2000 at most) are done in the server. Measured with one block beside 100,000 rows with a stand-in engine and four streams of 100 tokens a second: 0.6 % slower, longest gap 14 ms (in the server it was 69 % and 2.4 s).
- **Limits:** 10 s a row and 120 s a batch, then its worker is ended and goes on behind it; an hour for all; 4 MiB and 200 rows out of one row; 64 MiB for one batch; 32 KiB of text a block. A failing row is left out, counted and the first five are shown with their line; more than 20 % in one block (from 50 rows on) end the run. The error names the block.
- **Kept results** (`<folder of the source or job>/blocks/kept/`): what a block made of a row, by the checksum of the row and of the block. After a change only what is behind it is done again, and after an error what the other blocks made is still there. 512 MiB a file, 2 GiB a place. `POST /v1/scripts/again {place, block}` drops them for one block and runs.
- **The last run** (`blocks/last.json`, `run` in the draft's answer): for each block rows in, out, left out, failed, reused, seconds and three examples, also while it goes on. `enough` in the counts of a run: it ended early because as many rows had come out as were wanted.
- **Ready-made blocks** (`ready.py`, `GET /v1/scripts/ready?for=`) are such texts to begin from; `FLOWS` there are whole flows of them. A block that works on a text column also takes one of chat turns (`messages`) and then works on each turn, or on all of them together where it compares. Lines `NAME = value  # hint` at the top are their settings: the page shows them as fields. `held_out: True` in a row keeps it from training. A flow kept under a name lies in `<path>/scripts/flows/`; the ready-made ones come without an `id` and cannot be removed.
- **Our checks come after it** and it cannot switch them off: the shape of a chat, length, duplicates, the split. Rows that name Claude as their author never reach it; licence and origin stay the dataset's.
- **The draft** (`/v1/scripts`, files in `<path>/scripts/`): one for each source, uploaded file or dataset (`hub_key`: configuration and split count), with a version; a write from an older one gets 409 and the present text. After a write by the chat's agent (`by: agent`) `before` holds the owner's blocks, until the owner writes: the same ones to take the change, the old ones to undo it. `try` runs it over 20 rows and keeps before, after and counts with the draft.
  A source or job takes only a text whose last try was exactly this one, or the one it has. Blocks and checksum stay with it, the checksum also in the test report.
- What a script makes is not looked at for who wrote it: that is the owner's to say. What a model answered in it is (below).

### `ask()` (`../prepare_ask.py`)

`ask(prompt, system=None, schema=None, max_tokens=1000)` is there without an import and gives the model's text, or a dict when a JSON schema (`"type": "object"`) is given.

- **Who answers** is chosen for the job `data-script` of `../helper.py`, not in the script: an alias here or the helper, by default the judge. The question goes over the worker's pipe to the server, which makes the call: no tools, no notes, temperature 0. The script sees no address or key. Prompt and system together at most 60,000 characters, a schema 8 KiB, `max_tokens` 1-4000.
- **Beside the owner:** at the engine at most three calls at once, together with the knowledge writer's (`TrainCenter.places`); a request of the owner holds them where they are and they go on from the same token (`../background.py`), a dropped one is made again; no training job starts meanwhile (`Runner.guests`). At the helper as many as it is set to. Rows go to the workers one by one, so as many wait for the model as there are workers.
- **Limits:** `asks` = {`row`: 1-50, default 4; `run`: 1-100,000, default 5000}, kept with the block. At the limit of a row `ask` raises; at that of the run the run ends. Waiting for a model does not count as time of the row or the run. A try ends after three minutes and says what it waited for.
- **Kept answers** (`<path>/scripts/answers.sqlite`, 90 days): by checksum of the question, the settings and the model. A second run, a changed script or a run after a limit asks only what is new, and kept answers count for no limit.
- **A call that failed twice** costs its row, also when the script catches the error. When the helper is away the default alias answers.
- **Record:** a made row with an answer in it has `by` = {`model`, `at`, `date`} (the last one that answered; a script cannot set it), in `raw.jsonl`/`made.jsonl` and the split files. The counts have `asked` (calls, kept, tokens, seconds, who, rows), and the origin becomes `model` or `mixed` with the models in `script` and the card's kind in `card`.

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
- **Another pack in the engine:** a job that has begun its steps waits, with the reason in `why`, until the engine runs the pack it began on; "resume" and
  "queue" answer 409 (`Runner.barred`). One that has not begun trains on the pack the engine runs when it starts. The trainer checks the same in its checkpoint.
- A trainer that runs out of card memory does not end the job: it starts again from the last checkpoint with 1,536 MiB
  more working room (`vram_reserve_mib`), at most 3 times; `why`, `log.txt` and the journal say so.

### Preparing the data

Learning texts of knowledge sources and the ask() calls of a source's script need no window: the setting `prepare` says when the server does them by itself: `idle` (default: 20 s without a request before each new call, `PREPARE_S`, day and night),
`night` (inside the window) or `ask` (only on a click). `Runner.why_not_prepare` is that rule and the quiet file; `Writer.why_not` adds what else goes first: a sleeping engine sleeps on by day, a training job whose turn it is
starts before it (`training_first`), the owner's requests hold it (`serve/background.py`). When nothing is left, nothing keeps the engine awake. Training itself keeps the rules above.

### The lent card

A pack's job (`store.is_pack`) runs beside the engine when that is the only one loaded and lends its second card (INFO `peer_lend=1`): `PEER LEND`, then the
trainer with that card alone (`CUDA_VISIBLE_DEVICES`), batches of 3,072 tokens and 12 GiB of RAM available. Else it takes the cards as an adapter's job does.
A sleeping engine is woken for it. Two settings of the server (`SERVER_SETTINGS`; in the `window` object, changed at any time; the third is below):

| | `on_request: pause` (default) | `on_request: keep` |
|---|---|---|
| one chat | the job pauses, the card goes home while the answer already runs | runs beside the job, answers about 40 % slower (57 tok/s against 96, gpu/110), the job as fast as alone |
| 8,192 or more tokens to read | the job pauses | runs beside the job (speed not measured) |
| more than one request at work, a picture | the job pauses | the job pauses |
| goes on | after `resume_after_s` (60) without a request | after `resume_after_s` without more than one, in the next gap between two requests (`GAP`: the engine lends its card only while nothing runs) |

What counts as one (`Runner.at_work`): each request that has or waits for a slot, the server's own too (the curator, the dream, a source's texts and `ask()` calls). So one background call, or the dream with
one call after the other, runs beside the job in both modes; preparing data with two or three calls at a time pauses it. A background call that is held while the owner's request runs does not count.
Such work never waits for a pack (`training_first` says None for one), and while data are prepared no pack starts (`guests`). An adapter's job goes before it, as before.

- `night_cards: both` (default): inside the window, once nobody has asked for `idle_min` and the server has no work of its own (`_own_work`), the job moves to both cards, or starts there (the engine sleeps, batches of 6,144 tokens, about 300 tok/s
  against 192). A request wakes the engine; the job goes on beside it after `resume_after_s`, and takes both cards again after `idle_min`. The end of the window
  wakes the engine too. By day a pack never has both cards: a message to the sleeping engine had its first token after 19.4 s (gpu/212; its wake alone took 15 to 25 s in the live logs), against 0.4 s with one card lent, which is home 2.6 s after the message.
  Each move is a pause of the trainer: nothing learnt is lost, `train/facts.py` goes on inside the round with batches of the other size. `one`: it stays on the lent card.
- A picture, and with `pause` a long prompt, wait until the card is home, at most 25 s (`Runner.before_read`, `whole_engine`); all else starts at once on the main card. A
  parked conversation counts with all its tokens there: the bridge does not know how much of it the engine finds again.
- The trainer saves its place in the round and ends; its exit frees the card. One that still loads is killed at once: it has nothing to save.
- The card does not come back in 30 s: `/health` says so in `note`, answers go on from the main card, and the engine starts again once it is idle.
- A sleep, an unload or a library change brings the card home first (`_bring_home`).
- The page reads `runner.card` (`engine`, `lent`, `returning`; null: not for lending now), `runner.waits` (`chat`: paused for a request, goes on by itself;
  `night`: waits for its window; else null) and `runner.job`, which stays while the job is paused for a chat. A job's `hold` is `chat` for every pause that a request caused.

## States

`draft` → `preparing` → `ready` → (`queued` →) (`answering` →) `running` → `evaluating` → `done`; `pausing`/`paused`, `stopped`,
`failed`. Each finished or stopped run adds `versions/vN`. Publishing adds (or updates) one adapter per job, status
`testing` behind a hidden alias; an older version publishes the same way (roll back). An update keeps the adapter's
testing or live status and reads its targets, rank and layers again; its description is the job's, cut to the
library's 500 characters.

## Knowledge packs

A job whose `data.source` is `knowledge` (`TrainCenter.create_pack`, from `../knowledge`) has `{"targets": ["ple_rows"]}` as its whole config: the trainer takes its own defaults. Its rows and settings are not edited here, it has
no test set and no evaluation. `versions/vN/pack.plepatch` goes into the pack library (`../engine/ple_packs.py`) with the `names` of `report.json` as its tests: "testing", on at no alias; an alias that has an older version of it on keeps
that one. When that fails, `why` says so and `publish` tries again. A job of a pack that still waits takes newer rows and keeps its place. `PACK_S` (`settings.py`) is the time told before a start; None until it is measured.

## Expert lists

A job with `kind: experts` (`store.is_list`) trains nothing: `python -m train.prune` measures which experts the owner's texts use and proposes a list of them. No weight changes and no expert is deleted: a list is an expert mode
(`../expert_modes.py`) that an alias can choose. Data step, queue, pause, memory retries and the job folder are those of every job; its settings are `LIST_SETTINGS`, checked by `check_list`. It has no test set, no advisor and no `init_from`.

- **Answers first** (`answers.py`, state `answering`, stage `answers`). A list is measured on what the model writes itself. Rows that the served model answered (`by` of `ask()`, synthetic rows with it as `written_by`) are used as they are. Of the others up to 200
  are asked again up to their first question, with all experts (`expert_mode: full`, `adaptive_k: 0`, `missed_q2: off`), effort `medium` and the alias's own sampling, until `tokens` are there; 30 of them are held back for the check.
  Five at once, one place of the engine left free, as background calls that chats hold. **Only inside the window**, whatever the job's mode: `start` is refused while answers are missing, `queue` waits, the window's end pauses. No helper and no judge has a part in it: nothing leaves the machine.
  `data/rows*.jsonl` are the prepared rows, `data/answers.jsonl` gets each answer as it comes (also why there is none), `data/train.jsonl` and `eval.jsonl` are made of both. When all are there the trainer starts in the same night; a later run asks nothing again.
- **`job.json`** adds `least`, `counts`, `guard_share` and `guards`: `<path>/guards`, the general texts that every list is measured on too. Without that folder no list job starts (409).
- **Result:** `versions/vN/report.json` (in the job detail as `versions[].found`) and `experts-<count>.json`. `proposed` null: no size is close enough; the job is `done` all the same.
- **`publish {count?, confirm?}`** saves the list of that size (default: the proposed) as an expert mode; the job keeps `list: {id, v, count}` and a later one takes the same name. A size that did not pass needs `confirm`, else 409 names what suffers.
  **`withdraw`** removes it, refused while an alias, or a LoRA job or version, uses it. The job and that version cannot be deleted before.
- **`compare`** (optional, also by day): the published list beside all experts, by `evaluate.run` on the held-back prompts, the same alias on both sides; the judge here (`train-judge`) reads the pairs. `faults` counts answers that repeat themselves, have no end, call a tool wrongly or are in another language than the question.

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

`serve/tests/test_train.py` (a fake trainer, `train/fake_run.py`, in its own process), `test_train_settings.py`, `test_train_library.py`, `test_train_lists.py` (expert lists, from the draft to an alias),
`test_train_sources.py` (sets, search and origins against a fake hub), `test_prepare.py` (the blocks in the real sandbox: order, failing and endless rows, memory, network, several blocks, kept results, drafts, a source and a job; `Ask`: against a stand-in model), `test_ready.py` (every ready-made block in the sandbox), `test_aside.py` (the process of its own: errors, stop, nothing left when the server is killed), `test_train_loan.py` (the lent card: a stand-in engine and trainer)..
The real hand-over needs the GPU: it is not covered by them.

## Advisor

`advisor.py` (`POST /v1/train/jobs/<id>/advise`, `/v1/knowledge/sources/<id>/advise`, `{question?}`): the model chosen for the job `train-advisor` of `serve/helper.py` reads the goal, settings, figures, a few rows and earlier
versions, and answers with a verdict, points and questions. It changes nothing and nothing it says is learnt. A setting it proposes has passed the check of the owner's own settings, else it comes as `refused`. One review at a time (409).
It may have a server of its own (`advisor` of `/v1/helper`, choice `@advisor`), apart from the helper; while that is away the default alias reviews.
Tests: `serve/tests/test_advisor.py`.

# Training view

LoRA training on the machine itself, as the third view of the Models page: `/models/training` (jobs and the night queue),
`/models/training/new` and `/models/training/:id` (the setup until the first run, `?step=goal|data|test|settings|review`; then
the run, its loss, versions and reports). The server side is `serve/train`; a server without `/v1/train` gets an empty state.

- `domain.ts`: the server's shapes and everything without React (states and their actions, the settings in words, chart rows).
- The page of a job begins with its way (`wayOf`; in the list in small, `shortWay`), each stage leading to a part that is there. While it runs the run stands first, after it the version with its test and *Publish*.
- `List.tsx` jobs and queue, `Setup.tsx` + `DataStep.tsx` (columns, or a script: `features/script`) + `TestStep.tsx` the five steps, `Job.tsx` the run,
  `Versions.tsx` test reports, publish and roll back. `Beside.tsx` is shown on the packs page: what training a pack does while somebody chats, with the
  server's texts (`server_settings`), nothing on a server that sends none; its `Prepares` is in the night queue's panel: when data are prepared by themselves. `bits.tsx` is shared, `unsaved.tsx` asks before typed text is left.
- The settings step draws its fields from the server's list (`/v1/train/defaults`, `serve/train/settings.py`) and asks
  `jobs/ID/check` with every change for errors, warnings and the estimate; no range or formula is kept here. It saves only what changed.
- *Train again* and *Go on from vN* open the same setup for a job's next run (`?step=settings&from=base|vN`). From a version, its parts and rank are
  shown as fixed: the trainer can load it only into those. The page leaves the setup by itself once the run is queued.
- `ExpertList.tsx`: a job with `kind: experts`, chosen in the goal step where the server sends `list_settings`. No test set, no advisor. While answers are missing the review offers only *Queue for tonight*, as the model writes them at night only.
  Its version shows the table (kinds of text by size of the list), *Use the list of N* (a size that did not pass only after a dialog that names what suffers), then *Try it beside the full model* and *Remove the list*. The Overview's picture leaves such a job out: nothing is trained.
- `Advisor.tsx`: *Feedback from the advisor*, on a job's page, in its setup and on a knowledge source's page: a second model (Engine page, Helper model and jobs) reads what is saved (`POST .../advise`) and says what it would change. A proposed setting is saved only by its own button, and only while the job can be set up.
- A job with `pack` trains a knowledge pack: made on its source's page, no setup, no second run from here, but it can wait for the night; it counts names memorised (the trainer's `learnt`: its training sentences, no answer is looked at), and its version is in the pack library by itself (*Put it into the library* only when that failed).
- Writes: only `/v1/train/...`. Publishing a version goes through the adapter library on the server, hidden while testing.
- Related: the tokens for Hugging Face and GitHub are on the Engine page under Settings (`features/engine/token.tsx`); the chat can list, read and, after
  approval, start, pause, resume and queue jobs (`features/chat/tools.ts`), and read and change a job's settings
  (`get_training_options`, `set_training_config`, at once). The card for a start shows parts, settings, steps, time and warnings.
- The chat also makes training sets: `search_datasets`, `inspect_dataset`, `create_training_set` (one approval, several datasets, then the
  prepared job; not the training). The page shows such a set's datasets with licence, revision and origin (`Sources` in `bits.tsx`), as it
  does for a single import; it does not edit one.

A job queued by *Start now* or *Resume* (`mode: now`) reads "Starting soon". *Roll back* is offered for versions older than the one the library holds, *Update* for newer ones.

`Blocks.tsx` tells on a job's page, in every state, that the chat changed its blocks or that accepted blocks are not in the data yet, and opens them there. Using them on a queued job takes it out of the queue (the server prepares no queued job) and leads to Review, where one click puts it back; if the preparing cannot start, it is queued again.

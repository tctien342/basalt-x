# Engine page (`/engine`)

Controls the engine and shows how it is set up. Six views with their own address; Cache is in `features/cache`.

| Route | File | What |
| --- | --- | --- |
| `/engine` | `control.tsx` | models (load, unload, sleep, wake), totals and prices, the expert matrix, drafting and pauses (`activity.tsx`: a picture each, their figures in a fold; a pause is one moment with all slots that waited in it, and `app/pause-log.ts` keeps the last 60 while the page is open, because the engine tells only eight; the totals are the engine's and count each slot), scheduler, memory and cache |
| `/engine/settings` | `settings.tsx` | every engine setting in groups, the helper model and who does which small job, the tokens for Hugging Face and GitHub, the machine (`?open=speed,notes&q=&changed=1`) |
| `/engine/benchmark` | `benchmark.tsx` | four fixed prompts for each chosen alias, one alias after the other, one, two or four requests at once (runs are only held against runs of as many), a lane a prompt: one place for its figure before, during and after the run, a bar with a mark where the run before was; while they run the last minute under them; past runs as a table (all, one alias's, or the newest of each alias), with what was set for the alias then (`setup-of.ts`); best speeds since the start; "Share report" |
| `/engine/profile` | `profile.tsx` | what one output token costs, drafts included, and which step on which of the two cards, the CPU and the SSD takes the time: measure at most 32, 64 or 128 windows of the next reply (one that ends before gives what was measured) or of a test prompt, one real window as a moving time line (`profile-timeline.tsx`), lanes and steps, a column a layer, a comparison with one of the last eight results, all as text to copy |
| `/engine/log` | `log.tsx` | streamed server log: lines over time (a press goes there), progress lines of the same few shapes folded into one entry, from 1280 px every kind of warning and error beside it by its newest line; filter and level are in the address (`?show=warn\|err&q=`) |

`model-choice.tsx` (logic in `model-choice-data.ts`; server side `serve/model_choice.py`) is on Control when the server has `model-choice` and two models or more: which one runs, what the other lacks, the change and how it goes. One whose file is not on the disk but has a source is fetched after a yes that names size and room, with progress, time left and a cancel; a fetch that failed can go on or be deleted. The page asks every 3 s; while the server starts again it is offline for some seconds. Another pack of the model in use (`waits`) changes without that: the page stays connected, the question says that requests wait and that the other file is read from the disk, and how long it took the last time once that was measured (`took`).

Logic without React: `info.ts` (frame to model rows, machine facts, tables), `bench.ts` (payloads, figures, the run), `log-data.ts`
(stream, filter, folding, lines over time, kinds of lines, the weight of words, recent errors), `rig.ts`, `prices.ts`. `model-panel.tsx` shows a start as a row of marks that stand up as the weights come in, and says for some seconds that the engine is up (`useCameUp`); its `LoadButton` is the Overview's one thing to do when no model is up. `matrix-panel.tsx` shows where the routed experts are in one wide grid: layers from left to right, two columns each,
a square for about a 24th of the layer's experts, filled from the bottom by place, the busiest first. A new reading comes in from left to right behind a thin line (`swept`); the squares experts have moved into glow like embers as it passes, brighter the more they are (`squaresWith`), and cool down to their own colour. With reduced motion the picture just changes. A click or Enter enlarges a layer: a square an
expert. `matrix-draw.ts` paints either on one canvas; data and geometry are in `matrix.ts`, in whole device pixels. It asks
`GET /v1/engine/experts` every 2 s, only while the panel is on screen and the tab is shown; a 404 is said in the panel.
`home` bytes 0 and 1 are the console's Card 0 and Card 1, numbered as in the Memory panel (`nvidia-smi` order): on the
production machine Card 0 is the RTX 5060 Ti at PCI 04:00.0 and Card 1 the one at 83:00.0, and they are CUDA 0 and 1 as
long as the unit sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` and `CUDA_VISIBLE_DEVICES=0,1`; the server must send them in that
numbering. 2 is the CPU, 4 not in RAM (any other byte is shown as CPU).

`decision-alias` is a setting whose value is a name; its choices are the aliases served now, sent by the server. `loop-guard-mode` (group Loop guard, `?open=loopguard`) has words too, and its row brings `did`, what the guard did since the server's start (`guardedText`). It has nothing to do with the device guard (`guard-panel.tsx`, `?open=guard`) nor with the extra passes of the group Loop.

`settings.tsx` is the Settings view: from 1120 px the groups with their state stand at the left and the fields of one at the right, below that each group folds to its line of state; edits are collected, then sent together. In the middle of a long prompt the engine answers
after many seconds: the server then gives what it said before with `as_of_s`, and `as-of.tsx` says so in the settings, the matrix, the profile and the caches; a change waits, and the bar says that it does. A row is
in `settings-fields.tsx`: `LiveRow` for what can change now, `FixedRow` for the start words (`hot: false`), which are facts without a control. Under "Memory for 2-bit copies" either has `copies-strip.tsx`: how full the memory is, the way to a new size, and the hit rate of the last seconds and since the start (figures and words in `src/lib/copies.ts`, shared with the Overview). A hit rate is of the misses a copy was allowed to serve; with none asked for there is no rate.
**All words are in `settings-text.ts`**, in the page's order: group, label, the line that is always visible, what more and less does, cost,
when to change it, and for a start word the engine's own default, which the server does not send. `settings-text.test.ts` reads the
server's field names from `src/**/settings.cpp` and `serve/engine_settings.py`, with the production config's start words, and fails for one without words. What was measured for a setting or a switch of `exp` is in `settings-measured.ts`: the visible line, the day, the circumstances
for the fold and, where it may not hold today, why (`older set-up`, `another model`). A new setting needs a measurement there or `NOT_MEASURED`, else the same test fails; a figure is said there and nowhere else. After a change of the model file, the cards or the RAM: mark what was measured before as older. A field unknown here is
still shown, with its raw name and the server's help. Values, checks, units (32768 MiB is set as 32 GiB, and sent as MiB) and "old → new"
are in `src/lib/engineSettings.ts`, which the chat tools share. A server without `/v1/engine/settings` answers 404 and the view says so. `setup.tsx` adds the machine
to the last group. A `Panel` inside `InPanel` (helper, tokens) brings its content without a second frame. `recent-errors.tsx` exports
`RecentErrors` for the Overview.

The benchmark's report (`ReportDialog.tsx`): one run or up to eight as a picture on a background of `features/picture`, or as Markdown. `report.ts` has all that it says, for both: the writing figure is the harmonic mean of the three texts (as if each had as many tokens); the
fastest writer comes first; per cent go by the run of the model itself, or by the oldest when that is not there once; a setting that all have is said once, one that differs stands at its alias; busy engine, estimates and runs that were not measured alike are said in the picture. `picture.ts` lays out words,
figures and bars (`plan`) and draws them (`draw`): no cards, everything on one line at the left, the ground free at the right or, when tall, above. Writing and reading have a scale each. The bars of writing are built of square blocks like the mark, a said number of tokens a second each (`blocksFor`; the last one is as
wide as what is left). One run alone goes from red to amber by its speed; several have a colour each from `HUES`, a set for dark and one for light grounds. After a change there, run the dataviz validator again (neighbours for the colour-blind, 3 to 1 to the ground). A run keeps its colour while others come and go (`seated`). What made a run fast is kept with it: `setup` is the alias's own (`setupOf`), `speedups` the engine's (`speedupsOf`), and the
page collects both as it starts. Only what works on these prompts counts: not the loop, which needs thinking, nor "Short prompts in Performance", as the document is longer than that.

The Profile view reads `GET /v1/engine/profile` when it is opened, and every 500 ms only while something is measured. `profile-data.ts` has its logic: a **window** is one pass through the model
and writes `tokens` tokens, so every figure "a token" is the window's divided by them. The steps with `path` follow one another and add up to the window; the second card, the CPU and the SSD work beside them
and are never in that sum (in the columns by layer they hang downwards). Words for a step are in `STAGES` there; one without words is shown with its raw name. `profile-draw.ts` paints the time line: once whole, then in each frame that
picture with what goes on now; the playhead crosses what is shown in 8 s, stands still with reduced motion, off screen and in a hidden tab. Results are kept in the browser (`basalt.profile`) without their window.
The test prompt is always the same; its reply is let go of when the windows are measured, and when it is too short the measurement is switched off again, so that it does not go on with somebody else's reply.

`helper-panel.tsx` (logic in `helper.ts`; server side `serve/helper.py`) sets up the helper model and chooses, job by job, the helper or an alias; a job
changes at once. The jobs stand by area (the label before its colon), with a search when there are more than `MANY` and the avatar of who does each. A
job says what it needs to be otherwise than the alias has it (`ownText`), and offers only who can do it. The token is typed there only and never comes back.
`WhoDoes` names the choice on the pages where such a job is started (Knowledge, Notes, Training, an alias's Try it, Context and Thinking, Auto generate); its
link opens the list at that area. The chat's `set_job_model` changes a job after approval, but not those that check the chat itself (`GUARDS` in chat/tools.ts); the helper itself is set up on the page only.

`search-panel.tsx` (server side `serve/web_tools.py`) sets the address and token the chat searches the web with, in the group Access; saving asks every source behind it once and shows which ones the chat can choose.

Depends on the shared kit, `useEngine()`, `api` and `usePoll`. Side effects: `POST /v1/model-choice`, `/v1/load`, `/v1/unload`, `/sleep`,
`/wake`, `/v1/cache/clear`, `/v1/engine/settings`, `/v1/helper`, `/v1/web` (reads `/v1/engine/experts`), `/api/pricing`, `/api/totals-reset`, `/v1/engine/profile`, and the benchmark's and the profile's `/v1/chat/completions`. Results
of the benchmark are kept by the server (`/v1/benchmarks`, `serve/benchmarks.py`).

Tests: `__tests__/` (logic, the write controls and the Settings view against a fake `fetch`, `RecentErrors`).

`token.tsx`: one card a token of `serve/tokens.py`, from the table `TOKENS` (whose it is, what it is for, what the help says, what goes on without it). A further token is one more row there; its
service's name and the numbers of its check (`left`, `limit`, `reset`) are shown the same way. No tool of the chat reads or sets one.

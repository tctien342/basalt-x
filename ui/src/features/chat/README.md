# features/chat: the Chat page and the quick chat

One conversation with the engine, with tools that read the engine and change notes, aliases, adapters, skills and settings.

- Entry points: `index.tsx` (`#/chat`, `#/chat?new=1` starts empty) and `quick.tsx` (`<QuickChat/>`, mounted once by the
  shell; it loads `panel.tsx` and the rest only when opened).
- `store.ts` the conversation, streaming and the tool loop; `tools.ts` tool schemas and calls; `words.ts` a call as one line;
  `web.ts` which web addresses may be read; `hub.ts` what Hugging Face says about LoRA adapters
  and whether the engine can run one (its lists mirror `serve/engine/lora*.py`); `status.ts` what the chat is doing, in one state; `waiting.ts` what a question waits for (waking, a slot, how far its prompt is read), from the engine's state; `conversation.tsx`, `composer.tsx`, `chat.css` the view.
- `orb.tsx`, `orb.css` the orb: ready, reading, thinking, writing, a tool at work, waiting for you, reply ready, failed. It is only a picture, so its state stands beside it in words, or in the button's name. On the round button
  the three states that wait for the user also show their word; "reply ready" and "failed" go when the conversation is seen.
- `stream.ts` draws a growing answer. Text before the last safe place is drawn once and left behind, so an update costs the same however long the answer is; the result is the same as drawing all of it (`stream.test.ts` compares every step).
  The row being written has the key of the message it becomes, so nothing is drawn anew at its end. While a reply is written: no mask over the scroll area, no gliding, no moving part that is not its own layer. Each of these was measured and cost more than the faster drawing had saved.
- `cockpit.tsx` what stands around the conversation on the page. `Stage` marks the room of the 3D picture (`src/scene`): large on the start screen, in the column beside the conversation later, so the picture moves there with the first question.
  `Side` (from 1280 px) has the way of the reply and the engine's speed and loads; on a narrower window the way stands in one row over the message field while a reply runs, and there is no picture meanwhile. Nothing in the column moves by itself: the figures change with the engine's reading, once a second. With a bar that ran all the time, or a clock of its own, the 95th-percentile frame of a streamed answer was 20 to 40 % longer. Behind the text the picture's light is kept faint (`.chat-plate`, on the start screen `.chat-lead`).
- `way.ts` adds up how long a reply read, thought, used tools and wrote, over all its rounds, as this page saw it; waiting for the user's yes is in none of them. It is not saved with the conversation.
- Depends on `features/overview/readings.ts` (what the engine does, in words and figures), `api.chat.stream`, `api.models`, `api.skills`, `lib/md`, `lib/storage`.
- Side effects: saves to localStorage `basalt.chat.v1` (the engine's wire messages, at most 200, plus a `meta` field that is
  not sent). Note, alias and adapter strength or table-bits writes are sent at once (a change of bits is waited for, and so is its Undo); an adapter's testing/live status, settings (also the engine's own,
  `get_engine_settings` / `set_engine_settings` over `/v1/engine/settings`, with an Undo that sends the earlier values), alias deletion and adding or removing an
  adapter only after Approve. A training job's settings (`set_training_config`) are changed at once, as nothing runs until its start is approved; Undo sends the earlier values. The adapter tools read `huggingface.co` from the browser, with no credentials and no referrer.
  `inspect_lora` takes a repository or a pasted link, compares the base model it was made for with the library's (`runs`: no with a ground, check when unclear) and
  returns the declared datasets, the card's usage and training parts and the numbers of a small `trainer_state.json`; pickles are never opened.
- On the Knowledge and Training pages a question goes to the engine with one line that says what is open (`openNote`, kept in the message's `meta.open`). `script_read`, `script_write` and `script_try` work on the draft of its Python script and on the fields of the open dialog (`features/script/open.ts`) and need no approval, as nothing goes to work by them; at most five tries for a script in one answer.
  `create_training_set` and `add_knowledge_source` take a tried draft with `script: true` and show it with rows before and after on the approval card. While a dialog of these pages is open the round button sits in its head beside Close (`components/ui/beside.ts`), and the chat opens on the left.
- `web_search` and `web_fetch` (over `/v1/web`, `serve/web_tools.py`) only read. Which of them the server has, and the sources to choose from, is asked with every
  question (`webTools`); without a search address there is only `web_fetch`, on an older server neither. A read that failed, whoever refused it, tells the model that the page was not read. Any public address may be read (the
  server refuses private ones). Once a stranger's text stands in the conversation, an address that the model put together itself could carry something out: then only what the user, a search or a page
  wrote, the user's sites, a site's front page and some large public sites (`OPEN`) are read at once, and a card asks for any other (`reading` in `web.ts`). At most ten searches and pages for one answer; those of one round run side by side. The pages stand under the call as links.
- `WRITES` in `tools.ts` lists every tool that writes something lasting. Once a result with a stranger's text (`strangers` in `web.ts`: searches, pages, model cards, dataset rows) stands in the
  conversation, those that otherwise write at once show a card with all they would write, and `runTool` sends nothing without a yes. A new tool belongs in `WRITES`, or in the list of readers in `__tests__/writes.test.ts`, which fails for one that is in neither.
- Tests: `scripts/test-ram.sh 512 45 src/features/chat/__tests__/web.test.tsx src/features/chat/__tests__/writes.test.ts src/features/chat/__tests__/chat.test.ts src/features/chat/__tests__/lora.test.ts src/features/chat/__tests__/stream.test.ts src/features/chat/__tests__/waiting.test.ts src/features/chat/__tests__/way.test.ts`
  (fake `fetch`, no engine, no Hugging Face).

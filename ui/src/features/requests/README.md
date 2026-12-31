# Requests page (`#/requests/:id?`, `#/requests/sessions/:session?`)

What the engine was asked and what it answered: the list of recent requests and a reader for one of them.

- `index.tsx`: the page, the list, polling, routes and keys. `Reader.tsx`: summary, conversation, tools, raw bodies. `Journey.tsx`: the four stages of a request
  (waiting, reading, thinking, writing) and, in the list, the thin line that shows where its time went. Thinking and writing share one part of the line.
  While a request runs the engine gives no times at all: the reader notes between which two looks each stage began (`watch`). Looks up to 2 s apart give a time;
  else (it came late, had no slots yet, or the tab was hidden) it says "up to", the most the stage can have been.
- A running request opens at its end and stays there while the reader does. On a wide and tall window the summary does not scroll.
- A row is named by the first words of its question (`asked` from the monitor), by its model on a server that does not send them. The server's own calls say only that.
- While nothing was asked, the reader's place (on a phone the list's) shows how to ask: `FirstRequest` of the Overview.
- `model.ts` (no React): counts, states, reading a conversation from a request body (also one cut short), matching.
- Data: `GET /api/monitor` every 0.7 s while something runs, else 2 s; `?id=` for the open request, once when it is over.
  The engine stream (`useEngine`) adds what the monitor lacks: tokens and speed of a running request (its slot) and
  the finish reason of a recent one that has no `engine`. Both are matched by model, path and start time within 1 s.
- Writes: `POST /api/monitor/clear`, behind a confirmation, and `POST /api/monitor/clients`.
- Kinds (`kindOf`): chats, raw completions, the server's own background work (named after its task) and decisions. Without a log the server keeps the last 100 of each kind,
  so many decisions push out no chat. The list is filtered by state, kind and alias (`?show= &kind= &model=`) and by text. A decision shows its questions and how sure
  the model is of yes. The reads ahead of the next chat's prompt (`serve/warm.py`) are not requests and are not listed.
- A running request shows its last words in the list; open, only the new text is fetched (`output=`, `reasoning=`: how much the page has), five times a second.
- Kept for 7 days (`serve/request_log.py`): the list, its filters, counts and search are the server's (`limit= kind= model= state= find=`, `groups`, `more`), 100 rows and 100 more
  (`before=` the last one's start) by itself near the end, or with "Show older". A request opened later shows what it showed when it ended: the engine's own account of it (`engine`: finish reason, mode, slot, drafts, experts) and the
  time of each stage (`wrote_s`: when the answer began) are kept with it. Files in a request are not kept, only a note such as "[image/png, 120 KB]". "Clear list" deletes them all.
- While it runs the server shows 131,072 characters of a request; the conversation is shown up to the cut and says so.
- What the model looked up in its knowledge stands in the thinking; it is taken out of the text and shown under it as questions and passages (`features/knowledge/LookedUp.tsx`).
- The thinking mode (`ranInOf`: `thinking_mode` of the slot, then of `engine`), only when it was chosen here or is not the one asked for: "auto: xhigh" with how sure, "auto: medium, then xhigh" with after how many tokens, "low" with what was asked for.
- Which template leads the thinking (`ledOf`: the slot's `thinking_template` while the request runs, `engine.thinking_template` afterwards): the row has its name behind a bulb, while it runs with the phase ("dev-build, 2 of 3"),
  "picking a template" or "no template picked". The summary says the same with a link to the template, how sure the pick was or why there is none. Nothing stands there for a request without one, nor for a running one on a server whose slots do not say it. The conversation has the odds and the time of the decision, and shows the tokens of each phase against its budget, and how many headings were put in or put off.
- The tools that the engine ran itself (`steps` of a request) stand in the thinking where they were made: `pieces` in `trace.ts` cuts the text at their offsets, `OwnCalls.tsx` shows what ran, how long, and on a click what it was given and gave.
  The line that the server writes while one runs ("⏳ Running …") is taken out by `src/lib/waiting.ts`, also in the chat, where it becomes the words over the thinking.
- Sessions (`Sessions.tsx`): one row a conversation, `GET /api/monitor?sessions=1` every second while one runs, else 3 s. The reader is one list of steps (`stepsOf`): question, prompt read, thinking, tools on the engine,
  tools on the client with the result that came with the next request, answer. `spent` says who took the time; what a person took to ask again is in none of it. Running, only the requests from the first open one on are fetched (`after=`); earlier ones come with `before=` when one scrolls up.
  Over the steps stays a strip (`Strip.tsx`, `marksOf`): a square for each step, one row each for the user, the model (its left part blue where a prompt was read) and the tools (on the engine bright, on the client dark, failed red). It marks where one reads; a click or the arrow keys go to a step.
  The server puts requests together (`serve/talks.py`) by the client's session header, else by what was said. Requests from before that are in no conversation.
- **Who asked** (`who: {id, name, kind, version}` of a request and a session, worked out by `serve/clients.py`): `Logo.tsx` shows the logo in the colour of the text, `logos/` has the files, where they are from and their licences (`LICENSES.md`).
  A client without a logo has ours when it is a web page, else a terminal. In the filter, one line that scrolls sideways, each one whose sign is not its own has its name beside it. All that say only a library or nothing (`other` in `whos`) are one entry at the end, "Other", and `who=other` asks the server for them; a row and the reader still say what is known. A new client: a rule there with its source, and here a file and its id in `logos/index.ts`.
- Coming back to a tab, the session or request that was open is where one left it, with the same folds (`place` of `Follow` and `LongList`). One that is opened from the list begins at its newest end, a finished request at its start.
- **Naming a client** (`Client.tsx`, both readers): one that says only its library has `from: {key, place}`, and "Name this client" (`POST /api/monitor/clients`) gives all that comes from there a known client or a name of one's own (id `name:…`). It can be taken back.
- **Filters** (`Filters.tsx`, both tabs): client, state, alias, words, and kind for requests (`?who= &show= &model= &find= &kind=`). They stand in the address; who goes back to a tab by a link that names nothing finds the filters and the opened one again,
  but the newest if that had opened by itself. While another answer is on its way the old rows stay, dimmed after 150 ms (`List.tsx`, class `late`); an answer to an older question is dropped by `usePoll`.
- **Long lists**: `components/ui/long-list.tsx` draws only the rows near the view, of any height, and keeps what one reads in its place when rows come, go or grow above it (`lib/long-list.ts` has the arithmetic). What was opened in a row is kept by `useStay`, not `useState`, for the row goes when it is out of sight.
  `Follow` is the scroll area that opens at its end and stays there until one scrolls up. `listed.ts` keeps the rows of each tab that were read (5,000 at most) while the page is open.
- **Contents**: `kinds.ts` says what a text is (JSON, a difference, a command, a file in its language), `Content.tsx` draws it: `Prose` is Markdown as in the chat, `Given` and `Output` are what a tool got and gave, `Sheets` a raw body in pieces. *Rendered | Source* is kept in this browser.
  Texts are strangers': no HTML of theirs runs, and a picture from outside is a link. Files were never kept: a line says what stood there.
- To see it with 5,000 requests and a session of 1,000 steps: `/dev/requests.html#/requests` (`dev/requests.tsx`).
- Tests: `__tests__/`, run with `bash scripts/test-ram.sh 512 45 <file>`.

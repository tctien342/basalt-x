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
- Writes: `POST /api/monitor/clear`, behind a confirmation.
- Kinds (`kindOf`): chats, raw completions, the server's own background work (named after its task) and decisions. Without a log the server keeps the last 100 of each kind,
  so many decisions push out no chat. The list is filtered by state, kind and alias (`?show= &kind= &model=`) and by text. A decision shows its questions and how sure
  the model is of yes. The reads ahead of the next chat's prompt (`serve/warm.py`) are not requests and are not listed.
- A running request shows its last words in the list; open, only the new text is fetched (`output=`, `reasoning=`: how much the page has), five times a second.
- Kept for 7 days (`serve/request_log.py`): the list, its filters, counts and search are the server's (`limit= kind= model= state= find=`, `groups`, `more`), 100 rows and 100 more with
  "Show older". A request opened later shows what it showed when it ended: the engine's own account of it (`engine`: finish reason, mode, slot, drafts, experts) and the
  time of each stage (`wrote_s`: when the answer began) are kept with it. Files in a request are not kept, only a note such as "[image/png, 120 KB]". "Clear list" deletes them all.
- While it runs the server shows 131,072 characters of a request; the conversation is shown up to the cut and says so.
- What the model looked up in its knowledge stands in the thinking; it is taken out of the text and shown under it as questions and passages (`features/knowledge/LookedUp.tsx`).
- The thinking mode (`ranInOf`: `thinking_mode` of the slot, then of `engine`), only when it was chosen here or is not the one asked for: "auto: xhigh" with how sure, "auto: medium, then xhigh" with after how many tokens, "low" with what was asked for.
- Which template leads the thinking (`ledOf`: the slot's `thinking_template` while the request runs, `engine.thinking_template` afterwards): the row has its name behind a bulb, while it runs with the phase ("dev-build, 2 of 3"),
  "picking a template" or "no template picked". The summary says the same with a link to the template, how sure the pick was or why there is none. Nothing stands there for a request without one, nor for a running one on a server whose slots do not say it. The conversation has the odds and the time of the decision, and shows the tokens of each phase against its budget, and how many headings were put in or put off.
- The tools that the engine ran itself (`steps` of a request) stand in the thinking where they were made: `pieces` in `trace.ts` cuts the text at their offsets, `OwnCalls.tsx` shows what ran, how long, and on a click what it was given and gave.
  The line that the server writes while one runs ("⏳ Running …") is taken out by `src/lib/waiting.ts`, also in the chat, where it becomes the words over the thinking.
- Sessions (`Sessions.tsx`, `Views.tsx` switches): one row a conversation, `GET /api/monitor?sessions=1` every second while one runs, else 3 s. The reader is one list of steps (`stepsOf`): question, prompt read, thinking, tools on the engine,
  tools on the client with the result that came with the next request, answer. `spent` says who took the time; what a person took to ask again is in none of it. Running, only the requests from the first open one on are fetched (`after=`); "Show earlier steps" asks `before=`.
  Over the steps stays a strip (`Strip.tsx`, `marksOf`): a square for each step, one row each for the user, the model (its left part blue where a prompt was read) and the tools (on the engine bright, on the client dark, failed red). It marks where one reads; a click or the arrow keys go to a step.
  The server puts requests together (`serve/talks.py`) by the client's session header, else by what was said. Requests from before that are in no conversation.
- Tests: `__tests__/`, run with `bash scripts/test-ram.sh 512 45 <file>`.

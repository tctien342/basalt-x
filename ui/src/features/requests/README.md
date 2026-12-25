# Requests page (`#/requests/:id?`)

What the engine was asked and what it answered: the list of recent requests and a reader for one of them.

- `index.tsx`: the page, the list, polling, routes and keys. `Reader.tsx`: summary, conversation, tools, raw bodies. `Journey.tsx`: the four stages of a request
  (waiting, reading, thinking, writing) and, in the list, the thin line that shows where its time went. Thinking and writing are not timed apart by the engine, so they show tokens and share one part of the line.
  While a request runs the engine gives no times at all: the reader notes between which two looks each stage began (`watch`). Looks up to 2 s apart give a time;
  else (it came late, had no slots yet, or the tab was hidden) it says "up to", the most the stage can have been.
- A running request opens at its end and stays there while the reader does. On a wide and tall window the summary does not scroll.
- A row is named by the first words of its question (`asked` from the monitor), by its model on a server that does not send them. The server's own calls say only that.
- While nothing was asked, the reader's place (on a phone the list's) shows how to ask: `FirstRequest` of the Overview.
- `model.ts` (no React): counts, states, reading a conversation from a request body (also one cut short), matching.
- Data: `GET /api/monitor` every 0.7 s while something runs, else 2 s; `?id=` for the open request, once when it is over.
  The engine stream (`useEngine`) adds what the monitor lacks: tokens and speed of a running request (its slot) and
  the finish reason of a recent one. Both are matched by model, path and start time within 1 s.
- Writes: `POST /api/monitor/clear`, behind a confirmation.
- Kinds (`kindOf`): chats, raw completions, the server's own background work (named after its task) and decisions. The server keeps the last 100 of each kind,
  so many decisions push out no chat. The list is filtered by state, kind and alias (`?show= &kind= &model=`) and by text. A decision shows its questions and how sure
  the model is of yes. The reads ahead of the next chat's prompt (`serve/warm.py`) are not requests and are not listed.
- A running request shows its last words in the list; open, only the new text is fetched (`output=`, `reasoning=`: how much the page has), five times a second.
- The server keeps 131,072 characters of a request; the conversation is shown up to the cut and says so.
- Tests: `__tests__/`, run with `bash scripts/test-ram.sh 512 45 <file>`.

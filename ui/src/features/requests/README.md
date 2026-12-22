# Requests page (`#/requests/:id?`)

What the engine was asked and what it answered: the list of recent requests and a reader for one of them.

- `index.tsx`: the page, the list, polling, routes and keys. `Reader.tsx`: summary, conversation, tools, raw bodies.
- `model.ts` (no React): counts, states, reading a conversation from a request body (also one cut short), matching.
- Data: `GET /api/monitor` every 0.7 s while something runs, else 2 s; `?id=` for the open request until it finishes.
  The engine stream (`useEngine`) adds what the monitor lacks: tokens and speed of a running request (its slot) and
  the finish reason of a recent one. Both are matched by model, path and start time within 1 s.
- Writes: `POST /api/monitor/clear`, behind a confirmation.
- The server keeps 131,072 characters of a request; the conversation is shown up to the cut and says so.
- Tests: `__tests__/`, run with `bash scripts/test-ram.sh 512 45 <file>`.

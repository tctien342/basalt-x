# serve/infinity: a conversation of any length

The part of a conversation that no longer fits becomes notes in front of the messages that stay word for word. The client sends its whole history with every request; what is folded is found again by a digest of what was said. No thread, no engine and no model in here: the server gives a tokenizer, a model call and a warm-up as functions and decides when they run.

## The entry (`core.py`)

```python
inf = Infinity(Store(path), count, hide, read, tell)  # count(text) -> tokens; hide: without the owner's keys; read(message): what the server makes of it, only counted; tell(text): a line for the log
turn = inf.settle(messages, base, fixed, model)       # base 262144 or 524288; fixed: tokens of the system text and the tools
send(turn.messages)                                   # the very same list object until the first fold
if turn.work:                                         # a fold is due, or one whose server died goes on
    turn.work.run(model, warm)                        # beside the reply, in the caller's thread; or step by step: work.step(model, warm)
```

- `turn(messages, base, fixed)` never waits. With `turn.sync` the messages do not fit and the fold has to come first; `settle` does that itself and calls the model only then. Without a `model` the notes come from the log at once.
- `model({"messages", "schema", "max_tokens"}) -> str`: thinking off. The question stands behind the messages of the conversation, so their cache serves; only when those do not fit, or the list of very many short messages behind them, does it hold the old part itself. An exception leaves the fold where it is: the next request that finds it goes on (at once in a new process, else after `LEASE`). The caller sets the time limit of a call, says with `Work.touch()` that a long one goes on, and with `Work.leave()` that nobody goes on: then the next request does, at once. A fold takes two bad or unanswered replies for a piece, then the notes of that piece come from the log. A `ValueError` of the model (its answer was cut off) or a `TimeoutError` counts as such a reply. Why a reply was no use goes to `tell(text)` and into the fold's row (`job.refused`: `part`, `try`, `why`, `tokens`), never a word of the conversation, and the second question names it and asks for a shorter answer.
- `settle`, `run` and `step` take `alone=True` when the model that writes has not read the conversation (another alias was chosen, the job `chat-folds` of `../helper.py`): each question then brings its part of the messages along. It costs that alias the reading of the part, and the conversation's own cache stays as it is.
- `warm(messages)`: the engine reads the folded prompt ahead. When the fold is `ready`, the next `turn` uses it.
- `Turn.fold` and `Work.info` are the chunk field `context_fold` (`after` 0: not known yet), `Turn.lanes` is the answer of `GET /v1/context/<conversation>`, `Turn.problem` says why it cannot work (the messages are then untouched or too many), `Turn.notice` is for the user (the rules take more than their share).
- A full disk ends no chat: `turn` goes on with the notes that are there and says so in `notice`; only when the messages no longer fit is it a `problem`.
- `look(messages, base=None)` gives the same lanes for a saved chat and writes nothing; None: never folded. The chat may be ahead of the folded state or behind it.
- What the console puts behind a question (`[Open on the user's page: ...`) is in no digest, since the saved chat has it not.
- `search(messages, query)`, `open(messages, id, limit)`: the two tools (the id comes as `ref`: `id` is the call's own in the server's helper). `TOOLS` are their definitions and `NOTE` the lines for the system text; both must be there from the first request on, or adding them costs the cache. A request without them says so (`turn(…, tools=False)`): then the notes name no tool and ask to say what is not in them. The fold keeps that choice for its reading ahead.
- `forget(messages, others)` deletes a conversation; what `others` (its main chat, its forks) begin with too stays; `Store.tidy()` the old ones (30 days, 4 GiB), to be called now and then.

## How it works

| File | |
| --- | --- |
| `history.py` | Turns, their `source` (without picture links and blocks of the client), the digest chain, where a cut keeps calls and results together, what the user wrote themselves (`spoken`) |
| `budget.py` | The share of each lane. **`GROW` is the threshold**: a fold is due when the word-for-word end is `GROW` steps over its budget. Upper limits grow with the base above 256K |
| `tree.py` | Nodes and `shrink`: details to a label, 4 to 8 neighbours of one level to a node, then the store of old notes; `grow` is the way back for a larger base |
| `fold.py` | Where to cut, the pieces, the new state and its gates |
| `summary.py` | The question, its JSON schema, the gates on the reply, the notes from the log |
| `render.py` | `State` and its text; clipping of single messages |
| `machine.py` | The states of a fold and which may follow which |
| `store.py` | SQLite (WAL, 0600). Each step of a fold is one transaction |
| `search.py` | Words with and without diacritics (FTS5) |

- **Ids are ranges**: `#m12-140` is the note about the messages 12 to 140, `m12` a message. Nothing has to be numbered, and an id leads to the log also without its note.
- **Labels of joined notes are written by code** from the titles and the failed directions of the tasks in them. The model is asked once per piece, never about its own notes.
- **Messages are clipped only in a folded conversation**: a tool's result over `spill`, any other over the budget of the end, with the head, the end and the id. When one round of calls alone is too large, the limits go down until it fits.
- **Notes from the log keep the user's words**: the oldest and the newest messages of the piece in turn, each clipped, as far as one note has room.
- **What the user set stays also when the model leaves it out**: their sentences with a number or a decision that no field of the model's notes says go into the facts word for word, the oldest first, at most 16 of a piece.
- **The question is in English and every text of the answer is bounded** by the schema, so no answer runs on to its limit; the notes are in the language of the user's messages. The ranges of tasks that overlap or leave a gap (work that goes to and fro) are put right by code.
- **Rules** come from the model as quotes and must stand in what the user wrote outside every tagged block. Without a model, sentences that forbid or demand something are taken. Only a quote of the user ends one. They are never dropped.
- **Two conversations with one beginning share its notes.** All that is stored comes from the text under the digest: what a client put into tagged blocks is in no note and not in the file. `open` shows a message as the asking client sent it.
- An edit before the cut: the newest state whose digest still holds, else the whole text. A state for another base is fitted without a model.
- The recurrent state of a model cannot be cut at any place: a fold that only adds notes keeps the text before them, but the engine profits only from a snapshot near there.

Tests: `serve/tests/test_infinity.py` (`INFINITY_CASES=10000 INFINITY_JOBS=8` for the large run), `test_infinity_summary.py`, `test_infinity_sim.py` (as a program it compares thresholds).

# Knowledge view

Documentation and files the server keeps up to date, as a view of the Models page beside Adapters: `/models/knowledge` (the sources)
and `/models/knowledge/:id` (one source; `?page=` opens what was read of a page). The server side is `serve/knowledge`; a server
without `/v1/knowledge` gets an empty state. *Train a pack* on a source makes a job of the Training view (`Job.tsx` there shows it).

- `domain.ts`: the server's shapes and a source in words. `bits.tsx`: the two feeds (1.5 s while something is read, else 10 s) and `useDo`.
- `Add.tsx`: a link is looked at first (`/v1/knowledge/look`), then added; or files. `Dataset.tsx`: for a dataset on Hugging Face its columns, split, first rows, what is left out and why, and who made it, looked at again with every other choice; or a script instead of the columns (`features/script`), which a source's page has too. `Files.tsx`: the picker and the uploads, one after another.
- `List.tsx` the sources, `Source.tsx` one of them: pages, interval, versions.
- Which model writes and which checks is chosen on the Engine page (`features/engine/helper-panel.tsx`); the list says who it is (`WhoDoes`).
- `Learning.tsx`: the learning text and who wrote it (languages, how many facts, again after a change), why one that the server writes by itself has not begun (`waits`, with *Not now*), a page's facts with their quotes, and *Train a pack*: how many facts, how long
  (or that it was never measured) and what the engine does meanwhile are said before it starts, at once or tonight; the switch beside it (`retrain`) lets the night train it again after its text changed.
- `FactList.tsx`: all facts by what becomes of them (in the pack, to look at, weak name, did not fit, known, repeated, dropped), each with its line and link; pin, edit, drop, or say that a doubtful one holds.
- `packData.ts`, `Packs.tsx`: the packs (`/v1/ple`, `?alias=` and `?pack=` in the route): on or off and a strength per alias, saved when the slider is let go; the rows
  that packs share and which one is stronger; versions with their tests, one click to another one; the names that wake a pack, the ones not memorised marked so, read from its source as long as that still has the text the pack was taught (an imported pack carries none); import; below them what training a pack does while somebody chats (`features/train/Beside.tsx`). Nothing is shown when the engine takes no packs.
- A page's text is a stranger's. It is drawn by `lib/md.ts`, which makes no raw HTML and loads no picture.
- The chat has `list_knowledge`, `add_knowledge_source` (the card comes before the link is asked for anything), `check_knowledge_source`,
  `set_job_model` (with approval; who writes or checks) and `write_learning_text` (`features/chat/tools.ts`).
- Writes: only `/v1/knowledge/...` and `/v1/ple/...`.

# Knowledge view

Documentation and files the server keeps up to date, as a view of the Models page beside Adapters: `/models/knowledge` (the sources)
and `/models/knowledge/:id` (one source; `?page=` opens what was read of a page). The server side is `serve/knowledge`; a server
without `/v1/knowledge` gets an empty state. The training that makes a pack from the learning text is not here yet.

- `domain.ts`: the server's shapes and a source in words. `bits.tsx`: the two feeds (1.5 s while something is read, else 10 s) and `useDo`.
- `Add.tsx`: a link is looked at first (`/v1/knowledge/look`), then added; or files. `Files.tsx`: the picker and the uploads, one after another.
- `List.tsx` the sources, `Source.tsx` one of them: pages, interval, versions.
- `Authors.tsx`: which model writes and which checks, for all sources: this engine or an OpenAI-compatible server (address, key, model, calls, thinking, temperature, a test
  with one page). It says that the pages' text goes there and warns when the address is public. A key is typed here only and never comes back.
- `Learning.tsx`: the learning text and who wrote it (languages, how many facts, again by night), and a page's facts with their quotes.
- `FactList.tsx`: all facts by what becomes of them (in the pack, to look at, did not fit, known, repeated, dropped), each with its line and link; pin, edit, drop, or say that a doubtful one holds.
- `packData.ts`, `Packs.tsx`: the packs (`/v1/ple`, `?alias=` and `?pack=` in the route): on or off and a strength per alias, saved when the slider is let go; the rows
  that packs share and which one is stronger; versions with their tests, one click to another one; the names that wake a pack, read from its source as long as that still has the text the pack was taught (an imported pack carries none); import; below them what training a pack does while somebody chats (`features/train/Beside.tsx`). Nothing is shown when the engine takes no packs.
- A page's text is a stranger's. It is drawn by `lib/md.ts`, which makes no raw HTML and loads no picture.
- The chat has `list_knowledge`, `add_knowledge_source` (the card comes before the link is asked for anything), `check_knowledge_source`,
  `set_text_author` (with approval; takes no key) and `write_learning_text` (`features/chat/tools.ts`).
- Writes: only `/v1/knowledge/...` and `/v1/ple/...`.

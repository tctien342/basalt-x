# Knowledge view

Documentation and files the server keeps up to date, as a view of the Models page beside Adapters: `/models/knowledge` (the sources)
and `/models/knowledge/:id` (one source; `?page=` opens what was read of a page). The server side is `serve/knowledge`; a server
without `/v1/knowledge` gets an empty state. It keeps sources only: no pack is made from them yet.

- `domain.ts`: the server's shapes and a source in words. `bits.tsx`: the two feeds (1.5 s while something is read, else 10 s) and `useDo`.
- `Add.tsx`: a link is looked at first (`/v1/knowledge/look`), then added; or files. `Files.tsx`: the picker and the uploads, one after another.
- `List.tsx` the sources, `Source.tsx` one of them: pages, interval, versions.
- A page's text is a stranger's. It is drawn by `lib/md.ts`, which makes no raw HTML and loads no picture.
- Writes: only `/v1/knowledge/...`.

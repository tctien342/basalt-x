# Knowledge view

Documentation and files the server keeps up to date, as a view of the Models page beside Adapters: `/models/knowledge` (the sources)
and `/models/knowledge/:id` (one source; `?page=` opens what was read of a page). The server side is `serve/knowledge`; a server
without `/v1/knowledge` gets an empty state.
A source has two uses, each without the other: an alias **looks things up** in it (`knowledge` of the alias, the tool `internal_search_knowledge`), or a **pack** is trained on it. A server that cannot look up sends no `index`, and all of this stays away: the view is then as it was with packs alone. *Train a pack* on a source makes a job of the Training view (`Job.tsx` there shows it).

- `domain.ts`: the server's shapes and a source in words. `bits.tsx`: the two feeds (1.5 s while something is read, else 10 s) and `useDo`.
- `Add.tsx`: a link is looked at first (`/v1/knowledge/look`), then added; or files. `Dataset.tsx`: for a dataset on Hugging Face its columns, split, first rows, what is left out and why, and who made it, looked at again with every other choice; or a script instead of the columns (`features/script`), which a source's page has too. `Files.tsx`: the picker and the uploads, one after another.
- `List.tsx` the sources, each with its way in small; `Source.tsx` one of them: the whole way on a strip (`wayOf`, each stage leads to its part of the page), then the step that is due.
- `lookUp.ts` (no React): the state of a source's index in words, the found words and the piece of text that is shown, pieces of a page that share words, and a call of the model as the server writes it into the thinking (`lookedUp`; the format is the server's `serve/knowledge`: a changed line there is read as plain text here, never lost).
- `Uses.tsx`: both uses side by side on a source's page and in a row; the line `about`, which the model reads; and "Text by Claude is in it" (`origin_note`): such a source has `trainable: false`, says why (`why_not`) and offers no step towards a pack. Taking the mark away asks first and sends `sure`. A pack is a choice: `wants_pack: false` (`noPack`; the default of a new source) shows one button, "Make a pack", and none of the steps, facts or texts. With `true` the learning text is written by itself in the hours of the setting `prepare`; nothing is trained without `train` or `retrain`. `pack` of a source is another thing: the plan of its training.
- `Search.tsx`: *Try a search* on one source or over all (`?ask=`); a passage opens with its neighbours, two are asked for on each side to know whether there is more. `LookedUp.tsx`: the calls of a model, for the Requests page and the chat.
- An alias's sets are chosen in its form (`features/models/AliasKnowledge.tsx`), with the rules for packs from `packData.ts` (`edited`, `withEdits`).
- `due.ts` says which step that is (read, write, train, switch on, or nothing), `Next.tsx` shows it first and large: what will happen, with which settings, about how long, and the button. The source's details stand at the right.
- Which model writes and which checks is chosen on the Engine page (`features/engine/helper-panel.tsx`); the list says who it is (`WhoDoes`).
- `Learning.tsx`: the learning text that was written, by whom and from what, its settings (`WriteDialog`), the blocks behind the facts that a model picked (`fact_script`, place `at: "facts"`: they work at the next writing, before the sieve),
  and the switch `retrain`, which lets the night train the pack again after its text changed.
- `FactList.tsx`: all facts by what becomes of them (in the pack, to look at, weak name, did not fit, known, repeated, dropped), each with its line and link; pin, edit, drop, or say that a doubtful one holds.
- `packData.ts`, `Packs.tsx`: the packs (`/v1/ple`, `?alias=` and `?pack=` in the route): on or off and a strength per alias, saved when the slider is let go; the rows
  that packs share and which one is stronger; versions with their tests, one click to another one; the names that wake a pack, the ones not memorised marked so, read from its source as long as that still has the text the pack was taught (an imported pack carries none); import; below them what training a pack does while somebody chats (`features/train/Beside.tsx`). Nothing is shown when the engine takes no packs.
- A page's text is a stranger's. It is drawn by `lib/md.ts`, which makes no raw HTML and loads no picture.
- The chat has `list_knowledge`, `search_knowledge` (reads; what it finds is a stranger's text), `set_alias_knowledge` (the whole list of an alias, after a card), `add_knowledge_source` (the card comes before the link is asked for anything), `check_knowledge_source`,
  `set_job_model` (with approval; who writes or checks) and `write_learning_text` (`features/chat/tools.ts`).
- Writes: only `/v1/knowledge/...` and `/v1/ple/...`.

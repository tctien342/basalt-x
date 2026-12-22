# Models page

Routes: `/models` (alias list), `/models/aliases/:name` (one alias, or `new`; `?from=` starts a copy), `/models/adapters`,
`/models/skills`.

- `index.tsx`: the page, its three views and the polls (aliases and skills 10 s, adapters 5 s, 1 s during an operation).
- `domain.ts`: types and rules without React (grouping, the alias form, server message sections, adapter states, add form).
- `AliasList`, `AliasEditor`, `TryIt`, `Adapters`, `Skills`: the views. `Strength.tsx` is the one strength control; `stream.ts` reads
  one test reply; `bits.tsx` has copy and Markdown.

Writes go through `api.lora` and `api.skills`; every delete, remove, adapter update and leaving an unsaved alias asks first.
An adapter's default strength is saved without asking, with Undo; an alias stores a weight only where it differs from it.
The server's rules are in `serve/engine/lora_library.py` and `serve/skills.py`.

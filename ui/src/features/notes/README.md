# Notes page

Route `/notes/:category?/:note?` with `?q=`, `?kind=`, `?tag=`, `?new=1`. Server side: `serve/notes_api.py`.

| File | Holds |
|---|---|
| `index.tsx` | The page: route, loads, writes with Undo, keys (`/ j k e n Esc`), unsaved-text guard |
| `model.ts` | Logic without React: paths, places, search groups, request bodies, history changes, dream times |
| `data.ts` | `useLoad`: refetch when the version moves, keep the last answer |
| `Places.tsx` | Projects column (a select below 1280 px) and the global block meter |
| `List.tsx` | Note and inbox rows, chips, pager |
| `Reader.tsx` | One note: text, facts, history, delete dialog |
| `Follow.tsx` | "Follow this?" for a global preference (yes, keep as data, delete), and what was answered (`POST /notes/decide`) |
| `Editor.tsx` | Edit and new-note form |
| `InboxNote.tsx` | What the agent wrote beside what the curator made of it |
| `AskSheet.tsx` | A question in plain words: the notes found, and what was searched folded below (`POST /notes/search`) |
| `ProjectSheet.tsx`, `DreamSheet.tsx` | Project line and aliases; dream state and past runs |

Data is polled through `/notes/stamp` (3 s, 2 s while a dream runs) and refetched only when the stamp moves.
Note text is always rendered as text, never as markup.

Tests: `bash scripts/test-ram.sh 512 45 src/features/notes/__tests__/*.test.ts*`

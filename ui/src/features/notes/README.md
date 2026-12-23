# Notes page

Route `/notes/:category?/:note?` with `?q=`, `?kind=`, `?tag=`, `?new=1`. Server side: `serve/notes_api.py`.

| File | Holds |
|---|---|
| `index.tsx` | The page: route, loads, writes with Undo, keys (`/ j k e n Esc`), unsaved-text guard |
| `model.ts` | Logic without React: paths, places, search groups, request bodies, history changes, dream times |
| `data.ts` | `useLoad`: refetch when the version moves, keep the last answer |
| `Places.tsx` | Projects column (a select below 1280 px) and the global block meter |
| `List.tsx` | Note and inbox rows, chips, pager |
| `DreamBand.tsx` | The dream while it runs: its five stages, and for 12 s after it what it did. Shown only while somebody watches a run |
| `Reader.tsx` | One note: text, facts, history, delete dialog |
| `Follow.tsx` | "Follow this?" for a global preference (yes, keep as data, delete), and what was answered (`POST /notes/decide`) |
| `Editor.tsx` | Edit and new-note form |
| `InboxNote.tsx` | What the agent wrote beside what the curator made of it |
| `AskSheet.tsx` | A question in plain words: the notes found, and what was searched folded below (`POST /notes/search`) |
| `ProjectSheet.tsx`, `DreamSheet.tsx` | Project line and aliases; dream state and past runs |

The list is a `Rows`: a note that is written, merged or dreamed arrives, moves or leaves there, and a row whose `updated` changed lights up once.
On a phone kind, tag and order are three selects in one row, and the question and the dream stand aside while a note is open.

Data is polled through `/notes/stamp` (3 s, 2 s while a dream runs) and refetched only when the stamp moves.
Note text is always rendered as text, never as markup.

Tests: `bash scripts/test-ram.sh 512 45 src/features/notes/__tests__/*.test.ts*`

# features/script

"Prepare with Python": the owner's function `prepare(row)` for a knowledge source or the data of a training job (server: `serve/prepare.py`, `/v1/scripts`).
`index.tsx` has `ScriptSheet`: the draft from the server, a text area with line numbers, templates, "Try on 20 rows" with before and after, and the button that puts the script to work, which waits for a try of exactly this text.
`domain.ts` has its types, the templates and the sentences. Used by `features/knowledge` (`Add.tsx`, `Source.tsx`) and `features/train` (`DataStep.tsx`), which send the script with their own request.

The draft has a version: a write that was made from an older one is refused (409), and the sheet offers the newer text without dropping what was typed.

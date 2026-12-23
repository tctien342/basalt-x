# features/script

"Prepare with Python": the owner's function `prepare(row)` for a knowledge source or the data of a training job (server: `serve/prepare.py`, `/v1/scripts`).
`index.tsx` has `ScriptSheet`: the draft from the server, a text area with line numbers, templates, "Try on 20 rows" with before and after, and the button that puts the script to work, which waits for a try of exactly this text.
When the text has `ask(` in it, the sheet also shows who answers (`WhoDoes`, chosen on the Engine page), the limits of questions a row and in all, and after a try what the questions cost and an estimate for all rows (`costText`).
`domain.ts` has its types, the templates and the sentences. `open.ts` is what the chat beside the page knows of it: a page or dialog registers what is open (`useOpenPage`: the place, a name, the fields the chat may change, how to change them); `changeFields` changes them and `MovedFields` shows the change with Accept and Undo. It lives in this browser tab only. `changed` tells the page that the chat changed a script or a job on the server.
Used by `features/knowledge` (`Add.tsx`, `Source.tsx`) and `features/train` (`DataStep.tsx`), which send the script with their own request.

What is typed is kept in the draft after a moment (`write`, one after the other). A change of the assistant's comes with the text from before it (`before`): the sheet shows the lines that differ (`diffLines`) with Accept and Undo, and the script goes to work only after that. The draft has a version: a write that was made from an older one is refused (409), and the sheet offers the newer text without dropping what was typed.

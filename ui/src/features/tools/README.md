# Tools page

The tools the server runs itself while a model writes (`internal_*`): the built-in ones and those made here in Python. Server: `/v1/tools`; what an alias has is in the alias form (`features/models/AliasTools.tsx`).

Routes: `/tools` (all of them), `/tools/runs` (the last calls, `?name=` for one tool), `/tools/new`, `/tools/internal_x` (the editor).

- `index.tsx`: the page and its views. `feed.ts`: the catalog (10 s) and the runs (5 s). Whoever reads one feed gives it the same options: a sleeping and a waking reader of one feed start each other for ever.
- `domain.ts`: types and rules without React: the form (`draftOf`, `bodyOf`), what is wrong with it (`problems`), the arguments of a try, what differs between two versions, and what an alias has (`isOn`, `withTool`: it keeps only its differences from the default).
- `List.tsx`: a plate for each tool with its two switches, saved at once with Undo. `Runs.tsx`: the last runs. `DeleteTool.tsx`, `History.tsx`: delete and the versions, also of a deleted tool.
- `ToolEditor.tsx`: the form; the code is typed in the text area of `features/script`. `TryTool.tsx`: a form made of the parameters, and what came out.

What is typed is never replaced by itself. A newer version of the tool is taken over only when nothing was typed or only its switches differ; else (and after a 409) a panel asks which text goes on. Leaving with unsaved text asks.

A "System" tool runs commands on the server as the low-privilege user the server names, and the page has no password: the editor says so where the kind is chosen. Trying it runs it for real.

The chat beside the page works on the open tool (`tool_read`, `tool_write`, `tool_try`, `tool_save` in `features/chat/tools.ts`, through `useOpenPage`). What it writes is shown as a change with Accept and Undo. Each save, and each try of System code, needs a yes in *Ask* and in *Auto*.

Without a server that has them: `/dev/tools.html#/tools` on the preview; `dev/tools-server.ts` makes the answers up, for the tests too (`__tests__`, `features/models/__tests__/tools.test.tsx`, `features/chat/__tests__/server-tools.test.ts`).

# Tools page

The tools the server runs itself while a model writes (`internal_*`): the built-in ones and those made here in Python. Server: `/v1/tools`; what an alias has is in the alias form (`features/models/AliasTools.tsx`).

Routes: `/tools` (all of them), `/tools/runs` (the last calls, `?name=` for one tool), `/tools/shared` (the state all tools share), `/tools/new`, `/tools/internal_x` (the editor). Skills stand beside them at `/skills` (`features/models/SkillsPage.tsx`): under `/tools/` a tool could have that name.

- `index.tsx`: the page and its views. `feed.ts`: the catalog (10 s) and the runs (5 s). Whoever reads one feed gives it the same options: a sleeping and a waking reader of one feed start each other for ever.
- `domain.ts`: types and rules without React: the form (`draftOf`, `bodyOf`), what is wrong with it (`problems`), the limits, the arguments of a try, the line the model reads and the call it writes (`promptLine`, `exampleCall`: as `serve/tool_prompt.py` has them), a draft that is still being written (`soFar`, `coming`), what differs between two versions, and what an alias has (`isOn`, `withTool`: it keeps only its differences from the default). `FINDS_ALL` tells the assistant what is installed; it follows `serve/tools_kit.sh`.
- `signature.ts`: reads `def run(...)` out of the code, says where it differs from the list of parameters, and brings one to the other. No parser: what it cannot read it leaves alone.
- `List.tsx`: a plate for each tool with its two switches, saved at once with Undo; `internal_search_knowledge` has none, as an alias has it exactly when it has a set to look up in (`isByKnowledge`). `Runs.tsx`: the last runs. `DeleteTool.tsx`, `History.tsx`: delete and the versions, also of a deleted tool.
- `Start.tsx`, `starts.ts`: a new tool begins with what it should do, for the assistant, or with one of five that work as they stand, or empty. Each start brings what its try begins with.
- `ToolEditor.tsx`: the form, in the order one thinks: what it does, what the model fills in (`Params.tsx`), the code (typed in the text area of `features/script`) with where it runs, a try (`TryTool.tsx`), who has it (`WhoHasIt.tsx`, first on the page after a new tool was saved). Display name and limits stay closed until they are needed. `Preview.tsx`: the tool from the model's side.
- `State.tsx`: what a tool keeps between runs, under its editor, and with the same panel what all tools share (`SharedView`, which also names the tools that use it). Read again when the catalog shows another amount or another run (`mark`).
- `assistant.tsx`: the page's questions to the chat (`threads.ask`), what it is at, and what it said. The chat need not be opened, except for its cards and questions; then a button on the page says so.

Limits (`timeout_s`, `memory_mib`, `cpus`): an empty field is `null`, no limit, the default for both kinds. They hold for a try too. A try shows how long it runs; Stop, or leaving the page, aborts the request, and the server ends the run.

State: in `run()`, `state` is a dict of the tool's own and `shared` one of all tools, there only when the tool's field `shared` is `read` or `write`. `state_mib` (10 when the field is empty) stands with the limits, but is always a number. The entries are no part of the tool: a change of one is saved at once, and a value that is typed and not saved counts as unsaved text of the page. An entry over 16 KiB comes only when it is opened. A value with a whole number past 2^53 would come back rounded, so it can only be removed here. A try names the saved tool, works on a copy of its state and shows what it would have kept. The assistant gets the keys, not the values.

What is typed is never replaced by itself. A newer version of the tool is taken over only when nothing was typed or only its switches differ; else (and after a 409) a panel asks which text goes on. Leaving with unsaved text asks.

A "System" tool runs commands on the server as the low-privilege user the server names, and the page has no password: the editor says so where the kind is chosen. Trying it runs it for real.

The chat beside the page works on the open tool (`tool_read`, `tool_write`, `tool_try`, `tool_save` in `features/chat/tools.ts`, through `useOpenPage`). A new tool is seen filling in while the assistant writes it, and stands in the editor itself; with *Create tool* or a request for a repair the person takes it. Any later change is shown as the lines that went and came, with Accept and Undo. The error of a failed try reaches the assistant through `tool_read`, not in the user's words: it may hold a stranger's text. Each save, and each try of System code, needs a yes in *Ask* and in *Auto*.

Without a server that has them: `/dev/tools.html#/tools` on the preview; `dev/tools-server.ts` makes the answers up, for the tests too (`__tests__`, `features/models/__tests__/tools.test.tsx`, `features/chat/__tests__/server-tools.test.ts`).

`Environment.tsx`: the button and dialog of the owner's environment variables (`/v1/tools/env`), also on the Skills page and in both editors. A hidden value is read from the server only when it is shown or copied.

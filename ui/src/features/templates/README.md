# Chat templates, a view of the Prompting page

`#/templates`, `#/templates/original`, `#/templates/ID`; `?side=preview|checks|try|versions|use|docs` is the part beside the text, `?new=1` opens the form of a new one. A chat template is the Jinja text that makes the model's prompt out of a conversation. The server keeps them, renders and checks them (`/v1/chat-templates`, `serve/api/chat_templates.py`).

| File | What it does |
|---|---|
| `domain.ts` | What the server answers, ids, limits, the order of checks, places (lines and columns count code points), a conversation of one's own as JSON or out of a chat |
| `jinja.ts` | Reads a template while it is typed: tags, blocks and their partners, names it sets and where they hold, what stands at a place. It never throws on half a text |
| `offers.ts` | What is offered at a place and what is said about a word, from `/words` and the names of the text itself |
| `codemirror.ts`, `JinjaEditor.tsx` | The editor, loaded when a template is opened, on the base of `features/script/base.ts`. A narrow screen, and a browser where it does not load, has the plain one |
| `latest.ts`, `useLatest.ts` | Asks the server a moment after typing, and at once for any other change; only the answer to the newest question is shown |
| `turns.ts`, `Prompt.tsx`, `Preview.tsx` | The prompt by turns and pieces, tokens, the difference from the original's, the choice of a conversation and its settings |
| `drafts.ts`, `Leave.tsx` | Unsaved texts in `localStorage`, so they outlive a crash and are the same in every tab; the question when one leaves |
| `runs.ts`, `Try.tsx` | The same questions to the original and to this one |
| `sections.ts`, `Docs.tsx` | The docs cut into sections; a word opens the section that names it between backticks, a check the one with the heading ``Check `id` `` |
| `Library.tsx`, `Studio.tsx`, `Checks.tsx`, `Versions.tsx`, `Use.tsx`, `Diff.tsx`, `actions.tsx`, `feed.ts` | The page |

- The preview, the checks and a try use the text on screen, saved or not. An alias gets the saved one.
- A save sends the version that the draft was made from. When it moved on (409 with `template`), both texts are shown and one chooses. When an alias uses it and a check stops it (409 with `checks`), nothing is saved.
- A fix of a hint belongs to the text that was checked. The editor moves it along with what was typed since; where its place itself was changed it is refused.
- A try sends `console` and `bare`, so no notes, knowledge or private tools take part, and nothing is written into the chats. A tool that the model calls is shown and never run. `chat_template_source` carries an unsaved text. Leaving the page stops the reply.
- "Use" writes `defaults.chat_template` of the alias at once and keeps its other defaults. `chat_template_problem` of the alias says why the original is used instead.
- `Prompt.tsx` has a colour for each kind of text (`COLOR`), always with its name in the list above and at the turn.
- Files whose names differ only in the case of a letter confuse bun, so `turns.ts` and `sections.ts` are not called after their views.
- Also used by the alias form (`features/models/ChatTemplate.tsx`).

Look at it without a server: `dev/templates.html` (see `ui/README.md`). Tests: `__tests__/`, on the made-up server of `dev/templates-server.ts`.

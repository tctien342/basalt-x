# Thinking, a view of the Prompting page

`#/thinking`, `#/thinking/new`, `#/thinking/NAME`: templates that lead the thinking of a reply. A template is a list of headings, each with its share of a token budget. The model begins the first phase in its own words, and that heading is only its name. The server puts the next heading in when a phase has used its share and a paragraph ends (`serve/thinking_templates.py`). The model writes everything else.

| File | What it does |
|---|---|
| `domain.ts` | The template and the draft of it, shares that always sum to 1, the checks (keys as the server names a field), medians |
| `stream.ts` | One streamed reply: text, marks of the server (`thinking_steer`), tokens of each phase, and what was put in apart from what the model wrote |
| `runs.ts` | The runs of this session (20 at most, in memory). One run asks both sides at once; several go one after another and take turns at being first |
| `drafts.ts` | Unsaved drafts, in `sessionStorage`; `new` is the one without a name |
| `feed.ts` | The list from the server every 10 s; `missing` on an older server |
| `WhichOne.tsx`, `Odds.tsx` | Asks the engine which of several templates it would pick for a message (`POST /v1/thinking/pick`), and the odds; the Requests page has them too |
| `Library.tsx`, `Editor.tsx`, `Preview.tsx`, `Try.tsx`, `UsedBy.tsx`, `Bar.tsx`, `actions.tsx`, `Num.tsx`, `samples.ts` | The page |

- A try sends the draft on screen as an object in `thinking_template`, and `"free"` for the side without one, so an alias's own template never gets into the comparison. Replies that were stopped or failed are not in the figures.
- Counts with `~` are estimates from the length of the text, until the server says the number (a phase that ended, the last chunk).
- A reply that gets no text for 2 s says that it still writes: the server sends nothing while the model writes a private tool call.
- Leaving the page stops the replies. "Use it for an alias" is saved at once, through `defaults.thinking_template` of the alias; the other defaults stay. An alias with one template gets it replaced; to a list it is added, or taken from it (`namesOf`, `valueOf` in `domain.ts`). `about` answers "When should it be used?": the engine picks by that line.
- A phase has its colour by its place (`--p0` to `--p5`), always with its number or heading beside it.
- Also used by: the alias form (`features/models/ThinkingTemplate.tsx`), the Requests page (`PhaseUse`), the chat's `thinking_*` tools. Its `thinking_try` starts a run here (`startRun` gives the run as it ended) with `bare`: the asked model gets none of the server's private tools. Leaving the studio stops that run too, and the agent does not start one while another runs.

Look at it without a server: `dev/think.html` (see `ui/README.md`). Tests: `__tests__/`, on the made-up server of `dev/think-server.ts`.

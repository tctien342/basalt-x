# Javis chat — orb + Chat tab on the AI SDK, tools, markdown (2026-12-21/22)

Chat agent report for the Javis UI rebuild (plan Task 7). Worktree `wt-javis`,
branch `javis-ui`, on `.30`. Scope: `ui/src/features/chat/*`, `ui/src/lib/md.ts`
(adapted, not re-authored — see §3), `strings.ts` chat/orb keys, `storage.ts`
ChatV1Message widening, `test-setup.ts` stream globals, `AppShell.tsx` orb
mount, `index.css` chat block + glass-scrim merge. The shared worktree carried
parallel-agent churn throughout (console/monitor/notes/aliases); every
clobbered shared file is recorded in §6.

## Verdict

**Task 7 complete; all gates green.** The orb and the `/chat` tab bind ONE AI
SDK `Chat` instance; the transport speaks the bridge's OpenAI-compatible SSE
with the vanilla tool loop inside it (19 tools, Approve/Reject gating, Undo
cards, 12-round cap); the conversation persists under `basalt.chat.v1` with the
vanilla migration + tidy semantics; the orb is the §8 state machine with a live
region and reduced-motion rules.

| Gate | Command | Result |
| --- | --- | --- |
| Unit (chat scope) | `bun --smol test src/features/chat src/lib/__tests__/md.test.ts` | 43 pass / 0 fail (chat 14, chatUi 9, orbState 7, md 13) |
| RAM budget | `scripts/test-ram.sh 512 45` | chat.test 86 MB, chatUi 199 MB, orbState 8 MB, md 84 MB — all ok |
| Types | `tsc -b` | chat scope clean; 2 remaining errors are the console agent's WIP (BenchPanel/RequestsView) |
| Build | `bun --smol --bun vite build --outDir .build-chat` | exit 0 (see §4 for sizes) |
| Ports | `test_web_chat.cjs` / `test_web_md.cjs` / `test_web_orb.cjs` | behaviour ports: chat 14, md 13, orb 7 + UI half in chatUi |

## 1. Spike decision — AI Elements vs A2UI (plan T7 step 1)

**Adopted: AI Elements through the shadcn registry** (`bunx shadcn add message
message-scroller code-block collapsible trace bubble item empty field
attachment` → `src/components/ui/*`, new deps `@shadcn/react` + `shiki`).

- The shadcn-registry AI Elements are **primitives, not a full stack**:
  Message/MessageContent/Bubble/Collapsible layout pieces + MessageScroller
  (autoscroll/pending-scroll from `@shadcn/react`) + CodeBlock (shiki). No
  bundled markdown renderer — so **md.ts stays the markdown surface** for
  assistant text and reasoning, exactly as the plan's port requires.
- Composition used: user = `Message align=end` + `Bubble`; assistant =
  `Message` + `MessageContent` with `Collapsible` reasoning, `MarkdownView`
  (md.ts `createView`), tool blocks; the conversation log is a `role="log"`
  div with the vanilla near-bottom stick rule.
- **A2UI (a2ui.org) evaluated, rejected**: it is a generative-UI protocol —
  the agent streams a declarative UI document. The bridge speaks
  OpenAI chat-completions only, and the two card kinds this console needs
  (Approve: endpoint+body+buttons; Undo: batch) are fixed interactive shapes.
  Mapping tool calls into A2UI documents would add a second rendering stack
  and protocol for two cards; the primitives + md.ts cover every surface with
  the glass tokens.
- **ui-sdk behaviors (virtualizer/reorder) evaluated, not adopted**: the
  ≈200-message cap keeps a plain scroller fast; MessageScroller already gives
  autoscroll. Reorder has no consumer yet. Recorded here per the plan.

## 2. Architecture

- `features/chat/chatStore.ts` — the one `Chat` instance (`createChat()`),
  conversation persistence (basalt.chat.v1, ≈200 msgs, vanilla `tidy` repair:
  transcript starts at a user turn, orphan tool calls answer
  `{"error":"interrupted"}`; vanilla wire-shape messages migrate on load),
  `stopChat`/`newChat`, `orbInput`/`phaseOf` derivations, `roundCapHit`.
- `features/chat/chatSettings.ts` — NEW leaf module (settings store, model
  check, find-skills preload, status line, reset hook). The transport and the
  store both read it; splitting it killed the import cycle (a first attempt at
  `sendAutomaticallyWhen`-driven rounds + `onToolCall` produced a TDZ crash and
  an endless resubmit loop — the SDK folded every round into one message).
- `features/chat/bridgeTransport.ts` — **the vanilla turn semantics live
  here**: one `sendMessages` = one stream = up to `MAX_ROUNDS` (12) rounds.
  Per round: POST `/v1/chat/completions` (stream, tools, tool_choice auto,
  temp 0.7, reasoning_effort max, system prompt first), SSE → UIMessageChunk
  (`text-start/delta/end`, `reasoning-*`, `tool-input-*`, `tool-output-*`,
  `finish`; deltas carry `delta`, not `text` — a silent "undefined" bug caught
  by the ported tests). Tool calls run inside the loop (Approve gating via the
  pending-approval registry), each answered, then the wire grows; the 12th
  round still answers its calls, then the cap status shows. `reconnectToStream`
  returns null (no resumable streams). Errors surface as an `error` chunk
  (401 → the LOCKED hint); an explicit Stop is not an error.
- `features/chat/tools.ts` — the 19 tools verbatim (schemas + RUN):
  `get_stats` (cut/fit trim under 6 KB), notes (slim + 8-revision history),
  `change_setting` (SETTINGS validators before the card), aliases
  (validate-first; server validation is the source of truth; weights rules),
  skills; `delete_alias` Approve card with "Delete alias {name}?" and
  declined → `{declined:true, message:"declined by user"}`; `change_setting`
  reject → `{rejected:true}`. The approval registry is a `useSyncExternalStore`
  store the orb counts and the Approve cards resolve.
- `features/chat/orbState.ts` — the pure truth table (approval > busy >
  error-when-closed > idle) + per-state accessible names + title swap.
- UI: `ChatOrb` (52px, `data-state` looks ported from chat.css onto the
  tokens, aria-expanded/controls, polite live region while collapsed —
  "approval needed"/"the request failed"/"reply ready", reduced-motion kills
  the sweeps but keeps rings/dots/words; hidden on `/chat`), `ChatPanel`
  (floating glass tier; bottom sheet <520px; Escape collapses, focus returns
  to the orb), `ChatSurface` (settings row + log + status + composer; Enter
  sends, Shift+Enter newlines; shared by orb and tab), `ChatMessages` +
  `ToolCards` (ApproveCard/NoteUndoCard/AliasCard), `MarkdownView` (md.ts
  `createView`; `useChat({chat, throttle: 50})` mirrors the vanilla RENDER_MS).
- `AppShell` mounts `<ChatOrb/>` (shell-level floating surface).

## 3. md.ts — adopted, not re-authored

The aliases agent landed their own `lib/md.ts` port of the same vanilla module
(`createView`/`renderMarkdown` API) for their TestCard, noting "the chat tab
reuses it". One renderer beats two: `MarkdownView` and `md.test.ts` were
adapted to that API (the port of `test_web_md.cjs` — 13 tests, including the
EVIL safety set, fences+Copy, streaming tail-keep — runs against it). The
`src/chat/` stray directory from an scp arg slip was deleted.

## 4. Build

`bun --smol --bun vite build --outDir .build-chat` — exit 0 in 1.08 s:
`.build-chat/assets/index-B9QyNp1I.js` **1,223.72 kB (gzip 371.30 kB)**. The
>500 kB chunk warning is the whole-app bundle (react-router + recharts + AI
SDK + shiki via CodeBlock) — a code-splitting decision for the wave gate, not
a chat regression. `tsc -b` is clean for the chat scope; the two repo-wide
errors are BenchPanel/RequestsView WIP in the console agent's scope.

## 5. Tests ported

| Vanilla | Port | Notes |
| --- | --- | --- |
| `test_web_chat.cjs` | `__tests__/chat.test.ts` (14) | request body (stream/tools/order/temp/effort/system/model-first-row), tool loop, get_stats trim, 12-round cap, approve-before-send, reject payloads, bad settings, note undo output, migration + interrupted repair, ≈200 cap on save, LOCKED via UI test |
| `test_web_md.cjs` | `lib/__tests__/md.test.ts` (13) | all assertions against happy-dom + the real md.ts |
| `test_web_orb.cjs` | `__tests__/orbState.test.ts` (7) + `chatUi.test.tsx` (9) | truth table + names; UI half: orb button/aria, open→focus, collapse/Escape→focus return, settings row (effort max, temp 0.7), /chat tab, Approve card flow, 401 status line, CSS contract (52px, per-state rules, tokens, reduced motion, <520px sheet) |

## 6. Shared-worktree churn (recorded for the next agent)

- `strings.ts` clobbered twice by parallel writes (chat/orb keys lost once, the
  `t()` tail lost once) — re-merged from the union; `monitor.request.streamedNoSingleBody`
  had a missing value (i18n-en text restored).
- `index.css` clobbered three times by stale copies — final state = HEAD's chat
  block + the console agent's `glass-scrim` utility.
- `DreamDrawer.tsx` (notes WIP): `x ?? y || z` without parens is a syntax error
  that killed every app-importing test — one-paren fix committed.
- `test-setup.ts`: happy-dom's `TransformStream` is a stub (`readable` is a
  flag); the AI SDK pipes through one, so native `stream/web` streams take over
  the test globals (browser untouched).

## 7. Rejected / open

- No `execute`-style client tools: v7 `Chat` has no tools option; the transport
  owns execution + `tool-output-available` chunks (the plan's "human-in-the-loop
  addToolResult" maps onto the pending-approval registry + Approve cards).
- Approve card unmounts once decided (the trace shows the result); vanilla keeps
  an "Approved/Rejected" label on the card — deliberate simplification, the
  result text carries it.
- `/chat` reload-404s until the cutover handler check (Task 9), like `/lora`
  and `/aliases`.
- Orb screenshots (dark/light × wide/narrow) belong to the wave gate's live pass.

## Rollback

`git revert 37de759e7` (+ the chat files swept into `6299ddcd7`); nothing live
changes until the coordinator's wave gate ships `serve/web/`.

# Javis data layer — typed API client + polling module (2026-12-21)

Data-layer agent report for the Javis UI rebuild (plan Task 2). Branch `javis-ui`,
worktree `wt-javis` on `.30`. Scope: `ui/src/api/*` and
`ui/src/lib/{usePoll,useVisibility,variants}.ts` + tests. `src/shell`,
`src/components`, `src/App.tsx`, `src/features/*` and `package.json` untouched —
the parallel shell task (t1d4) landed `4512e603a` in the same worktree mid-task;
its files are untouched here and its suites run green alongside mine.

## Verdict

**Task 2 complete — data-layer tests green, `tsc -b` clean, real-handler integration green.**
A typed client for every handler route family, the one-owner polling module with the
vanilla cadence contract, the `variantParts` port with every vanilla assertion, and
one integration test driving the real bridge handler (`:8091`, mock engine) through
the client.

| Gate | Command (from `ui/`) | Result |
| --- | --- | --- |
| Data-layer unit | `bun test src/api/__tests__/client.test.ts src/api/__tests__/handler.test.ts src/lib/__tests__/usePoll.test.tsx src/lib/__tests__/variants.test.ts` | 38 pass / 0 fail (client 16, handler 4, usePoll 11, variants 7) |
| Worktree suite | `bun test` | 70 pass / 0 fail, 194 expect() calls (includes the shell task's 32) |
| Types | `./node_modules/.bin/tsc -b` | exit 0 (strict) |
| Lint | `bun run lint` | 5 warnings / 0 errors — all five in shell-task files; data layer 0 |
| Real handler | integration test spawns `python -m serve.server --mock-engine --port 8091` from the worktree root (`.venv`) | `/metrics`, `/health`, `/v1/models` + 404 error mapping pass |

## What landed

| File | Role |
| --- | --- |
| `ui/src/api/endpoints.ts` | Pure URL builders for every route family (reads, notes, lora, skills, control, chat); `withQuery` encodes like the vanilla `URLSearchParams` use |
| `ui/src/api/client.ts` | `createApi()` fetch wrapper + `api` singleton: same-origin root-relative URLs (`baseUrl` for tests), `Authorization: Bearer` from the `basalt.key` session key, `cache: "no-store"` everywhere, `ApiError{status,message}` from the handler's `{"error":{…}}`/`{"error":"…"}` bodies, `api.chat.stream()` SSE handle |
| `ui/src/api/types.ts` | Typed response for every endpoint — verified heads exact (mock-engine payloads + handler code), unread nested parts `unknown`; no `any` |
| `ui/src/lib/usePoll.ts` | The console's one polling owner: per-resource registry (one loop, one in-flight fetch, shared by every consumer), hidden-tab/off-screen gating, stale-response drop on selection change, StrictMode-safe, `{data,error,stale,refresh}` |
| `ui/src/lib/useVisibility.ts` | `document.visibilityState` gate (vanilla `document.hidden` semantics) |
| `ui/src/lib/variants.ts` | `variantParts` + `variantLabel` ported verbatim from `serve/web/basalt-x.js` |
| Tests | `client.test.ts` (URL shapes, auth, error mapping, SSE), `handler.test.ts` (real handler), `usePoll.test.tsx` (fake clocks, slow responses, StrictMode, gating, selection drops, stale), `variants.test.ts` (port of `test_web_variants.cjs`, every assertion) |

### Polling contract (Global Constraints → usePoll)

| Feed | Vanilla source | Cadence | Wiring |
| --- | --- | --- | --- |
| API monitor | `monitor.js:247` | 0.7–2 s shown (live/idle), 10 s hidden | `pollWhenHidden: true` + gate function |
| Notes stamp | `notes.js:745` | 3 s, 2 s while a dream runs | gate function on dream state |
| Notes overview | `basalt-x.js:843` | 15 s | `DEFAULT_INTERVAL_MS` (15 000) |
| LoRA | `lora.js:145` | 5 s, 1 s during an operation | gate function on op state |
| Aliases | `aliases.js:438` | 10 s | `DEFAULT_INTERVAL_MS` |

The gate function (`intervalMs: ({visible}) => …`) is re-read on every schedule, so
features close over fresh refs (monitor's live-request count, LoRA's op strip)
without restarting the loop. `active: false` pauses an off-screen feed; visibility
changes refresh at once (vanilla `visibilitychange → refresh()` semantics).

## Findings and decisions

- **`?model=`** — the handler reads it on `/metrics` (multi-model routing), but no
  vanilla sender exists (grep over `serve/web/*.js` + `index.html` finds none). The
  client exposes `api.metrics({ model })` and a test pins `/metrics?model=<name>`.
- **SSE handle** — `api.chat.stream()` posts with `Accept: text/event-stream`,
  yields parsed events in arrival order, `[DONE]` terminates without an event,
  `close()` cancels the reader; a non-OK stream throws `ApiError` before reading.
- **happy-dom fetch + CORS** — happy-dom's fetch applies CORS against the window
  origin (`http://localhost:3000/` from `test-setup.ts`); the integration test points
  it at the handler (`window.happyDOM.setURL("http://127.0.0.1:8091/")`) so the
  same-origin reads succeed. The handler itself is untouched.
- **Mock-engine gaps** — the mock has no notes store and no LoRA registry: those
  families answer 404 with `{"error":{"message":…}}`, which the integration test
  pins as the error-mapping proof; their success shapes come from the handler code
  (`serve/notes_api.py`, `serve/api/lora.py`) and are typed with `unknown` heads.
- **`api.skills.*`** added beyond the plan's family list — the Aliases editor and
  the chat tools both consume `/v1/skills*`; one family beats scattering it.
- **Port convention** — `:8091` for the dev handler (foundation's smoke port);
  `JAVIS_HANDLER_PORT` overrides it in the integration test.

## Limits / next

- Nothing consumes `usePoll` yet — feature tabs (Tasks 3–8) wire it with the
  cadences above; the module's tests pin the mechanism, the features pin the values.
- `types.ts` narrows further as each feature reads its endpoint deeply (e.g. the
  expert cube's `experts_map`, monitor request bodies).
- Rollback: branch-only commit, nothing live changes; `git revert` it.

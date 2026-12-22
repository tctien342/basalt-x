# Javis Monitor — API Monitor tab (2026-12-21)

Monitor agent report for the Javis UI rebuild (plan Task 4). Worktree `wt-javis`,
branch `javis-ui`, on `.30`. Scope held to `ui/src/features/monitor/*`,
`ui/src/lib/useShortcuts.ts` + the additive shared-file hunks below and the
slot's tests; `scripts/test-ram.sh` (owner RAM gate, untracked) is committed
with the scope per the coordinator directive.

## Verdict

**Task 4 complete — gates green in scope.** The Monitor tab ports
`serve/web/monitor.js` + `logs.js` + `app.js`'s log stream to React: request
list with the All/Active/Errors filter, the full request reader (kicker,
timing strip, Read/Tools/Request/Response, fold, colophon, Copy), the server
log SSE stream with WARN/ERR word labels, the j/k/1-4/c//Escape shortcut set,
the in-flight tab badge and the three responsive layouts.

| Gate | Command (in `ui/`) | Result |
| --- | --- | --- |
| Slot tests | `bun --smol test src/features/monitor` | **80 pass / 0 fail**, 234 expects, exit 0 |
| RAM/time budget | `bash scripts/test-ram.sh` | all 6 monitor files `ok`, peak **70–75 MB** (≤512), wall <45 s; 29 files ok overall |
| Suite remainder | same run | 6 FAIL — all other slots: chat×3 (11 GB OOM WIP), `loraPage`, `stateStream`, `tabs` ("/chat lands on Chat" — the chat slot's page lacks its heading) |
| Types | `./node_modules/.bin/tsc -b` | **0 errors** in monitor scope (35→0); remaining errors are other slots' WIP (client.ts notes-type imports, types.ts duplicate `best`, aliases keys, chat UIMessage types) |
| Build | `bun --smol --bun vite build --outDir .build-monitor` | exit 0, 1.57 s / 1.18 s; 641 kB js (202 kB gzip) — the >500 kB chunk warning pre-exists |
| Commit | `9603ca40d` + `b183e0790` on `javis-ui` | index.lock retry loop, clean |

No ship, no `:8091` — the coordinator ships at the wave gate.

## What landed

| File | Role |
| --- | --- |
| `src/features/monitor/index.tsx` | `MonitorPage`: feed wiring, selection, shortcuts, badge, layout |
| `src/features/monitor/monitorModel.ts` | the pure ports: `requestCounts`, formatters (`fmtSec/Ms/Int/Clock`, `wallclock`), `filterRecords`/`filterCounts`, `turnsOf`/`plainContent`/`argsText`/`toolCallText`, `proseParts`, `colophonParts`, `statRows`, `copyableText`, `copyToClipboard`, `FOLD=900` |
| `src/features/monitor/RequestList.tsx` | search + All/Active/Errors seg with counts, rows, footer (kept/in-flight, hints, Clear all) |
| `src/features/monitor/RequestReader.tsx` | kicker, timing strip, the four views, fold, colophon, Copy, narrow overlay + back |
| `src/features/monitor/MonitorChips.tsx` | state chip (square dot + word) and `ModelBadges` (variantParts split) |
| `src/features/monitor/ServerLog.tsx` | the `/api/logs/stream` SSE consumer + rows |
| `src/features/monitor/monitor.css` | monitor.css ported onto the index.css tokens (3 breakpoints, chips, turns, log rows) |
| `src/lib/useShortcuts.ts` | the shared shortcut hook (Notes reuses it) |
| additive shared | `api/client.ts` `monitorDetail(id)` + `logsStream(query, signal)`; `endpoints.ts` `logsStream` query builder; `types.ts` record detail fields + `MonitorToolDef`/`MonitorToolCall` + `LogStreamFrame`; `strings.ts` ~80 monitor keys under BTI18N names; `routes.ts`/`TabNav`/`MenuButton` `badgeTone` (the monitor badge warns, per the preview); `README.md` status; `.gitignore` `.build-*`; `scripts/test-ram.sh` |

## Behavioural parity (spec: serve/web/*.js + test_web_monitor.cjs)

- **List** — All/Active/Errors with live counts; search over id/path/model
  (trim + lowercase); completed rows show the wall clock, live rows a state
  chip, error rows `HTTP x error`; meta = clock · model (only while **two or
  more models are loaded** — §4 ported) · `HTTP x`/`tok/s`; footer
  "N of M kept in memory … · X in flight" + shortcut hints + Clear all
  (`POST /api/monitor/clear`, running requests come back).
- **Reader** — kicker `POST path · model · start · state`; the stat strip
  (First token / Decode tok/s hot-while-live / Prompt +cached / Output
  +thinking / Wall clock / Status pending-when-live / Format / Tools /
  Request-id); Read/Tools/Request/Response with the Tools (N) count; transcript
  turns (messages, function calls/results, Anthropic blocks, tool_calls,
  prompt bodies, cut-short note, waiting/no-text states, truncation note);
  fold past 900 chars with "Show all N characters"; single-escaped tool labels
  (§3); colophon sentences with the values in `<b>`; Copy = view payload with
  the clipboard + `execCommand` fallback and the Copied / "Select the text"
  labels reverting after 1.5 s.
- **Variant badges** — the kicker's model splits against the engine model
  (`metrics.engine.model`): `qwen4-35b-uncen-writer:looped` + base
  `qwen4-35b-base` → uncen / writer / looped chips; plain text when there is
  nothing to split.
- **Server log** — one SSE connection: resume past `after`, instance reset →
  "The server restarted.", dropped-buffer warn line, 2 s retry, hidden-tab
  pause, 401 → "API key required"; rows carry `WARN `/`ERR ` word labels next
  to the colour; follow-scroll with a jump button; arrival animation under
  `prefers-reduced-motion: no-preference`.
- **Shortcuts** — `j`/`k`/arrows move the selection, `1`–`4` switch views,
  `c` copies, `/` focuses search, Escape closes the narrow overlay (blurs the
  search first); document-level, dead in fields, with modifiers, in the header
  or a dialog; mounted only on this tab.
- **Polling contract** — `usePoll("monitor", …)` with `pollWhenHidden`:
  700 ms while a request is live, 2 s idle, 10 s hidden, plus the vanilla
  refresh-on-shown; the detail feed is one resource keyed by the selection
  (stale resolves dropped by generation, failed pull clears the selection,
  live detail refreshes with the list cycle); the metrics feed (overview's
  resource, 15 s) supplies the badge base and the loaded-models list — no
  component invents an interval.
- **Badge** — `in_flight` rides the tab badge through `shellState.setCounts`
  with the warn tone from `TabMeta.badgeTone`.
- **Layout** — 3 columns (320px/1fr/380px) ≥1280px; list + reader with the
  log below at 721–1279px; the reader becomes a full-width overlay with a
  back button below 720px (no auto-pick on phones). Glass panels, DESIGN.md
  tokens only, max two blur tiers.

## Decisions, findings, conflicts

1. **`monitorDetail(id)`** — `gather()` answers `?id=` with a bare record, so
   the client gets a dedicated typed method instead of overloading
   `monitor(query)`; `MonitorResponse` stays the list shape.
2. **`badgeTone` on TabMeta** — the preview shows the Monitor badge in warn
   tone; the tone is data on the route meta, read by both navs — no
   special-case branch in the components.
3. **Shared-file races** — parallel whole-file writes clobbered `strings.ts`
   and `types.ts` twice mid-task (and left a dangling comma in strings). The
   monitor block and the detail types were re-merged idempotently;
   `pickARequest`/`footer.lineInFlight` were restored **vanilla-verbatim**
   (a shortening pass had dropped "…j and k step through the list" and the
   "kept in memory" clause). The worktree also raced the edit-tool sync; the
   late fixes were applied with host-side python instead.
4. **ServerLog double translation** — the note state stored a translated
   string while the render translated again (empty note); it now stores keys.
5. **`tabs.test` "/chat lands on Chat"** still fails — the chat slot's page
   lacks the routing heading; monitor's own routing tests pass (the page
   carries an `sr-only` "API Monitor" heading).
6. **Interim contract** — the engine-model/loaded-models list rides the
   metrics feed until Task 8's state stream pushes models shell-wide.

## Tests (6 files, 80 tests)

`monitorModel.test.ts` (formatters, counts, filter, turns, prose, colophon,
stat rows, copy), `requestList.test.tsx` (filters/counts/search/rows/naming
rule/footer/empties), `requestReader.test.tsx` (kicker, **variant badge
split**, strip, views, fold, single-escape, colophon, overlay),
`shortcuts.test.tsx` (guards + page wiring), `monitorPoll.test.tsx` (cadence
700/2 s/10 s + visibility, badge, auto-pick, **§2 pull races**, clear-all),
`serverLog.test.tsx` (frames, labels, resume, reset, dropped, 401, retry).
`test_web_monitor.cjs`'s four behaviours are ported, not re-stated.

## Rollback

`git revert b183e0790 9603ca40d` (or restore `serve/web/` from the previous
bridge release) — nothing live changes until the wave gate ships.

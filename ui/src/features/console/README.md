# features/console — console extras (plan Task 8)

The shell-level extras the vanilla console kept beside its tabs: the model
control and Share menu in the top bar, the lock screen, the bench rig, the
share card and the stream-fed Requests pane. Everything here is ported from
`serve/web/{topbar,lock,bench,share}.js` + `console-panes.js` (the
behavioural spec); the pure rules live beside the markup so tests pin them.

## Structure

| File | Role |
| --- | --- |
| `modelControls.ts` | Pure ports of topbar.js: rowView/settle/barView/rigOf/shareDataOf/bestRead + the short* / kt / buildOf helpers. No React. |
| `ModelMenu.tsx` | The top-bar model control: per-model load/unload + sleep/wake, one POST per click, pending until the models list shows it took, failed message for 8 s. |
| `ShareMenu.tsx` | Share → Best this session / Benchmark (entries only; AppShell owns the flow). |
| `LockScreen.tsx` | The 401 screen: centred panel over the contour terrain, key → `basalt.key` + stream reopen, refused variant, hides when data flows. |
| `terrain.ts` | The contour terrain (share.js): drawTerrain + cardTerrain + lockTerrain. Shared by the lock backdrop and both cards. |
| `bench.ts` | The bench math (bench.js): fixtures, payloads, seeded filler, spec/timings/row, the `basalt.bench` result store. Pure + tested. |
| `BenchPanel.tsx` | The bench panel: fixed order conv → struct → prose → prefill, one pass, cancel, wait-idle/no-model gates, result → Share card. |
| `card.ts` | The share-card canvases (share.js): drawBest / drawBench / drawSalty + poses; English-only Geist Latin. |
| `ShareCard.tsx` | The card dialog: 1200x630 canvas with Close / Copy / Download (+ Run again) as DOM over it, so the PNG stays clean. |
| `RequestsView.tsx` | The stream-fed Requests pane (console-panes.js requestsPane/queuePane port): queue + recent-requests table from the one state frame. |

## Dependencies

- `@/lib/stateStream` + `@/shell/StateStream` — the ONE whole-shell SSE
  connection (`/api/state/stream`); nothing here opens its own feed.
- `@/api/client` (`api.control.*`, `api.chat.completions`) for the posts.
- `@/lib/storage` (`basalt.key` session key), `@/lib/strings` (BTI18N keys).
- Assets: `mark.svg` + `salty-card-*.webp` ship from `ui/public/` (fetched
  under the bundle base for the card's mark/poses).

## Entry points

- `ModelMenu` / `ShareMenu` render inside `shell/TopBar.tsx`.
- `LockScreen` renders from `shell/AppShell.tsx` while the stream is locked.
- `BenchPanel` / `ShareCard` mount from AppShell's one console flow
  (palette "Run bench", the Share menu, a finished pass, Run again).
- `RequestsView` stands in for the Overview tab until Task 3 replaces it.

## Side effects

- `BenchPanel` saves every finished pass to `sessionStorage basalt.bench`;
  reopening the bench with a saved result shows the card directly.
- `LockScreen` writes `sessionStorage basalt.key` and reopens the stream.
- `ShareCard` fetches `mark.svg` / `salty-card-*.webp` under the base URL and
  creates object URLs for the download (revoked on redraw/close).

## Tests

`__tests__/bench.test.ts` (test_web_bench.cjs port), `modelControls.test.ts`
(the bar's rules), `console.test.tsx` (lock, model menu, share menu, requests
pane), `benchShare.test.tsx` (the pass + the card). The stream's own contract
lives in `src/lib/__tests__/stateStream.test.tsx`.
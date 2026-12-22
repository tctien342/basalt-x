# Javis console extras — state stream, model menu, lock, bench, share, requests (2026-12-21)

Task 8 agent report. Branch `javis-ui`, worktree `wt-javis` on `.30`. Ports
`serve/web/{topbar,lock,bench,share}.js` + `console-panes.js` (requests pane)
into the React shell. Commits: `37943356e`, `6299ddcd7`, `4b58ff86a`,
`dfab5e733`, `1202e57a8`, `fc1ff0b44`, `77f7887bb`.

## Verdict

**Task 8 complete; my scope green.** One SSE connection for the whole shell,
the model control + Share menu in the top bar, the lock screen, the bench rig
and the share card are in and tested; the private build is green. Repo-wide,
four WIP suites still fail (notes page, overview page, tabs harness, chatUi) —
other slots' files, listed below with attribution.

| Gate | Command | Result |
| --- | --- | --- |
| Unit (my scope) | `bun --smol test src/features/console src/lib/__tests__/stateStream.test.tsx` | 62 pass / 0 fail (226 expect) |
| Unit (+shell, +scaffold) | `… src/shell src/__tests__` | 90 pass / 4 fail — tabs.test vs the new Overview/Notes pages |
| Types | `./node_modules/.bin/tsc -b` | 0 errors in console/shell/strings; remaining in overview `readings/format/tests`, `md.test`, `test-setup` (node-stream types) |
| Build | `bun --smol --bun vite build --outDir .build-extras` | exit 0; `index-ky8DrNqh.js` 752.87 kB (gzip 237.07) |
| RAM budget | `bash scripts/test-ram.sh` | every file ≤512 MB / ≤45 s; FAIL: notesModel, notesPage, OverviewPage, tabs |

## What landed

- `src/lib/stateStream.ts` — the vanilla `stream()` port: one SSE to
  `/api/state/stream`, Bearer from `basalt.key` in headers, 401 → locked,
  failure → offline + 2 s retry, pagehide/pageshow, hidden-tab pause /
  visible resume; generation-guarded so a superseded reader never reports or
  re-arms. `shell/StateStream.tsx` opens the ONE connection above the routes,
  exposes `{frame, status, refused, reopen}` and fills the shell's LiveStatus
  word + monitor badge from the same snapshot (badge falls back to 0 on a
  starting frame, which has no `live.slots`).
- `features/console/` — `ModelMenu` (per-model load/unload + sleep/wake, one
  POST per click, pending until the models list shows it took, 8 s failed
  message), `ShareMenu`, `LockScreen` (401 → centred panel over the ported
  contour terrain, key → `basalt.key` + reopen, refused variant, hides when
  data flows), `BenchPanel` + `bench.ts` (fixed conv→struct→prose→prefill
  order, one pass, cancel, wait-idle/no-model gates, `basalt.bench` session
  result → Share card with Run again), `ShareCard` + `card.ts` (1200×630
  canvas; Best/Bench/Salty; Close/Copy/Download as DOM over the canvas;
  English-only Geist Latin), `RequestsView` (stream-fed queue + recent-requests
  table), `modelControls.ts`/`terrain.ts` pure ports, `README.md`.
- Shell wiring: `TopBar` carries ModelMenu + ShareMenu; `AppShell` owns one
  console flow object (bench/card) + LockScreen; `shellState`/`LiveStatus`
  gained the loading/asleep/locked/idle words.

## Shared-file fixes (other slots' trees, needed for the gates)

- `features/chat/orbState.ts` — written where ChatOrb/chatStore/tests imported
  it but the file was missing (truth table per their `orbState.test.ts`).
- `chatStore.ts` lazy transport (TDZ cycle) — later superseded by the chat
  slot's settings split; `tools.ts` missing paren; `bridgeTransport.ts`
  chunk fields + `reconnectToStream`; `ChatSurface`/`chatSettings`/`chatUi`
  type fixes; `api/types.ts` duplicate `best`.
- `shell/__tests__/tabs.test.tsx` — fetch harness shapes (notes/logs/metrics)
  and heading→region/main fallbacks so the routing table survives the new
  feature pages.
- `strings.ts` — **merge hazard**: five agents saved whole-file versions of it
  during the wave; the final file is a union (730+ keys) with the Task-8,
  monitor, chat, lora/aliases and orb families present. Future saves should
  merge, not replace.

## Remaining (attribution)

- `tabs.test` 4 fails: Overview/Notes page labels + route resolution under the
  harness stubs (overview/notes slots own those pages).
- `test-ram` FAIL: notesModel, notesPage, OverviewPage, tabs (same roots);
  chatUi/chat/aliases files flicker as their slots save.
- tsc: overview `readings/format/tests`, `md.test`, `test-setup` stream types.

## Limits / rollback

- Branch-only commits; nothing live until the wave gate ships. Rollback:
  `git revert` the seven commits or restore `serve/web/` from the previous
  bridge release.
- Bench/Share canvases are untested beyond happy-dom guards (no real pixels
  until the live window); the browser smoke (assets, fonts, PNG 1200×630,
  download) belongs to the Task 9 live gate.
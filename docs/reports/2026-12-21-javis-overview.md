# Javis UI — Overview tab (Task 3)

**Verdict: shipped in the worktree, all overview gates green.** The Overview tab is
implemented end-to-end in `wt-javis` (branch `javis-ui`): KPI row, ExpertCube canvas,
Recharts decode/prefill/VRAM charts, Engine/GPUs/Scheduler/Memory/Slots/RecentErrors
panels, Notes card, and the polling contract. Not shipped to :8091 (coordinator gate).

## Evidence

| Gate | Command | Result |
| --- | --- | --- |
| Unit suites | `bun --smol test src/features/overview` | exit 0 — 31 pass / 0 fail / 147 expects across 3 files |
| RAM/time budget | `bash scripts/test-ram.sh` | overview suites ok: readings peak=10MB, ExpertCube peak=72MB, OverviewPage peak=160MB (all ≤512MB, ≤45s) |
| Typecheck | `npx tsc -b` | overview + types + strings clean; 705 remaining error lines are other agents' WIP (chat/console/notes, md/stateStream tests) |
| Private build | `bun --smol --bun vite build --outDir .build-overview` | exit 0 (re-run after the index.css merge, also exit 0) |

Commits: `acddfde57` (core: readings/format/Frame/ExpertCube/Charts/KpiRow),
`f188bf6d8` (engine card + LoRA chips), `134adebdf` (Task 3 full tab + tests),
`54fd918d7` + `d94d9ffc6` (index.css: panel-traffic pulse; merge restoring the
chat surfaces block another agent had added).

## What landed

- `ui/src/features/overview/` — `OverviewPage` (3 `usePoll` feeds: engine bundle
  metrics+slots at 1 s with the catalog refetch on engine-key change, log stream at
  1 s with after-cursor + restart reset, notes overview at 15 s; visibility-gated),
  `KpiRow`/`readings` (six tiles, vanilla shapes incl. missing dash),
  `ExpertCube` (tier cells + per-variant waves, rAF ~30 fps busy / ~10 fps idle,
  stops hidden/off-screen, reduced-motion + toggle, accessible summary),
  `Charts` (Recharts 60 s windows, legend toggles, hover crosshair),
  `EngineCard`/`GpuCard`/`SchedulerCard`/`MemoryCard`/`SlotsCard`/`ErrorsCard`/
  `NotesCard`, `Frame` (Panel/Meter/Sparkline/InfoBox), `format`, plus a README.
- Behaviour ports from `serve/web/basalt-x.js`; visuals from DESIGN.md §3–§10 and the
  owner-signed preview; strings under `ov.*` in `ui/src/lib/strings.ts`.
- `ui/src/api/types.ts` — `MetricsHistory.slot_tok_s` corrected to `(number | null)[][]`
  (matches the live wire, verified on :8080) and the duplicate `Metrics.best` removed.

## Tests

- `__tests__/readings.test.ts` — KPI formatting: units, scopes, missing dash, all six
  tiles + `buildKpis` order; vanilla formatters (`fmt/gib/kt/lim/tick/memorySize/
  reading/dur/clock/shortGpu/shortCpu/nice/tail/stats/busyStats/kvPool`), phase and
  KV-pool readings, vision badge.
- `__tests__/ExpertCube.test.tsx` — cube props: `buildCells` geometry/tier counts/
  glow, `buildWaves` grouping/colours/labels/looped tag, accessible summary, motion
  toggle, reduced motion, prefill tint.
- `__tests__/OverviewPage.test.tsx` — polling contract through `usePoll`: attach
  fetches (metrics/slots/logs/notes + catalog), 1 s cadence with hidden pause/resume,
  15 s notes cadence, stale labelling on engine-feed failure.

## Rejected paths / limitations

- `scripts/test-ram.sh` already existed (committed `e506a8ddb`); no scripts change needed.
- Full-script exit 1 comes from other agents' suites: `shell/tabs` legacy-hash
  redirects (2 fails, pre-existing before this task), `lib/stateStream` and
  `notes/notesPage` fail inside the full run but pass standalone (flaky under load).
- Recharts renders 0×0 under happy-dom (width warnings, no crash); chart pixels get
  verified when the coordinator ships to :8091.
- Rollback: revert `134adebdf` (+ the two index.css commits); nothing else touches
  shared shell/routing files.

# Engine page (`/engine`)

Controls the engine and shows how it is set up. Three views with their own address.

| Route | File | What |
| --- | --- | --- |
| `/engine` | `control.tsx` | models (load, unload, sleep, wake), settings changed while it runs, setup, totals and prices, drafting, pauses, scheduler, memory and cache |
| `/engine/benchmark` | `benchmark.tsx` | four fixed prompts, last and previous result, best speeds, share picture |
| `/engine/log` | `log.tsx` | streamed server log; filter and level are in the address (`?show=warn\|err&q=`) |

Logic without React: `info.ts` (frame to model rows, setup, tables), `bench.ts` (payloads, figures, the run), `log-data.ts`
(stream, filter, recent errors), `rig.ts`, `prices.ts`. `settings.tsx` is the Settings panel: edits are collected, then sent
together; its values, checks and "old → new" words are in `src/lib/engineSettings.ts`, which the chat tools share. A server
without `/v1/engine/settings` answers 404 and the panel says so. `card.ts` draws the picture. `recent-errors.tsx` exports
`RecentErrors` for the Overview.

Depends on the shared kit, `useEngine()`, `api` and `usePoll`. Side effects: `POST /v1/load`, `/v1/unload`, `/sleep`,
`/wake`, `/v1/cache/clear`, `/v1/engine/settings`, `/api/pricing`, `/api/totals-reset`, and the benchmark's `/v1/chat/completions`. Results
of the last two benchmarks stay in `sessionStorage` (`basalt.bench`, `basalt.bench.previous`).

Tests: `__tests__/` (logic, the write controls and the Settings panel against a fake `fetch`, `RecentErrors`).

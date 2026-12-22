# Engine page (`/engine`)

Controls the engine and shows how it is set up. Three views with their own address.

| Route | File | What |
| --- | --- | --- |
| `/engine` | `control.tsx` | models (load, unload, sleep, wake), setup, totals and prices, drafting, pauses, scheduler, memory and cache |
| `/engine/benchmark` | `benchmark.tsx` | four fixed prompts, last and previous result, best speeds, share picture |
| `/engine/log` | `log.tsx` | streamed server log; filter and level are in the address (`?show=warn\|err&q=`) |

Logic without React: `info.ts` (frame to model rows, setup, tables), `bench.ts` (payloads, figures, the run), `log-data.ts`
(stream, filter, recent errors), `rig.ts`, `prices.ts`. `card.ts` draws the picture. `recent-errors.tsx` exports
`RecentErrors` for the Overview.

Depends on the shared kit, `useEngine()`, `api` and `usePoll`. Side effects: `POST /v1/load`, `/v1/unload`, `/sleep`,
`/wake`, `/v1/cache/clear`, `/api/pricing`, `/api/totals-reset`, and the benchmark's `/v1/chat/completions`. Results
of the last two benchmarks stay in `sessionStorage` (`basalt.bench`, `basalt.bench.previous`).

Tests: `__tests__/` (logic, the write controls against a fake `fetch`, `RecentErrors`).

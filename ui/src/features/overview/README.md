# Overview tab (`features/overview`)

The console's landing screen (plan Task 3): engine figures at a glance, the
expert-residency cube with its throughput/VRAM charts, and the telemetry cards
on glass panels. Behaviour ports from `serve/web/basalt-x.js` (the vanilla
spec); visuals follow `DESIGN.md` §3–§9 and the owner-signed
`docs/plans/javis-ui-preview.html`.

## Structure

| File | Role |
| --- | --- |
| `OverviewPage.tsx` | The tab: one `usePoll` loop per feed (engine bundle 1 s, log stream 1 s, notes overview 15 s), layout, stale labelling, shell status/notes-badge fill. |
| `KpiRow.tsx` + `readings.ts` | The six stat tiles (state, decode, prefill, slots, prefix hit, VRAM w/ expert-KV split) and their pure derivations (vanilla `stateWord`/`cacheChip`/`drawHero`/`drawVram` ports). |
| `EngineCard.tsx` | Panel 01 body: KPI row + LoRA usage chips (`drawModel`/`adapterAliases`) + session totals (`drawTotals`). |
| `ExpertCube.tsx` | The canvas residency lattice (`drawExperts`/`drawWaves`/`paintCube`/`animateCube`/`syncCube` ports): tier cells lit by recent lookups, one wave per working model variant (prefill rises amber), rAF ~30 fps busy / ~10 fps idle, stops hidden/off-screen, reduced-motion + manual toggle, accessible summary + text inspection. Pure parts: `buildCells`, `buildWaves`. |
| `Charts.tsx` | Recharts line charts (decode w/ per-slot legend toggles + vanilla dash patterns, prefill, VRAM per GPU): 60 s window, hover crosshair, scale names. |
| `GpuCard.tsx` | Panel 03: per-GPU load/power/temp trends (`sbGpu`/`sbTable`/`sbLoad` ports), VRAM rows, the System block. |
| `SlotsCard.tsx` | Panel 04: slot rows (phase word, `decode_mode` + native-slot badges, rate, 60 s spark, output/TTFT, context + hit, draft accept) with `InfoPopover` pinned metadata. |
| `SchedulerCard.tsx` | Panel 06: queue/parked/prefix-cache rows, the admission / KV-pool / engine-policy / PCIe boxes, the queue table. |
| `MemoryCard.tsx` | Panel 07: logical slot-context box and the physical KV-pool box kept separate (§9), per-GPU VRAM, host memory, conversation cache. |
| `ErrorsCard.tsx` | Panel 05: log errors + failed requests merged, newest first, capped at the vanilla ERRMAX (6). |
| `NotesCard.tsx` | Notes summary: store figures, global-block meter with the dream-target mark, categories, dream line. |
| `Frame.tsx` | Shared frames: `Panel` (glass + `NN /` index + corner bracket + traffic pulse), `Tag`, `Meter`, `Sparkline` (vanilla `lines`/`poly`/`spark`), `InfoBox` (vanilla `box`). |
| `format.ts` | The vanilla number/label ports (`fmt`/`gib`/`kt`/`lim`/`tick`/`memorySize`/`reading`/`dur`/`clock`/`nice`/`tail`/`stats`/`stateLabel`/`slotPhase`/`slotDecodeMode`/`kvPool`/`link`). |

## Dependencies

Consumes the data layer only: `api.metrics/slots/logs/notes.overview/models/health`
(`@/api/client`), `usePoll`, `useMediaQuery`, `useShellState`, `variantParts`/
`variantLabel`, `InfoPopover`, the strings module (`ov.*` keys) and DESIGN.md
tokens (`glass-panel`, `corner-bracket`, `pop-detail`, `panel-traffic`). No
other feature imports it.

## Side effects

Read-only GETs (the engine bundle at 1 s while shown, logs with an after
cursor + restart reset, notes at 15 s); the cube runs a rAF loop only while on
screen, visible and unpaused. Fills the shell's status slot and the notes tab
badge from its feeds.

## Tests

`__tests__/readings.test.ts` (KPI formatting: units, scopes, missing dash +
the vanilla readings), `__tests__/ExpertCube.test.tsx` (cube props: cell
geometry, wave grouping/labels/colours, accessible summary, motion toggle),
`__tests__/OverviewPage.test.tsx` (the polling contract through `usePoll`:
cadences, visibility gating, catalog refetch, stale labelling).

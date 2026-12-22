# Javis LoRA + Aliases tabs — Task 6 (2026-12-21)

Feature agent report for the Javis UI rebuild (plan Task 6). Worktree `wt-javis`,
branch `javis-ui`, on `.30`. Scope: `ui/src/features/lora/*`,
`ui/src/features/aliases/*`, `ui/src/lib/md.ts` (+ `.md` styles in `index.css`),
`ui/src/components/Chip.tsx`, shadcn `table/scroll-area/checkbox/label`,
`api/client.ts` (one widened signature), the strings module block, and the
suites/tests. No ship, no :8091 (coordinator ships at the wave gate).

## Verdict

**Task 6 complete; every gate green.** 55/55 in my suites, `tsc -b` clean for my
files, the RAM-budget runner passes all six of my files (max peak 220 MB ≤ 512 MB),
and `bun --smol --bun vite build --outDir .build-lora` builds (876 ms). The repo
runner still shows 4 FAIL files — all other agents' WIP (chat ×3 over the RAM/time
budget, shell tabs); noted below, not mine.

| Gate | Command (from `ui/`) | Result |
| --- | --- | --- |
| My suites | `bun --smol test src/features/lora src/features/aliases src/lib/__tests__/md.test.ts` | **55 pass / 0 fail** (379 expects) |
| RAM budget | `bash scripts/test-ram.sh` | rc=1 — **28 ok / 4 FAIL**, all four other agents' (chat.test/chatUi/debug over budget, tabs); mine: aliasesPage 220 MB, testCard 111 MB, md 82 MB, loraPage 157 MB, domains 7 MB |
| Types | `./node_modules/.bin/tsc -b` | **0 errors** in my files (strict; the repo-wide run still carries other agents' WIP errors) |
| Build | `bun --smol --bun vite build --outDir .build-lora` | ✓ 876 ms (`index-Cr9g3MV6.js`, `index-nxmD_da6.css`); chunk-size warning only |
| Commits | `ff964acec` … `95c401149` (9 commits, see below) | index.lock retries used |

## What landed

### LoRA tab (`src/features/lora/`)

| File | Role |
| --- | --- |
| `domain.ts` | Pure ports of `lora.js` (size/shortRev/ago/visible/engineChip/statusLevel/canUpdate/canLoad/canUnload/where/addBody/opLine) + the narrowed adapter/operation types (verified against `serve/engine/lora_library.py describe()`) |
| `weights.ts` | The shared weight rules: `stem: 0.5` defaults table, 0–4 clamp at 3 decimals, `draftWeights` = listed adapters with ≠ 1.0 only (the `{}` clear rule) |
| `WeightControl.tsx` | Range 0–2 step 0.05 + numeric box 0–4 with the vanilla sync semantics (box rewrites only when the clamp changed the typed text) |
| `AdapterTable.tsx` | Dense table: adapter/about, source · shortRev · rank, status + engine + pinned chips, VRAM, last used, aliases with `looped` chips, Update/Load/Unload actions, update error text; **InfoPopover** per row for the full revision/ranks/targets/license/engine detail/loads/last-used/update |
| `AddAdapterForm.tsx` | The add-adapter FormSheet (repo/id required with the vanilla patterns; revision/subfolder/file/alias optional; trimmed body via `addFormBody`) |
| `OperationStrip.tsx` | The running-operation strip: op line + step list, running/failed/done levels |
| `LoraPage.tsx` | Served/All switch + count, status line (engine-down / checked / action notices), Check for updates, add/update/load/unload; **Update behind ConfirmDialog** with the hidden-alias check-then-switch text ("the old version stays" on failure); poll = shared `"lora"` resource, **5 s / 1 s during an op** (the fetcher records the op state before the settle reads the cadence — the vanilla `refresh()`/`tick()` ordering) |

### Aliases tab (`src/features/aliases/`)

| File | Role |
| --- | --- |
| `domain.ts` | Pure ports of `aliases.js` (testAliases/baseAlias/stackSize/rankText/targetsText/adapterLabel/statusLabel/protectedText/draftBody/draftSkillList/normalizeSkill/instrCount/maxPacked) + `packGroups`/`updateText`/`skillMeta`/`limitsText`; the draft/body types |
| `AliasTable.tsx` | Registry table: name + display/about + the **protection reason**, `id ×factor` chips (weighted ones accent), status + served chips, flags (prefill ucen / looped / instructions / N skills with hint tooltips), Edit/Delete disabled behind the protection |
| `AliasEditor.tsx` | The FormSheet editor: name (locked when editing)/display/status/looped (forced off on testing), ordered adapter stack (move/remove, add picker excluding added ids, `stem` default weight), **WeightControl** rows, purpose/about, instructions with the **8000-cap counter**, Skills section, validation messages (errors/warnings/OK · packed rank) |
| `SkillsPanel.tsx` | Attached-skill chips (name, id, SKILL.md size, Force load, detach), the attach picker, add-from-skills.sh (source + skill name → choices list with select-all, duplicate names carry their path) |
| `SkillsLibrary.tsx` | The library card grouped by pack: meta line (files · bytes · SKILL.md · sub-skills · **pinned commit**), update state chips, used-by, Update / **Update pack** / Remove (disabled while an alias uses it) |
| `TestCard.tsx` | Served-alias selector (protected tagged), generated **test-prompts** fill, streamed `/v1/chat/completions` → **md view with collapsed Reasoning**, optional **compare with base** (two streams, two columns), Stop/Clear, empty-reply error |
| `AliasesPage.tsx` | Bar (count, limits `r cap` + arena, Refresh, + New alias), editor/sheet wiring, delete + remove-skill **ConfirmDialogs**; polls `"aliases"` + `"skills"` at **10 s** and reuses the shared `"lora"` resource for adapter metadata |

### Shared

- `src/lib/md.ts` — the DOM-only markdown port (headings/emphasis/fences+Copy/lists/
  quotes/GFM tables/safe links/images-as-links, EVIL-inert, tail-only streaming
  `createView`). Landed for the test card; the chat task's suite ports against the
  same API (`render` alias added for their `BasaltMD.render` name). `.md` styles
  appended to `index.css` (tokens only).
- `src/components/Chip.tsx` — the vanilla `.badge` levels as a token chip (ok/warn/
  err/accent/weight), word + colour never colour-alone.
- shadcn `table`, `scroll-area`, `checkbox`, `label` added via the CLI.
- `api/client.ts` — `lora.add` body widened to `Partial<Record<…>>` (the form
  requires repo+id; the handler reads the optional fields itself).

## Behaviour ports and decisions

- **Validate-first**: the editor POSTs `…/aliases/validate` on open (`creating:
  true`) and debounces on every change with the vanilla delays (250/150/200/300 ms)
  behind a sequence number — a late answer for a superseded draft never overwrites
  newer messages. Save posts create (`/v1/lora/aliases`) or update
  (`/v1/lora/aliases/<name>`); a refused save keeps the sheet open with the errors.
- **Weight rules** (tests): >1.5 warns (the engine's validate text; the constant
  `WEIGHT_WARN_ABOVE` pins the rule), 0 is kept and turns the adapter off, 1.0 and
  unlisted ids are dropped — removing an adapter drops its weight (`{}` clear).
- **Polling**: no component invents an interval — `usePoll` owns the cadences
  (LoRA 5 s / 1 s during an op via a gate function; aliases + skills 10 s).
- **Native range/number + native selects** instead of shadcn Slider/Select: the
  vanilla sync/clamp semantics and option-replacement behaviour are the spec, and
  happy-dom friction with radix selects was real in tests. Marked as a deliberate
  deviation from the DESIGN.md §7 mapping (clarity + port fidelity over effects).
- **usePoll remount semantics** bit the tests twice: a remount while a fetch is
  in flight is served by that fetch (no refetch) — the LoRA tests now settle the
  first poll before remounting, and the cadence test pins both 1 s and 5 s legs.

## Shared-file churn (recorded for the next agent)

`strings.ts` and `api/client.ts` are pushed wholesale by several agents; mine were
clobbered **four times** and re-merged each time (the monitor agent's mid-edit push
also arrived with three value-less entries — filled and committed). Final state is
committed (`ff964acec` + follow-ups): if a future push drops the `lora.*`/`aliases.*`
block again, the suites fail loudly (`t()` returns undefined), so the regression is
caught at the first gate, not silently shipped.

## Repo state at report time (other agents' scope)

- `scripts/test-ram.sh` FAIL: `chat.test.ts` (11 GB peak / 45 s timeout — the
  budget bisection item), `chatUi`, `debug` (chat agent); `tabs.test.tsx` (shell).
  scaffold/stateStream went green mid-session.
- Repo-wide `tsc -b` still carries WIP errors outside my files.

## Commits (branch `javis-ui`, on `.30`)

`ff964acec` (main scope) · strings re-merge + `test-ram.sh` · monitor strings fill ·
`6da59c962` md import + re-query · `6308e9dcb`/`197393d03` check-for-updates test
fixes · `ee8f5ebdb` HTMLElement casts · `cb3513159` client widen + structural
`whereText` · `95c401149` Record type (tsc strict).

## Limits / next

- `/lora` and `/aliases` still reload-404 until the cutover handler check (Task 9
  step 1 owns that — the shell report noted it).
- The test card's stream has no virtualiser (vanilla parity); long conversations
  are the chat task's problem.
- No ship: `serve/web/` untouched by this task (`.build-lora` is the private gate).

## Rollback

`git revert` the Task 6 commits (or restore `ui/src/features/{lora,aliases}` +
`md.ts` + `index.css` + `strings.ts` from the previous bridge release) — nothing
live changes until the wave gate ships.

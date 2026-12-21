# Javis foundation — worktree, scaffold, ship pipeline (2026-12-21)

Foundation agent report for the Javis UI rebuild (Task 0 + Task 1 scaffold half +
Global Constraints). Branch `javis-ui`, worktree `wt-javis` on `.30`. Shell/router,
component kit and feature tabs are the next tasks — none built here.

## Verdict

**Scaffold complete and smoke-green.** Reconciled base SHA `bc4518637fe9bcc7024a22b31ea872af010cad54`
(the release's recorded `bridge/COMMIT`/`BRIDGE.tree` proved stale inherited metadata —
see §1). `ui/` builds deterministically under bun, ships additively into `serve/web/`,
and the real bridge handler on `:8091` serves the new bundle with all gates 200.

| Gate | Command | Result |
| --- | --- | --- |
| Worktree | `git worktree add …/wt-javis -b javis-ui bc4518637…` | exit 0, clean tree |
| Build (determinism) | `bun install && bun run build` ×2 | same asset names, exit 0 |
| Unit | `bun test` | 1 pass / 0 fail (scaffold smoke) |
| Ship | `bun scripts/ship.mjs` | 7 files, additive, legacy kept |
| Handler smoke | `python -m serve.server --mock-engine --port 8091` + curl | `/` = dist index.html byte-identical; `/web/assets/*.js|css` 200; `/fonts/` + `/web/fonts/` 200; 4 page URLs 200 |
| CJS web baseline | `node serve/tests/test_web_*.cjs` (13 files) | 11 pass / 2 fail — both fail identically at pristine base |
| Python (handler patch) | `uv run --with pytest pytest serve/tests/test_server.py -q` | 46 passed + 87 subtests |
| Python (webui) | `… pytest serve/tests/test_webui_dispatch.py test_webui_telemetry.py -q` | 12 passed + 8 subtests |

## 1. Task 0 — bridge SHA reconciliation

Release: `/root/Strata/releases/qwen4n-20261220w` (live, serving :8080).

- Recorded `bridge/COMMIT` = `7f941cda13e5097f0c17083b6ecb83f494062b54`
  ("q4n-tune: merge q4n-xlora a55f57df5"); recorded `BRIDGE.tree` = `60b848f14662c787`.
- Both are **inherited byte copies from `qwen4n-20261220m`** through the whole
  20m→20w overlay chain (`cp -a` release copies; `deploy20w.sh` never rewrites them).
  `60b848f1…` does not reproduce from `7f941cda` under the documented `tree16`
  definition (fn-webui2 `prep_bridge.sh`: sha256-of-sorted-sha256sums over
  `serve tools`, first 16 hex) — computed `1d2ea1fda1721f26`; nor from the release
  bridge dir itself (`834a3a8608b90da9`).
- Content reconciliation instead of metadata: release `bridge/serve` (non-test) is
  **byte-identical to `bc4518637`** (`git archive` diff empty); release `bridge/tools`
  is byte-identical to `7f941cda` (deploy20w overlays only `serve`, excluding
  `serve/tests/`). `bc4518637fe9bcc7024a22b31ea872af010cad54` is a descendant of
  `7f941cda` (+18 commits) and contains every release-lineage commit
  (e99f734de, 3d7db3bcd, 1c1cc9599, dae2b77e3, 2fde5c3b1, f69ede266, d4f6034b9,
  c52b9664a, 00b3e756d, f29e0039e, 5dea36427 — all `merge-base --is-ancestor` YES).
  RELEASE.txt itself names it: "20w = 20v + q4n-aliasx bc4518637".
- **Decision: base SHA = `bc4518637fe9bcc7024a22b31ea872af010cad54`.** It is the live
  bridge's serve code (the porting spec `serve/web/*.js` differs from `7f941cda` by
  +2335 lines across 14 files — alias console, skills, i18n), and a strict superset of
  the recorded COMMIT.
- Worktree: `/root/Strata/basalt-qwen4-20261204-7ZSqws/wt-javis`, branch `javis-ui`,
  created from the source repo at `…/7ZSqws/source` (never edited directly).
- Source checkout state at task time: branch `qwen4-port`, HEAD `bc9005322`
  ("qwen4exp: allow CPU sidecar vision on the shared FP16 pool"), `git status
  --porcelain` = 0 lines (nothing dirty, nothing staged).
- Rollback release: `qwen4n-20261220w` (untouched by this task; production keeps
  serving from it on :8080). The javis branch changes nothing live until deploy.

## 2. Scaffold (`ui/`)

- Vite 8.4.5 `react-ts` template (bunx create-vite era template ships oxlint,
  TS ~7.1.2), React 19.3.1. **TypeScript strict** added to `tsconfig.app.json` and
  `tsconfig.node.json` (template omitted it); `@/*` → `src/*` paths in root
  `tsconfig.json` + `tsconfig.app.json` (shadcn CLI resolution).
- Tailwind CSS 4.3.5 via `@tailwindcss/vite`; CSS-first `@theme inline` in
  `src/index.css` implementing DESIGN.md §12: §5 palette (dark default on `:root`,
  light on `[data-theme="light"]` from the owner-signed preview), `glass-panel`
  `@utility` (§4 recipe; light softens panel line/top/shadow per §4), `tnum`
  utility, `dark` variant re-keyed onto `[data-theme="dark"]` (no `.dark` class),
  `theme-light` custom variant verbatim §12.
- shadcn/ui CLI 4.24.1 init: `radix` base + `nova` preset + CSS variables
  (the "new-york" style choice was retired in shadcn 3+; radix base is its
  successor). All shadcn semantic variables (`--background/--card/--primary/
  --accent-foreground/--chart-*/--sidebar-*`) mapped onto the DESIGN.md table;
  ink-on-accent pairs flip per theme. `iconLibrary: "tabler"` (template's
  lucide-react removed; `@tabler/icons-react` pre-installed). `button` + `card`
  added as kit validation (they import `cn` from the `cn` package, `Slot` from
  `radix-ui` — shadcn 4 needs no `src/lib/utils.ts`).
- Geist/Geist Mono variable-weight woff2 + OFL copied from `serve/web/fonts/`
  into `ui/public/fonts/`; `@font-face` in `src/index.css` (font-display: swap);
  preloads in `index.html`.
- `index.html`: pre-paint theme script — stored `basalt.theme` wins, `"auto"`
  follows the system, **first visit defaults to dark** (§5/§11); title Basalt-X.
- Pre-installed deps (later agents should not touch `package.json`):
  `@tabler/icons-react` `recharts` `cmdk` `react-router` `@ai-sdk/react` `ai`
  `@testing-library/react` `happy-dom` (+ `@happy-dom/global-registrator`,
  `@types/bun` for the test runner). `engines`: node ≥ 24, bun ≥ 1.2.
- **Owner directive mid-task: bun everywhere.** `bun 1.4.3`; `bun.lock` committed
  (npm's `package-lock.json` removed); scripts `dev`/`build`/`preview` via
  `bun --bun vite`, `test` = `bun test`; vitest + jsdom removed in favor of
  `bun test` + happy-dom globals registered by `src/test-setup.ts` through
  `bunfig.toml` `[test] preload`. `bun test` smoke renders `App` through
  Testing Library with the `@` alias (1 pass).
- `ui/scripts/ship.mjs`: recursive dist → `../serve/web` copy, overwrite-in-place,
  never deletes (legacy stays until cutover). Errors if `dist/` missing.

## 3. Serving the bundle (handler + base)

The plan's Global Constraints allow the one handler change "if `/web/` asset
subpaths need confirming" — the smoke gate (`/web/assets/*.js` 200) proved it:
the handler's `/web/` branch rejected any name containing `/` (flat-library era),
and `base: "./"` produced references resolving outside every served prefix.

- `serve/handler.py`: `/web/` branch now resolves the name under `serve/web/` and
  checks containment (`is_relative_to`) + extension + existence instead of the
  flat-name guard; `.woff2` added to the MIME map. `/fonts/` branch untouched.
- `ui/vite.config.ts`: `base: "/web/"` → every built URL is absolute under the
  handler's asset prefix and resolves from all page URLs (`/`, `/api-monitor`,
  `/monitor.html`, `/notes`); dev server serves the app under `/web/` too.

## 4. Verification detail

- Determinism: two consecutive `bun run build` runs produce identical asset names
  (`index-C-HDxT6Z.js`, `index-1xrZ-kOq.css`); stale npm-era hashed assets removed
  so `serve/web/assets/` equals the current dist file set exactly.
- Handler smoke (`/tmp/javis-smoke4.log`, existing venv
  `/root/Strata/basalt-20261031/.venv`, cwd = worktree, mock engine):
  `GET /` → 200 text/html, **byte-identical to `ui/dist/index.html`**;
  `GET /web/assets/index-C-HDxT6Z.js` → 200 text/javascript;
  `GET /web/assets/index-1xrZ-kOq.css` → 200 text/css;
  `GET /web/fonts/geist-latin-wght.woff2` and `/fonts/…` → 200 font/woff2;
  `GET /api-monitor` `/monitor.html` `/notes` → 200 text/html;
  unknown `/web/nope.js` → 404 JSON (no index fallthrough).
- CJS web baseline (13 `test_web_*.cjs`, run with `node`): 11 pass; fails
  `test_web_monitor.cjs` (`sessionStorage is not defined` in the fake DOM) and
  `test_web_i18n.cjs` ("monitor.js must render the role through roleLabel") —
  **both fail identically on a pristine `git archive bc4518637` checkout**, i.e.
  pre-existing at base, not caused by this task. These are the known failures the
  vitest→bun-test ports (Task 1 step 6) must reproduce as behaviours.
- Python: `test_server.py` 46 passed + 87 subtests; `test_webui_dispatch.py` +
  `test_webui_telemetry.py` 12 passed + 8 subtests (uv-created worktree `.venv`,
  `--with pytest`; pytest is not a project dependency). Full-suite baseline vs
  base branch remains a cutover gate, not needed for the scaffold diff.

## 5. Commits (branch `javis-ui`, all on `.30`)

| Commit | Subject |
| --- | --- |
| `c5c9d5720` | javis: scaffold Vite react-ts ui (strict TS, Tailwind 4, vitest) with pre-installed feature deps |
| `8b8b1c601` | javis: glass tokens (DESIGN.md S5/S12), self-hosted Geist, theme pre-paint, shadcn radix/nova init |
| `ac2f40c09` | javis: ship script (dist -> serve/web additive) + ui README + shipped scaffold bundle |
| `9212e9faa` | javis: smoke green — clean npm ci build, shipped via handler :8091, stale hashed assets dropped |
| `2d1b92a30` | javis: serve the bundle under /web/ — handler asset subpaths + vite base /web/, smoke green |
| `08d61cf50` | javis: toolchain to bun (bun.lock, bun test + happy-dom), owner directive; smoke green |

(`serve/web` was touched only via ship output: new `index.html`, `assets/`,
`favicon.svg` overwrite + legacy files intact.)

## 6. Notes for the next agents

- **Tailwind auto-scans `ui/`** — editing `ui/README.md` or adding text files
  changes the CSS bundle (hash churn). Expected; not a regression.
- Hashed assets accumulate in `serve/web/assets/` additively; stale pairs are
  removed by hand until cutover (Task 9) owns the cleanup contract.
- `ui/dist/` stays gitignored; the committed bundle in `serve/web/` is the
  release artifact. Reproduce with `bun install && bun run build && bun
  scripts/ship.mjs`.
- Favicon/asset URLs are absolute `/web/...`; the dev server must be reached
  under `/web/` (vite `base`).
- Storage keys, `BTI18N` string module, polling contract and the shell/router
  acceptance list are untouched here — they belong to Task 1's second half.
- The shared checkout (`…/7ZSqws/source`, branch `qwen4-port`) was never edited;
  rollback = delete the worktree/branch, production release `20w` untouched.
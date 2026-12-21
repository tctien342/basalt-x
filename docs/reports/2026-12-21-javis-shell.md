# Javis shell — router, one-nav top bar, theme, kit, palette, stubs (2026-12-21)

Shell agent report for the Javis UI rebuild (plan Task 1, steps 3–8 + shell
acceptance). Worktree `wt-javis`, branch `javis-ui`, on `.30`. Scope held to
`ui/src/shell/*`, `src/App.tsx`, `src/components/*`, feature route stubs and
shell tests; `src/api` + `src/lib/usePoll|variants` stayed with the data agent.

## Verdict

**Shell complete; every gate green.** `bun test` 32/32 in my suites (66 pass /
1 fail repo-wide — the single failure is the data agent's handler-spawn test,
not shell), `tsc -b` strict + `bun run build` clean, oxlint 0 errors, shipped
into `serve/web/`, and the real handler on `:8091` serves the new bundle at all
4 page URLs with assets 200.

| Gate | Command | Result |
| --- | --- | --- |
| Unit (shell) | `bun test src/shell src/__tests__` | 32 pass / 0 fail, 101 asserts |
| Unit (repo) | `bun test` | 66 pass / 1 fail (`src/api` handler-spawn, data agent's scope) |
| Build | `bun run build` (tsc -b strict + vite) | exit 0; `dist/index.html` 1.44 kB, js 461.75 kB (gzip 148.81) |
| Lint | `bun run lint` | 0 errors / 7 warnings (4 pre-existing conventions: shadcn-generated files, canonical useMediaQuery pattern) |
| Ship | `bun scripts/ship.mjs` | 7 files additive into `serve/web/`; stale scaffold hashes dropped |
| Handler smoke | `.venv/bin/python -m serve.server --mock-engine --port 8091` + curl | `/`, `/api-monitor`, `/monitor.html`, `/notes` → 200 serving `index-lVp1WRSc.js`; `/web/assets/*.js|css` 200 with correct MIME; `/fonts/*.woff2` 200 |

## What landed

### Router (`src/App.tsx` + `src/shell/routes.ts` + `LegacyHashRedirect.tsx`)

- `createBrowserRouter`: `/` → overview, `/api-monitor` + `/monitor.html` →
  monitor, `/notes`, `/lora`, `/aliases`, `/chat`, `*` → 404 card **inside the
  shell** (wordmark/nav intact, "Back to Overview").
- `routes.ts` is the single route source: `TABS`/`TAB_META` (label keys +
  canonical paths) + `HASH_ALIASES` (`api-monitor`/`requests` → monitor,
  `console` → overview — vanilla `shell.js` parity). TabNav, MenuButton and
  the palette all map over `TAB_LIST`; parity is structural, not maintained.
- Legacy hash redirects run per location change with `replace: true`
  (no history entry between alias and target); a sub-route hash
  (`#notes/mistakes/3`) is preserved on the target for the notes feature, a
  bare tab hash is dropped; unknown hashes stay put (vanilla `routeOf`
  semantics, asserted in tests).

### One primary nav per breakpoint (DESIGN.md §3)

- Wide (≥900px): flat `TabNav` — uppercase 10px/.08em, count badges
  (`CountBadge`, warn tone ready), selected = mint text + 1px mint underline,
  arrow/Home/End keys move + wrap + focus (ported from `shell.js`).
- Narrow (<900px): one labelled `MenuButton` (icon + "Menu") with a Popover
  dropdown — same entries, badges and order from `TAB_META`. `useMediaQuery`
  picks exactly one; the tests assert "never both" at both breakpoints.
- `TopBar`: BASALT-X wordmark with the owner-signed diamond glyph, live status
  (`LiveStatus`: square + word, never colour alone; OFFLINE until the state
  stream wires it), `ThemeSwitch`, palette trigger. Glass bar = `glass-bar`
  utility (panel-bg + 18px blur + one structural line).
- Wordmark/status/badges render from `shellState.tsx` slots — the shell owns
  them; no component invents polling.

### Theme (`src/lib/theme.ts` + `storage.ts`)

- `useTheme` is a module-level `useSyncExternalStore` store (ThemeSwitch and
  the palette must share one state), cycling auto → light → dark → auto with
  the vanilla `nextTheme`/`resolveTheme` ports (unknown → auto; "auto" follows
  the OS via a watched `matchMedia`).
- Dark default: nothing stored → dark, matching the pre-paint script in
  `index.html` (which was already correct — unchanged).
- `storage.ts`: typed accessors for the four verbatim keys — `basalt.theme`
  (localStorage), `basalt.key` (sessionStorage), `basalt.chat.v1` (typed
  ChatV1), `basalt.notes.sort` — every access guarded like the vanilla app.

### Kit + palette

- `ConfirmDialog` (Modal — every destructive/one-shot action; confirm closes),
  `FormSheet` (right Sheet — every form/drawer, scrolling body),
  `InfoPopover` (inline-pinned disclosure under its row per §7 — *not* a
  floating layer — plus `InfoHint` tooltip wrapper for short hints),
  `FeatureStub` (the glass "in progress" panel the stubs render).
- shadcn primitives added via CLI: dialog, sheet, popover, tooltip, command,
  badge (+ input/textarea/input-group pulled in) — all token-mapped already.
- `CommandPalette` (cmdk, Cmd/Ctrl+K global toggle): route group from
  `TAB_LIST` ("Go to X" + kind tags), flow entries (Run bench, Serve alias)
  that open their review `FormSheet` instead of running on Enter, theme entry
  labelled from live state ("Switch theme: dark → auto"), hint bar. Esc closes
  and focus returns to the trigger explicitly (radix alone would restore focus
  to `<body>` after a Ctrl+K open — the preview's pattern, tested).
- Ambient layer (§8): static 44px grid + ≤4% accent bloom, fixed behind the
  app; `live-breathe` on the status square only; global reduced-motion kill.

### Feature stubs

`src/features/{overview,monitor,notes,lora,aliases,chat,not-found}/index.tsx` —
placeholder glass panels (title + "In progress") so every route renders while
feature agents replace their own directories.

### Tests (`src/shell/__tests__/tabs.test.tsx`, 32 with scaffold)

Routing table (7 legacy paths + 404), 7 hash-redirect cases + sub-route
preservation + unknown-hash stay, menu↔tab parity both breakpoints (same
entries, one nav each), badge slots (present only where counted), theme cycle
+ dark default + stored-wins + OS-follow + vanilla helper ports, palette route
parity + theme label + flows + Esc focus return + navigate-on-select, storage
keys verbatim + round-trip + invalid-reads-null, route helper ports, app smoke.
`test_web_shell.cjs` behaviour is asserted through the React shell, not
re-stated.

## Fixes found while building (recorded for the next agent)

1. **react-router v8 has no `hash` navigate option** — the hash belongs to the
   `To` object (`navigate({ pathname, hash }, { replace })`). bun test strips
   types without checking; only `tsc -b` caught it.
2. **cmdk needs its `Command` root** — shadcn's `CommandDialog` does not
   provide the store; `CommandInput`/`CommandList` without it crash on open
   (`o.subscribe` of undefined).
3. **happy-dom's default URL is `about:blank`** — `createBrowserRouter` needs
   a real origin; `src/test-setup.ts` now registers with
   `url: "http://localhost:3000/"` (shared file — one-line change + comment).
4. `src/__tests__/scaffold.test.tsx` asserted the old placeholder text
   `BASALT-X`; updated to the shell wordmark link (same assertion as the app
   smoke).

## Rejected / open

- **No bare `/monitor` route** — the handler serves `index.html` only at the 4
  page URLs, so canonical monitor path is `/api-monitor` (reload-safe today);
  `#monitor`/`#requests`/`#api-monitor` all redirect there. `/lora`,
  `/aliases`, `/chat` reload-404 until the cutover handler check (Task 9
  step 1 owns that) — noted, not fixed here.
- Badge `tone="warn"` exists in `CountBadge` (the mock's warn badge) but no
  producer yet; counts stay empty until the state stream/features fill them.
- Data agent's `handler.test.ts` (:8091 spawn) failed in my runs both before
  and after my changes — their scope; my manual smoke proves the handler
  serves the shipped bundle.
- Lint warnings left as-is: `only-export-components` on App.tsx/shellState.tsx
  matches the shadcn-generated files' own pattern; `set-state-in-effect` in
  useMediaQuery is the canonical sync pattern.

## Rollback

`git revert` the shell commit (or restore `serve/web/` from the previous
bridge release) — nothing live changes until deploy; production keeps serving
`qwen4n-20261220w` on :8080.
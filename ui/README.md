# ui/ — Basalt-X console (the Javis rebuild)

The React SPA that replaces the vanilla web console (`../serve/web/*.js` is the
behavioural spec being ported). One app, built by Vite, shipped into the bridge
tree as committed static files. Design language: `DESIGN.md` (glass cyber
console); implementation plan: `docs/plans/2026-12-21-javis-webui.md` in the
NvidiaLLM workspace; visual target: `docs/plans/javis-ui-preview.html`.

**Status: shell (Task 1) + data layer + API Monitor (Task 4) complete.**
Tokens, toolchain, shadcn base, ship pipeline, the router, the one-nav top
bar, theme, the component kit, the command palette and the feature route
stubs are in; `src/api` + `src/lib` (typed client, `usePoll`, the
`variantParts` port) and the `src/features/monitor` tab (request list +
filters, request reader, server log stream, shortcuts, tab badge) are in —
see `docs/reports/2026-12-21-javis-{data,monitor}.md`. The remaining feature
tabs are being replaced per-directory by the feature agents.

## Stack

- React 19 + Vite 8 (`react-ts` template), TypeScript **strict** everywhere.
- **bun** toolchain (owner directive 2026-12-21): `bun install`, `bun run …`,
  `bun test`; `bun.lock` is the committed lockfile (no `package-lock.json`).
  `bunx create-vite` / `bunx shadcn …` for scaffolding commands.
- Tailwind CSS 4 — CSS-first: all tokens live in `src/index.css` (`@theme`),
  no `tailwind.config.js`. `@tailwindcss/vite` plugin.
- shadcn/ui (CLI 4.x, `radix` base + `nova` preset, CSS variables mapped onto
  the DESIGN.md §5 table). Icons: `@tabler/icons-react` (`iconLibrary` in
  `components.json`; the template's lucide was removed).
- Routing: `react-router` v8 `createBrowserRouter` (pushState); legacy hash
  deep links (`#monitor`, `#api-monitor`, `#notes/<cat>/<n>`, …) redirect in
  `src/shell/LegacyHashRedirect.tsx`.
- Tests: `bun test` + Testing Library with **happy-dom** globals registered by
  `src/test-setup.ts` via `bunfig.toml` `[test] preload` (the registration
  carries an explicit URL — react-router's DOM router needs a real origin,
  the registrator default `about:blank` does not provide one).
- Pre-installed for the upcoming tasks (later agents should not need to touch
  `package.json`): `@tabler/icons-react`, `recharts`, `cmdk`, `react-router`,
  `@ai-sdk/react`, `ai`, `@testing-library/react`, `happy-dom`.
- Fonts: Geist / Geist Mono, variable-weight woff2 self-hosted in
  `public/fonts/` (copied from `serve/web/fonts/`, OFL license included).

## Structure

```text
ui/
  index.html          # shell page: pre-paint theme script (basalt.theme,
                      # dark default), font preloads, #root mount
  vite.config.ts      # react + tailwind plugins, base "/web/" (the handler's
                      # asset prefix), "@" -> src alias
  bunfig.toml         # bun test: happy-dom preload
  components.json     # shadcn/ui config (radix base, nova preset, css vars)
  scripts/ship.mjs    # dist -> ../serve/web additive copy (the deploy step)
  src/
    index.css         # THE token source: DESIGN.md §5 palette (dark default +
                      # [data-theme="light"]), glass-panel/glass-bar/
                      # corner-bracket/pop-detail utilities, ambient layer,
                      # theme-light variant, shadcn variable mapping, Geist
    main.tsx          # React entry
    App.tsx           # the routing table + RouterProvider (appRoutes)
    test-setup.ts     # happy-dom global registration for bun test
    __tests__/        # scaffold smoke
    api/
      endpoints.ts    # URL builders for every handler route (pure functions;
                      # the client tests pin the exact wire shape of each family)
      client.ts       # same-origin fetch wrapper: Bearer from the basalt.key
                      # session key, no-store, ApiError{status,message}, the
                      # api.* families and the chat SSE stream handle
      types.ts        # typed responses for every endpoint (no any at the boundary)
      __tests__/      # URL shapes + error mapping + the real-handler
                      # integration (:8091, mock engine)
    lib/
      storage.ts      # typed access to basalt.theme/key/chat/notes.sort
      theme.ts        # useTheme (useSyncExternalStore store) + vanilla ports
      strings.ts      # English-first strings under BTI18N key names (t())
      useMediaQuery.ts# reactive matchMedia (nav breakpoint, auto theme)
      usePoll.ts      # the console's one polling owner: one loop per resource,
                      # visibility/off-screen gating, stale-response drops,
                      # StrictMode-safe; the vanilla cadences (docs inside)
      useVisibility.ts# document-visibility gate
      variants.ts     # the ported vanilla variantParts (serve/web/basalt-x.js)
      __tests__/      # usePoll fake-clock/StrictMode tests; variants port
    shell/
      routes.ts       # THE route source: TABS/TAB_META/hash aliases — TabNav,
                      # MenuButton and the palette all render from it
      shellState.tsx  # engine status + tab badge counts (slots, no polling)
      TopBar.tsx      # wordmark + one nav per breakpoint + status + theme + K
      TabNav.tsx      # wide-screen flat tabs (badges, mint underline, arrows)
      MenuButton.tsx  # <900px labelled menu replacing the tabs (never both)
      LiveStatus.tsx  # square + word, never colour alone
      ThemeSwitch.tsx # auto → light → dark cycle
      CommandPalette.tsx # Cmd/Ctrl+K: shared route list, theme, flows
      LegacyHashRedirect.tsx # old hash deep links → routes
      AppShell.tsx    # workspace layout + palette/flow wiring
      __tests__/      # shell acceptance tests (tabs.test.tsx)
    components/
      ConfirmDialog.tsx # Modal: every destructive/one-shot action
      FormSheet.tsx     # right Sheet: every form and drawer
      InfoPopover.tsx   # inline-pinned detail + InfoHint tooltips
      FeatureStub.tsx   # the "in progress" placeholder panel
      ui/               # shadcn primitives (button, card, dialog, sheet,
                        # popover, tooltip, command, badge, input, …)
    features/
      overview/ monitor/ notes/ lora/ aliases/ chat/ not-found/
                      # route stubs; each feature agent replaces its own dir
  public/
    fonts/            # Geist + Geist Mono variable woff2 (self-hosted)
    favicon.svg
```

## Commands

All from `ui/` (bun ≥ 1.2 on `.30`; `engines` in `package.json`; `bun.lock` is
committed — `bun install` reproduces the tree):

```bash
bun install           # install from bun.lock
bun run dev           # vite dev server (app served under /web/)
bun run build         # tsc -b && vite build -> dist/
bun test              # bun test (happy-dom + Testing Library)
bun run lint          # oxlint
bun scripts/ship.mjs  # dist/ -> ../serve/web/ (additive)
bunx shadcn@latest add <component>   # kit additions (dialog/sheet/popover/
                                     # tooltip/command/badge already in)
```

## Deploy contract

- `bun run build` writes `ui/dist/` (gitignored). `bun scripts/ship.mjs`
  copies the dist file set into `../serve/web/`, overwriting same-named files
  and **never** emptying or deleting legacy files — the vanilla console stays
  the baseline until the cutover task removes it. Drop stale hashed assets by
  hand after shipping (the committed bundle references only the new hashes).
- The committed `serve/web/` output is what ships: `serve/handler.py` serves
  `ROOT/serve/web/<name>` under `/web/` (subpaths included — the javis branch
  relaxed the handler's flat-name guard) plus `/fonts/`; the page URLs
  (`/`, `/api-monitor`, `/monitor.html`, `/notes`) serve `index.html`, and the
  bridge `git archive` release flow is unchanged. No CDN or runtime deps
  outside the bundle.
- Reproducibility gate (plan Global Constraints): from a clean checkout,
  `bun install && bun run build` + ship reproduces the committed `serve/web/`
  bundle. `base: "/web/"` makes every built URL absolute under the handler's
  asset prefix, so it resolves from all page URLs.
- Smoke after shipping: start the handler dev server on a spare port
  (`python -m serve.server --mock-engine --port 8091` from the bridge root,
  existing venv) — `/` must return the new `index.html` and
  `/web/assets/*.js|css` must return 200.

## Conventions for later agents

- Tokens come from `DESIGN.md` §5 only; `src/index.css` is the single source.
  Dark is the default theme; light swaps the same names under
  `[data-theme="light"]` (never a `.dark` class — the `dark` variant is
  re-keyed onto the attribute).
- The nav/palette route list has ONE source: `src/shell/routes.ts` (`TAB_META`).
  Add a tab there and all three surfaces follow.
- Strings: every visible string goes through `t()` from `src/lib/strings.ts`
  under a BTI18N key name (Task 10 ports the dictionaries).
- Storage: typed accessors in `src/lib/storage.ts`; keys stay verbatim
  (`basalt.theme`, `basalt.key`, `basalt.chat.v1`, `basalt.notes.sort`).
- Status/badge slots: fill them through `useShellState()` — no component
  invents its own interval or polling.
- TypeScript strict; no `any` at the API/data boundary; `.tsx` for components.
- Commit style on branch `javis-ui`: `javis: ...`. Work happens in the
  `wt-javis` worktree only; never edit the shared checkout.
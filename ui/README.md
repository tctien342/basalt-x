# ui/ — Basalt-X console (the Javis rebuild)

The React SPA that replaces the vanilla web console (`../serve/web/*.js` is the
behavioural spec being ported). One app, built by Vite, shipped into the bridge
tree as committed static files. Design language: `DESIGN.md` (glass cyber
console); implementation plan: `docs/plans/2026-12-21-javis-webui.md` in the
NvidiaLLM workspace; visual target: `docs/plans/javis-ui-preview.html`.

**Status: scaffold.** Tokens, toolchain, shadcn base and the ship pipeline are
in; the shell/router (TopBar, TabNav, command palette) and feature tabs are the
following tasks. `src/App.tsx` is a placeholder that proves the token pipeline.

## Stack

- React 19 + Vite 8 (`react-ts` template), TypeScript **strict** everywhere.
- Tailwind CSS 4 — CSS-first: all tokens live in `src/index.css` (`@theme`),
  no `tailwind.config.js`. `@tailwindcss/vite` plugin.
- shadcn/ui (CLI 4.x, `radix` base + `nova` preset, CSS variables mapped onto
  the DESIGN.md §5 table). Icons: `@tabler/icons-react` (`iconLibrary` in
  `components.json`; the template's lucide was removed).
- vitest + Testing Library (jsdom) wired through `vite.config.ts`.
- Pre-installed for the upcoming tasks (later agents should not need to touch
  `package.json`): `@tabler/icons-react`, `recharts`, `cmdk`, `react-router`,
  `@ai-sdk/react`, `ai`, `vitest`, `@testing-library/react`, `jsdom`.
- Fonts: Geist / Geist Mono, variable-weight woff2 self-hosted in
  `public/fonts/` (copied from `serve/web/fonts/`, OFL license included).

## Structure

```text
ui/
  index.html          # shell page: pre-paint theme script (basalt.theme,
                      # dark default), font preloads, #root mount
  vite.config.ts      # react + tailwind plugins, base "./", "@" -> src alias,
                      # vitest jsdom config
  components.json     # shadcn/ui config (radix base, nova preset, css vars)
  scripts/ship.mjs    # dist -> ../serve/web additive copy (the deploy step)
  src/
    index.css         # THE token source: DESIGN.md §5 palette (dark default +
                      # [data-theme="light"]), glass-panel utility, theme-light
                      # variant, shadcn variable mapping, Geist @font-face
    main.tsx          # React entry
    App.tsx           # scaffold placeholder (replaced by AppShell in Task 1)
    components/ui/    # shadcn primitives (button, card; more via shadcn add)
  public/
    fonts/            # Geist + Geist Mono variable woff2 (self-hosted)
    favicon.svg
```

## Commands

All from `ui/` (node ≥ 24, npm ≥ 11 — `engines` in `package.json`;
`package-lock.json` is committed, `npm ci` reproduces the tree):

```bash
npm ci              # clean install from the lockfile
npm run dev         # vite dev server (public/ served at /, so /fonts/ works)
npm run build       # tsc -b && vite build -> dist/
npm test            # vitest run
npm run lint        # oxlint
node scripts/ship.mjs   # dist/ -> ../serve/web/ (additive)
```

## Deploy contract

- `npm run build` writes `ui/dist/` (gitignored). `node scripts/ship.mjs`
  copies the dist file set into `../serve/web/`, overwriting same-named files
  and **never** emptying or deleting legacy files — the vanilla console stays
  the baseline until the cutover task removes it.
- The committed `serve/web/` output is what ships: `serve/handler.py` serves
  `ROOT/serve/web/<name>` under `/web/` (and `/fonts/`), the page URLs
  (`/`, `/api-monitor`, `/monitor.html`, `/notes`) serve `index.html`, and the
  bridge `git archive` release flow is unchanged. No CDN or runtime deps
  outside the bundle.
- Reproducibility gate (plan Global Constraints): from a clean checkout,
  `npm ci && npm run build` + ship reproduces the committed `serve/web/`
  bundle. Asset URLs are relative (`base: "./"`) so the bundle is
  location-independent.
- Smoke after shipping: start the handler dev server on a spare port
  (`python -m serve.server --mock-engine --port 8091` from the bridge root,
  existing venv) — `/` must return the new `index.html` and
  `/web/assets/*.js|css` must return 200.

## Conventions for later agents

- Tokens come from `DESIGN.md` §5 only; `src/index.css` is the single source.
  Dark is the default theme; light swaps the same names under
  `[data-theme="light"]` (never a `.dark` class — the `dark` variant is
  re-keyed onto the attribute).
- TypeScript strict; no `any` at the API/data boundary; `.tsx` for components.
- Storage keys stay verbatim: `basalt.theme`, `basalt.key`, `basalt.chat.v1`,
  `basalt.notes.sort`.
- Commit style on branch `javis-ui`: `javis: ...`. Work happens in the
  `wt-javis` worktree only; never edit the shared checkout.
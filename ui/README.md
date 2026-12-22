# ui: the Basalt-X web console

React 19, Vite, Tailwind 4, Radix primitives. Read [DESIGN.md](DESIGN.md) before changing anything visible.

- `bun install`, then `node node_modules/.bin/vite --port 5180`: a preview fed by the live engine at `UI_ENGINE` (default
  `http://127.0.0.1:8080`). Reads and chat pass; other writes are refused unless `UI_WRITE=1`.
- `node_modules/.bin/tsc -b`, `bun test`, `node node_modules/.bin/vite build`.
- The build goes to `dist/`: flat files with hashed names, served by the bridge under `/web/`, fonts from `/fonts/`. Pages are
  hash routes (`/#/notes/quizlm/12`), so the bridge needs no new route; old page URLs and hashes are mapped in `src/app/routes.tsx`.

Folders: `src/app` (shell, engine stream, routes), `src/components/ui` (the kit), `src/features` (one folder a page), `src/api`
(typed client), `src/lib` (helpers).

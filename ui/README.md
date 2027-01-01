# ui: the Basalt-X web console

React 19, Vite, Tailwind 4, Radix primitives; the 3D picture is plain WebGL2. What the pages show: [docs/console.md](../docs/console.md).
Read [DESIGN.md](DESIGN.md) before changing anything visible.

## Work on it

- `bun install`, then `node node_modules/.bin/vite --port 5180`: a preview with hot reload, fed by the live engine at `UI_ENGINE`
  (default `http://127.0.0.1:8080`). Reads and chat pass; other writes are refused unless `UI_WRITE=1`.
- Checks: `node_modules/.bin/tsc -b`, and `bash scripts/test-ram.sh 512 45 FILE...` for the tests of what you changed (each file in
  its own process with a memory limit; a plain `bun test` of everything once used up the machine's RAM).
  A list with the same key twice fails its test (`src/test-setup.ts`): in the browser, rows that are gone would stay on the page.
- The training on the Overview, without a trainer: `/dev/show.html?play=lora|pack|beside|chat|idle&at=start|run|late|paused|back|cycle|end|failed|stopped`
  on the same preview (`dev/engine.ts` makes the answers up). It also tells what a frame of the picture costs the graphics card. Never built or shipped.
- The 2-bit copies on the same page: `&copies=busy|still|unused|grow|shrink|empty|off`, with their setting at `#/engine/settings?open=speed` (`&cold`: fixed at the start, as an older engine has it).
- The Profile view without an engine, on the same page: `&profile=ready|empty|waiting|running|refused|broken|cannot|old` at `#/engine/profile` (`dev/profile.ts`, made-up figures); Measure takes its course there, with a test prompt too.
- Search vectors that are made and sources that are read, on the same page: `&index=5|45|98|waits|cards|end&reading=0..4`, also at `#/knowledge` and `#/knowledge/nextjs`; `&flip=6` lets a request come and go (`dev/knowledge.ts`).
- The Tools page and the tools of an alias, on a made-up server: `/dev/tools.html#/tools`, `#/models/aliases/m-trader` (`?theme=light`, `?slow=2000`, `?try=8000`, `?broken`, `?away`, `?nosystem`: see `dev/tools.tsx`; `dev/tools-server.ts`), with an assistant that follows a script (in the chat: "Compare ...", "Add these ..." and "How did it go?" play comparisons, `dev/comparisons-server.ts`). Nothing reaches the engine.
- The Thinking page, the template of an alias and a request led by one, on a made-up server that streams: `/dev/think.html#/thinking`, `#/models/aliases/m-coder` (one template), `m-all` (several), `m-modes` (thinking modes with auto), `m-fast` (speed settings with a closeness test, made-up figures: `dev/closeness-server.ts`), `#/requests/r1` (led), `r2` (picked), `r3` (picked none), `r4` to `r6` (a mode that was picked, one the model changed, one the alias has not) (`?theme=light`, `?speed=20`, `?empty`, `?old`, `?broken`, `?fail`: see `dev/think.tsx`; `dev/think-server.ts`).
- The Chat templates page and the choice of a chat template in the alias form, on a made-up server: `/dev/templates.html#/templates`, `#/templates/short-effort` (in use), `no-line-end` (stopped by a check), `#/models/aliases/m-coder` (`?theme=light`, `?empty`, `?old`, `?moved`, `?fail`: see `dev/templates.tsx`; `dev/templates-server.ts`). With `UI_ENGINE` at a test server, `index.html#/templates` talks to real routes; checks and renders pass without `UI_WRITE`.
- The Comparison page on a made-up server that runs the queue, checks and mends: `/dev/compare.html#/compare` (`?n=4&kind=html&times=3&go` starts one at once; `queue=5`, `old=60`, `faulty`, `fail`, `cut`, `endless`, `hide`, `paused`, `busy=share|pause`, `limit=10`, `rate=10`, `unable`, `rests`, `anew`, `file`, `away`, `goes`, `stay`, `speed=5`, `temp=0`, `measured`, `norate`, `other`, `misfit`, `games`, `heavy`, `grounds`, `gone`, `poor`, `theme=light`: see `dev/compare.tsx`; `dev/compare-server.ts` and `dev/compare-grounds.ts` are also the servers of its tests).
- The Requests page on a made-up server: `/dev/requests.html#/requests`, `#/requests/sessions` (`?requests=5000&steps=1000`, `slow=800`, `running`, `theme=light`: see `dev/requests.tsx`).
- A slot that waits for a tool, on the same page: `play=chat&tool=python`.
- What is throttled, on the same page: `&heat=cool|warm|ram|cpu|card|ssd|cap|all`. The device guard: `&guard=ready|start|hold|full`, also at `#/engine/settings?open=guard`.
- When the engine is idle there is little to see: send it a few requests to look at the matrix, the waves and the charts.

## Ship it

The bridge has no Node, so the build is committed in `serve/web`. After a change:

```sh
node node_modules/.bin/vite build
cp ../serve/web/README.md /tmp/web-README.md && rm -r ../serve/web && cp -r dist ../serve/web && mv /tmp/web-README.md ../serve/web/README.md
```

`serve/tests/test_live_usage.py` checks that every file the page names is served. On a running server: back up its `serve/web`, copy
the new files, replace `index.html` last, then remove the old ones. No restart; open pages need a reload.

What the bridge asks of the build (`vite.config.ts` sees to it): flat files under `/web/`, fonts only from `/fonts/NAME.woff2`.
Pages are hash routes (`/#/notes/PROJECT/12`), so the bridge needs no new route; every address that ever worked still opens the same thing
(`MOVED` and `OLD_ROUTES` in `src/app/routes.tsx`; `src/app/__tests__/places.test.tsx` goes through all of them). Links in the page lead to the new address, not through an old one.

## Where things are

- `src/components/ui/select.tsx`: the one select, a popover with a list (Radix and cmdk). Give every option a title and, where picking it means something, an `about`; from nine options on it has a search. No native `select`. In tests: `pickOption`, `optionsOf` of `src/test-select.ts`.
- `src/lib/avatar.ts`: which avatar a model name has: a shape of open-bot-avatar and a colour, from a hash of the name, so the choice is not stored (`components/avatar.tsx` keeps the finished drawings in this browser, by `lib/kept.ts`; change the version in its key with the package); two of one list never look the same. That holds only when the rows stand in one order everywhere: the served model, its listed aliases as the registry has them, the rest (`inListOrder` on the Models page, `modelLooks` in the chat). An alias may keep a picked one (`avatar`, "mug/teal"). `src/components/avatar.tsx` draws it: a picture, or `live` in one place; the package (some 35 kB gzip) loads with the first one.
- `src/App.tsx`: the routes; an error of a page is shown in its place, with the menu still there. Each page is a file of its own; the others are fetched one after another once the first one is up and idle, and a page that is there opens without a skeleton. `src/app`: shell, menu, routes and the engine stream (`engine.tsx`). `settle.ts` hides a request until the engine names its slot;
  `read-meter.ts` works out each slot's reading speed, and `speed()` that of the last seconds (`readSpeed` in `engine.tsx`: the engine's own figure is the mean since the read began). `copies-meter.ts` does the same for the 2-bit copies, of which the engine only sends totals since its start (`copies_lately` of the frame). `palette.tsx` is Go to (Ctrl K): pages and their views, aliases, adapters, settings by name, and a search in the notes and the log.
- `src/scene`: the 3D picture behind every page. `scene.ts` draws, `glsl.ts` has the shaders, `training.ts` the paths and places of the training
  (light, plates of names), `shield.ts` the webs of the device guard in the two rings (from `lib/guard.ts`), `embers.ts` the glow and embers of what is throttled (from `lib/heat.ts`, which the page's words use too), `shell.ts` the shell of 2-bit copies around the blocks and its waves, `vectors.ts` the search vectors that are made (rays, and the motes they become). `feed.ts` turns an engine frame and the training feed into what it shows, and decides which
  training is shown (`show.ts` gives it to the page too, so that picture and words agree); `backdrop.tsx` places it. The canvas must stay
  opaque: on a see-through one some browsers drop light that covers nothing. `sketch.ts` is the same thing, from the same data and with every part of it, drawn flat and small on a 2D canvas, for the Chat page, where nothing moves behind the text.
- What comes in a flood is drawn at a pace: `src/lib/paced.ts` (chat, alias trials, thinking templates, log) draws once for all that came and rests twice as long as the draw took; `lib/stateStream.ts` passes on the newest of the engine's readings, at most five a second.
- The build runs the React Compiler (`vite.config.ts`, with Babel 7: with Babel 8 it skips every nested default). It keeps what a component worked out until its inputs change, so nothing from outside React may be read while drawing: take the time from `src/lib/useNow.ts` and hand it on (`ago(t, now)`); a hook that reads a registry says `"use no memo"` (`usePoll`, `useShow`). `bun test` runs without the compiler: look at the built page after a change.
- `?perf` in the address shows how smoothly this browser draws the page (`src/lib/perf.ts`, `src/app/perf-panel.tsx`): frames, waits, the graphics card's time for a 3D frame. Off, nothing is measured.
- `src/features/overview`: the page. `readings.ts` works out every figure and the words to the picture (`doing`), `stage-status.tsx` is the panel that says what goes on (`acts`), with the instrument `instrument.ts` draws, `float-log.tsx` shows the newest log lines over it (a poll every 1.5 s, not a stream: a browser keeps only six connections to a server), `training.tsx` has what stands there while a model is trained. `first.tsx` says where to send the first request, also on the Requests page, while the saved totals count none: the list itself is empty after every start. The server's own warm starts (rows without an API path, `src/lib/requests.ts`) are in no list and no headline, and an answer of under 16 tokens is no headline speed.
- `src/features`: one folder a page. `src/components/motion`: everything that moves, with its own README. `src/components/ui`: the kit (`failure.tsx`: why the server could not do something, GitHub's limit in the reader's time). `src/api`: the typed client. `src/lib`: helpers.

- `src/app/routes.tsx`: `AREAS`, the one table of areas, menu entries and views. The menu, the switch between the views of a page, the phone bar with its *More* sheet, the palette (also by old names, `also`) and the window's title are all made from it.
- `src/app/last.tsx`: the menu leads back to where one was. For each entry with views the last address (view, filters, what was open) is kept as long as the browser's tab (`basalt.places` in the session's storage) and is the link's address
  in the menu, the phone bar and Go to. From within an entry its link goes to the first view. Only an address can be remembered: a tab, a filter or a choice in a page that should come back belongs in the query. Something new that was only begun
  (`…/new`, `?new=1`) is not kept. A page that finds what its address names gone puts `<OrTheList />` into what it says: whom the menu led there gets the list instead, whom a link led there reads that it is gone.
- `src/app/kept.tsx`: pages that stay while another one is open, with React's `<Activity>`. `kept: true` at a view in `AREAS` is all it takes; at most five stay, with the open one. Coming back, the page is there as it was left (typed words, folds, scroll place)
  and its feeds are read once at once. For a page to be kept:
  - its filters belong in the address: the link of its tab leads there with them, and a click on the open tab takes them off.
  - it must ask for nothing while hidden. Effects end when it is hidden and begin again when it is shown, so `usePoll` and streams opened in an effect are silent by themselves; a loop begun by a click is not. `useEngine` and the address stand still.
  - its effects must be safe to begin again: one that scrolls, focuses or resets "at the start" does so at every return (`useFollow` in `chat/conversation.tsx` looks whether the question is a new one).
  - what the rest of the app looks for in the document (`data-stage`) must be put there by a layout effect and taken away by its end: a hidden page is still in the document.
  - not for unsaved text behind a question ("Discard changes": it would come back), for canvases in use, or for what is opened from a list (one alias, one tool): that begins anew.
- `src/app/joined.tsx`: pages that share a head. The title, the views and the actions stay where they are while the view changes; a view's `Page` puts its line and its actions in there. The page of one thing (`detail`) has its own head, and its menu entry stays lit.
- `src/components/mark.tsx`: the mark of Basalt-X, which does what the engine does (`markState` in `src/app/engine.tsx`); shape and colours in `src/lib/mark.ts`, which `public/favicon.svg`, `public/mark.svg` and the README's pictures repeat. Every state: `/dev/show.html?play=idle&mark=idle|read|write|load|off`.
- `src/components/ui/find.tsx`: the search of a list, the same everywhere: `useFind("a name of its own")`, `ListSearch` at the head of the list (`/` goes there, Esc empties it, it says how many of how many), `NothingFound` in place of the rows. What was typed is still there when one opens a row and comes back. `src/lib/find.ts` compares without case and marks; give it all that a person remembers of a row.
- `src/components/ui/sideways.tsx`: one line of like things (tabs, chips, clients, a toolbar) that never wraps and scrolls sideways, with a fade and a small arrow only at a side where there is more. `at` says which one is chosen; it comes into sight. `Segmented` and the views beside a title stand in it. Not for fields, texts, tables, the main action, or what must be seen all at once.

To add a page: a folder in `src/features`, a route in `src/App.tsx`, an entry or a view in `AREAS`. A list that can grow past a handful has a search.

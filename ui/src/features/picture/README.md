# Pictures to share

A picture made in the browser, on a background, in three shapes. The Comparison (`features/compare/poster`) and any other page that shares one use this; it knows nothing of what is in the picture.

| File | What it does |
|---|---|
| `PictureDialog.tsx` | The dialog: shape, background, the picture, Share, Copy, Download, and why there is none |
| `paint.ts` | A ground by its id, with the colours of all that stands on it |
| `letters.ts` | Fonts, lines, cutting |
| `style.ts` | The colours (`styleOf`), the body of a card, a sheet for words (`labelled`), the bottom line (`sign`) |
| `ground.ts` | What a ground is told (`Spec`, `At`) and what is wrong with one that was drawn (`judged`) |
| `grounds/` | Ours, a function each; `index.ts` is the list, `tools.ts` noise, veils, colours. `stone.ts`: the columns of basalt |
| `run.ts`, `worker.ts` | Draws one away from the page's thread: ours in a worker, one by a model in a worker inside a shut frame |
| `own.ts` | Those that a model writes, as the server has them (`serve/grounds`) |
| `tiles.ts`, `GroundList.tsx` | The small demo pictures and the list of them |
| `GroundDialog.tsx`, `WrittenBy.tsx` | A new one; its picture, code, changes and versions; who writes |

- A ground is `(x, at) => ({ accent? })`: it paints the whole size, takes its chance from `at.random()` only, and stays calm where `at.away(px, py)` is small, as the words of `foot` stand there on the ground itself. `title` is a sheet with words that covers what is under it, as the cards do. Most of it is seen at the edges, between the cards and in a free place of the grid. A new one of ours: a function and a line in `index.ts`. Change `DRAWN` in `tiles.ts` when one is drawn in another way.
- Whether the words are light or dark is read from the pixels under them, never told by the ground. The colours of the cards follow from that (`styleOf`).
- A program by a model is a stranger's: its frame has no origin and no network, it finds none of the names of the page, it is ended after 5 seconds, and only pixels and one colour come out. The server wraps it the same way, so the lines of faults agree: change `script()` in both or in none.
- The page looks at each new version once, in two shapes, and tells the server what it saw (`seen`). The kinds are in `Fault`; each text is a sentence that a model can act on. The limits are loose on purpose, as every fault costs a run of the model.
- Who writes them and how often a fault is mended is one setting on the server, the same as on the Engine page; one ground may have its own.

## A picture of your own

1. Open `PictureDialog` with `make`: plan where all stands, `await paint(ground, spec, signal)`, size the canvas, draw `picture` over all of it and close it, then yours in the colours of `style`. Throw when `signal` is aborted. `make` is called again for another shape or background, and when `of` changes.
2. `spec`: the size in units, `cards` with the colour of whose they are, `title` a sheet that covers the ground too, `foot` the places of words on the ground itself.
3. Sizes in units of a picture 1600 wide (tall: 1200), drawn at twice that. Browsers draw at most 16,000 px to a side.

Tests: `__tests__/`, on the made-up server of `dev/compare-grounds.ts`; drawing itself needs a browser: `/dev/compare.html?grounds` (see `ui/README.md`).

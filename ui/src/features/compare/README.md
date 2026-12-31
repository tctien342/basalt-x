# Comparison

`#/compare` the form, the queue and the last comparisons; `#/compare/ID` one of them. One prompt goes to two to six aliases, each answers one to three times, and the answers stand beside each other as text, HTML or SVG. The server asks, checks, mends and keeps everything (`serve/comparisons.py`); this folder chooses what is asked, watches the one on the page and shows it.

| File | What it does |
|---|---|
| `kinds.ts` | The kinds and the text that goes behind the prompt of each. The web agent's tools send the same |
| `domain.ts` | A comparison as the page has it, examples, how code is found in a reply (`codeOf`), the verdict of a check, tries, means and ranges |
| `wire.ts` | The shapes of the server, and how `Run` is made of a snapshot and goes on with each event (`after`) |
| `store.ts` | The form, the one that is watched, the queue and the history. Outside React |
| `index.tsx` | The page: form, course in one line, grid of answers, one round at a time, the empty page |
| `Composer.tsx`, `choices.tsx` | The form, its settings, and the line over the results |
| `Column.tsx`, `Output.tsx`, `Large.tsx` | An answer, the head over the answers of an alias, what is shown of it, one with the whole window |
| `Page.tsx`, `pictures.ts` | A page or drawing in its card: as far as it is written, then a picture of it, and "Run". Makes and keeps the pictures, and says which page runs |
| `Thumbs.tsx` | The same pictures small, in the history and under the large view |
| `Lists.tsx` | The queue and the history |
| `Setting.tsx` | "All comparisons": what they do while another request runs, and the quiet line that says it |
| `poster/` | "Share your comparison": `Share.tsx` the view, `poster.ts` plans the picture and draws what stands on the ground, `said.ts` has its words and figures. Its order: see below. Dialog, backgrounds, letters: `features/picture` |

- `sides` lie round after round: the first answer of every alias, then the second ones. `order` gives the columns from left to right; hiding the names mixes it. Which ones are hidden is kept in this browser only (`basalt.compare.views`).
- Each connection begins with a snapshot, so after a lost one nothing is missed or doubled. An answer without news stays the same object and its column is not drawn again.
- `go` counts the beginnings of an answer, a retry is one more in `earlier`. Both name the frame of a page: the newest try that was seen stays until a newer one shows something, also when that takes two retries.
- When a part of the changes did not fit (`leftOut`) and the page is still faulty, the same retry goes on with the whole file: what the changes led to is kept as `drawn`, only so that it stays to be seen until then.
- A retry is asked for changes only. Their words are `patch` and never run into `text`, which is the whole file or empty; `withFile` gives the last whole one for copying and for the shared picture. The Code view shows the changes while they are written (`changesOf`), afterwards what differs from the try before (`diffLines` of the script page).
- `check.notes` is what the check saw but does not count as a fault; it stands with the errors, behind one button.
- With hidden names nothing may tell who it is: no avatar, level, thinking, tokens or reason. What the check found is shown.
- Figures are tokens, never time or speed, which tell of the server and the moment. The count of an answer is the sum of its tries; thinking and answer are those of the first one, the retries stand apart. All bars of a comparison have one scale (`scaleOf`). No answer is marked as the best.
- The one exception is a comparison with `way` "measured" (order "measured" of the server): each answer runs alone at the engine, alias by alias, and has its `speed`, each alias its `speeds`. They come from the server and are never worked out here. The answers come in the order they are asked; `toldOf` puts them round after round, as `sideAt` finds them. With the names hidden no speed is shown, as no other figure is.
- What comparisons do beside other requests is one setting for all of them on the server. It comes with the queue (`queue.setting`), so a change made elsewhere is seen with the next reading. An answer that rests to keep to the limit keeps its state and has `held` "limit".
- "Not fully checked" (`sound` null) is neither sound nor failed: nothing was found, but the page uses something the checker cannot try, and that is said.
- Words of errors come from the model's page and are shown as text only.
- Pages and drawings run only in the shut frames of `features/chat` (`live-view.tsx`; `still.ts` for the picture). A frame that gives nothing is asked a second time; a drawing is then taken as its own file, and such a fault is not kept: the next one who asks has it tried again.
- Every page has the same window, whatever the size of its card (`WINDOWS`: 1280 x 800 or 390 x 844), so that they can be compared and one picture serves all places. Only the large view gives a running page more room.
- The pace belongs to the page and not to a card. What comes from the server is shown for all columns together, four times a second for pages and drawings and ten times for text (`DRAW_MS` in `store.ts`), and a column without news is not drawn. The drawings share one line (`frames.ts` of the chat). Measured at the end of 2026 with games that never stand still, on a processor made four times slower: 6 cards 60 frames a second and no preview older than 6 s; 18 cards 56 and about 9 s.
- On a phone the chosen aliases are one line that scrolls sideways (`components/ui/sideways.tsx`); the button that adds one and *Run* stand outside it. An added one is brought into sight.
- The code of finished answers stands there plain at once and gets its colours one column after another (`calm` of `Code` in the chat): six in one go held the page for half a second on a slow machine.
- A finished page is a picture. It is drawn once, in a hidden frame that is then taken away, and kept by the hash of its code, its kind and its width: in memory, and in IndexedDB (`basalt.compare`, at most 400 or 150 MB, the one not used for longest goes first). The theme is no part of it: a page always stands on a light ground. Change `DRAWN` when they are drawn in another way. The server does not know them, so another browser draws its own.
- "Run" puts the page itself over its picture. One runs at a time; it ends when it leaves the view, when another one runs and when the tab is hidden. One that moves shows its play mark always.
- The whole console has no 3D ground while answers are shown (`useNoGround`).
- The picture is made in the browser and sent nowhere. The same prompt always gives the same ground. One in which the answers would be too small gets taller than its shape. Its signature is drawn from `src/lib/mark.ts`.

## The shared picture

For one who looks at it and was not there, in this order: what came out, whose it is, how it went, what was asked, what made it.

- The answers begin at the top, from edge to edge, as large as their number allows; `gridOf` tries every arrangement and `plan` takes the lowest picture in which they are as large as they can be (wide: up to 5:4, tall: up to 3:5). Pages are pictured down to their end, so a high card shows more.
- Under an answer: name, what this alias was set to and others were not, what the check found, and the figures from the right, at the same place in every card (`wayOf` picks one way to say them for all). "Fewest tokens" and "highest" stand only where they are a fact (`only` in `said.ts`): one alone has it, and all are known. An answer that was cut or is faulty never has the fewest tokens; its speed counts like any other.
- The prompt is small (15 to 17 units of 1600, about 12 % of the picture at most), straight on the ground, in the free place of the grid if there is one. A long one is cut at a word and says how many are missing. It is no headline; only a title that somebody gave is one. Names and figures stay in the frame of their answer: tried on the ground, they could be read, but nothing was left of it.
- `u` makes letters larger on the tall shape, which is for phones.

Look at it without a server: `dev/compare.html` (see `ui/README.md`). Tests: `__tests__/`, on the made-up server of `dev/compare-server.ts`.

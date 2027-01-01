# Comparison

`#/compare` the form, the queue and the last comparisons; `#/compare/ID` one of them. One prompt goes to two to six aliases, each answers one to three times, and the answers stand beside each other as text, HTML or SVG. The server asks, checks, mends and keeps everything (`serve/comparisons.py`); this folder chooses what is asked, watches the one on the page and shows it.

| File | What it does |
|---|---|
| `kinds.ts` | The kinds and the text that goes behind the prompt of each. The web agent's tools send the same |
| `domain.ts` | A comparison as the page has it, examples, how code is found in a reply (`codeOf`), the verdict of a check, tries, means and ranges |
| `wire.ts` | The shapes of the server, and how `Run` is made of a snapshot and goes on with each event (`after`) |
| `store.ts` | The form, the one that is watched, the queue and the history. Outside React |
| `index.tsx` | The page: form, course in one line, grid of answers, one round at a time, the empty page |
| `Composer.tsx`, `choices.tsx` | The form, its settings, and the line over the results with the ways to go on from one |
| `arrange.tsx` | Another order by dragging or with the arrow keys: the columns, the tabs over them on a phone, the chips of the form |
| `AddAlias.tsx` | "Add alias": one more for the comparison on the page |
| `Column.tsx`, `Output.tsx`, `Large.tsx` | An answer, the head over the answers of an alias, what is shown of it, one with the whole window |
| `Page.tsx`, `pictures.ts` | A page or drawing in its card: as far as it is written, then a picture of it, and "Run". Makes and keeps the pictures, and says which page runs |
| `Thumbs.tsx` | The same pictures small, in the history and under the large view |
| `Mend.tsx` | "Mend": one try more by hand, with what its alias will be told |
| `Lists.tsx` | The queue and the history |
| `Setting.tsx` | "All comparisons": what they do while another request runs, and the quiet line that says it |
| `poster/` | "Share your comparison": `Share.tsx` the view, `poster.ts` plans the picture and draws what stands on the ground, `said.ts` has its words and figures. Its order: see below. Dialog, backgrounds, letters: `features/picture` |

- `sides` lie round after round: the first answer of every alias, then the second ones. `order` gives the columns from left to right; hiding the names mixes it, and a hand may change it (`compare.arrange`). It is kept with what is hidden, in this browser only (`basalt.compare.views`, the newest 50); the server knows the order they were asked in and nothing else.
- What follows `order`: one round and all of them, the large view, the small pictures, the shared picture, the faces over the results and in the history, *Edit as new* and *Run again*. With hidden names the last three keep to the order they were asked in, as the one on the page would tell there who is who. Hiding the names mixes an order that was set by hand, and it does not come back with the names.
- A column that changes its place is not moved in the document: a frame that is moved begins anew, in every browser. `useArrange` gives the places by the style `order` and the order in the document as `laid`, which changes only when the order was made elsewhere. So no rule for the grid may ask for the first or last child. While one is dragged only the boxes round the columns are drawn; the order is set when it is let go. Esc, a browser that scrolls instead, and an alias that comes take it back.
- In the dialog of the shared picture all aliases stand in one line, those of other comparisons among them, moved by the same `useArrange`. There is one order: that of the comparison itself goes to the page (`onArrange`), where one of another comparison stands is known to the dialog only. The picture stays that of the comparison it was opened from, also when another one's alias is first. Its cards cannot be dragged: it is one drawn picture, and is drawn anew for each order.
- One alias that is there more than once has its thinking level beside its name (`levelBeside`): in that dialog and on the tabs; heads and chips always say it.
- A finger takes only the grip, or a tab, as the rest scrolls; the mouse also the head of a column and the whole chip.
- Three ways to go on: *Add alias* asks one more in this comparison (`compare.extend`, one call each), *Edit as new* opens the form filled from it and makes another, *Run again* asks all aliases once more in another. When the form has only more aliases than the one it came from (`compare.extra`), it offers to add them there.
- A column that is added comes by itself, as a new snapshot with more answers, on every page that is open; the sides that were there stay the same objects. It stands last in `order`. With hidden names the last one would be the new one, so the columns are mixed when it comes, and once more when all is over, as the one at work is known until then. Each browser mixes for itself.
- An alias can be added while another model is in use. Its column then has its own `base` and `pack`; `writerOf` and `apartBy` say "Written by ..." at each column and card where they are not all alike, and then no speed is the highest.
- Each connection begins with a snapshot, so after a lost one nothing is missed or doubled. An answer without news stays the same object and its column is not drawn again.
- `go` counts the beginnings of an answer, a retry is one more in `earlier`. Both name the frame of a page: the newest try that was seen stays until a newer one shows something, also when that takes two retries.
- When a part of the changes did not fit (`leftOut`) and the page is still faulty, the same retry goes on with the whole file: what the changes led to is kept as `drawn`, only so that it stays to be seen until then.
- A retry is asked for changes only. Their words are `patch` and never run into `text`, which is the whole file or empty; `withFile` gives the last whole one for copying and for the shared picture. The Code view shows the changes while they are written (`changesOf`), afterwards what differs from the try before (`diffLines` of the script page).
- *Mend* stands at every finished page or drawing that has a file. `reportOf` puts together what is known: the errors of the server's check, and what went wrong in this browser (`trouble` in `pictures.ts`) with the lines of code round it and the lines it was called from. The field is all that the alias is told. `retries` of an answer is how many tries it has by now, once one was asked for by hand. A server without the call answers 404, which is said there.
- Safari hides what an error in a frame without an origin says ("Script error."). `readable` in the chat's `preview.ts` gives each script an address of its own there, with its line numbers kept; the rules of the frame stay as they are.
- *Download* gives the file that is looked at, whole, also where the try is only changes; with hidden names its name has the letter (`fileOf`).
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
- A page with a large canvas is looked at until something is on it and has stopped to grow (`settles.ts` of the chat), for 9 seconds at most on top of the usual time; after 2.5 it goes behind others that wait. One that was not ready then is kept with `unready`, and tried again at the next two visits. Tried on 2027-01-01 in Chromium and WebKit with canvases that show after 0, 1, 3 and 6 seconds, in pieces, fading in, under a loading layer or word, in a worker, lost, never, and with none: a page without a canvas takes as long as before.
- Safari draws an image before the pictures inside it are there, and so for each size anew: pictures of pages had no canvas. `arrives` in `settles.ts` compares with the same drawing without them and draws again.
- "Run" puts the page itself over its picture. One runs at a time; it ends when it leaves the view, when another one runs and when the tab is hidden. One that moves shows its play mark always.
- The whole console has no 3D ground while answers are shown (`useNoGround`).
- The picture is made in the browser and sent nowhere. The same prompt always gives the same ground. One in which the answers would be too small gets taller than its shape. Its signature is drawn from `src/lib/mark.ts`.

## The shared picture

For one who looks at it and was not there, in this order: what came out, whose it is, how it went, what was asked, what made it.

- The answers begin at the top, from edge to edge, as large as their number allows; `gridOf` tries every arrangement and `plan` takes the lowest picture in which they are as large as they can be (wide: up to 5:4, tall: up to 3:5). Pages are pictured down to their end, so a high card shows more.
- Any answers can be in it, one at least, and with *Add* those of other comparisons of the same kind, six aliases in all. The choice is the dialog's own. Each answer is drawn once, when it is first wanted.
- `saidOf` holds figures against each other ("fewest", "highest", one scale for the bars) only when all answer the same prompt, instruction and files, and speeds only when they were measured on the same cards, pack and release. What is not alike is said at its card (`apart`). One alone is held against nothing. Names that are hidden in this browser stay hidden, and letters go on from one comparison to the next.
- Under an answer: name, what this alias was set to and others were not, what the check found, and the figures from the right, at the same place in every card (`wayOf` picks one way to say them for all). "Fewest tokens" and "highest" stand only where they are a fact (`only` in `said.ts`): one alone has it, and all are known. An answer that was cut or is faulty never has the fewest tokens; its speed counts like any other.
- The prompt is small (15 to 17 units of 1600, about 12 % of the picture at most), straight on the ground, in the free place of the grid if there is one. A long one is cut at a word and says how many are missing. It is no headline; only a title that somebody gave is one. Names and figures stay in the frame of their answer: tried on the ground, they could be read, but nothing was left of it.
- `u` makes letters larger on the tall shape, which is for phones.

Look at it without a server: `dev/compare.html` (see `ui/README.md`). Tests: `__tests__/`, on the made-up server of `dev/compare-server.ts`.

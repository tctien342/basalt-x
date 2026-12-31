# Basalt-X console: design rules

One operator watches and steers an inference engine all day, often with several agents running. The interface is quiet and
exact: the data is the loudest thing on the screen. `src/features/overview` is the model to follow; `src/components/ui` is
the kit. Look at both before writing a page.

## Colour means something
- Everything that is not data or state is neutral: `bg`, `surface`, `raised`, `hover`, `line`, `line-strong`, `fg`, `fg-2`
  (supporting), `fg-3` (captions). Selection is `bg-raised`, the main action is `bg-solid`. There is no accent colour on buttons,
  links, headings or borders.
- `ember` = generating. `read` = reading a prompt. `gpu0`, `gpu1`, `ram` = where something lives. `s0`-`s3` = which slot. `ok`, `warn`, `err` = state.
  `p0`-`p5` = the phases of a thinking template by their place, always with the phase's number or heading beside the colour.
  On the Chat templates page they are the kinds of text in a prompt (user, assistant, thinking, tool call, system, tools), always with the name beside the colour; what a tool gave back has the colour of the call and a dashed line.
  In a chart that a reply draws they are its series, in this order, with a legend and a table: six at most, checked for colour-blind eyes on both themes.
  The lanes of a folded conversation (an alias's Context tab, the chat) take `p0` to `p3`, each with its name beside it.
  Code in a reply and in an editor has the `--code-*` tokens and nothing else has them.
  Search vectors that are made (`index`) are paper, `fg`: the only work without a hue, as nobody asked for it.
  Nothing else gets a hue. A state always says its word too (`Status`, `Badge`).
- The expert matrix (Engine page) has its own `--matrix-*` tokens and takes `gpu0` and `ram`: four places that must stay apart
  in squares of 3 px, also to colour-blind eyes. Its legend says each place in words.
- Time on the Profile view: a lane has the colour of its place, the SSD `fg-2`. Work is a full bar, waiting is striped in `fg-3` and has no hue, idle is empty.
- An alias's avatar has one of twelve colours of its own (`lib/avatar.ts`, the same on both themes, in hex because the package wants it). They tell aliases apart and mean nothing else; nothing else has them.
- The mark of Basalt-X (`lib/mark.ts`, drawn by `components/mark.tsx`) has colours of its own, from yellow to red, in hex because files and canvases draw from them too. It is the one thing that is not data and still has a hue: it is the name of the product in a picture, in the menu, the tab and the README, and must look the same there. Nothing else has these colours. What it does is data: still when idle, its middle in `read` while slots only read, the blocks going round while one writes, dropping in while a model loads, dim when the engine is asleep or away. It moves by transitions of transform and opacity, with no timer while idle.
- Only these tokens exist; no raw hex, no `dark:` variants. Both themes come from `index.css`. Check both.

## Type
- Geist for everything, `font-mono` only for code, ids that people copy, and raw JSON. Numbers use `num` (tabular).
- Sizes: `text-xs` 12 (badges, axis), `text-sm` 13 (captions, tables), `text-base` 14 (default), `text-lg` 16, `text-xl` 20 (page
  title), `text-3xl` 28 (readings). Nothing smaller than 12. Weights 400, 500, 600.
- Sentence case. No uppercase labels, no letter spacing tricks, no `01 /` numbers, no emoji.

## Structure
- `Page` gives the title, one line, the actions. Views of one page stand beside its title (from `AREAS`), and nothing in the head moves when one changes. One `primary` button per page at most.
- `Panel` is the only frame. Never a box in a box: inside a panel use space, `divide-y divide-line`, or a heading.
- Space 4, 8, 12, 16, 24. Panels have 16 padding and 16 between them.
- A list with a reader fills the window (`Page fill`), each column scrolls by itself. Below 768 px the list and the reader are
  two steps with a visible way back, driven by the route, so the browser's Back works.
- Text never gets cut where the reader needs it: wrap, or truncate only names that are readable in full elsewhere.
- Nothing scrolls sideways at 390 px except a table inside its own scroller.

## The Overview is the cockpit
- The one page with a show: from 1024 px everything stands on one screen around a 3D picture (`src/scene/scene.ts`), and only
  panels scroll. The same picture runs behind every page (`src/scene`), dim where people read and edit.
- Every frame is a `.hud` plate: square, thin line, bright corners. What floats above the page is `.hud-solid`.
- The picture is data, never decoration alone: the blocks are the sampled experts in the colour of their card, a slab a layer, the wind
  running through them as through a pipe has the colours of the slots at work (`s0`-`s3`, also its mark and its line), broad while it reads, fine while it writes. An idle engine gets a stray strand.
  The ring at the mouth is lit in `read` while a prompt goes in, the one at the end in `ember` while an answer comes out. Work of the server that is held has its strands stand still in the air.
  Asleep, the blocks are dark glass that breathes; without a model they are empty frames, and loading lets them come down into these from the first layer on, a `read` light at the front.
  Waking sends that light along until the experts are back; when the engine is up, one `ok` light runs through all layers.
  Under the pipe stands a bowl of plates in neutral glass, the n-gram table (PLE), open in the middle; it goes round slowly like a galaxy, the inner rings faster, with two paler arms (that motion says nothing). Waves run from its hole to its rim, faster and closer together the more is looked up. The rows held in RAM are its inner plates, in the colour of RAM, as many as the row cache is full; the dark ones and the last ring are the SSD's. A lookup the SSD had to read comes from those, in white, at the engine's own share. A lookup lights a plate in the colour of its slot, and it shoots a beam into a block, which flashes. The pace follows the slot's speed; which plate and which block it is, is not measured. A training puts its own table there.
  Around the blocks turns a thin shell of small tiles, the 2-bit copies of experts: as much of it stands as their memory is part of all experts (it fills along a spiral, its edge shines while the size changes), in the colour of RAM where a place has its copy.
  It is glass: clear in front of the blocks, denser at its outline, never brighter than they are. While copies are used, waves leave it: a ripple over the skin, a soft front through the gap, light in the blocks of that layer; more use, more waves. Without use it only turns.
  While search vectors are made and nobody asks, rays of light shoot through all layers, eight in a volley as the engine takes the passages; the blocks they go through flash in the colours of their cards, in the layers that are computed for a vector.
  At the ring where answers come out a ray bursts into motes, white with a breath of the cards' colours (on the light page in these colours), which float there and go out within some seconds. How far it is stands in words beside it. A request ends it at once. Nothing in the picture is a thing of paper or metal: it is glass and light.
  Around the engine stands a cube of glass for each sandbox in which a conversation ran tools within the last five minutes, at places outside its outline, so that none hides a block: below the table first, then the free corner at the upper left and the right side; never where the log lines run. Inside are small cubes in a grid with free cells, never text. While a tool runs, they slide from cell to cell, and fine wind in the colour of the slot goes to and fro between the cube and the experts nearest to it; else it stands still and dim, and it fades at the end of its five minutes. In the flat drawing beside the chat they stay tiles along the foot.
  The newest log lines float at the top right and fade downwards; the state is the first panel at the right (`Now`): an instrument with a ring for reading, one for writing and a scope of both, over a line for each with its word and figure.
  What is throttled burns: its blocks glow red like coal, each breathing on its own, and embers rise from them; `err` in the picture means this. A card at its power limit does not burn, it only says so.
  The Chat page and the answers of a comparison have no 3D behind them (it darkens, then it is not drawn at all). On the Chat page a flat drawing of the same picture, with every part of it in the same colours, stands in its Engine panel. What is added to the 3D picture is added there too.
  "What you see" at its lower right explains it: `explain.tsx` has a row for each part with its meaning (`parts.ts`), its figures of now and a small moving drawing from the same data (`part-art.ts`). A new part of the picture gets its row there.
  It opens over the right column, never over the picture; the part one points at stands out in it (`scene/spot.ts`), the rest draws back. What does not go on now is drawn as an example and says so.
  Changes glide. Every fact in it is also written beside it: `doing` in `readings.ts` says the state in one or two words, with one line of detail.
- Training is a show of its own, in `ok`, one idea a state; the page's readings change with it (`trainingReadings`):
  a **LoRA** has a coil around the pipe, lit as far as the steps are made, its light running forward and back; the slots and their speed make room
  for the loss curve. A **knowledge pack** has the table under the pipe, a cell a name, a light going up from the open ones and back; a learnt name
  bursts and stays lit; the slots stay, dim, with what a message does. **Beside a running engine** the blocks of the lent card stand on a deck of their own over the table;
  the wind stays with the pipe. While the engine sleeps its blocks are dark glass. An end shows for 12 seconds how it ended. What the server does not send is left out.
- Light has a haze (a small blurred copy); white is only for what happens this moment: the passing light, the place reached, a burst.
- WebGL without a library, at most 60 frames a second, 20 behind a page and there less sharp; half of that while nobody asks and nothing goes on. On the Chat page it is not drawn at all. The small 2D drawings run at 30, at rest at 15, on the same beats (`paced`), and only while they can be seen. It stops in a hidden tab, stands still with reduced motion, and the page works without it.

## Words
- Name things as the operator does: "Prompt from cache", not "prefix hit rate". Units always shown. Missing is "–" (`lib/format`).
- Buttons say what happens ("Delete alias"). The same action keeps its name through the dialog and the message after it.
- Errors say what happened and what to do. Empty lists say why they are empty and offer the next step (`Empty`).
- English, plain, short. No exclamation marks.

## Behaviour
- Every view has its loading (`Skeleton`), empty, error and stale state. A refresh never blanks what is already shown.
- A dialog is as wide as what is in it, by `size` of `Modal` and `Sheet` (`ui/overlay.tsx`), never by a class of the page: `small` 28rem, a question or one or two fields; `medium` 40rem, a form or a text to read; `large` 60rem, a picture or two things side by side; `full` 75rem, an editor with its preview. A line of text in it has about 70 characters at most.
- Saved, deleted, copied: `toast`, with Undo when the server can undo. Not undoable: `Confirm`. Forms: `Sheet`, or in place.
- Unsaved text is never lost without asking.
- Real elements: `button`, `a`/`Link`, `label` + `Field`, `table`. Everything works by keyboard, focus is visible, icon buttons have
  a `label`. Touch targets are at least 28 px high, 36 px for main controls.
- State that someone would want to link or come back to is in the route.
- What appears, goes or grows does so softly, within a fifth of a second, and nothing waits for it: the next click works at once.
- Motion tells what happened or what goes on, and comes from the kit (`src/components/motion`, see its README): a panel comes in, rows change
  place, a number rolls, a frame lights up when its data change. Nothing moves only to look busy; reduced motion and hidden tabs stand still. The one exception is the avatar on the chat's model button: it looks at the pointer, and three dots hop while a reply runs. Every other avatar is a still.

## Code
- `src/app` shell, routes, engine stream. `src/lib` pure helpers. `src/api` typed client. `src/features/<page>` one folder a page.
- Live engine data comes from `useEngine()`. Other feeds use `usePoll`; no component makes its own interval. What an answer leaves unchanged stays the same object (`lib/same.ts`), so a row in `memo` is drawn again only when its own data changed; an answer that says nothing new draws nothing, but for a beat every 10 s for words like "3 min ago".
- Logic that can be tested without React lives in its own `.ts` with tests beside it. Test behaviour that could break; not markup.
- No new dependency, no state library, no wrapper for one use. The exceptions, loaded when needed: mermaid, lowlight and highlight.js for what a reply shows in the chat (owner, 2026-12-28), and CodeMirror for the files of a skill and for chat templates (`features/script/CodeEditor.tsx`, `features/templates/JinjaEditor.tsx`; the owner asked for colours and completion, 2026-12-29), and open-bot-avatar for the avatars of the aliases, its flat material only (owner, 2026-12-30).
- The build is flat files under `/web/` with hash routes, because the bridge serves only that (`serve/handler.py`).

# features/script

"Prepare with blocks": the code blocks between a knowledge source or the data of a training job and what is learnt from it (server: `serve/prepare.py`, `/v1/scripts`; what a block is: `serve/train/README.md`).

- `index.tsx`: `FlowSheet`. Left the way of the rows (`Rail.tsx`: a stop for the source, each block and what the checks take; a band is as wide as the share of rows that goes on; + adds a block there), right the chosen stop. "Try on 20 rows" runs all blocks and goes to the one that broke; the button that puts them to work waits for a try of exactly these blocks. While a run over everything goes on, its counts are read again: a light goes down a band when more rows went on, and the numbers roll.
- `Way.tsx`: the whole way on one strip, for a source from its pages to the aliases that use its pack and for a job from its data to the library. The stages come from `wayOf` in `features/knowledge/domain.ts` and `features/train/domain.ts`; each says what came out of it and leads to its place. In a list `SmallWay` draws the same stages as dots, as does the strip on a narrow screen until it is opened.
- `Code.tsx`: the text area with line numbers, and what the assistant changed, block by block (`diffBlocks`). Both serve the editor of the Tools page too (`Lines` draws the changed lines).
- `Gallery.tsx`: whole flows (ready-made ones and those kept under a name) and the ready-made blocks by what they are for. A flow is added as a chain: what one block makes is what the next one is fitted to. A ready-made block's columns are fitted to the rows that reach it (`fitted`).
- `Passed.tsx`: rows before and after, what stayed as it was dim.
- `domain.ts`: types, sentences, the settings at the top of a block (`settingsOf`, `withSetting`: only plain texts, numbers, True and False on lines of their own before the function) and `startBlock`, which writes the block for columns that were chosen before.
- `open.ts`: what the chat beside the page knows of it. A page or dialog registers what is open (`useOpenPage`: the place, a name, the fields the chat may change, how to change them); `changeFields` changes them and `MovedFields` shows the change with Accept and Undo. It lives in this browser tab only. `changed` tells the page that the chat changed the blocks or a job on the server. The Tools page registers its open tool there as `tool`, without a place.

When a block has `ask(` in it, its panel also shows who answers (`WhoDoes`, chosen on the Engine page), the limits of questions, and after a try what they cost with an estimate for all rows (`costText`).
Used by `features/knowledge` (`Add.tsx`, `Source.tsx`) and `features/train` (`DataStep.tsx`), which send the script with their own request.

What is typed is kept in the draft after a moment (`write`, one after the other). A change of the assistant's comes with the blocks from before it (`before`): the sheet shows what differs with Accept and Undo, and nothing goes to work before that. The draft has a version: a write that was made from an older one is refused (409), and the sheet offers the newer blocks without dropping what was typed.

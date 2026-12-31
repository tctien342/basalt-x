# Cache, a view of the Engine page (`/engine/cache`)

What the engine and the server keep to be faster, how much of the graphics cards, the RAM and the SSD each part holds, and a reset for each. Server: `GET /v1/caches` (every 4 s while the page is seen), `POST /v1/caches/reset {key}` (`serve/caches.py`).

- `caches.ts`: all words and figures, without React. `TEXT` says for each key what it makes faster and, for the question before a reset, what is lost and what that costs; `GROUPS` is the order. A key without words is still shown, under "Other". A test reads the keys out of the engine's and the server's source and fails for one without words.
- `index.tsx`: the three bars (`Bar`; a place has one hue, its caches are steps of it), the rows (`Row`), and the question (`Confirm`). The question closes when it is answered; the row says that the cache is being emptied, which the engine can do only after the replies it is writing, and then a refusal with its reason. The rest of the page goes on meanwhile. `as_of_s`: `features/engine/as-of.tsx`. `reset: false` with `why` shows the reason in place of the button.
- The heat map under the learned expert list is the Engine page's `ExpertMatrix` (`features/engine/matrix-panel.tsx`), not a copy.

Only what is made again by itself may be listed: notes, sources, chats, adapters, packs, expert lists and settings are not caches. "All experts in RAM" has no reset, as the running engine computes from it; Fast restart in the settings says whether it stays after a stop.

Without a server that has it: `/dev/show.html?play=idle&caches=up|unloaded|refused|old#/engine/cache` on the preview (`dev/caches.ts`).

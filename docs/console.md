# The web console

The server's address opens the console. It is this fork's own page, written in React in [`ui/`](../ui/README.md); its build is in
`serve/web` and the server reads it from disk, so a new build needs no restart, only a reload of the page. The endpoints it uses are
described in [the API](api.md) and [the metrics](metrics.md).

`Ctrl K` goes anywhere: pages, recent requests, notes and aliases. The menu folds. Dark, light or the system's theme.

## Overview

One screen from 1024 px on; the panels scroll, the page does not.

- **The matrix** is the model's routed experts. A block is about 18 of them; layers run from left to right. Its colour is the card
  that serves them (yellow: used from RAM), its brightness how much they were used lately.
- **The wind** is the work. The matrix is a pipe: strands in the colours of the slots at work gather at its left end, run through it
  and leave at the right; many and broad while a prompt is read, fine while text is written, a stray one when nothing runs. Each
  working slot also sends a wave of its colour through the layers. Both follow the slot's speed; neither shows which layer the
  engine computes at that moment.
- **The coil** appears while an adapter is trained: the two small matrices of a LoRA, wound around the experts with a pair of beads at
  each layer. It winds up when training starts, is bright as far as the steps are done, and fades at the end. A wave runs forward
  through the layers and a stronger one back; while a version is tested only forward; none while paused. Its rhythm is not the
  trainer's. The line above the picture names the job, its step and the time left.
- **Slots, Speed, Processing devices, Experts, Memory, Last requests.** Speed has a line for all slots and one for each. A slot's reading speed is worked
  out in the page from the progress marks, and corrected when the read ends and the engine says how much came from the cache.
  *Processing devices* are the cards and the CPU, which computes the experts that stay in RAM; the engine keeps no history of the
  CPU's load, so its line starts when the page is opened.
  *Experts* is the room the cards have for experts (`expert_slots`); it is not counted from the map, whose marks name the
  slowest place that serves a good part of a block.

## The other pages

- **Requests:** running and recent requests with a reader (messages, tools, raw request, response, timings) and the server log.
- **Notes:** the agents' notes by project, kind and tag, a question in plain words (**Ask**), the inbox of the curator, history and undo, and the nightly dream.
- **Models:** aliases (adapters and their weights, instructions, skills, a test prompt) and the adapter and skill libraries. An adapter is marked testing or live and has a short description, written by the base model from its model card and editable. On the new-alias form, **Auto generate** takes a description of what you want and has the base model put a testing alias together and try it. *Training* makes an adapter from examples on this machine, now or in the night queue: follow its loss and read the test of each version before publishing it.
- **Chat:** a chat with any alias that can also look into the engine and, after you approve it, change notes, aliases and settings.
- **Engine:** load, unload, sleep and wake, prices and totals; every setting explained, with the helper model, who does which small job, the Hugging Face token and the hardware (Settings); benchmark and the
  configuration file.

## Limits

- The server keeps the first 131K characters of a request, so the newest messages of a very long one are missing in the reader.
- For about 0.2 s after it arrives, a request has no slot yet; the console waits for the engine to name it.
- Adapter lists and the note search can take 10 to 30 s while the engine is busy.
- English only. The page does not work with `--web-port` (the page on its own port) or behind a proxy that adds a path prefix yet:
  it expects the API at the root of its own address.

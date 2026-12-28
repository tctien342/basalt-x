# The web console

<p align="center"><img src="img/basalt-x-console.webp" alt="The Overview: the experts as a pipe of glass blocks over the n-gram table, with the slots at work, speed, cards and memory" width="960"></p>

The server's address opens the console. It is this fork's own page, written in React in [`ui/`](../ui/README.md); its build is in
`serve/web` and the server reads it from disk, so a new build needs no restart, only a reload of the page. The endpoints it uses are
described in [the API](api.md) and [the metrics](metrics.md).

`Ctrl K` goes anywhere: pages, recent requests, notes and aliases. The menu folds. Dark, light or the system's theme.

## Overview

Under the pipe of experts lie the plates of the n-gram table (PLE): they light at the pace of the lookups, in the colour of the slot. Reading and writing stand over the picture
one by one, with their figure; the newest log lines float at the right and fade downwards (all of them: Engine, Log).

One screen from 1024 px on; the panels scroll, the page does not.

- **The matrix** is the model's routed experts. A block is about 18 of them; layers run from left to right. Its colour is the card
  that serves them (yellow: used from RAM), at rest the place where most of them lie, its brightness how much they were used lately.
- **The wind** is the work. The matrix is a pipe: strands in the colours of the slots at work gather at its left end, run through it
  and leave at the right; many and broad while a prompt is read, fine while text is written, a stray one when nothing runs. Each
  working slot also sends a wave of its colour through the layers. Both follow the slot's speed; neither shows which layer the
  engine computes at that moment.
- **Training** changes the page. The line above the picture names the job; its light runs in a rhythm of its own, not the trainer's.
  - *A LoRA*: its two small matrices are a coil around the experts, lit as far as the steps are made. A light runs forward through the
    layers and a stronger one back; only forward while a version is tested; none while paused. The engine sleeps, so the loss curve takes the place of
    the slots, and the readings are loss, step, training speed and time left.
  - *A knowledge pack*: the n-gram table lies under the experts and each name it teaches is a cell. An open name is an outline, a
    learnt one is full with a column of light over it; it goes out again if the trainer finds it open again. A finished round is a ring through the table. *Names*
    lists them with their loss. The time left is a limit: training ends as soon as all are learnt. The slots say what a message does now.
  - *A pack beside the running engine* (servers that send `runner.card`): the experts of card 1 leave the pipe for a deck over the table while
    the card is lent, and come back with it. While a chat has both cards the training is paused and the line says when it goes on.
  - How a training ended stays for 12 seconds on a page that was open: done, stopped, or failed and why.
- **Indexing.** While the engine makes the search vectors of a knowledge source, sheets of text fly into the first third of the layers, as deep as it computes for them, and the results
  gather as a ring around the table, lit as far as the source is done. The status says how many passages are made and how fast; a request goes first and the picture fades.
- **A slot with the badge *Background*** does the server's own work (facts, tests, notes) and names it. It pauses at once when you ask something, and gives its slot up when all are taken; it is not counted as waiting.
- **Slots, Speed, Processing devices, Experts, Memory, Last requests.** Speed has a line for all slots and one for each. A slot's reading speed is worked
  out in the page from the progress marks, and corrected when the read ends and the engine says how much came from the cache.
  *Processing devices* are the cards and the CPU, which computes the experts that stay in RAM; the engine keeps no history of the
  CPU's load, so its line starts when the page is opened.
  *Experts* is the room the cards have for experts (`expert_slots`); it is not counted from the map, whose marks name the
  slowest place that serves a good part of a block.

## The other pages

**Chat** holds several conversations: one goes on working while you use another, the list says which one waits for you, and they are kept on the server. The page runs the tools, so a reply ends when its page is closed.
*Ask / Auto / Full* beside the model says who approves changes. Several changes of one step are approved on one card, each with a tick. The agent may put up to five questions at once.

**Feedback with advisor**, on a training job and a knowledge source, has a second model review it before it is trained; the advisor is a model on another server with its own address and token, or an alias of this engine: Engine page, *Helper model and small jobs*, which also says when each job last ran and by whom.

- **Requests:** running and recent requests with a reader (messages, tools, raw request, response, timings) and the server log.
- **Notes:** the agents' notes by project, kind and tag, a question in plain words (**Ask**), the inbox of the curator, which preferences the model follows (it asks before one written by a model counts), history and undo, and the nightly dream.
- **Thinking studio:** write a thinking template and run it beside the plain model on the same question; several can be given to an alias, and the model picks one for each message.
- **Thinking modes** (an alias's Model tab): the modes it may run in, its default, and Auto, where a mode is picked before each reply or the model changes it itself.
- **Models:** aliases (adapters and their weights, instructions, skills, whether they use the notes, what the model reads before your message with its tokens, a test prompt) and the adapter and skill libraries. An adapter is marked testing or live and has a short description, written by the base model from its model card and editable. On the new-alias form, **Auto generate** takes a description of what you want and has the base model put a testing alias together and try it. *Training* makes an adapter from examples on this machine, now or in the night queue: follow its loss and read the test of each version before publishing it.
  *Knowledge* holds the sources: a link or files, how far each is read and indexed, which aliases look it up, whether a pack is trained from it, and a search to try.
- **Tools:** what the server runs itself while a model writes: the built-in tools and your own, written in Python. Each is switched on or off for all, and on or off by default for aliases; an alias can differ from that (Models, section *Tools*).
  A tool of your own runs in the sandbox (no network, no files) or as a *System command line* tool, which may run the machine's programs as a low-privilege user. The page has no password: anyone who can open it can run commands as that user.
  To make one, say what it should do and the assistant writes it, or begin with one that works. Try it before you save it; when a try fails, the assistant can repair it. Then switch it on for the aliases that should have it.
  A tool can keep *state* between its runs, such as what it saw last: the editor shows every entry, to change, add or remove. *Shared state* is one for all tools; each tool says whether it reads or changes it. Both are the same for all aliases and chats, and anyone who can open the page can read them, so they are no place for passwords or keys.
  A tool has no limit for time, memory or processors unless you set one, and keeps at most 10 MiB of state unless you say another amount (up to 20); the reply waits until it is done. The editor keeps every version; *Runs* lists the last calls with their alias, time and error. A tool that sends text outside your network says so.
- **Chat:** (nothing moves behind the text; a flat picture of the engine stands in the panel at the right) a chat with any alias that can also look into the engine, read web pages and search the web (with a search address set on the Engine page) and, after you approve it, change notes, aliases and settings.
- **Engine:** load, unload, sleep and wake, prices and totals; every setting explained, with the helper model, who does which small job, the Hugging Face token and the hardware (Settings); benchmark and the
  configuration file.
- **Cache Prune:** what the server keeps to be faster, how much of the graphics cards, the RAM and the SSD each part takes, how often it helped, and a reset for each one alone. The learned expert list is one of them: after a reset the engine starts again from the list the model came with. A reset costs time, never notes, sources, chats, adapters or settings, and says first what it costs.

## Limits

- The server keeps the first 131K characters of a request, so the newest messages of a very long one are missing in the reader.
- For about 0.2 s after it arrives, a request has no slot yet; the console waits for the engine to name it.
- Adapter lists and the note search can take 10 to 30 s while the engine is busy.
- English only. The page does not work with `--web-port` (the page on its own port) or behind a proxy that adds a path prefix yet:
  it expects the API at the root of its own address.

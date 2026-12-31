# The web console

<p align="center"><img src="img/basalt-x-console.webp" alt="The Overview: the experts as a pipe of glass blocks over the n-gram table, with the slots at work, speed, cards and memory" width="960"></p>

The server's address opens the console. It is this fork's own page, written in React in [`ui/`](../ui/README.md); its build is in
`serve/web` and the server reads it from disk, so a new build needs no restart, only a reload of the page. The endpoints it uses are
described in [the API](api.md) and [the metrics](metrics.md).

The menu has the Overview and three areas: **Use** (Chat, Comparison), **Build** (Models, Prompting, Tools, Knowledge) and **Run** (Requests, Engine). It folds; on a phone it is a bar with four pages and *More*. The views of a page stand beside its title, each with an address of its own. Older addresses still lead to the same place.

The menu leads back to where you were: leave *Engine* at *Cache*, and *Engine* opens *Cache* again, with its filters or the item that was open. A click on the area you are in goes to its first view. It is remembered per tab of the browser, also over a reload; a link or bookmark that names a view always wins.
Lists, the Engine's figures and the open chat are as you left them when you come back, with their scroll place and the words you typed. While another page is open they ask the server for nothing. The five pages used last are kept so.

`Ctrl K` goes anywhere: pages and their views (by their old names too), recent requests, notes and aliases. Dark, light or the system's theme.

Every list that can grow has a search. `/` goes there and Esc empties it. It looks at what a row is for, where it comes from and who uses it, not only at its name; capitals and accents make no difference. It is still there when you open a row and come back.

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
- **Indexing.** While the engine makes the search vectors of a knowledge source, rays of light shoot through the layers and burst into motes at the ring at the end; the blocks light up as deep as it computes for them. The status says how many passages are made and how fast; a request goes first and the picture fades.
- **A slot with the badge *Background*** does the server's own work (facts, tests, notes) and names it. It pauses at once when you ask something, and gives its slot up when all are taken; it is not counted as waiting.
- **Heat.** What is throttled glows and is named beside the picture. When the device guard rests the engine to keep a device below that heat, two webs close in the rings at the ends of the pipe.
- **Sandboxes** are glass cubes around the engine, one for each conversation whose tools ran within the last five minutes; its small squares change places while a tool runs.
- **Slots, Speed, Processing devices, Experts, Memory, Last requests.** Speed has a line for all slots and one for each. A slot's reading speed is worked
  out in the page from the progress marks, and corrected when the read ends and the engine says how much came from the cache.
  *Processing devices* are the cards and the CPU, which computes the experts that stay in RAM; the engine keeps no history of the
  CPU's load, so its line starts when the page is opened.
  *Experts* is the room the cards have for experts (`expert_slots`); it is not counted from the map, whose marks name the
  slowest place that serves a good part of a block.

## The other pages

**Chat** holds several conversations: one goes on working while you use another, the list says which one waits for you, and they are kept on the server. The page runs the tools, so a reply ends when its page is closed.
A reply shows code in colour, diagrams (`mermaid`), charts and small web pages, which have no network until you allow it. Give it pictures, PDF, Office files and text by button, paste or drop. With *Engine work* off the agent's own tools are gone and what the alias brings stays.
A chat keeps its newest 200 messages; with an alias of context size Infinity it keeps all, up to 32 MiB with its files (the page says when a chat can no longer be saved). It opens with its newest messages; earlier ones appear as you scroll up.
Any question of yours can be edited: the new one is asked in a *fork*, a chat of its own that begins like this one, and this one stays as it is. The forks stand under their chat in the list, the newest five and those at work; deleting a chat deletes its forks too, after a question, and deleting a fork leaves the rest.
Where the old part of such a chat was folded, a line stands over the reply; a click shows what the model has of the chat: the newest messages word for word, notes on older work, facts and your rules.
*Ask / Auto / Full* beside the model says who approves changes. Several changes of one step are approved on one card, each with a tick. The agent may put up to five questions at once.

**Feedback from the advisor**, on a training job and a knowledge source, has a second model review it before it is trained; the advisor is a model on another server with its own address and token, or an alias of this engine: Engine page, *Helper model and small jobs*, which also says when each job last ran and by whom.

- **Requests:** the requests of the last 7 days with a reader (messages, tools, raw request, response, timings). *Sessions* puts those of one conversation together, with every step in order: question, prompt read, thinking, each tool on the server or on the client, answer, and who took the time. Every step is also a square in a strip above; a click goes there.
- **Knowledge,** *Notes*: the agents' notes by project, kind and tag, a question in plain words (**Ask**), the inbox of the curator, which preferences the model follows (it asks before one written by a model counts), history and undo, and the nightly dream. **Facts** lists short facts made from the notes (search, change, delete; two notes that disagree stand first) and says who gets them: nobody, chosen aliases or every alias. When a question names one, a short line with it goes behind the question.
- **Prompting,** *Thinking*: write a thinking template and run it beside the plain model on the same question; several can be given to an alias, and the model picks one for each message.
- **Prompting,** *Chat templates*: the text that turns a conversation into the model's prompt, as a Jinja template. Read the original, make a copy, and see at each change what the model then reads. Checks say what would break; one that stops a template keeps it from being used. Try it beside the original, go back to any version, and give it to an alias; "Back to the original" takes it away again. [How to write one](chat-templates.md).
- **Comparison:** one prompt to two to six aliases, to compare the quality of what they give back, as text, as an HTML page or as an SVG drawing. Pages and drawings are drawn while they are written, all in a window of the same size; their scripts do not run yet. A finished one stands there as a picture, kept in this browser for the next visit. *Run* starts it, one at a time; a small play mark says which ones move. The large view runs the page you look at.
  - *Runs on the server:* you may close the page. "Add to queue" lines up several, which run one after another; the queue can be ordered, paused and resumed. *All comparisons*, under "Queue and history", says what they do while another request runs, for all of them and at once, also for one that runs: share the engine or pause. Sharing can have a limit, in percent of the engine's time (reading their prompts counts too) or in tokens a second for all of them together; while nothing else runs they have full speed. "Measure speed" waits until the engine is free in any case.
  - *1x, 2x, 3x:* each alias answers so many times, to see whether a good answer was luck. With a seed the second and third answers take the next seeds; a seed does not promise the same answer twice.
  - *Temperature:* as each alias has it, 0, or a number of your own for all of them. 0 takes the likeliest word each time: good for fair tests of facts and code, but repeats are then much alike, though not always equal. One set by hand is said with the result, in the history and in the picture.
  - *Checks:* a page or drawing is checked for errors, not for taste. A faulty one goes back to its alias with what is wrong, up to 5 times (2 unless you change it). It then writes only what has to change, or the whole file when that cannot be used or was not enough ("1 did not fit": that part was left out); *Code* shows the changes as they come, and afterwards what was changed. Each answer says whether it was sound at once, after how many retries, or failed; every try can be looked at with its errors. "Not fully checked" means that nothing was found, but the page uses something the checker cannot try, such as WebGL.
  - *Tokens:* each answer shows how much it put out, split into thinking, answer and retries, all bars on one scale. Time and speed are left out on purpose: they depend on the server and the moment.
  - *Measure speed* (More, *Order*): one answer at a time, alias by alias, only while the engine does nothing else. Each answer then shows its tokens a second (t/s), each alias the median and range of its answers, and "Speed measured" says on which cards, pack and release. When something else needs the engine, the answer gives way, says "Interrupted once" and goes on later; that time does not count. Use 3x, and compare medians. It takes longest, and holds the queue behind it.
  - *Hide names* mixes the columns and hides everything that tells who is who, until you show them again.
  - *Share your comparison* makes one picture of all answers in the browser, in three shapes and on one of 22 backgrounds. The answers take most of it; under each stand its name, what sets this alias apart, what the check found, its tokens and, when it was measured, its speed. The prompt stands small at the foot, to be read or copied. It is sent nowhere. *Custom* has a background written from a few words by the alias you choose under *Written by*, with all of its own settings (the base model until you choose); the pencil opens it again, with its picture, its code, *Ask for a change* and all versions. Each one is looked at and its faults are mended, again and again until it is sound or the tries are used up (0 to 10, 5 unless you say otherwise); then the best version stays, and *Go on mending* gives it more. *Use for all* keeps alias and tries as the setting. It is written in the background by the same rules as comparisons (share, limit, pause) and goes on without the page; Stop works at any time. Such a program runs shut in, without the page and without the network.
  - *Queue and history* keeps every comparison with its answers. Each has its own address, can be searched, renamed, run again and deleted.
  - An alias answers with its own instructions, adapters and settings; its notes, tools and knowledge stay out.
- **Thinking modes** (an alias's Model tab): the modes it may run in, its default, and Auto, where a mode is picked before each reply or the model changes it itself.
- **Context size** (an alias's Context tab): how much of a conversation the alias reads at once, 64K to 1M, or Infinity: the newest part stays word for word, the older one becomes notes, made beside the replies, and the model looks old messages up when it needs them. Clients send their whole history as ever and must not shorten it themselves; the tab shows how to set them. A chat that grows by more than fits at once waits while it is folded. Infinity needs the notes switched on and an engine with at least 256K.
- **Models:** aliases (adapters and their weights, instructions, skills, whether they use the notes, what the model reads before your message with its tokens, a test prompt), each with an avatar that the chat's model list shows too, and the adapter and skill libraries. An adapter is marked testing or live and has a short description, written by the model from its model card and editable. On the new-alias form, **Auto generate** takes a description of what you want and has the model put a testing alias together and try it. *Compared with the full model* measures how far the alias's speed settings move it from the model without them, and answers one prompt both ways. *Training* makes an adapter from examples on this machine, now or in the night queue: follow its loss and read the test of each version before publishing it.
- **Knowledge,** *Sources*: a link or files, how far each is read and indexed, which aliases look it up, whether a pack is trained from it, and a search to try.
- **Skills** (Tools, *Skills*): a search and two filters (where from, used by which alias) find one among many. In the Skill studio write a skill of your own, or let the assistant write it: its text, its files and scripts, where its commands run and with what limits, and a command to try before you save. Skills from GitHub are read by the model and never run.
- **Tools:** what the server runs itself while a model writes: the built-in tools and your own, written in Python. Each is switched on or off for all, and on or off by default for aliases; an alias can differ from that (Models, section *Tools*).
  A tool of your own runs in the sandbox (no network, none of the machine's files), in the sandbox with a network, which also reaches your local network and this server, or as a *System command line* tool, which may run the machine's programs as a low-privilege user. The page has no password: anyone who can open it can run commands as that user.
  To make one, say what it should do and the assistant writes it, or begin with one that works. Try it before you save it; when a try fails, the assistant can repair it. Then switch it on for the aliases that should have it.
  A tool can keep *state* between its runs, such as what it saw last: the editor shows every entry, to change, add or remove. *Shared state* is one for all tools; each tool says whether it reads or changes it. Both are the same for all aliases and chats, and anyone who can open the page can read them, so they are no place for passwords or keys.
  A tool has no limit for time, memory or processors unless you set one, and keeps at most 10 MiB of state unless you say another amount (up to 20); the reply waits until it is done, or, for one set to *async*, goes on after 5 s while the call becomes a job whose result the model gets later. The editor keeps every version; *Runs* lists the last calls with their alias, time and error. A tool that sends text outside your network says so.
  *Environment* holds your variables, API keys among them: a tool, a skill or the working folder gets those you pick for it and no others, and a hidden value is taken out of what a run prints. That stops accidents, not a script that means to send it away.
  Two of the built-in tools are off until an alias gets them. The *working folder* gives each conversation a folder in the sandbox where the model runs commands, reads, writes and edits files, finds what you attached and gives you files; it goes after 6 hours without use. *magic_call* lets the model write one script that calls many tools, those of your client too, and read only what the script prints.
  Files that an answer cannot hold go to an S3 bucket of yours and come as a link that ends after 1 to 7 days, or never (Engine, *Settings*, Access).
- **Chat:** (nothing moves behind the text; a flat picture of the engine stands in the panel at the right) a chat with any alias that can also look into the engine, read web pages and search the web (with a search address set on the Engine page) and, after you approve it, change notes, aliases and settings.
  It also makes comparisons: write or attach a test and say who shall answer it ("compare a, b and c on this, each twice", or "add these ten"). The card shows the test word for word, its files and the aliases before anything is sent; then the progress and a link to each stand under the call. Ask for speed ("which is faster?", "tokens a second") and it adds one that measures it, which runs only while the engine does nothing else; it names no speed otherwise. "Comparisons at most 10 %" sets what all of them may take while other requests run, after your yes. Comparisons run on the server one after another, so the chat can be closed.
  Later ask "how did it go?" or "which one is best, and why?": the agent reads the answers, how many pages were sound at once or after retries, and the tokens. It can also pause, resume, stop and delete them.
- **Engine:** load, unload, sleep and wake, prices and totals, and which model runs. Another pack of the same model is changed while the server goes on; another model starts the server again. A missing file is fetched first, and one that does not load gives way to the model before. Needs [`model-choice`](configuration/models.md#one-chosen-model).
  - *The expert matrix* on the same view shows where each expert lies: layers from left to right, the busiest first; what has just moved glows. A click enlarges a layer.
  - *Settings*: every setting explained, with the helper model, the tokens, the hardware and the *device guard*, which holds each device just below the heat at which it slows itself down, by itself or at a temperature of yours.
  - *Helper model and jobs* (in Settings): everything the server asks a model for by itself, such as reading a source, tidying the notes, judging a trained adapter, the notes of a long chat or a background, and which alias does it. Search the list, or follow the link from the page where the job is started. An alias you pick works with all of its own settings; where a job needs something else, such as a low temperature for a judge, it says so. A choice holds from the next run on. The checks of web pages and of the agent's changes can be given to another alias too, but their limits were measured with the built-in one. When a chosen alias is gone, the default does the job and the list says it.
  - *Benchmark*: four fixed prompts for each alias you choose, with one, two or four requests at once. Results stay on the server, with what was set for the alias then.
  - *Profile*: what one token costs, and which step on which card, the CPU or the SSD takes the time, over up to 128 passes of the next reply or of a test prompt.
  - *Log*: the server's log, with a filter.
  - *Cache*: what the server keeps to be faster, how much of the graphics cards, the RAM and the SSD each part takes, how often it helped, and a reset for each one alone. The learned expert list is one of them: after a reset the engine starts again from the list the model came with. A reset costs time, never notes, sources, chats, adapters or settings, and says first what it costs.

## Limits

- While a request runs, the reader shows its first 131K characters, so the newest messages of a very long one are missing until it is over.
- For about 0.2 s after it arrives, a request has no slot yet; the console waits for the engine to name it.
- Adapter lists and the note search can take 10 to 30 s while the engine is busy.
- English only. The page does not work with `--web-port` (the page on its own port) or behind a proxy that adds a path prefix yet:
  it expects the API at the root of its own address.

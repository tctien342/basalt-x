# serve/compare

Comparisons: two to six aliases answer one prompt, on the server and one comparison after the other, for the console's page and its agent (`/v1/comparisons`, `serve/api/comparisons.py`). No page has to be open.

- `spec.py`: the checks of what is asked for, and the parts of a message that become files.
- `store.py`: `comparisons.sqlite` (mode 0600) and the folder `comparison-files/<id>/<k>`, both in the training pages' folder (`--train`), so outside a release. Everything stays until it is deleted; the files go with their comparison.
- `ask.py`: one chat request to the server's own port as a background call, read as it comes. The backgrounds of the shared picture (`serve/grounds/`) use it too.
- `center.py`: `Center`, the queue on one thread and each answer under way on a thread of its own. An answer is a chat request to the server's own port, marked as a background call (`serve/background.py`, `Call.share`): with `share` it runs beside requests and gives its slot up when one waits, with `pause` it stands still for every request. With the order `measured` it runs alone (below). Its text is saved every two seconds while it comes. `events` compares what a watcher has with what there is, so there is no list of events to keep.
- `check.py`: whether an HTML or SVG answer is sound, and what the alias is told when it is not. The text is always looked at (`html_errors`, `svg_errors`; the XML opens no entity and loads nothing). When the server has a browser, `in_browser.py` runs with it inside the sandbox (`BrowserSandbox` in `serve/sandbox.py`: no network, own user, 2 CPUs behind everything else, 1.5 GiB, 60 s, one at a time). Each check starts a browser of its own and ends it with all it wrote, also when it is stopped or the bridge is killed. A browser that runs out of memory or time is the check's failure, not the answer's.
- `patch.py`: a retry is asked for changes only, blocks of SEARCH and REPLACE, and they are put into the file of the try before. White space at line ends and one common indent are forgiven, nothing else is guessed; a block that does not fit is left out and counted (`left_out`). When none fits, or the file is still faulty and something was left out, the whole file is asked for once more, in the same try.
- `mend.py`: what a reader says is wrong with an answer, as plain text, and the words to the alias (`Center.mend`).
- `gaps.py`, `gaps.json`: what the fallback Lightpanda has not; chrome-headless-shell needs none of it and says itself what it was asked for in vain. With Lightpanda, after an error that is not certain the page is opened a second time with a script that notes what it really touches of these things. If it touches one, the error is not held against the answer: it is "not fully checked". A name that only stands in the source, or in a function that does not run, excuses nothing.

`Center.followers` are called when the setting or the pause changes, and `Center.measures` says that speeds are being measured: the backgrounds keep to the same rules by them.

**Measuring speed** (order `measured`): alias by alias, one answer at a time, the check of the last one over. An answer begins when `Background.free` says that nothing else has used the engine or its cards for two seconds: no request, no call of the server's own, no vectors (`Background.using`), no trainer. When something comes, its slot is given up before that reaches the engine (BSTOP, not BHOLD: standing still would count as writing time), and it goes on later behind its last token. The rate is the engine's own tokens over the engine's own decoding time (BDONE), added up in `Call.wrote` over the stretches that began with nothing else there. Without such figures there is no rate.

The browser is the first one there of `check.BROWSERS`, `/opt/basalt-browser/chrome-headless-shell/chrome-headless-shell` and `/opt/basalt-browser/lightpanda` (`tools/sandbox/browser.sh` puts both there), or the one at the path in `mini-tools-python`'s `browser`. It is looked for at each check, without a restart.

- chrome-headless-shell is steered over a pipe (no port that a page could reach) and keeps its own sandbox inside the jail. It draws WebGL 1 and 2 by the CPU (SwiftShader): there is no graphics card in the jail. A small page takes about 3.5 s and 100 MiB. When 3D pictures take long, `requestAnimationFrame` stops after the first few and a note says so; when one takes longer than `DRAWS_S`, the answer is "not fully checked". An endless loop is known by the CPU time of the page's own thread, and where it stands is said. A script goes before the page's (`DRAWS` in `in_browser.py`): it tells of shaders that do not compile, programs that do not link, lost contexts.
- "Not fully checked" with it: WebGPU, a camera or microphone, drawing or workers that take all the time.
- Lightpanda has no WebGL, audio or real layout, and does not see errors in workers and frames.

Without a browser, or when it fails, only the text is looked at and the answer says so.

Side effects: requests to this server's own port, and the two paths above. Tests: `serve/tests/test_compare.py`, `test_compare_patch.py`, `test_compare_speed.py`, `test_compare_add.py`, `test_compare_check.py` (with `BASALT_BROWSER=<path>` also the pages of `compare_pages.py` in that browser; with chrome-headless-shell also what a page cannot reach and what is left behind, `BASALT_BROWSER_CHECKS=50` for a long row), `test_background_share.py`.

# The API

All paths need the console's key and, for a POST, the console's own page and JSON, as /v1/benchmarks. A refused call is
`{"error": {"message": "…", "fields"?: {"aliases": "…"}}}` with 400 (bad input), 404 (no such comparison, answer or file) or 409 (cannot be done now).
Times (`at`, `started`, `ended`) are seconds since 1970 (float), for order and history. Nothing here says how fast or how long: that depends on the server and the moment, not on an alias.

### Calls

    GET  /v1/comparisons?limit=30&before=<cursor>&q=<words>   the history, newest first: {"comparisons": [ROW], "next": "<cursor>"|null}
    GET  /v1/comparisons?ids=a,b,c                            the rows of these (at most 100), in this order; one that is gone is left out
    POST /v1/comparisons                                      SPEC -> the whole comparison, queued; or
                                                              {"comparisons": [SPEC, …]} -> {"comparisons": [ROW, …]}, all or none
    GET  /v1/comparisons/<id>                                 one whole (with texts)
    GET  /v1/comparisons/<id>/events                          live: text/event-stream (below)
    GET  /v1/comparisons/<id>/files/<k>                       the bytes of its file k (application/octet-stream, nosniff; the type stands in `asked.files`)
    POST /v1/comparisons/<id>/pause | /resume | /stop         {} -> the whole comparison
    POST /v1/comparisons/<id>/move                            {"to": "first"|"up"|"down"|"last"} or {"before": "<id>"} -> QUEUE
    POST /v1/comparisons/<id>/set                             {"title": "…"} -> the whole comparison
    POST /v1/comparisons/<id>/aliases                         {"model": "coder", "effort"?: "high"} -> the whole comparison: one alias more (see "One alias more")
    POST /v1/comparisons/<id>/delete                          {} -> {"id": "…", "deleted": true}; stops it first; its files go too
    POST /v1/comparisons/<id>/answers/<n>/stop | /again       {} -> the whole comparison (n = the answer's `n`)
    POST /v1/comparisons/<id>/answers/<n>/mend                {"said": "…"} -> the whole comparison: one try more, asked for by hand (see "Mending by hand")
    GET  /v1/comparisons/queue                                QUEUE = {"paused": false, "setting": SETTING, "running": ROW|null, "waiting": [ROW in order]}
    POST /v1/comparisons/queue/pause | /resume | /skip        {} -> QUEUE
    GET  /v1/comparisons/setting                              SETTING; POST {"when_busy"?, "limit"?} -> SETTING: what all comparisons do while another request runs (below)

A whole column: the page makes the call for each of its answers. "Run again" of a whole comparison: POST a new one made of the old one's `asked` (files: see below).

### Start: SPEC

    {"prompt": "A landing page for a tea shop", "kind": "html",            // text | html | svg
     "instruction": "Answer with one self-contained HTML file, only the code.",   // optional; goes after the prompt, one empty line between, in the same user message
     "title": "Tea shop",                                                   // optional; else the first line of the prompt, cut
     "aliases": [{"model": "assistant"}, {"model": "coder", "effort": "high"}],   // 2..6 in the order of the columns; the same one may be there twice; effort left out = what the alias has
     "repeats": 1,                                                          // 1..3
     "order": "all",                                                        // all (at once) | one (after another)
     "temperature": 0.7,                                                    // optional
     "retries": 2,                                                          // 0..5, html and svg only (text: always 0); 0 = checked, not mended
     "files": [PART, …],                                                    // optional, at most 8
     "by": {"who": "agent", "chat": "<chat id>"}}                           // optional; default {"who": "hand", "chat": null}

Only prompt and aliases are needed; the others default to text, no instruction, 1, all, 2 retries. (`when_busy` and `seed` of older pages are taken and have no effect.) An alias that is not served is a 400 with `fields.aliases`.
In a list the field names carry the place of the faulty SPEC, from 0: `{"2.aliases": "…"}`; nothing is taken in then.
At most 100 may wait; more is a 409. A new one is `queued` at the end with its `place`; when nothing runs it starts at once.

PART has the shape the chat sends (`ui/src/features/chat/attach.ts`), there is no upload call:

    {"type": "image_url", "image_url": {"url": "data:image/png;base64,…"}, "filename": "shop.png"}
    {"type": "file", "file": {"filename": "menu.pdf", "file_data": "data:application/pdf;base64,…"}}
    {"type": "kept", "from": "<comparison id>", "file": 0}                  // a file of another comparison (Run again): copied, nothing is sent up

In place of the data: address there may be a link of this server's own file storage, as a chat keeps its pictures; the server reads it. Any other address is a 400.
One body has at most 32 MiB. The server keeps the bytes as files of the comparison, as long as it is there. They go into the user message before the prompt.
In `asked.files` stands `[{"name": "shop.png", "type": "image/png", "size": 48211, "file": 0}]`; the bytes: `GET /v1/comparisons/<id>/files/0`.

### A whole comparison

    {"id": "9f3c1a7be204", "title": "Tea shop", "kind": "html",
     "state": "running",            // queued | running | paused | done | stopped
     "why": null,                   // of paused: "hand" | "request" (every answer under way stands still for a request)
                                    // of queued: "queue" (another one is before it) | "hand" (the queue is paused) | "model" (its model is not in use; it goes on when that is back)
                                    // of queued and running: "engine" (the server takes no requests now: put to sleep by hand, paused, changing its pack; it goes on by itself)
     "waits_for": null,             // with why "model": the model that is not in use
     "place": null,                 // 1, 2, … while queued, else null
     "at": 1767150000.1, "started": 1767150001.0, "ended": null,
     "by": {"who": "hand", "chat": null},
     "seq": 57,                     // number of the last change that is in here
     "base": "qwen38-flash-next", "pack": "….gguf",      // the served model when it was added. A column of an alias that came later has a "base" or "pack" of its own where that was another
     "keywords": [["…", "…", "…", "…", "…"], …],         // five details for each repeat, which make one variant of the task of it; found by the served model before the first answer is asked (null until then; words.py). None comes twice, and for a task with a right answer they are only a setting. The prompt of repeat r ends with "Details to work into it: " and its five, for all aliases the same
     "asked": {…the SPEC with every default filled in, without "by"; "files" as above…},
     "columns": [{"model": "coder", "effort": "high",     // effort null = the alias's own
                  "was": {"display": "Coder", "about": "…", "purpose": "…", "avatar": "mug/teal", "adapters": [{"id": "coder-lora", "strength": 1.0}],
                          "defaults": {"temperature": 0.6, "reasoning_effort": "medium", …}, "instructions": "…"}}],
     "answers": [ANSWER, …]}        // in the order they are asked: all columns of repeat 1, then repeat 2, …; those of an alias that came later at the end

`was` is the alias as it was when the comparison was added; a key that does not apply is left out or empty. `avatar` "" = the one that follows from the name.

### An answer

    {"n": 0, "column": 0, "repeat": 1,
     "state": "writing",            // waiting | reading | writing | checking | paused | done | stopped | failed
     "why": null,                   // of paused: "hand" | "request"; of failed: "faulty" (it was checked and is not sound) | "engine" (it could not be asked); else null
     "try": 1,                      // 1 = the first, 2 = the first retry, …; retries used = try - 1. `try` > 1 with waiting, reading or writing is "Mending, <try - 1> of <retries, or asked.retries when that is null>"
     "check": null,                 // CHECK of this try, once it was checked; always null for text
     "earlier": [],                 // the tries before this one, the oldest first: [{"try", "by", "patch", "places", "thinking", "text", "finish", "figures", "check"}]
     "said": null,                  // what a reader said was wrong, when this try was asked for by hand; the rows of `earlier` have it too
     "retries": null,               // once it was mended by hand: how many retries this answer may have, in the place of asked.retries
     "by": null, "patch": "", "places": null,      // how it was mended: see "Mending by a patch"
     "total": null,                 // once done or faulty: {"tokens", "thinking_tokens", "answer_tokens"} of all tries together = what the alias spent. The first try's: `earlier[0].figures`, or `figures` when try is 1
     "thinking": "…", "text": "…",  // these, finish, figures and check are the present or last try's
     "finish": null,                // of done: "stop" | "length"
     "error": null,                 // of failed: a sentence for people
     "anew": null,                  // {"why": "restart" | "dropped" | "skipped", "at": 1767150100.0, "times": 1}: it was cut and asked again from its start
     "changed": [],                 // what of the alias was no longer as in `was` when it was asked, e.g. ["instructions", "adapters"]
     "started": 1767150001.2, "ended": null,
     "figures": {"tokens": 1240, "thinking_tokens": 400, "answer_tokens": 840, "prompt_tokens": 812}}

The engine's own counts, there when the try is written to its end; `tokens` = `thinking_tokens` + `answer_tokens` always; without thinking `thinking_tokens` is 0. Before that, and of an
answer that was stopped or failed, all four are null: no count is guessed (`total` too). `finish` "length": it was cut at the limit, so its count is no fair one (cut inside the thinking: `answer_tokens` 0).
An answer that gave its slot up counts each token once, one that was asked anew only what stands.
"Thinks" for the page: `writing` with `thinking` and no `text` yet.

### CHECK (html and svg)

    {"sound": false,               // true | false | null: not fully checked, see `gaps`
     "gaps": [],                    // e.g. ["WebGPU", "a camera or microphone"], words for people: what the page used and the checker has not or cannot do in time, so that what came of it may be the checker's own fault. [] else
     "browser": true,               // it was run in a browser; false: only the text was looked at ("Not checked in a browser")
     "errors": [{"kind": "script", "text": "Uncaught TypeError: x is null", "line": 41, "source": "x.addEventListener('click', go)"}],   // at most 10; line and source null when there is none.
                                    // "stack": [["draw", 41], ["", 60]] stands in an error that had callers: [function, line], the innermost first, "" without a name
     "notes": ["console: 3 items"]}                                                                                                      // no faults, words for people: what the page itself logged as an error (its first three in words: "console.error: no data (line 12)"), a canvas of one plain colour, a lost WebGL context, and "asks for a font from the internet; without it another one is shown"

kind: "none" (no HTML or SVG in the answer) | "cut" (stopped at the limit, or its end is missing) | "form" (not well-formed, nothing to draw, not allowed in an SVG) | "script" (an error, a rejected promise, or a shader that does not compile or link; the line is that of the shader's text where it stands in the file once) | "outside" (it asks for something from outside; a font is only a note, as the page works without it) | "empty" (nothing to be seen) | "endless" (it did not come to rest).
Words in `text` and `source` come from the model's page: show them as text only.
What is taken as the file: the longest closed ``` block that begins like HTML (kind svg: like SVG); else an open one to the end of the answer; else from the first `<!doctype html`, `<html` or `<svg` to the last `</html>` or `</svg>`.
How an answer ends: `done` with `check.sound` null = not fully checked (`gaps` says why), at the first try or after a retry; it is not mended and not failed. `done` with try 1 = sound at once; `done` with try 3 = sound after 2 retries; `failed` why "faulty" = still faulty after try - 1 retries, its last try is shown as it is, `error` is the sentence.
A fault of the check itself never counts against the answer: then `browser` is false and the look at the text decides.

### Mending by a patch

A retry is asked for changes only and the server puts them into the file of the try before: `by` "patch". It is asked for the whole file, `by` "file", when a patch makes no sense: that file was not found, cut, never closed or empty.

    "by": "patch",                 // null: the first try | "patch" | "file"
    "patch": "…",                  // what the alias wrote as changes, word for word; "" when there is none. A text, like `thinking` and `text`
    "places": 2,                   // how many places the patch changed, once it is in the file; else null

- While a patch is written it grows in `patch` and `text` is "": the picture of the last try stays. When it is in the file, `text` is the **whole** new file (in a ``` block, as an answer gives it) and the state goes to `checking`. `text` never holds a patch: draw, share, export and read `text`.
- **A patch that cannot be used** (its words stand nowhere in the file or more than once, no block, no change, cut at the limit): within the same try the alias is asked again, now for the whole file. `by` turns to "file", `patch` keeps what it wrote, `places` stays null, `text` grows as in a first try. `figures` then counts both, and `thinking` holds both, one after the other. It is no retry of its own.
- An alias that gives the whole file at once in place of changes: `by` "file", `patch` "". Its words came as `patch` until then, so an `answer` event with `cleared: true` and the same `try` comes, and after it everything once more as `text`.
- Asked anew ("restart", "dropped", "skipped"), such a try begins again with the patch. Stopped while a patch is written, `text` is ""; the file of the try before is in the last row of `earlier`.
- The rows of `earlier` have `by`, `patch` and `places` too.

### Mending by hand

`POST …/answers/<n>/mend` gives an html or svg answer that is over one try more, also when it was sound or has used all its retries, and after a restart. It goes on from the file that is there, as a retry does (a patch, else the whole file), and the
tries before it stay in `earlier`. One call is one try: `retries` becomes `try` - 1, so it is not sent back once more when it is still faulty. An answer that was stopped while a retry had no file yet begins that retry again.

- `said` (at most 4,000 characters, control characters are taken out) is all the alias is told of what is wrong; its lines are quoted as a report, as they may be words of the page. Empty or left out: the errors of `check` are told, and without any it is a 400.
- 409, and nothing is changed: it is being written, it is a text, there is no file, its alias is not served, or another model is in use.
- With the order `measured` it waits until the engine is free and runs alone as every other answer does; the speed stays that of the first try.

The form of a patch, any number of these:

    <<<<<<< SEARCH
    words of the file, copied exactly, enough to stand there once
    =======
    what takes their place
    >>>>>>> REPLACE

### One alias more

`POST …/aliases` adds an alias to a comparison, whether it runs, waits or is over, also after a restart. It gets a column behind the others and as many answers as they have, asked the same: prompt, instruction, files, temperature, keywords, retries and order. They come after all that is not asked yet.

- What is there is not touched. `columns`, `asked.aliases` and `answers` grow at their ends, so every `n` stays what it was; `answers` is then no longer round after round: go by `column` and `repeat`. Whoever watches gets a new `snapshot`.
- `was` is the alias as it is now. One that was over is queued again, next in line, as with `again`.
- 400 with `fields.aliases` when the alias is not served, 409 when there are 6.
- With another model in use than the one of the others, its column has its `base` and `pack`. Each answer is asked only while the model of its column is in use: when what is left is for another one, the comparison goes back into the queue (`why` "model", `waits_for`) and lets the others by. With the order `measured`, `measured_on.mixed` says that the speeds are not measured alike.

### SETTING

    {"when_busy": "share",          // share (default) | pause: what comparisons do while another request runs
     "limit": null,                 // null (default) | {"unit": "percent", "value": 1..50} | {"unit": "tokens", "value": 1..1000}, whole numbers
     "can_limit": true,             // whether the engine can hold to a limit (INFO aside=1)
     "why_not": null}               // a sentence for people when it cannot

One for all, at once for running, waiting and future comparisons, kept in the store (fact `setting`). "Measure speed" (`order` "measured") is not touched by it.
The limit is for all answers together and counts with "share" only, while something else runs: a part of the engine's time, the reading of their prompts whole, or so many tokens written a second.
The engine holds the windows to it (GEN key `aside=1`; `Background.tell` sends `SET aside-share` or `SET aside-tokens` after each start and wake and at a change; `src/program/serve/row_budget.hpp`).
A prompt it reads in one go, so for "percent" the next one waits in the server, without a slot and without the control lines, until the last one is paid for: its time x (100 / percent - 1). No request waits behind it.
Until then the answers have `why` "limit" with their state as it is, and the comparison too when all of them do. A wrong value is a 400 with `error.fields`; a limit that the engine cannot hold a 409 with `why_not`.

### ROW

    {"id", "title", "kind", "state", "why", "waits_for", "place", "at", "started", "ended", "by", "base", "repeats", "retries", "temperature": null,      // null: each alias kept its own
     "files": 1,                   // how many
     "prompt": "the first 300 characters",
     "columns": [{"model", "effort", "display", "avatar"}],
     "counts": {"all": 6, "waiting": 1, "reading": 0, "writing": 2, "checking": 0, "paused": 0, "done": 3, "stopped": 0, "failed": 0},
     "checked": {"at_once": 2, "mended": 1, "faulty": 0, "partly": 0, "no_browser": 0, "retries": 2},     // null for text; of the answers that are over; retries: all that were used
     "error": null}                 // the sentence of the first failed answer

`checked.partly`: not fully checked; such an answer is not in at_once, mended or faulty. `no_browser` counts apart from the others.

`q` is looked for in title and prompt; upper and lower case and Vietnamese marks make no difference ("tieng viet" finds "Tiếng Việt").

### Live events

`GET …/events` with the key in the header, read as the chat's stream is. Each event has `event:`, `id:` (= `seq`) and a JSON `data:`.
**Every connection starts with one `snapshot`; put it in the place of what you have.** Another one comes when an alias was added. After it come changes only, `seq` always rising (with gaps: small changes are put together, at most about 20 a second). A page that comes back simply connects again: nothing is missed or doubled. No `Last-Event-ID` is needed.

    event: snapshot     data: {"seq": 57, "comparison": {…whole, with texts…}}
    event: comparison   data: {"seq": 60, "comparison": {…as whole, without "answers"…}}       state, why, place, title, ended
    event: answer       data: {"seq": 61, "answer": {…as above WITHOUT "thinking", "text" and "patch"…}, "cleared": false}
    event: text         data: {"seq": 62, "n": 0, "thinking": "more", "text": "more", "patch": "more"}   to be added at the end; each may be ""
    event: gone         data: {"seq": 63}                                                        it was deleted; the stream ends

- `cleared: true`: a new text begins. Is `try` one more than before, put the thinking, text and patch you have into the last row of `earlier` (the event carries `earlier` without its texts); else (asked anew, or "again") they are void. Keep the old picture until the new one has something to show.
- All text of an answer is sent before the `answer` event that says done, stopped or failed.
- The stream stays open after the end (an "again" may follow); `: keep-alive` lines come every 10 s. Close it when the page is left.
- 404 before the stream when there is no such comparison.
- The queue has no stream: read `GET /v1/comparisons/queue` or `?ids=` every few seconds; they carry no texts.

### What the server does
- **Mending** (html, svg): a try is written, then checked; a faulty one goes back to the same alias with the first prompt, its last answer and the errors, for a patch or the whole file, until it is sound or `retries` are used up. Same settings. A retry goes before answers that have not begun. A stop, a pause, a give-way or an engine error is no try; asked anew, the answer keeps its earlier tries.
- **One comparison at a time, in the order of the queue.** One whose answers failed is `done` with `error` in its row; the next one starts. The queue survives a restart and needs no page.
- **share**: answers run beside requests. When a request would have to wait for a slot, the newest answer gives its slot up (`paused`, why `request`), keeps its text and goes on after its last token when a slot is free. Nothing is lost or doubled, and with a seed the draws count on. The engine reads the text again for that, which rounds a little differently from writing it, so what follows may be worded otherwise than in an undisturbed run, also with a seed. An answer that only stood still in its slot (**pause**) goes on exactly.
- **pause**: all answers stand still while a request runs and one second after it.
- **Paused by hand**: `pause` on the running comparison pauses the queue: it stands still and nothing behind it starts; `/queue/pause` is the same thing. `resume` on it or on the queue lets both go on. A pause by hand stays over a restart. `/queue/skip` puts the running one behind the next one and goes on with that: whole answers stay, cut ones are asked anew at its next turn (`anew.why` "skipped"); 409 when nothing waits behind it.
- One that waits cannot be paused by itself (409): move it, or take it out with `stop` (it stays in the history as `stopped`) or `delete`.
- `move` is for waiting ones (409 otherwise). "first" is the first behind the running one.
- `stop` ends every answer that is not over (`stopped`, text kept). `again` empties one answer that is over and asks it again; a comparison that was over is then `queued` again, first in line.
- **After a restart** it goes on by itself: whole answers stay, a cut one is asked anew ("restart"). An answer that stood still for half an hour, or whose model was put to sleep or changed, is asked anew too ("dropped").
- **What counts of an alias**: thinking level and sampling (temperature, top_p, …) are sent as they were when the comparison was added. What a request cannot carry (instructions, adapters and strengths, skills, template) is what the alias has when it is asked; when it differs from `was`, the answer says so in `changed`. An alias that is gone: its answers are `failed` with that reason, the others go on.
- The engine wakes for the queue as for any request, and may sleep again when the queue is empty.
- Comparison calls take no notes, use no tools and enter no learned store. On the Requests page they are the server's own work, named "Comparison".

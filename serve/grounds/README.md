# serve/grounds

The owner's own backgrounds for the shared picture of a comparison. Each is a small JavaScript function that draws on a canvas; a model writes, changes and mends it as background work. The page draws it in a frame without rights (`ui/src/features/compare`); the server never runs it outside the jail.

- `guide.md`: what the model is told (the system message): the drawing interface, what a good background is, how to go about it, usual faults, two examples. Read at each request, so a change of it needs no restart. The interface is the page's: change both together.
- `grounds.py`: `Grounds`, one thread that asks and one that checks. A request goes to the server's own port as a background call (`serve/compare/ask.py`), under the setting of all comparisons: `Center.setting` and `paused`, told by `Center.followers`. While speeds are measured nothing is written (`Center.measures`). Changes and mendings are asked for as blocks of SEARCH and REPLACE (`serve/compare/patch.py`); when one does not fit, the whole code is asked for.
- `check.py`, `stand_in.js`: each version runs in the browser and jail of the comparisons (`Checker.run`). That browser draws no pixels, so the code gets a stand-in context that notes the calls: does it run, end, cover the picture at each size, stay the same for a seed, write no words. What may be the stand-in's or the browser's own gap is no fault (`sound` null).
- `store.py`: `grounds.sqlite` (mode 0600) in the training pages' folder (`--train`), so outside a release.

Side effects: requests to this server's own port, and the file above. Tests: `serve/tests/test_grounds.py`; with `BASALT_BROWSER=<program> BASALT_SANDBOX_VENV=<venv>` the check runs in the real browser too.

# The API
JSON over HTTP, guarded like `/v1/comparisons` (a key, the console's Origin). 400 with `error.fields` for bad input, 404 for what is not there, 409 for what cannot be done now.

    GET  /v1/grounds                         {"grounds": [ROW], "setting": SETTING, "seq": 1767150057}, the newest first Cheap, to be asked every second or so; `seq` is the same when nothing changed
    GET  /v1/grounds/<id>                    WHOLE
    GET  /v1/grounds/<id>/versions/<n>       VERSION with "code"
    POST /v1/grounds                         {"prompt": "…", "alias"?: "coder"|null, "name"?: "…"} -> WHOLE. alias left out or null: the choice for all. "tries" (0 to 10) too: its own number, null or left out: the setting's
    POST /v1/grounds/<id>/change             {"prompt": "…", "code"?: "…"} -> WHOLE. The model changes the current version. `code`: as it stands in the editor; when it differs it is kept first as a version by hand.
                                             With no version yet (the first writing failed or was stopped) the prompt takes the place of the first one, and it is written anew
    POST /v1/grounds/<id>/save               {"code"?: "…", "name"?: "…", "alias"?: "coder"|null, "tries"?: 3|null} -> WHOLE. code: a new version by hand; the others alone: at any time
    POST /v1/grounds/<id>/back               {"version": 3} -> WHOLE. A new version with the code of that one
    POST /v1/grounds/<id>/seen               {"version": 4, "faults": [{"kind", "text"}]} -> WHOLE
    POST /v1/grounds/<id>/stop | /delete     {} -> WHOLE | {"id", "deleted": true}. delete stops it first

    ROW = {"id": "9f3c1a7be204", "name": "Quiet harbour", "prompt": "a harbour at dusk",      // prompt: the first one
           "alias": null,             // its own choice; null: the choice for all
           "writer": "coder",         // who writes it now: its own alias, else the choice for all, else the base model
           "missing": null,           // the alias that should write it but is not served any more; then `writer` is who stands in, and that is to be said
           "state": "writing",        // waiting | writing | checking | mending | done | failed | stopped
           "why": null,               // of waiting, writing and mending, when it does not go on: "queue" (another ground is written, or speeds are being measured) | "engine" (the server takes
                                      // no requests now) | "hand" (comparisons are paused, and this with them) | "request" (it stands still for a request) | "limit" (it rests, see the setting
                                      // of comparisons). Of failed: "faulty" | "engine"
           "error": null,             // of failed: a sentence for people
           "wish": "a harbour at dusk",       // what is or was asked for last: the prompt or a change
           "written": 1840, "thought": 5200,  // characters of the present answer and of its thinking so far; 0 while nothing is written
           "tries": 5,                 // how often it may be mended for one wish: its own number or the setting's
           "mended": 0,               // mendings since the last wish
           "version": 3,              // the current one; null before the first
           "look": true,              // the current version is by the model and no page has said yet what it saw: draw it and send `seen`
           "at": 1767150000.1, "changed": 1767150057.0}

    WHOLE = ROW and
          {"code": "…",               // of the current version, null before the first
           "text": "…",               // while it is written: the answer so far (after a wish for a change or in a mending mostly blocks of SEARCH and REPLACE); else ""
           "versions": [VERSION, …]}  // the oldest first, without "code"

    VERSION = {"number": 1, "by": "model",      // model | hand | back
               "alias": "coder",                // who wrote it; null by hand and back
               "asked": "a harbour at dusk",    // the wish; "Mending" for a mending; "" by hand; "Version 2" for back
               "at": 1767150050.0,
               "sound": true,                   // true | false (`faults` says why) | null: the server could not look
               "faults": [{"kind", "text", "line"}],     // of the server's check and of `seen`; line of the code or null
               "seen": false}                   // whether a page has said what it saw

- **The setting**: `SETTING = {"alias": "coder"|null, "writer": "coder", "gone": false, "tries": 5}`; `POST /v1/grounds/setting {"alias"?, "tries"?}` -> SETTING, 400 with `error.fields`. alias null: the base model. writer: who does it now. gone: the chosen alias is not served any more, the base model stands in. It holds for the next request at once: new ones, changes and mendings. The alias is the same value as the job `compare-backgrounds` of `/v1/helper` on the Engine page.
- **`POST /v1/grounds/<id>/mend {"tries"?}`** -> WHOLE, "Go on mending": for one that failed or was stopped, or whose current version (by hand, say) has faults. `mended` begins at 0 again; `tries` becomes its own number. 409 when there is nothing to mend.
- **The loop**: written, checked here, looked at by the page (`seen`), mended by a patch, and so on until there is no fault or `mended` has reached `tries` (0: never mended). The base of a mending is the best version of this wish so far (first the ones that run at all, then the ones with the fewest faults, then the newest), not the last one. A fault that comes back after a patch: the next time the whole code is asked for, with what went wrong before in a few words. Used up: `failed`, `why` "faulty"; what was good before the wish stays the current version, else the best one is it and can be used. Nobody has the page open: the check here decides, it is `done` with `look` true, and a fault that the page finds at the next visit goes on with the loop where it was.
- **All of the alias holds**: thinking level and modes, thinking and chat template, adapters, experts, sampling, limits, instructions and skills. We send the messages and nothing else. Its instructions and its always-on skills come first on models with the server's own part (else behind the guideline); the guideline says itself that the function and the form of the answer stay as it has them. With thinking on it can read its other skills too. Off for these calls, as for all of the server's own: notes, facts and preferences, knowledge, the web, folders, scripts (a skill's too), and the folding of an Infinity alias.
- **One ground is written at a time**, as background work under the setting of all comparisons (share, limit, pause). It goes on without the page and after a restart of the server; an answer that was cut is asked anew.
- **The current version** is the newest one without known faults; when none is without, the newest. So a change that went wrong does not take the good picture away; its version stays in the list. What the owner chose (`by` "hand" or "back") counts with its faults too, so that nobody's own code vanishes from the editor.
- **Check**: the server runs each version in its browser on a stand-in for the context, at 1600 x 1000, 1200 x 1400 and 1600 x 6000 (cards and words where the page's `demo` and `tall` have them), and at 1600 x 860 and 1200 x 1500 without cards, as the benchmark's report has its words: kinds `script`, `time`, `empty`, `holes`, `same` (not the same calls for the same seed), `text` (it writes words), `none` (no function `ground`). Faults: the model mends by patch, at most `tries` times for a wish, each mending a version of its own. Then it is `failed`, why "faulty". An answer without whole code makes no version and is asked for once more, which counts as a mending.
- **seen**: counts once for a version, from whichever page comes first; later ones and those for a version that is no longer the current one change nothing (200). No faults: good. With faults and mendings left: `mending`. A version by hand is mended only when it is asked for (`mend`); its faults are kept.
- While one waits, is written, checked or mended: change, save of code and back are a 409 ("stop it first").
- A version written by hand is `checking` for a few seconds, then `done`, sound or not.
- `state` "stopped" and "failed" keep all versions; the current one can be used.
- Limits: prompt 4,000 characters, name 60, code 200,000; 100 grounds; 10 faults of 300 characters.
- **Around the code**: the server wraps the code like this, with nothing but a line break before it:
  `(function (document, window, self, globalThis, fetch, XMLHttpRequest, WebSocket, importScripts, setTimeout, setInterval, requestAnimationFrame, postMessage) { return (function () {\n` + code + `\nreturn ground })() })()`: the names are undefined for it. Its value is the function `ground`; the code is evaluated anew for each picture, with `Math.random` already the seeded one. The page's frame does the same, so that lines and faults agree. A fault of `seen` may have a `line` of the code too.
- The model gives the name in the first line of the code as a comment (`// Quiet harbour`) when none was chosen.

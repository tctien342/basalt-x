"""`POST /v1/systemone` and `POST /v1beta/decisions`: single-token decisions read from log probabilities.

One engine request per question (a hierarchical choice: one per group, then one final): the prompt is the Decision LoRA's
serving format (a system turn, the state, then the question), nothing is generated, and the engine returns the log
probability of every label token at the next position (`sampling["_lpids"]`). The answer is calibrated here.

    request -> parse (schema, limits) -> Question list + shared state parts
            -> Prompt per engine request (rendered question, label token ids)
            -> run(): the first prompt alone (it reads the state and the engine checkpoints it: `_mark`), then the rest
               concurrently; all of them at once where the engine reads several in one pass (`in_passes`); at most `decisions.max_slots` in flight bridge-wide, first come first served
            -> score: label logits (logsumexp of the token variants) -> calibration -> softmax -> the answer fields

`Service.decide` sends one Prompt to the engine; this module knows nothing about the engine, the template or HTTP.
"""
from __future__ import annotations

import collections
import contextlib
import json
import math
import string
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, Future, InvalidStateError, ThreadPoolExecutor, wait
from dataclasses import asdict, astuple, dataclass, field, replace

from serve.engine.flags import QUALITY_MODES

BACKEND = "qwen4-logprob-v1"            # X-Decision-Backend
PATHS = ("/v1/systemone", "/v1beta/decisions")
BUILT_IN = "built-in"                   # `decider`: the config's default arm, whatever the Engine page has chosen
DECIDERS = ("web-check", "agent-check", "knowledge-rank")      # or a job of serve/helper.py: the alias chosen for it, else the built-in arm
MAX_QUESTIONS = 32
MAX_OPTIONS = 255
MAX_CRITERIA = 256                      # over the whole request (a noul question counts 2)
MAX_BYTES = 4096                        # one question's instructions plus one criterion
MAX_MEDIA = 8
GROUP = 26                              # options of one prompt: the letters A-Z
MAX_LEVELS = 10                         # score: the digits 0-9
FLOOR_LOGPROB = -20.0                   # a label whose log probability is missing or not finite (the reference's floor)
LETTERS = string.ascii_uppercase

# the prompt strings of the reference server (decisions_quickstart.py), byte for byte
SYSTEM = {
    "choice": "You are a precise decision engine. Evaluate the input against the criteria and output ONLY the single "
              "option letter. Do not explain.",
    "noul": "You are a precise decision engine. Evaluate whether the statement is true for the input. Output ONLY Yes or No.",
    "score": "You are a precise decision engine. Rate the input using the ordered rubric and output ONLY the single "
             "integer score.",
    "bundled": "You are a precise decision engine. Follow the task instructions exactly and output ONLY the single "
               "requested decision token (letter, Yes/No, or digit).",
}
LEAD = "\n\n"                           # the prompt is shared up to here (system + state + LEAD); a question follows

IMAGE_TYPES = ("image_url", "input_image", "image")
VIDEO_TYPES = ("video_url", "input_video", "video")
AUDIO_TYPES = ("input_audio", "audio", "audio_url")


class Cancelled(Exception):
    """The client left: the outstanding engine requests were cancelled."""


class Busy(Exception):
    """The decision queue is full: the request was refused before any of it ran. `retry_after`: whole seconds (>= 1), see Gate."""

    def __init__(self, retry_after: int, waiting: int):
        super().__init__(f"{waiting} decision requests are already waiting for a slot")
        self.retry_after, self.waiting = retry_after, waiting


# ---- the config: serve.json model entry "decisions" ----

CAL_KEYS = ("temperature_choice", "temperature_noul", "temperature_score", "noul_yes_bias", "choice_prior_biases")


@dataclass(frozen=True)
class Calibration:
    """One arm's post-hoc calibration, in the reference's names (its calibration JSON files load as they are)."""
    temperature_choice: float = 1.0
    temperature_noul: float = 1.0
    temperature_score: float = 1.0
    noul_yes_bias: float = 0.0
    choice_prior_biases: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Arm:
    name: str
    alias: str                          # the model alias that runs it (its adapters, knowledge packs, expert list and KV namespace)
    calibration: Calibration
    calibrated: bool                    # the config gave a calibration block


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def parse_calibration(where: str, value) -> Calibration:
    if not isinstance(value, dict):
        raise ValueError(f"{where}: an object with {', '.join(CAL_KEYS)}")
    for key in value:
        if key not in CAL_KEYS:
            raise ValueError(f"{where}.{key}: not a calibration key ({', '.join(CAL_KEYS)})")
    out = {}
    for key in CAL_KEYS[:3]:
        if key in value:
            if not _number(value[key]) or value[key] <= 0:
                raise ValueError(f"{where}.{key}: a temperature above 0, not {value[key]!r}")
            out[key] = float(value[key])
    if "noul_yes_bias" in value:
        if not _number(value["noul_yes_bias"]):
            raise ValueError(f"{where}.noul_yes_bias: a number, not {value['noul_yes_bias']!r}")
        out["noul_yes_bias"] = float(value["noul_yes_bias"])
    biases = value.get("choice_prior_biases", {})
    if not isinstance(biases, dict):
        raise ValueError(f"{where}.choice_prior_biases: an object of option letters (A-Z) to numbers")
    for letter, bias in biases.items():
        if letter not in LETTERS or not _number(bias):
            raise ValueError(f"{where}.choice_prior_biases.{letter}: a letter A-Z and a number, not {bias!r}")
    out["choice_prior_biases"] = {k: float(v) for k, v in biases.items()}
    return Calibration(**out)


RATE_WINDOW_S = 10.0                    # Gate: the completions of the last 10 s give the service rate
RATE_DEFAULT = 3.0                      # ... and with fewer than two of them, 3 a second (the engine's rate beside a running chat request: 10 decisions a 3.3 s cycle)
RETRY_MAX_S = 60


class Gate:
    """At most `n` decision engine requests in flight, the oldest waiter first, a waiter leaving when `cancel` is set.
    `cap`: how many may wait beyond the ones in flight; a request that would be the next one over it is refused at once
    (`Busy`, see `slot`). A waiter has no time limit of its own: it waits until its turn or until `cancel` is set."""

    def __init__(self, n: int, cap: int | None = None):
        self.n, self.cap, self.running, self.queue, self.cv = n, cap, 0, collections.deque(), threading.Condition()
        self.done = collections.deque(maxlen=256)      # when each engine request that ran ended, oldest first

    def retry_after(self) -> int:
        """Seconds a refused client should wait (caller holds `cv`): the waiting requests over the service rate, which is the
        completions of the last RATE_WINDOW_S seconds over that time (RATE_DEFAULT a second when there are fewer than two),
        rounded up, at least 1 and at most RETRY_MAX_S: about when the queue has drained, as the retry would see it."""
        now = time.monotonic()
        recent = [t for t in self.done if now - t <= RATE_WINDOW_S]
        rate = len(recent) / RATE_WINDOW_S if len(recent) >= 2 else RATE_DEFAULT
        return max(1, min(RETRY_MAX_S, math.ceil(len(self.queue) / rate)))

    @contextlib.contextmanager
    def slot(self, cancel: threading.Event, admit: bool = False):
        """One engine request's place. `admit`: the first request of a call, which the cap may refuse (Busy) when it has to
        wait and `cap` requests already do; the rest of an admitted call is never refused."""
        ticket = object()
        with self.cv:
            if admit and self.cap is not None and (self.running >= self.n or self.queue) and len(self.queue) >= self.cap:
                raise Busy(self.retry_after(), len(self.queue))
            self.queue.append(ticket)
            try:
                while not (self.running < self.n and self.queue[0] is ticket):
                    if cancel.is_set():
                        raise Cancelled
                    self.cv.wait(0.25)
            except BaseException:
                self.queue.remove(ticket)
                self.cv.notify_all()
                raise
            self.queue.popleft()
            self.running += 1
            self.cv.notify_all()
        try:
            yield
        finally:
            with self.cv:
                self.running -= 1
                self.done.append(time.monotonic())
                self.cv.notify_all()


class Decisions:
    """The model entry's `decisions` block: its arms, the default and the engine-request cap."""

    def __init__(self, default: str, arms: dict[str, Arm], max_slots: int, own_slot: bool = False):
        self.default, self.arms, self.max_slots, self.own_slot = default, arms, max_slots, own_slot
        self.gate = Gate(max_slots, max_slots)         # as many may wait as are in flight
        self._tokens = None
        self._lock = threading.Lock()
        self._warned = None

    def arm(self, model, aliases=()) -> Arm:
        """What a request's `model` names: an arm, by its name or its alias, else one of the model entry's `aliases`, which
        decides without a calibration; none means the default arm."""
        if model is None:
            return self.arms[self.default]
        if not isinstance(model, str):
            raise ValueError("model: a string")
        if model in self.arms:
            return self.arms[model]
        for arm in self.arms.values():
            if arm.alias == model:
                return arm
        if model in aliases:
            return Arm(model, model, Calibration(), False)
        raise ValueError(f"model: unknown decision model {model!r}; use one of {', '.join(dict.fromkeys([*self.arms, *aliases]))}")

    def fell_back(self, name: str, why: str | None) -> None:
        """Log once that the chosen alias `name` cannot decide and the default arm does; `why` None: it can (again)."""
        now = (name, why) if why else None
        if now is not None and now != self._warned:
            print(f"[server] warning: decisions: {name!r} is chosen for them but cannot decide ({why}); "
                  f"{self.default!r} does", flush=True)
        self._warned = now

    def tokens(self, tok) -> Tokens:
        with self._lock:
            if self._tokens is None or self._tokens.tok is not tok:
                self._tokens = Tokens(tok)
            return self._tokens


def parse_decisions(where: str, value, aliases) -> Decisions:
    """The `decisions` block of a model entry; ValueError names what is wrong. `aliases`: the entry's alias names."""
    if not isinstance(value, dict):
        raise ValueError(f'{where}: {{"default": ARM, "max_slots": N, "own_slot": false, "arms": {{ARM: {{"alias": ALIAS, "calibration": {{...}}}}}}}}')
    for key in value:
        if key not in ("default", "max_slots", "own_slot", "arms"):
            raise ValueError(f"{where}.{key}: not a decisions key (default, max_slots, own_slot, arms)")
    arms_in = value.get("arms")
    if not isinstance(arms_in, dict) or not arms_in:
        raise ValueError(f"{where}.arms: an object of at least one arm")
    slots = value.get("max_slots", 2)
    if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
        raise ValueError(f"{where}.max_slots: a whole number of 1 or more, not {slots!r}")
    own = value.get("own_slot", False)
    if not isinstance(own, bool):
        raise ValueError(f"{where}.own_slot: true or false, not {own!r}")
    arms = {}
    for name, arm in arms_in.items():
        here = f"{where}.arms.{name}"
        if not name.strip():
            raise ValueError(f"{where}.arms: an arm name must not be empty")
        if not isinstance(arm, dict):
            raise ValueError(f'{here}: {{"alias": ALIAS, "calibration": {{...}}}}')
        for key in arm:
            if key not in ("alias", "calibration"):
                raise ValueError(f"{here}.{key}: not an arm key (alias, calibration)")
        alias = arm.get("alias")
        if not isinstance(alias, str) or alias not in aliases:
            raise ValueError(f"{here}.alias: {alias!r} is not an alias of this model entry")
        arms[name] = Arm(name, alias, parse_calibration(f"{here}.calibration", arm.get("calibration", {})),
                         "calibration" in arm)
    default = value.get("default", next(iter(arms)))
    if default not in arms:
        raise ValueError(f"{where}.default: {default!r} is not one of the arms ({', '.join(arms)})")
    return Decisions(default, arms, slots, own)


# ---- the request ----

@dataclass
class Question:
    id: str
    type: str                           # choice | noul | score
    instructions: str                   # as text
    keys: list                          # the answer's names: option keys (choice), "0".."n-1" (score), "false"/"true"
    given: list                         # the criteria as the client sent them (None: nothing)
    texts: list                         # the criteria as prompt text


@dataclass
class Request:
    parts: list                         # the shared state, as chat content parts
    questions: list
    model: str | None
    beta: bool                          # /v1beta/decisions: the reference's answer fields
    mode: str | None = None             # `quality_mode`; None: the engine's setting decision-mode
    decider: str | None = None          # BUILT_IN or one of DECIDERS: not the alias chosen for all other decisions


def _text(value) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)


def _payload(value) -> bool:
    return isinstance(value, (str, dict, list))


def _size(question: str, instructions: str, criterion: str) -> None:
    if len(instructions.encode("utf-8")) + len(criterion.encode("utf-8")) > MAX_BYTES:
        raise ValueError(f"questions.{question}: each instruction plus criterion must fit in {MAX_BYTES} bytes")


def parse_question(qid: str, q) -> Question:
    def err(msg: str) -> ValueError:
        return ValueError(f"questions.{qid}: {msg}")
    if not isinstance(q, dict):
        raise err("must be an object")
    instructions, kind, criteria = q.get("instructions"), q.get("type"), q.get("criteria")
    if not _payload(instructions) or instructions == "":
        raise err('"instructions" must be non-empty text, an object or an array')
    text = _text(instructions)
    if kind == "choice":
        if not isinstance(criteria, dict) or not criteria:
            raise err('"criteria" must be a non-empty object')
        if len(criteria) < 2:
            raise err('"criteria" must have at least 2 options')
        if len(criteria) > MAX_OPTIONS:
            raise err(f"too many options ({len(criteria)}), at most {MAX_OPTIONS}")
        keys, given, texts = [], [], []
        for key, desc in criteria.items():
            if key == "" or not (desc is None or _payload(desc)):
                raise err("option keys must be non-empty, descriptions must be null, text, an object or an array")
            keys.append(key)
            given.append(desc)
            texts.append(key if desc is None else _text(desc))
            _size(qid, text, texts[-1])
        return Question(qid, kind, text, keys, given, texts)
    if kind == "score":
        if not isinstance(criteria, list) or not 2 <= len(criteria) <= MAX_LEVELS:
            raise err(f'"criteria" must be an array of 2 to {MAX_LEVELS} levels')
        texts = []
        for level in criteria:
            if not _payload(level):
                raise err("level descriptions must be text, an object or an array")
            texts.append(_text(level))
            _size(qid, text, texts[-1])
        return Question(qid, kind, text, [str(i) for i in range(len(criteria))], list(criteria), texts)
    if kind == "noul":
        if criteria is not None and not isinstance(criteria, dict):
            raise err('"criteria" must be an object')
        sides = {}
        for key, desc in (criteria or {}).items():
            if key not in ("false", "true") or not _payload(desc):
                raise err('"criteria" may only describe "false" and "true" with text, an object or an array')
            sides[key] = _text(desc)
            _size(qid, text, sides[key])
        _size(qid, text, "")
        return Question(qid, kind, text, ["false", "true"], [(criteria or {}).get("false"), (criteria or {}).get("true")],
                        [sides.get("false"), sides.get("true")])
    raise err('"type" must be one of: choice, score, noul')


def parse_questions(body: dict) -> list[Question]:
    questions = body.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ValueError('"questions" must be a non-empty object')
    if len(questions) > MAX_QUESTIONS:
        raise ValueError(f"at most {MAX_QUESTIONS} questions per request")
    out = [parse_question(qid, q) for qid, q in questions.items()]
    if sum(2 if q.type == "noul" else len(q.keys) for q in out) > MAX_CRITERIA:
        raise ValueError(f"at most {MAX_CRITERIA} criteria per request in all")
    if body.get("stream"):
        raise ValueError("stream: streaming is not supported")
    return out


def _data_url(where: str, source) -> str:
    if not isinstance(source, str) or not source.startswith("data:"):
        raise ValueError(f"{where}: media must be inline data: URLs")
    if source.startswith("data:audio/"):
        raise ValueError(f"{where}: audio is not supported (this model has no audio encoder)")
    return source


def state_parts(state, files=()) -> list[dict]:
    """The state as chat content parts: a string is one text part; an object one text part of its JSON; an array one
    part per item (a string, a chat text/image/video part, else the item's JSON). `files` (the October `files` and
    `images` arrays of data URLs) come first."""
    from serve.frontend import _image_source, _video_source
    parts = []
    for i, url in enumerate(files):
        _data_url(f"files[{i}]", url)
        parts.append({"type": "video_url", "video_url": {"url": url}} if url.startswith("data:video/")
                     else {"type": "image_url", "image_url": {"url": url}})
    if isinstance(state, str):
        items = [state]
    elif isinstance(state, dict):
        items = [state]
    elif isinstance(state, list):
        items = state
    else:
        raise ValueError('"state" must be text, an object or an array')
    for i, item in enumerate(items):
        where = f"state[{i}]" if isinstance(state, list) else "state"
        kind = item.get("type") if isinstance(item, dict) else None
        if isinstance(item, str):
            parts.append({"type": "text", "text": item})
        elif kind in ("text", "input_text"):
            if not isinstance(item.get("text"), str):
                raise ValueError(f"{where}: a text part needs a string \"text\"")
            parts.append({"type": "text", "text": item["text"]})
        elif kind in IMAGE_TYPES:
            _data_url(where, _image_source(item))
            parts.append(item)
        elif kind in VIDEO_TYPES:
            _data_url(where, _video_source(item))
            parts.append(item)
        elif kind in AUDIO_TYPES:
            raise ValueError(f"{where}: audio is not supported (this model has no audio encoder)")
        else:
            parts.append({"type": "text", "text": _text(item)})
    parts = [p for p in parts if not (p.get("type") == "text" and p.get("text") == "")]
    if sum(1 for p in parts if p.get("type") != "text") > MAX_MEDIA:
        raise ValueError(f"at most {MAX_MEDIA} media parts are supported")
    return parts


def parse_mode(body: dict) -> str | None:
    """`quality_mode`: "performance" prefers the experts on the graphics cards and leaves out light ones elsewhere, "quality" takes what the router picks."""
    mode = body.get("quality_mode")
    if mode is not None and mode not in QUALITY_MODES:
        raise ValueError(f"quality_mode: expected {', '.join(QUALITY_MODES)}, not {mode!r}")
    return mode


def parse_decider(body: dict) -> str | None:
    """`decider`: "built-in" or a job, for a caller whose limits were measured with the default arm. A field of its own: a server that does not
    know it ignores it, and would refuse an unknown `model`."""
    who = body.get("decider")
    if who is not None and (who not in (BUILT_IN, *DECIDERS) or body.get("model") is not None):
        raise ValueError(f"decider: one of {', '.join((BUILT_IN, *DECIDERS))}, without a model")
    return who


def parse_systemone(body: dict) -> Request:
    """`POST /v1/systemone`: {"state", "questions": {id: {type, instructions, criteria}}, "model"? | "decider"?, "quality_mode"?}."""
    if "state" not in body or body["state"] is None:
        raise ValueError('"state" must be provided')
    files = []
    for key in ("files", "images"):
        if body.get(key) is not None:
            if not isinstance(body[key], list):
                raise ValueError(f'"{key}" must be an array of data URLs')
            files += body[key]
    if body.get("videos"):
        raise ValueError('"videos" is not supported; send a video as a chat part in "state"')
    return Request(state_parts(body["state"], files), parse_questions(body), body.get("model"), False, parse_mode(body), parse_decider(body))


def parse_decisions_request(body: dict) -> Request:
    """`POST /v1beta/decisions`: {"model"? | "decider"?, "input": [{type: text, text} | {type: image, data, mime_type}], "questions"}."""
    blocks = body.get("input")
    if not isinstance(blocks, list):
        raise ValueError('"input" must be an array of text and image blocks')
    parts = []
    for i, block in enumerate(blocks):
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            if not isinstance(block.get("text"), str):
                raise ValueError(f"input[{i}]: a text block needs a string \"text\"")
            if block["text"]:
                parts.append({"type": "text", "text": block["text"]})
        elif kind == "image":
            mime = block.get("mime_type") or "image/jpeg"
            if not isinstance(block.get("data"), str) or not block["data"] or not isinstance(mime, str) \
                    or not mime.startswith("image/"):
                raise ValueError(f"input[{i}]: an image block needs base64 \"data\" and an image/* \"mime_type\"")
            parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{block['data']}"}})
        else:
            raise ValueError(f"input[{i}]: \"type\" must be text or image")
    if sum(1 for p in parts if p["type"] != "text") > MAX_MEDIA:
        raise ValueError(f"at most {MAX_MEDIA} media parts are supported")
    return Request(parts, parse_questions(body), body.get("model"), True, parse_mode(body), parse_decider(body))


# ---- prompts and label tokens ----

class Tokens:
    """Single-token ids of label strings, from the model's tokenizer."""

    def __init__(self, tok):
        self.tok, self._one, self._sets = tok, {}, {}

    def one(self, text: str) -> int | None:
        if text not in self._one:
            ids = self.tok.encode(text, parse_special=False)
            self._one[text] = int(ids[0]) if len(ids) == 1 else None
        return self._one[text]

    def label(self, forms) -> list[int]:
        """The ids of each form and of " " + the form that are one token each (distinct, in order)."""
        out = []
        for form in forms:
            for text in (form, " " + form):
                i = self.one(text)
                if i is not None and i not in out:
                    out.append(i)
        if not out:
            raise RuntimeError(f"the tokenizer has no single token for {forms[0]!r}")
        return out

    def labels(self, kind: str, n: int) -> tuple[tuple, tuple]:
        """(ids, labels): every id to ask the engine for, and per label the positions in `ids` of its variants."""
        key = (kind, n)
        if key not in self._sets:
            if kind == "choice":
                forms = [[LETTERS[i]] for i in range(n)]
            elif kind == "score":
                forms = [[str(i)] for i in range(n)]
            else:
                forms = [["No", "no", "NO"], ["Yes", "yes", "YES"]]       # false, true
            ids, labels = [], []
            for f in forms:
                here = [i for i in self.label(f) if i not in ids]
                labels.append(tuple(range(len(ids), len(ids) + len(here))))
                ids += here
            self._sets[key] = (tuple(ids), tuple(labels))
        return self._sets[key]


@dataclass(frozen=True)
class Prompt:
    """One engine request: the question text after the shared state, and the label tokens to read."""
    system: str
    rest: str                           # the question, after the shared LEAD
    ids: tuple                          # token ids sent as `_lpids`
    labels: tuple                       # per label (A.., 0.., false/true): its positions in `ids`
    mark: bool = True                   # the engine checkpoints the state (`_mark`): only worth it when another prompt follows it


def system_for(questions) -> str:
    return SYSTEM[questions[0].type] if len(questions) == 1 else SYSTEM["bundled"]


def render(q: Question, options: list[int] | None = None) -> str:
    """The question text that follows the shared state (without the leading LEAD)."""
    if q.type == "noul":
        t, f = q.texts[1], q.texts[0]
        predicate = q.instructions if t is None and f is None else q.instructions + " (" + "; ".join(
            x for x in ((f"Yes = {t}" if t is not None else None), (f"No = {f}" if f is not None else None)) if x) + ")"
        return f"Predicate: {predicate}\n\nRespond with a single word: Yes or No.\nAnswer:"
    options = list(range(len(q.keys))) if options is None else options
    if q.type == "choice":
        lines = "\n".join(f"{LETTERS[n]}: {q.texts[i]}" for n, i in enumerate(options))
        return f"Task: {q.instructions}\n\nOptions:\n{lines}\n\nAnswer (single letter A-{LETTERS[len(options) - 1]}):"
    lines = "\n".join(f"{i}: {t}" for i, t in enumerate(q.texts))
    return f"Task: {q.instructions}\n\nRubric:\n{lines}\n\nAnswer (single digit 0-{len(q.texts) - 1}):"


def prompt_for(system: str, q: Question, tokens: Tokens, options: list[int] | None = None) -> Prompt:
    n = len(options) if options is not None else len(q.keys)
    ids, labels = tokens.labels("noul" if q.type == "noul" else q.type, 2 if q.type == "noul" else n)
    return Prompt(system, render(q, options), ids, labels)


# ---- scoring ----

def logsumexp(values) -> float:
    peak = max(values)
    return peak + math.log(sum(math.exp(v - peak) for v in values))


def logits_of(prompt: Prompt, lp: dict) -> list[float]:
    """Per label, the logsumexp of its token variants' log probabilities."""
    out = []
    for positions in prompt.labels:
        vals = []
        for p in positions:
            v = lp.get(prompt.ids[p], FLOOR_LOGPROB)
            vals.append(v if math.isfinite(v) else FLOOR_LOGPROB)
        out.append(logsumexp(vals))
    return out


def softmax(logits, temperature: float) -> list[float]:
    scaled = [x / temperature for x in logits]
    peak = max(scaled)
    exps = [math.exp(x - peak) for x in scaled]
    total = sum(exps)
    return [e / total for e in exps] if total > 0 and math.isfinite(total) else [1.0 / len(exps)] * len(exps)


def choice_probs(cal: Calibration, prompt: Prompt, lp: dict) -> list[float]:
    logits = [x - cal.choice_prior_biases.get(LETTERS[i], 0.0) for i, x in enumerate(logits_of(prompt, lp))]
    return softmax(logits, cal.temperature_choice)


def noul_answer(cal: Calibration, prompt: Prompt, lp: dict, beta: bool) -> dict:
    no, yes = logits_of(prompt, lp)
    p_no, p_yes = softmax([no, yes - cal.noul_yes_bias], cal.temperature_noul)
    out = {"type": "noul", "noul": p_yes}
    if beta:
        out["confidence"] = max(p_yes, 1.0 - p_yes)
    return out


def score_answer(cal: Calibration, q: Question, prompt: Prompt, lp: dict) -> dict:
    probs = softmax(logits_of(prompt, lp), cal.temperature_score)
    return {"type": "score", "score": sum(i * p for i, p in enumerate(probs)),
            "legend": {k: g for k, g in zip(q.keys, q.given)},
            "probabilities": dict(zip(q.keys, probs)), "confidence": max(probs)}


def groups_of(n: int) -> list[list[int]]:
    """The option indexes of each group of a choice of more than GROUP options: balanced, in the given order."""
    g = -(-n // GROUP)
    sizes = [n // g + (1 if i < n % g else 0) for i in range(g)]
    out, at = [], 0
    for s in sizes:
        out.append(list(range(at, at + s)))
        at += s
    return out


def finalists_of(groups, probs) -> list[int]:
    """The top k = max(1, 26 // groups) options of each group by group probability, in the given order."""
    k = max(1, GROUP // len(groups))
    keep = []
    for idx, p in zip(groups, probs):
        order = sorted(range(len(idx)), key=lambda j: (-p[j], j))
        keep += [idx[j] for j in order[:k]]
    return sorted(keep)


def choice_answer(q: Question, probs: dict, best: int) -> dict:
    named = {q.keys[i]: probs[i] for i in sorted(probs)}
    return {"type": "choice", "choice": q.keys[best], "probabilities": named, "confidence": probs[best]}


def hierarchical_probs(n_groups: int, group_probs: dict, finalists: list, final: list) -> dict:
    """Option index -> probability: a non-finalist keeps its group probability over the number of groups; the finalists
    share the rest in proportion to the final round's probabilities."""
    probs = {i: p / n_groups for i, p in group_probs.items() if i not in finalists}
    rest = 1.0 - sum(probs.values())
    probs.update({i: rest * p for i, p in zip(finalists, final)})
    return probs


# ---- running a request ----

@dataclass
class Timing:
    """Milliseconds of a decision, in the order of the `Server-Timing` metrics (headers()). One engine request fills
    parse (render + tokenize), queue (the bridge's gate and turn, the service's FIFO), prefill and pick (the engine's own
    "prompt ... read in X ms, ... generated in Y ms", from its DONE line) and wire (the rest of the engine round trip:
    pipe, the engine line's parsing, what the engine does after DONE); the call adds its validation to parse,
    its wait for the turn to queue, and post (calibration, softmax, JSON)."""
    parse: float = 0.0
    queue: float = 0.0
    prefill: float = 0.0
    pick: float = 0.0
    wire: float = 0.0
    post: float = 0.0

    def total(self) -> float:
        return self.parse + self.queue + self.prefill + self.pick + self.wire + self.post

    def __add__(self, other: "Timing") -> "Timing":
        return Timing(*(a + b for a, b in zip(astuple(self), astuple(other))))


@dataclass
class Reply:
    """One engine request's result: the log probability of each asked token id, the prompt's token counts and its
    timing."""
    lp: dict
    prompt_tokens: int
    reused: int
    timing: Timing = field(default_factory=Timing)


@dataclass
class Result:
    answers: dict
    input_tokens: int
    cached_tokens: int
    timing: Timing = field(default_factory=Timing)   # one request's own; of several, the first and the slowest later one


@dataclass
class _Next:
    """A question's next round: more prompts, and what to make of their replies."""
    prompts: list
    then: object


def plan(q: Question, system: str, tokens: Tokens, cal: Calibration, beta: bool):
    """(prompts, then): a question's first-round prompts and `then(replies)`, which returns its answer or a _Next."""
    if q.type == "noul":
        p = prompt_for(system, q, tokens)
        return [p], lambda r: noul_answer(cal, p, r[0].lp, beta)
    if q.type == "score":
        p = prompt_for(system, q, tokens)
        return [p], lambda r: score_answer(cal, q, p, r[0].lp)
    if len(q.keys) <= GROUP:
        p = prompt_for(system, q, tokens)

        def plain(r):
            probs = dict(enumerate(choice_probs(cal, p, r[0].lp)))
            return choice_answer(q, probs, max(probs, key=lambda i: probs[i]))
        return [p], plain
    groups = groups_of(len(q.keys))

    def round1(r):
        per = [choice_probs(cal, p, x.lp) for p, x in zip(prompts, r)]
        finalists = finalists_of(groups, per)
        group_probs = {i: pr for idx, ps in zip(groups, per) for i, pr in zip(idx, ps)}
        final = prompt_for(system, q, tokens, finalists)

        def round2(r2):
            final_probs = choice_probs(cal, final, r2[0].lp)
            probs = hierarchical_probs(len(groups), group_probs, finalists, final_probs)
            return choice_answer(q, probs, finalists[max(range(len(finalists)), key=lambda j: final_probs[j])])
        return _Next([final], round2)
    prompts = [prompt_for(system, q, tokens, g) for g in groups]
    return prompts, round1


def in_passes(engine, adapter: dict, own: dict, parts: list) -> bool:
    """Whether the engine reads these prompts without a slot, several in one pass: then it keeps the state for all of them by itself.
    Not where the state may pass the 4096 tokens it reads that way: slots would each read it anew."""
    info = getattr(engine, "info", None)
    return isinstance(info, dict) and bool(info.get("decision_batch")) and not adapter.get("packs") and not own.get("_experts") \
        and all(p.get("type") == "text" for p in parts) and sum(len(p["text"]) for p in parts) <= 8192


def run(req: Request, arm: Arm, tokens: Tokens, decisions: Decisions, ask, cancel: threading.Event, together: bool = False) -> Result:
    """Answer every question. `ask(prompt) -> Reply` sends one engine request (thread-safe). The first prompt goes alone
    (it reads the state, which the engine checkpoints) unless `together` (in_passes), the rest follow concurrently, `decisions.max_slots` at a time
    across the whole bridge. A client that leaves (`cancel`) raises Cancelled; a full queue (`Gate.cap`) refuses the call with
    Busy before anything ran; any other failure sets `cancel` to stop the rest and is raised."""
    system = system_for(req.questions)
    plans = [plan(q, system, tokens, arm.calibration, req.beta) for q in req.questions]
    count, total = threading.Lock(), {"in": 0, "cached": 0}
    replies, last_at = [], [0.0]            # every engine reply (the first one first), when the last came

    # a state is read once for the prompts that follow it: a call with one engine prompt has none, and sends no mark
    share = sum(len(p) for p, _ in plans) >= 2

    def call(prompt: Prompt, admit: bool = False) -> Reply:
        if not share:
            prompt = replace(prompt, mark=False)
        waited = time.monotonic()
        with decisions.gate.slot(cancel, admit):
            entered = time.monotonic()
            if admit and together:
                begun.set()
            reply = ask(prompt)
        reply.timing.queue += (entered - waited) * 1000.0
        with count:
            total["in"] += reply.prompt_tokens
            total["cached"] += reply.reused
            replies.append(reply)
            last_at[0] = time.monotonic()
        return reply

    pool = ThreadPoolExecutor(max_workers=decisions.max_slots, thread_name_prefix="decide")

    def start(prompts, then, warm) -> Future:
        done: Future = Future()

        def fail(e):
            try:
                done.set_exception(e)
            except InvalidStateError:
                pass

        def gather(prompts, then, warm=None):
            replies, left, lock = [None] * len(prompts), [len(prompts)], threading.Lock()

            def got(i, f):
                if f.exception() is not None:
                    return fail(f.exception())
                replies[i] = f.result()
                with lock:
                    left[0] -= 1
                    if left[0]:
                        return
                try:
                    out = then(replies)
                    if isinstance(out, _Next):
                        gather(out.prompts, out.then)
                    else:
                        done.set_result(out)
                except BaseException as e:      # noqa: BLE001 - delivered to the waiting request
                    fail(e)

            for i, p in enumerate(prompts):
                f = warm if warm is not None and i == 0 else pool.submit(call, p)
                f.add_done_callback(lambda f, i=i: got(i, f))
        gather(prompts, then, warm)
        return done

    try:
        warm = Future()
        if together:          # on its way as soon as the queue has let it in (it may refuse it: Busy); the rest follow at once
            begun = threading.Event()
            warm = pool.submit(call, plans[0][0][0], True)
            warm.add_done_callback(lambda _: begun.set())
            begun.wait()
            if warm.done():
                warm.result()
        else:                 # the first prompt alone: its slot reads the state and checkpoints it (the queue may refuse it: Busy)
            warm.set_result(call(plans[0][0][0], True))
        futures = [start(p, t, warm if i == 0 else None) for i, (p, t) in enumerate(plans)]
        finished, _ = wait(futures, return_when=FIRST_EXCEPTION)
        for f in finished:
            if f.exception() is not None:
                raise f.exception()
        answers = {q.id: f.result() for q, f in zip(req.questions, futures)}
    except BaseException:
        cancel.set()
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown(wait=False)
    # the timing of a call with one engine request is that request's; of several: the first (it ran alone) and the
    # slowest later one (the rest ran beside it), which stands for the longest chain except for a hierarchical choice's
    # second round; `together` the slowest one is that
    timing = max((r.timing for r in replies), key=Timing.total) if together else replies[0].timing
    if len(replies) > 1 and not together:
        timing = timing + max((r.timing for r in replies[1:]), key=Timing.total)
    timing = replace(timing, post=(time.monotonic() - last_at[0]) * 1000.0)
    return Result(answers, total["in"], total["cached"], timing)


def systemone_body(result: Result) -> dict:
    return {"answers": result.answers,
            "usage": {"input_tokens": result.input_tokens, "cached_tokens": result.cached_tokens, "output_tokens": 0}}


def decisions_body(result: Result, arm: Arm) -> dict:
    return {"model": arm.name, "answers": result.answers,
            "usage": {"total_input_tokens": result.input_tokens, "total_output_tokens": 0,
                      "total_tokens": result.input_tokens}}


def headers(arm: Arm, timing: Timing | None = None) -> dict:
    out = {"X-Decision-Backend": BACKEND, "X-Decision-Model": arm.name,
           "X-Decision-Calibrated": "true" if arm.calibrated else "false"}
    if timing is not None:   # the standard header (a list of name;dur=ms): where the call's time went
        out["Server-Timing"] = ", ".join(f"{k};dur={v:.1f}" for k, v in asdict(timing).items())
    return out

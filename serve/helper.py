"""The helper: one OpenAI-compatible server of the owner's (another machine, say) that can do the small jobs of this one, and who
does each job: the helper or an alias served here. The advisor is a second such server, for the reviews of `serve/train/advisor.py` and the tool `internal_ask_advisor` (serve/system_tools.py) alone. A job that nobody chose for is done as before; when the helper is away or gives
nothing usable, the job's default alias does it, one log line says so and the page shows it.

Unlike the knowledge sources' links (`serve/knowledge/web.py`) the address may be plain http and private: the owner types it in, no
page or model does. No redirect is followed, and a key goes to the address it was saved for only. Kept in `<config>.helper.json`,
beside the other live settings, readable by this user alone; the key is never shown again. `serve/api/helper.py` is the HTTP face.
Stdlib only."""
from __future__ import annotations

import contextlib
import http.client
import ipaddress
import json
import os
import re
import socket
import ssl
import threading
import time
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

from serve.train.evaluate import exchange
from serve.train.origin import is_claude
from serve.train.runner import Cancelled
from serve.train.store import Invalid, read_json

HERE = "this engine"
HELPER = "@helper"                  # the choice of a job that the helper does; no alias has such a name
ADVISOR = "@advisor"                # ... that the advisor does: an endpoint of its own, for ADVISES only
ADVISES = "train-advisor"
SAVED = {HELPER: "endpoint", ADVISOR: "advisor"}       # where the settings keep each
CALLS_MAX, CALLS_DEFAULT = 16, 2
SPARE_SLOTS = 2                     # of the endpoint's places, left to its owner and to the note search
LOOK_S = 10.0
SECONDS = (5, 3600, 600)            # one answer: least, most, default
TOKENS = (100, 100_000)
AWAY_S = 60.0                       # so long an endpoint that did not answer is left alone
REPLY_MAX = 8 << 20
EXTRAS = ("tool_choice", "chat_template_kwargs", "thinking_budget_tokens")      # OpenAI's own server refuses the first without tools and does not know the others
THOUGHT = 3000                      # tokens on top of the answer's for a model that may think first
NOT_CLAUDE = "Claude's output must not train another model: take another model"


class Work(NamedTuple):
    key: str
    label: str                      # "Area: what", grouped by the area on the page
    does: str
    outside: bool = True            # whether the helper can do it, or only an alias of this server
    own: tuple = ()                 # what the job says itself also to an alias that was chosen, of OURS: all else is the alias's
    quick: bool = False             # one token (serve/api/systemone.py): an alias gives its adapters and experts, nothing else of it has a part
    plain: str = ""                 # who does it when nobody was chosen and the default has no name


OURS = ("effort", "temperature", "max_tokens")
EXACT = ("temperature",)            # it judges, or keeps to a text: low
WAITED = OURS                       # a reply waits for it: no thinking, and a short answer
JOBS = (
    Work("knowledge-reader", "Knowledge: reader", "Reads a source and lists its facts. This engine sorts them afterwards.", own=EXACT),
    Work("knowledge-writer", "Knowledge: writer", "Writes the sentences and questions that a fact is taught with."),
    Work("knowledge-checker", "Knowledge: checker", "Compares every fact with its page and answers the questions.", own=EXACT),
    Work("knowledge-rank", "Knowledge: best passage", "Puts what a search of the sources found in order.", False, quick=True),
    Work("data-script", "Scripts: ask()", "Answers what a script that prepares rows asks.", own=EXACT),
    Work("train-rows", "Training: example rows", "Writes training examples when a job asks for them."),
    Work("train-prompts", "Training: test questions", "Writes the questions a trained adapter is tested with."),
    Work("train-judge", "Training: judge", "Compares the answers of a trained adapter, or of a new list of experts, with those of the base.", False, EXACT),
    Work("train-advisor", "Training: advisor", "Reviews the settings and data of a training job or knowledge pack when you or the chat ask it. It changes nothing."),
    Work("lora-about", "Adapters: descriptions", "Sums up an adapter's model card in one or two sentences."),
    Work("lora-alias", "Aliases: auto generate", "Designs an alias from your description."),
    Work("lora-tests", "Aliases: test prompts", "Suggests questions to try an alias with.", False),
    Work("notes-curator", "Notes: curator", "Checks each new note before it is kept."),
    Work("notes-dream", "Notes: nightly dream", "Tidies the notes at night."),
    Work("notes-facts", "Notes: facts", "Takes short facts out of the notes for the aliases that use them, and reads each one against its note again.", False, EXACT),
    Work("notes-search", "Notes: search in plain words", "Finds notes for a question. While somebody is chosen, a thinking chat can ask it too.", own=WAITED),
    Work("web-guard", "Web pages: guard", "Looks for orders to AI in the pages that aliases read with the web tool and in what the chat reads. This engine judges what it finds and cuts it out.", own=WAITED),
    Work("web-check", "Web pages: check", "Judges each passage of such a page, and each address that an alias wants to open. Its limits were measured with the built-in one.", False, quick=True),
    Work("agent-check", "Chat: changes by the agent", "Judges what the chat's agent wants to change when you let it act without asking. Its limits were measured with the built-in one.", False, quick=True),
    Work("thinking-pick", "Chat: thinking on Auto", "Picks how much, and by which template, an alias on Auto thinks about a message. Its limits were measured with the built-in one.", False, quick=True),
    Work("chat-folds", "Chat: Infinity", "Writes the notes that stand for the old part of a long chat. An alias reads that part anew, and one with less context than the chat's own is passed over.", False, WAITED,
         plain="the alias of the chat"),
    Work("compare-backgrounds", "Comparison: backgrounds", "Writes, changes and mends the backgrounds of the shared picture. A background may name another alias.", False),
)
WORKS = {w.key: w for w in JOBS}


class Away(RuntimeError):
    """The endpoint does not answer now; it may later."""


class Unusable(RuntimeError):
    """An empty reply, or one that was cut: the model's settings do not fit the work."""


class Places:
    """How many calls the helper gets side by side, over all jobs; the limit may change while they run."""

    def __init__(self):
        self.limit, self.busy, self.cond = CALLS_DEFAULT, 0, threading.Condition()

    @contextlib.contextmanager
    def one(self, cancel: threading.Event):
        with self.cond:
            while self.busy >= self.limit:
                if cancel.is_set():
                    raise Cancelled
                self.cond.wait(0.2)
            self.busy += 1
        try:
            yield
        finally:
            with self.cond:
                self.busy -= 1
                self.cond.notify()


class Endpoint:
    """`endpoint(messages, cancel, ...)` -> the reply's text and usage. Away when it cannot be reached or is overloaded, Cancelled when `cancel` is set."""

    def __init__(self, url: str, model: str = "", calls: int = CALLS_DEFAULT, key: str = "", thinking: bool | None = None, temperature: float | None = None,
                 top_p: float | None = None, top_k: int | None = None, max_tokens: int | None = None, seconds: int = SECONDS[2]):
        """`thinking`: switched on or off in the request, None: the endpoint's own way. `temperature`: for all calls, None: what each job asks for. `max_tokens`: of
        an answer at most, thoughts not counted, None: what each job asks for. `seconds`: one answer may take."""
        self.url, self.model, self.calls, self.key, self.thinking, self.temperature = url, model, calls, key, thinking, temperature
        self.top_p, self.top_k, self.max_tokens, self.seconds = top_p, top_k, max_tokens, seconds
        self.places: Places | None = None
        self.refused: set = set()           # of EXTRAS: a server that knows one of them not may refuse the request
        at = urlsplit(url)
        self.https, self.host, self.port, self.path = at.scheme == "https", at.hostname, at.port, at.path
        self.name = at.netloc

    def spec(self) -> dict:
        return {k: getattr(self, k) for k in FIELDS}

    def _open(self, seconds: float):
        """A connection that has LOOK_S to be made, so that a machine that is off is soon known to be, and `seconds` for each answer."""
        conn = http.client.HTTPSConnection(self.host, self.port, context=ssl.create_default_context()) if self.https else http.client.HTTPConnection(self.host, self.port)
        conn.timeout, connect = min(LOOK_S, seconds), conn.connect

        def then_wait():
            connect()
            conn.sock.settimeout(seconds)
        conn.connect = then_wait
        return conn

    def _headers(self) -> dict:
        return {"Content-Type": "application/json", "User-Agent": "docs-reader/1.0", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}

    def public(self) -> bool:
        """Whether what is sent leaves the local network; an unknown name counts as public."""
        try:
            return any(ipaddress.ip_address(a[4][0].split("%")[0]).is_global for a in socket.getaddrinfo(self.host, self.port or 80, type=socket.SOCK_STREAM))
        except (OSError, ValueError):
            return True

    def post(self, path: str, body: dict, cancel: threading.Event, seconds: float) -> tuple[int, bytes]:
        """POST below the address -> (status, the reply's bytes); Cancelled when `cancel` is set."""
        return exchange(self._open(seconds), self.path + path, body, self._headers(), cancel)

    def get(self, path: str):
        """The JSON below the address."""
        return self._get(self.path + path)

    def _get(self, path: str):
        conn = self._open(LOOK_S)
        try:
            conn.request("GET", path, headers=self._headers())
            reply = conn.getresponse()
            data = reply.read(REPLY_MAX)
        except (OSError, http.client.HTTPException) as exc:
            raise Away(f"{self.name} does not answer: {str(exc)[:120] or type(exc).__name__}") from None
        finally:
            conn.close()
        if reply.status != 200:
            raise Away(f"{self.name} answers HTTP {reply.status} to {path}" + (": it wants a key" if reply.status in (401, 403) else ""))
        try:
            return json.loads(data)
        except ValueError:
            raise Away(f"{self.name} does not speak the OpenAI API: no JSON at {path}") from None

    def models(self) -> list[dict]:
        got = self.get("/models")
        rows = got.get("data") if isinstance(got, dict) else None
        if not isinstance(rows, list):
            raise Away(f"{self.name} does not speak the OpenAI API: no list of models")
        return [{"id": m["id"], "owner": str(m.get("owned_by") or ""), "refused": is_claude(f"{m['id']} {m.get('owned_by') or ''}")} for m in rows if isinstance(m, dict) and isinstance(m.get("id"), str)][:500]

    def slots(self) -> int | None:
        """How many requests it serves at once, when it says so (llama.cpp's /slots)."""
        try:
            got = self._get(self.path.removesuffix("/v1") + "/slots")
        except Away:
            return None
        return len(got) if isinstance(got, list) and got else None

    def thinks(self) -> bool | None:
        """True when its model's chat template has a switch for thinking (llama.cpp's /props). On is the better choice for most: gemma-4-e4b picked 35 usable
        facts of 38 with it, and mostly cut or empty replies without."""
        try:
            got = self._get(self.path.removesuffix("/v1") + "/props")
        except Away:
            return None
        return True if isinstance(got, dict) and "enable_thinking" in str(got.get("chat_template") or "") else None

    def body(self, messages: list[dict], max_tokens: int, temperature: float, schema: dict | None, think: bool | None = None) -> dict:
        """One request. `think`: for this one, None: as set up. Off is said twice: some of llama.cpp's models think in spite of the template's switch, and only a budget of 0 stops them."""
        off = {"chat_template_kwargs": {"enable_thinking": False}, "thinking_budget_tokens": 0}
        thinking = self.thinking if think is None else think
        body = {"model": self.model, "messages": messages, "max_tokens": min(max_tokens, self.max_tokens or max_tokens) + (0 if thinking is False else THOUGHT),
                "temperature": temperature if self.temperature is None else self.temperature,
                **{k: v for k in ("top_p", "top_k") if (v := getattr(self, k)) is not None},
                "tool_choice": "none",             # without it this very server puts the owner's notes and its own tools into the request
                **({} if thinking is None else {"chat_template_kwargs": {"enable_thinking": True}} if thinking else off),
                **({"response_format": {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema}}} if schema else {})}
        return {k: v for k, v in body.items() if k not in self.refused}

    def __call__(self, messages: list[dict], cancel: threading.Event, *, max_tokens: int, temperature: float, schema: dict | None, think: bool | None = None) -> dict:
        try:
            with self.places.one(cancel) if self.places else contextlib.nullcontext():
                while True:
                    body, began = self.body(messages, max_tokens, temperature, schema, think), time.monotonic()
                    status, data = self.post("/chat/completions", body, cancel, self.seconds)
                    known = {k for k in EXTRAS if k in body and k.encode() in data} if status == 400 else set()
                    if not known:
                        break
                    self.refused |= known
        except (OSError, http.client.HTTPException) as exc:
            raise Away(f"{self.name} does not answer: {str(exc)[:120] or type(exc).__name__}") from None
        took = time.monotonic() - began                     # without the wait for a place
        if status == 429 or status >= 500:
            raise Away(f"{self.name} answers HTTP {status}")
        if status != 200:
            raise RuntimeError(f"{self.name}: HTTP {status}: {data[:160].decode(errors='replace')}")
        try:
            got = json.loads(data)
            said = got["choices"][0]["message"]
            text = (said.get("content") or "").rsplit("<channel|>", 1)[-1].strip()      # gemma's thought may stand before it
            cut = got["choices"][0].get("finish_reason") == "length"
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise RuntimeError(f"{self.name}: not an answer of the OpenAI API") from None
        if is_claude(str(got.get("model") or "")):          # an endpoint may answer with another model than it was asked for
            raise RuntimeError(f"{self.name} answered with {got['model']}. {NOT_CLAUDE}")
        if cut or not text:
            raise Unusable(f"{self.name}: {self.model} gave {'a reply that was cut' if cut else 'an empty reply'}; try it with thinking switched {'off' if self.thinking else 'on'}")
        return {"content": text, "usage": got.get("usage") or {}, "timings": got.get("timings") or {}, "thought": bool(said.get("reasoning_content") or said.get("reasoning")), "seconds": took}

    def ask(self, *, max_tokens: int, temperature: float):
        """`ask(messages, schema, cancel)`, as `serve.dream.http_ask` makes one for the engine. A reply that is empty or cut counts as "", which the job asks again for."""
        def ask(messages, schema, cancel):
            try:
                return self(messages, cancel, max_tokens=max_tokens, temperature=temperature, schema=schema)
            except Unusable:
                return {"content": "", "usage": {}}
        return ask

    def call(self, _model: str, messages: list[dict], cancel: threading.Event, *, max_tokens: int, temperature: float, schema: dict, effort: str = "") -> dict:
        """The same in the shape of `serve.train.evaluate.Caller`; the endpoint has a model and a way to think of its own."""
        return self.ask(max_tokens=max_tokens, temperature=temperature)(messages, schema, cancel)


FIELDS = ("url", "model", "calls", "key", "thinking", "temperature", "top_p", "top_k", "max_tokens", "seconds")
NUMBERS = {"calls": (1, CALLS_MAX), "temperature": (0, 2), "top_p": (0, 1), "top_k": (0, 1000), "max_tokens": TOKENS, "seconds": SECONDS[:2]}      # field -> its range
WHOLE = ("calls", "top_k", "max_tokens", "seconds")


def address(value) -> str:
    """`http://host:port/path` as the owner typed it, without a slash at the end; ValueError with the reason."""
    if not isinstance(value, str) or len(value) > 500:
        raise ValueError("an address such as http://192.168.1.20:8080")
    at = urlsplit(value.strip())
    try:
        port = at.port
    except ValueError:
        port = -1
    if at.scheme not in ("http", "https") or not at.hostname or port == -1 or re.search(r"[\s\\]", value.strip()):
        raise ValueError("an address such as http://192.168.1.20:8080")
    if at.username or at.password or at.query or at.fragment:
        raise ValueError("only the address: a key has its own field")
    return f"{at.scheme}://{at.netloc}{at.path.rstrip('/')}"


def clean_url(value) -> str:
    """`http://host:port/v1`; ValueError with the reason."""
    url = address(value)
    if is_claude(urlsplit(url).hostname):
        raise ValueError(NOT_CLAUDE)
    return url if url.endswith("/v1") else url + "/v1"


def path_of(config: str | None) -> str | None:
    """`<config>.helper.json`; no config: nowhere."""
    return str(Path(config).with_suffix("")) + ".helper.json" if config else None


class Job:
    """One job of this server: who does it now."""

    def __init__(self, helper: "Helper", key: str, default):
        self.helper, self.key, self.default = helper, key, default

    def choice(self) -> str | None:
        """Whom the owner chose, None for nobody."""
        return self.helper.choice(self.key)

    def choose(self, who: str | None) -> None:
        """As the Engine page does it; Invalid by the job's key."""
        self.helper.save({"jobs": {self.key: who}})

    def own(self, alias: str | None, says: dict) -> dict:
        """What a call of `alias` says itself, of `says` (OURS): all of it to who did it before anybody chose; None, the alias's own, where an alias was chosen and the job can do without."""
        return says if alias != self.choice() else {**says, **{k: None for k in OURS if k not in WORKS[self.key].own}}

    def through(self, call):
        """`call`, a `serve.train.evaluate.Caller`, for this job."""
        return lambda alias, messages, cancel, **says: call(alias, messages, cancel, **self.own(alias, says))

    def endpoint(self) -> Endpoint | None:
        """The helper or the advisor when it was chosen for this job, away or not."""
        return self.helper.endpoint(who) if (who := self.helper.choice(self.key)) in SAVED else None

    def outside(self) -> Endpoint | None:
        """The helper when it was chosen and is not known to be away: None says that the engine does it."""
        return self.endpoint() if time.monotonic() >= self.helper.away.get(self.helper.choice(self.key), 0.0) else None

    def alias(self) -> str | None:
        """The alias that does it here: the chosen one while it is served, else the default."""
        chosen = self.helper.choice(self.key)
        return chosen if chosen and chosen in self.helper.aliases() else self.default()

    def turn(self) -> str | None:
        """`alias()` for a call that is made now."""
        self.ran(got := self.alias())
        return got

    def ran(self, by: str | None) -> None:
        """Who was asked last, for the page: an alias, HELPER or ADVISOR."""
        if by:
            self.helper.last[self.key] = {"at": time.time(), "by": by}

    def failed(self, why) -> None:
        """The helper could not do it: the default alias does."""
        if isinstance(why, Away):
            self.helper.away[self.helper.choice(self.key)] = time.monotonic() + AWAY_S
        self.helper.trouble[self.key] = {"at": time.time(), "why": str(why)[:300]}
        print(f"[server] helper: {self.key}: {str(why)[:160]}; {self.default() or 'the plain way'} does it", flush=True)

    def did(self) -> None:
        self.helper.trouble.pop(self.key, None)
        self.ran(self.helper.choice(self.key))

    def do(self, theirs, ours):
        """`theirs(endpoint)` when the helper is to do it, else, and when that fails, `ours()`."""
        if (e := self.outside()) is not None:
            try:
                got = theirs(e)
                self.did()
                return got
            except (RuntimeError, ValueError, OSError) as exc:
                self.failed(exc)
        return ours()


class Helper:
    """The settings: the endpoint, and by job who does it."""

    def __init__(self, path: str | None = None):
        self.path, self.lock = path, threading.Lock()
        self.saved = (read_json(Path(path)) if path else None) or {}
        self.places = {who: Places() for who in SAVED}
        self.services: list = []            # of this server, for the names of their aliases
        self.jobs: dict[str, Job] = {}      # those this server has
        self.last: dict[str, dict] = {}     # job -> {"at", "by"}: who was asked last since the start
        self.trouble: dict[str, dict] = {}  # job -> {"at", "why"}: its last call was not done by the helper
        self.away: dict[str, float] = {}    # HELPER or ADVISOR -> until then (monotonic) it is not asked

    def job(self, key: str, default) -> Job:
        """The job `key`, for the code that does it; `default()` names the alias that did it before anybody chose."""
        job = Job(self, key, default)
        self.jobs.setdefault(key, job)
        return job

    def choice(self, key: str) -> str | None:
        return (self.saved.get("jobs") or {}).get(key)

    def aliases(self) -> list[str]:
        return list(dict.fromkeys(name for svc in list(self.services) for name, v in svc.variants().items() if v.refused is None))

    def deciders(self) -> list[str]:
        """Those of `aliases` that a quick decision may name."""
        can = {name for svc in list(self.services) for name in svc.decision_aliases()}
        return [name for name in self.aliases() if name in can]

    def endpoint(self, who: str = HELPER) -> Endpoint | None:
        got = self.saved.get(SAVED[who])
        if not got:
            return None
        e = Endpoint(**got)
        self.places[who].limit, e.places = e.calls, self.places[who]
        return e

    def shown(self) -> dict:
        """What the page gets: never the key."""
        names, ends = {w.key: w for w in JOBS}, {}
        for who in SAVED:
            e = self.endpoint(who)
            ends[who[1:]] = {**e.spec(), "key": bool(e.key), "public": e.public(), "away": time.monotonic() < self.away.get(who, 0.0)} if e else None
        rows = []
        for w in (names[k] for k in names if k in self.jobs):
            job = self.jobs[w.key]
            rows.append({**w._asdict(), "choice": self.choice(w.key), "default": job.default(), "now": self.choice(w.key) if job.outside() else job.alias(), "trouble": self.trouble.get(w.key), "last": self.last.get(w.key)})
        return {**ends, "away": bool(ends["helper"] and ends["helper"]["away"]), "jobs": rows, "aliases": self.aliases(), "deciders": self.deciders()}

    def _endpoint(self, spec, errors: dict) -> Endpoint | None:
        """`spec` {"url", "model"?, ...}: a key that is left out is the one saved for the same address."""
        if not isinstance(spec, dict) or set(spec) - set(FIELDS):
            errors["url"] = ", ".join(FIELDS)
            return None
        try:
            url = clean_url(spec.get("url"))
        except ValueError as exc:
            errors["url"] = str(exc)
            return None
        kept = next((e["key"] for name in SAVED.values() if (e := self.saved.get(name)) and e["url"] == url), None)
        got = {k: v for k, v in spec.items() if v is not None and k != "url"}
        if "key" not in got and kept is not None:
            got["key"] = kept
        if not isinstance(got.get("key", ""), str) or len(got.get("key", "")) > 500 or re.search(r"[^\x21-\x7e]", got.get("key", "")):
            errors["key"] = "the key without spaces"
        if not isinstance(got.get("model", ""), str) or len(got.get("model", "")) > 200:
            errors["model"] = "one of the endpoint's models"
        if type(got.get("thinking", True)) is not bool:
            errors["thinking"] = "true, false or null"
        for k, (least, most) in NUMBERS.items():
            if k in got and (type(got[k]) not in ((int,) if k in WHOLE else (int, float)) or not least <= got[k] <= most):
                errors[k] = f"{'a whole number, ' if k in WHOLE else ''}{least} to {most}"
        return None if errors else Endpoint(url, **got)

    @staticmethod
    def _listed(e: Endpoint, errors: dict) -> None:
        row = next((m for m in e.models() if m["id"] == e.model), None)
        if row is None:
            errors["model"] = "the endpoint has no such model"
        elif row["refused"]:
            errors["model"] = NOT_CLAUDE

    def look(self, spec: dict) -> dict:
        """What an endpoint offers, before it is saved."""
        errors: dict = {}
        e = self._endpoint(spec, errors)
        if errors:
            raise Invalid(errors)
        models, slots = e.models(), e.slots()
        return {"url": e.url, "models": models, "slots": slots, "calls": min(CALLS_MAX, max(1, slots - SPARE_SLOTS)) if slots else CALLS_DEFAULT, "public": e.public(), "switch": e.thinks()}

    def _checked(self, spec) -> Endpoint:
        """The endpoint of `spec` with a model that it has and that may be used."""
        errors: dict = {}
        e = self._endpoint(spec, errors)
        if e:
            self._listed(e, errors)
        if errors:
            raise Invalid(errors)
        return e

    def try_it(self, spec: dict) -> dict:
        """A small task for an endpoint that need not be saved: how fast it is, whether it keeps to the format and whether it thought."""
        e, began = self._checked(spec), time.monotonic()
        try:
            got = e([{"role": "user", "content": TASK}], threading.Event(), max_tokens=1000, temperature=0.0, schema=TASK_SCHEMA)
        except Unusable as exc:
            return {"seconds": round(time.monotonic() - began, 1), "tok_s": None, "thought": None, "problem": str(exc)}
        seconds = time.monotonic() - began
        try:
            good = [f["port"] for f in json.loads(got["content"])["services"]] == [8080, 5432]
        except (ValueError, KeyError, TypeError):
            good = False
        speed = got["timings"].get("predicted_per_second") or (got["usage"].get("completion_tokens") or 0) / max(seconds, 1e-3)
        return {"seconds": round(seconds, 1), "tok_s": round(speed, 1), "thought": got["thought"],
                "problem": "its answer was wrong" if not good else "it thought although thinking is off" if got["thought"] and e.thinking is False else None}

    def save(self, spec: dict) -> dict:
        """{"helper"?, "advisor"?: endpoint or null, "jobs"?: {job: null (as before), "@helper", "@advisor" or an alias}}; what is left out stays. An advisor that is new gets its job."""
        if not isinstance(spec, dict) or not spec or set(spec) - {"helper", "advisor", "jobs"} or not isinstance(spec.get("jobs", {}), dict):
            raise Invalid({"body": "helper, advisor, jobs"})
        ends = {SAVED[who]: self._checked(e).spec() if (e := spec[who[1:]]) is not None else None for who in SAVED if who[1:] in spec}
        chosen = {**({ADVISES: ADVISOR} if ends.get("advisor") and not self.saved.get("advisor") and ADVISES in self.jobs else {}), **spec.get("jobs", {})}
        with self.lock:
            new = {**{name: self.saved.get(name) for name in SAVED.values()}, **ends, "jobs": dict(self.saved.get("jobs") or {})}
            errors = {}
            for key, who in chosen.items():
                if key not in self.jobs:
                    errors[key] = "no such job on this server"
                elif who == ADVISOR and key != ADVISES:
                    errors[key] = "the advisor only reviews what is to be trained"
                elif who in SAVED and not WORKS[key].outside:
                    errors[key] = "an alias of this server"
                elif who in SAVED and not new[SAVED[who]]:
                    errors[key] = f"set up {'a helper' if who == HELPER else 'an advisor'} first"
                elif who is not None and who not in SAVED and who not in self.aliases():
                    errors[key] = "no such alias on this server"
                elif who is not None and WORKS[key].quick and who not in self.deciders():
                    errors[key] = "this alias makes no quick decisions"
                new["jobs"][key] = who
            if errors:
                raise Invalid(errors)
            new["jobs"] = {k: who for k, who in new["jobs"].items() if who and (who not in SAVED or new[SAVED[who]])}      # without a helper its jobs go back to the default
            self._write(new)
            self.saved, self.away, self.trouble = new, {}, {}
        return self.shown()

    def _write(self, new: dict) -> None:
        if not self.path:
            return
        tmp = Path(self.path).with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
            json.dump(new, f)
        os.replace(tmp, self.path)


TASK = """List the services that this text names, with their ports, in its order.
Text: "The web console answers on port 8080. The database behind it listens on 5432 and is not reachable from outside."
Reply with JSON: {"services": [{"name": "...", "port": 0}]}"""
TASK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["services"], "properties": {"services": {"type": "array", "maxItems": 5, "items": {
    "type": "object", "additionalProperties": False, "required": ["name", "port"], "properties": {"name": {"type": "string"}, "port": {"type": "integer"}}}}}}

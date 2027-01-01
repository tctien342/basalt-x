"""How far an alias's speed settings move the model from the whole model: the same given texts, token by token, once with every speed setting off and once
with the alias's, saved or as they stand in the form. The pack, the adapters and the knowledge packs are the same on both sides, so the figure is
the cost of the settings alone.

Two paths, for the 2-bit copies have two switches (PATHS): `reading`, the prompt read under the alias's `prompt_mode` and everything after it as the original does; `writing`,
the prompt read as the original does and the rest under `missed_q2`, `adaptive_k`, `expert_prior`, `quality_mode` and the list of experts; and `alias`, both together as it runs. What reading
changes stays in the conversation's state, so it is measured on the tokens that follow. A fixed list that also reads the prompt (`expert_reads` list) does so in `alias` only.

What is asked. One request of one token (`max_new` 1) for each scored token of a text: the text up to there goes on in the slot that holds it, and its last token runs as one
row of a decode window, as in a reply. The first request of a text brings the prompt and SKIP tokens of the answer, new to the slot and far under the 6,000 tokens that
`prompt_mode` performance is for; every later one has nothing left to read. That is what the figures stand on: a text read again in between would be read as the pass reads
prompts, the scored tokens with it, and no longer hold what the pass's writing did to it. So the texts go one after the other, never side by side: the read of one takes the
others' idle conversations out of the cards' memory, and these are kept nowhere else (three side by side on 2026-12-27: about 4 of 5 requests read their whole text again,
and a test took over 10 minutes). A path in which it happened all the same, for a request of the owner, gets no verdict (`reread`).

The passes over all texts: `scout` (original: names the 20 likeliest tokens of each place, and brings the texts' experts onto the cards), `original`, the paths that are not
the original, `again` (original). They stand between two originals because the noise grows with time; original against original is the noise, measured in the same run.

The quick test runs `alias` alone over the first QUICK scored tokens of every text, against the original as it was measured before (`references`: scout, original and again, kept by
engine, pack, adapters and texts; a whole test leaves them too, and without them the quick test measures them first). Its noise is that of then, and no pass has brought the texts'
experts onto the cards for it, so more of them may come from 2-bit copies than in a whole test. It tells a clear fault, not two close settings apart.

What is computed. KL(original || path) over the named tokens and all others as one. Joining tokens can only make it smaller, so it is a lower bound;
`covered` says how much of the original's probability the named tokens hold.

What keeps it honest and out of the way:
- The test is one session with a slot of its own and several texts, so what one pass has read is gone when the next one starts the same text; a first request that
  finds more of its text already read than the head all texts share (the chat template's) ends the test.
- The engine counts the 2-bit copies used while reading and while writing apart. A path whose switch is on and that used none, or that used the other switch's, or had other
  requests beside it, gets no verdict. `adaptive_k`, `expert_prior`, `quality_mode` and the lists have no count: the engine refuses a request whose setting it cannot follow, and that is all.
- The engine leaves the copies of a reply's writing out while it runs alone, as every text here does: the test asks for them all the same (`flags.Q2_ALONE_KEY`).
- `drafts` allows copies in drafted rows only and a request of one token has none: it is measured as `all`, which is more than it can do (`upper`).
- Calls of the server's own (serve/background.py): a request of the owner goes first. `_keep` 0: nothing enters the conversation cache. No notes, no request log.
  The rows count in the experts' use like those of any reply, and fade like them.

Texts: `<train path>/guards/*.held.jsonl` (tools/guards/make.py, SOURCES.md there): prompts of public sets written by people, answers of the served model itself with all
experts. Stdlib only."""
from __future__ import annotations

import collections
import contextlib
import hashlib
import json
import math
import os
import statistics
import threading
import time
from pathlib import Path

from serve import expert_modes
from serve.api.logprobs import KEEP_KEY, LPIDS_KEY, MAX_TOP, REQUEST_KEY, TURN_KEY
from serve.config import checked_sampling
from serve.engine.errors import EngineDied, EngineError
from serve.engine.flags import Q2_ALONE_KEY
from serve.frontend import openai_to_messages
from serve.train.manager import Conflict
from serve.train.runner import Cancelled
from serve.train.store import read_lines

PATH, WHAT = "/v1/alias-check", "Closeness test"
# the original: `quality_mode` quality leaves no expert out (the engine writes no row of that mode, kernels/route_mode.hpp)
ORIGINAL = {"quality_mode": "quality", "expert_mode": "full", "expert_reads": "full", "adaptive_k": 0, "expert_prior": "off", "missed_q2": "off", "prompt_mode": "quality", "layer_runs": None}
KINDS = {"vi": "vietnamese", "code": "code", "en": "knowledge"}         # kind of text -> its file
PATHS = ("reading", "writing", "alias")
COUNTED = {"writing": ("missed_q2", "off", "used"), "reading": ("prompt_mode", "quality", "read_used")}      # what a path's copies hang on, and the engine's count of them
LEAST = 6                       # texts, for a spread over them
PER_KIND, SKIP, SCORED = 4, 16, 20          # texts of a kind; tokens of the answer read before the first scored one; scored tokens a text (on 2026-12-27 a step took 0.03 to 0.05 s in the engine, a first request 0.6 s)
QUICK = 10                      # scored tokens a text in the quick test: the spread is between the texts, not within them
EXAMPLES, BEFORE = 6, 28        # places shown where the choice changed; tokens of the text before each
REFERENCES = 8                  # originals kept, the newest
MAX_PROMPT = 320                # tokens: longer prompts take the time and add no scored token
COUNTS = ("missed", "used", "read_missed", "read_used")
COUNT_S = 3.0                   # the engine's counters follow a request's end by up to half a second
# The verdict's line is a judgement, put between rules measured before (night/gpu/137-modes-kld-paired, 2026-12-24, 19 texts of 128 tokens, the same way of comparing; KLD above
# noise and points of "same likeliest token" lost to it): leaving out light experts by rank, by weight or by a small sum .003 to .005 and 1.5 to 1.8; the next stronger sum .011
# and 3.4; the first that were clearly too much .021 and 5.7; every missed expert left out .129 and 13. It has not been tried against tasks.
LARGE_KLD, LARGE_SAME = 0.015, 0.045
SURE = 2.0                      # standard errors of the paired difference that count as noise


def effective(svc, settings: dict) -> dict:
    """The speed settings a request under these would run with now, one value for each key of ORIGINAL; ValueError. An engine without 2-bit copies or modes has them off."""
    if not isinstance(settings, dict) or set(settings) - set(ORIGINAL):
        raise ValueError(f"settings: an object of {', '.join(ORIGINAL)}")
    checked_sampling(settings)
    out = {**ORIGINAL, "expert_reads": "list", **{k: v for k, v in settings.items() if v is not None}}
    out["quality_mode"] = svc.quality_mode(settings) or "quality"
    if out["expert_mode"] == "full" or expert_modes.auto(out["expert_mode"]) is not None:
        out["expert_reads"] = "full"            # says nothing there
    out = svc.for_engine(out, {})
    return {**out, "layer_runs": out.get("layer_runs")}


def paths_of(settings: dict) -> dict:
    """{path: its settings} for the paths that differ from the original; one that is all the alias does is not run twice (`alias` is left out)."""
    list_read = {} if settings["expert_mode"] == "full" else {"expert_reads": "full"}
    out = {"reading": {**ORIGINAL, "prompt_mode": settings["prompt_mode"]}, "writing": {**settings, "prompt_mode": "quality", **list_read}, "alias": settings}
    out = {k: v for k, v in out.items() if v != ORIGINAL}
    if any(out[k] == settings for k in ("reading", "writing") if k in out):
        del out["alias"]
    return out


def kl(p: dict[int, float], q: dict[int, float]) -> float:
    """KL(p || q) of log probabilities for the same tokens, all others as one."""
    rest = [max(1e-9, 1.0 - sum(math.exp(v) for v in x.values())) for x in (p, q)]
    return max(0.0, sum(math.exp(v) * (v - q[i]) for i, v in p.items()) + rest[0] * math.log(rest[0] / rest[1]))


def _mean(values: list[float]) -> dict:
    """{mean, se}: the standard error over the texts, null for fewer than two."""
    return {"mean": statistics.fmean(values), "se": statistics.stdev(values) / len(values) ** 0.5 if len(values) > 1 else None}


def compare(texts: list[dict], path: str) -> dict:
    """`texts`: [{kind, target: [id], original | again | <path>: [(likeliest id, {id: logprob})]}] -> the figures, over all and by kind.
    `nll`: how much worse (above 0) the path expects the given text; `worst`: the distance at the worst single token."""
    rows = []
    for t in texts:
        a, b, x = t["original"], t["again"], t[path]
        each = list(zip(t["target"], a, b, x))
        far = [(kl(o[1], s[1]) + kl(o2[1], s[1])) / 2 for _, o, o2, s in each]
        rows.append({
            "kind": t["kind"],
            "kld": statistics.fmean(far), "worst": max(far),
            "noise": statistics.fmean((kl(o[1], o2[1]) + kl(o2[1], o[1])) / 2 for _, o, o2, _ in each),
            "same": statistics.fmean(((o[0] == s[0]) + (o2[0] == s[0])) / 2 for _, o, o2, s in each),
            "noise_same": statistics.fmean(float(o[0] == o2[0]) for _, o, o2, _ in each),
            "nll": statistics.fmean((o[1][g] + o2[1][g]) / 2 - s[1][g] for g, o, o2, s in each),
            "noise_nll": statistics.fmean(o[1][g] - o2[1][g] for g, o, o2, _ in each),
            "covered": statistics.fmean(sum(math.exp(v) for v in o[1].values()) for _, o, _, _ in each),
        })

    def of(some: list[dict]) -> dict:
        return {"texts": len(some), **{k: _mean([r[k] for r in some]) for k in ("kld", "noise", "same", "noise_same", "nll", "noise_nll")},
                "above": _mean([r["kld"] - r["noise"] for r in some])}
    return {**of(rows), "covered": statistics.fmean(r["covered"] for r in rows), "worst": max(r["worst"] for r in rows), "tokens": sum(len(t["target"]) for t in texts),
            "kinds": {k: of(some) for k in KINDS if (some := [r for r in rows if r["kind"] == k])}}


def examples(texts: list[dict], path: str, decode, most: int = EXAMPLES) -> dict:
    """Places where `path` would go on with another token than the original, the furthest apart first: {changed: how many of `tokens` places, shown: [{kind, before: the text up
    to there, original | path: {text, p: how likely (null: not among the named tokens)}, kld, again: whether the original itself changed its choice between its two passes
    (null: not known yet)}]}."""
    found, tokens = [], 0
    for t in texts:
        for k, (o, s) in enumerate(zip(t["original"], t[path])):
            tokens += 1
            if o[0] != s[0]:
                found.append((kl(o[1], s[1]), t, k, o, s))
    found.sort(key=lambda f: -f[0])
    said = lambda pick, lp: {"text": decode([pick]), "p": math.exp(lp[pick]) if pick in lp else None}                     # noqa: E731
    return {"changed": len(found), "tokens": tokens, "shown": [
        {"kind": t["kind"], "before": decode(t["ids"][max(t["first"] - SKIP, t["first"] + k - BEFORE):t["first"] + k]), "original": said(*o), "path": said(*s), "kld": far,
         "again": t["again"][k][0] != o[0] if "again" in t else None} for far, t, k, o, s in found[:most]]}


def verdict(figures: dict) -> str:
    """noise | small | large | unclear (the spread reaches from noise to large)."""
    above, spread = figures["above"]["mean"], SURE * (figures["above"]["se"] or 0.0)
    if above > LARGE_KLD or figures["noise_same"]["mean"] - figures["same"]["mean"] > LARGE_SAME:
        return "large" if above > spread else "unclear"
    if above > spread:
        return "small"
    return "noise" if above + spread <= LARGE_KLD else "unclear"


def unproven(settings: dict, used: dict | None, shared: bool, reread: int = 0) -> str | None:
    """Why a pass is not known to show what its settings do: its texts did not stay in their slot, or the 2-bit copies are not known to have been at work, and only where they
    are allowed; None when it does."""
    if reread:
        return f"a text had to be read again before {reread} of its tokens, so the figures are not what the settings do"
    on = {path: settings[key] != off for path, (key, off, _) in COUNTED.items()}
    if not any(on.values()):
        return None
    if used is None:
        return "the engine sent no counts of its 2-bit copies"
    if shared:
        return "other requests ran at the same time, so the 2-bit copies that were counted may be theirs"
    for path, (_, _, count) in COUNTED.items():
        if on[path] and used[count] <= 0:
            return f"no 2-bit copy was used while {path}, so this is not what the setting does"
        if not on[path] and used[count] > 0:
            return f"2-bit copies were used while {path}, where they are off, so the two paths are not apart"
    return None


class AliasCheck:
    """One test at a time. `path`: the JSON file with the last result of each alias; `guards`: the folder of the texts."""

    def __init__(self, svc, path: str, guards: str, clock=time.time):
        self.svc, self.path, self.guards, self.clock = svc, Path(path), Path(guards), clock
        self.lock, self.job, self.failed = threading.Lock(), None, None
        self.kept = self.path.with_name(self.path.stem + "-originals.json")
        try:
            # (one without `reread` is of 2026-12-27, when most texts were read again before each token: its figures are not what the settings do)
            self.results = {name: r for name, r in json.loads(self.path.read_text()).items() if "reread" in r["paths"]["alias"]}
        except FileNotFoundError:
            self.results = {}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"[server] warning: closeness tests: the earlier results were not read: {exc}", flush=True)
            self.results = {}

    # -- what the routes call --
    def state(self) -> dict:
        with self.lock:
            job, failed, results = self.job, self.failed, dict(self.results)
        running = job and {"alias": job["alias"], "asked": job["asked"], "pass": job["pass"], "done": job["done"], "of": job["of"], "since": job["since"], "quick": job["quick"], "held": self.svc.background.busy(), "examples": job["examples"]}
        known = self.svc.variants()
        return {"available": True, "running": running or None, "failed": failed,
                "results": {name: {**r, "outdated": self._outdated(name, r)} for name, r in results.items() if name in known}}

    def start(self, alias, settings, quick=False) -> dict:
        """ValueError for what cannot be measured, Conflict while another one runs, EngineDied without an engine."""
        if not isinstance(alias, str) or alias not in self.svc.variants():
            raise ValueError(f"alias: no alias {alias!r} on this server; save it first")
        if type(quick) is not bool:
            raise ValueError("quick: true or false")
        if self.svc.variants()[alias].loop:
            raise ValueError("alias: the looped form cannot be tested, its plain one can")
        now = effective(self.svc, settings)
        if now == ORIGINAL:
            raise ValueError("settings: every speed setting is off, so the alias is the original")
        if not self.svc.loaded():
            raise EngineDied("the engine is not loaded; send a message first")
        if int(getattr(self.svc.engine, "batch", 0) or 0) < 2:
            raise ValueError("the test needs an engine with more than one slot, so that one stays free")
        job = {"alias": alias, "asked": {k: v for k, v in settings.items() if v is not None}, "settings": now, "quick": quick, "pass": "scout", "done": 0, "of": 0, "since": self.clock(),
               "stop": threading.Event(), "calls": [], "examples": None}
        with self.lock:
            if self.job is not None:
                raise Conflict(f"{self.job['alias']} is being tested")
            self.job, self.failed = job, None
        threading.Thread(target=self._work, args=(job,), name="closeness test", daemon=True).start()
        return self.state()

    def cancel(self) -> dict:
        with self.lock:
            job = self.job
        if job is not None:
            self._stop(job)
        return self.state()

    # -- the test --
    @staticmethod
    def _stop(job: dict) -> None:
        job["stop"].set()
        for mine in list(job["calls"]):
            mine.set()

    def _work(self, job: dict) -> None:
        failed = None
        try:
            result = self._measure(job)
            with self.lock:
                self.results[job["alias"]] = result
                new = self.path.with_suffix(".new")
                new.write_text(json.dumps(self.results, ensure_ascii=False))
                os.replace(new, self.path)
            print(f"[server] closeness test of {job['alias']}: {', '.join(f"{k} {r['verdict'] or 'no verdict'} {r['kld']['mean']:.4f}" for k, r in result['paths'].items())}, noise {result['paths']['alias']['noise']['mean']:.4f}, {result['seconds']:.0f} s", flush=True)
        except Cancelled:
            pass
        except Exception as exc:                            # noqa: BLE001 - told on the page
            failed = {"alias": job["alias"], "message": str(exc) or type(exc).__name__, "at": self.clock()}
            print(f"[server] warning: closeness test of {job['alias']}: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        finally:
            with self.lock:
                self.job, self.failed = None, failed

    def _measure(self, job: dict) -> dict:
        texts = self.texts()
        if len(texts) < LEAST:
            raise RuntimeError(f"the test needs {LEAST} texts, {self.guards} has {len(texts)} that fit")
        quick, key = job["quick"], self._original_key(job["alias"], texts)
        paths = {"alias": job["settings"]} if quick else paths_of(job["settings"])
        original = self._originals().get(key) if quick else None
        # (the paths stand between the two originals: one right after the other they agree to the last digit, and the noise reads 0)
        passes = paths if original else {"scout": ORIGINAL, "original": ORIGINAL, **paths, "again": ORIGINAL}
        whole = [name for name in passes if name not in paths]
        job["of"] = len(texts) * (SCORED * len(whole) + (QUICK if quick else SCORED) * len(paths))
        if original:
            for t, rows in zip(texts, original["texts"]):
                t.update(rows)
        began, proof = time.monotonic(), {}
        for name, settings in passes.items():
            job["pass"], job["examples"] = name, None
            if settings["missed_q2"] == "drafts":
                settings = {**settings, "missed_q2": "all"}
            before, since = self._copies() if name in paths else None, self.svc.background.clock()
            reread = self._pass(job, name, settings, texts, QUICK if quick and name in paths else SCORED)
            if name in paths:
                shared, after = self._others(job, since), self._copies()
                proof[name] = ({k: after[k] - before[k] for k in COUNTS} if before and after else None, shared, reread)
        at = self.clock()
        if original:
            at = original["at"]
        else:
            self._keep_original(key, texts, at)
        if quick:
            for t in texts:
                t["target"] = t["target"][:QUICK]
        done = {}
        for name, (used, shared, reread) in proof.items():
            figures, why = compare(texts, name), unproven(paths[name], used, shared, reread)
            done[name] = {**figures, "settings": paths[name], "copies": used, "reread": reread, "verdict": None if why else verdict(figures), "why": why, "examples": examples(texts, name, self.svc.tok.decode)}
        if "alias" not in done:                 # one path is all the alias does
            done["alias"] = next(r for name, r in done.items() if paths[name] == job["settings"])
        return {"paths": {k: done[k] for k in PATHS if k in done}, "asked": job["asked"], "settings": job["settings"], "stack": self._stack(job["alias"]), "at": self.clock(),
                "seconds": time.monotonic() - began, "upper": job["settings"]["missed_q2"] == "drafts", "quick": quick, "original_at": at}

    # -- the originals that quick tests stand on --
    def _original_key(self, alias: str, texts: list[dict]) -> str:
        """What the original's figures hang on: the engine's build, the pack, the adapters and knowledge packs, and the texts."""
        info = getattr(self.svc.engine, "info", None) or {}
        what = [info.get("commit"), info.get("kv"), *self._stack(alias)[:-1], [[t["first"], t["ids"]] for t in texts], SCORED]
        return hashlib.sha256(json.dumps(what).encode()).hexdigest()

    def _originals(self) -> dict:
        """{key: {at, texts: [{named, original, again}]}}, the oldest first; {} when there are none that can be read."""
        rows = lambda got: [(int(pick), {int(i): float(v) for i, v in lp.items()}) for pick, lp in got]                 # noqa: E731
        try:
            return {key: {"at": o["at"], "texts": [{"named": t["named"], "original": rows(t["original"]), "again": rows(t["again"])} for t in o["texts"]]} for key, o in json.loads(self.kept.read_text()).items()}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            print(f"[server] warning: closeness tests: the kept originals were not read: {exc}", flush=True)
            return {}

    def _keep_original(self, key: str, texts: list[dict], at: float) -> None:
        kept = self._originals()
        kept.pop(key, None)
        kept[key] = {"at": at, "texts": [{k: t[k] for k in ("named", "original", "again")} for t in texts]}
        new = self.kept.with_suffix(".new")
        new.write_text(json.dumps(dict(list(kept.items())[-REFERENCES:])))
        os.replace(new, self.kept)

    def _pass(self, job: dict, name: str, settings: dict, texts: list[dict], scored: int = SCORED) -> int:
        """Every text once under `settings`, one after the other; -> how many requests after a text's first had to read it again."""
        svc, mine, reread = self.svc, threading.Event(), 0
        svc.request_ctx.path, svc.request_ctx.model, svc.request_ctx.arrived = PATH, job["alias"], time.time()      # this thread's own
        job["calls"].append(mine)
        sampling = expert_modes.with_digest({**settings, "temperature": 0.0, TURN_KEY: 0, KEEP_KEY: 0, Q2_ALONE_KEY: True})
        with svc.background.call(mine, WHAT) as call:
            call.svc = svc
            for t in texts:
                rows = []
                for k in range(scored):
                    if job["stop"].is_set():
                        raise Cancelled
                    ask, ids = {REQUEST_KEY: MAX_TOP} if name == "scout" else {LPIDS_KEY: t["named"][k]}, t["ids"][:t["first"] + k]
                    pick, reused = self._row(job["alias"], ids, {**sampling, **ask}, mine, call)
                    if pick is None:
                        raise Cancelled if job["stop"].is_set() else RuntimeError("the engine was needed for another request; start the test again")
                    if k == 0 and reused > t["head"] and name != "scout":
                        raise RuntimeError(f"{reused} tokens of a text were already read by another pass, so the passes are not apart")
                    reread += k > 0 and reused < len(ids) - 1
                    rows.append((int(pick), dict(pick.lp[1])))
                    with self.lock:
                        job["done"] += 1
                if name == "scout":
                    t["named"] = [sorted({pick, *likely, given}) for (pick, likely), given in zip(rows, t["target"])]
                else:
                    t[name] = rows
                    if name in PATHS:
                        job["examples"] = examples([x for x in texts if name in x], name, self.svc.tok.decode)
        return reread

    def _row(self, alias: str, ids: list[int], sampling: dict, mine: threading.Event, call) -> tuple:
        """(the likeliest next token with its log probabilities, how many of `ids` the slot held); (None, 0) when it was dropped. In the engine's books it is a running
        request while it runs, as a decision is (Service.decide), and nothing after."""
        svc = self.svc
        for _ in svc._vram_gate(mine):
            pass
        st = {"busy": True, "phase": "reading the prompt", "prompt_tokens": len(ids), "generated": 0, "started": time.time(), "first_token": None, "tool": None, "tail": "", "max_tokens": 1,
              "slot": None, "reused": None, "thread": threading.get_ident(), "api": "closeness", "model": alias, "background": WHAT}
        more = {"background": call} if call.holdable() else {}
        with contextlib.ExitStack() as turn:
            with svc.fifo:
                svc.ensure_loaded()
            adapter = turn.enter_context(svc.adapter_seats(sampling))
            with svc.status_lock:
                svc.live_reqs[id(st)] = (st, collections.deque(maxlen=1))
                svc.last_request_at = time.time()
            pick = None
            try:
                gen = svc.lora_room.generate(lambda: svc.engine.generate(ids, 1, sampling, mine, session="closeness", pin_session=True, **more, **adapter), mine)
                with contextlib.closing(gen):
                    for t in gen:
                        if t is not None and pick is None:
                            pick = t
            finally:
                with svc.status_lock:
                    svc.live_reqs.pop(id(st), None)
                    svc.last_request_at = time.time()
        if pick is None or mine.is_set():
            return None, 0
        if getattr(pick, "lp", None) is None:
            raise EngineError("the engine sent no log probabilities (it does not take lpids)")
        return pick, int((svc.engine.last or {}).get("reused") or 0)

    # -- what it stands on --
    def texts(self) -> list[dict]:
        """The same PER_KIND texts of each kind every time, spread over the file: {kind, ids, first: where the first scored token stands, target}."""
        self.svc.request_ctx.template_now = self.svc.template       # the same texts for every alias
        out = []
        for kind, name in KINDS.items():
            fit = []
            for row in read_lines(self.guards / f"{name}.held.jsonl"):
                *asked, answer = row["messages"]
                thought = answer.get("reasoning_content")
                if answer["role"] != "assistant" or not (thought or answer.get("content")) or (thought and kind == "vi"):
                    continue                    # the thoughts of the Vietnamese rows are in English
                messages, _, kwargs = openai_to_messages({"messages": asked, "chat_template_kwargs": {"reasoning_effort": "medium" if thought else "off"}})
                prompt, said = self.svc.encode_prompt(messages, None, kwargs), self.svc.tok.encode(thought or answer["content"])
                if len(prompt) <= MAX_PROMPT and len(said) >= SKIP + SCORED:
                    first = len(prompt) + SKIP
                    ids = [*prompt, *said[:SKIP + SCORED]]
                    fit.append({"kind": kind, "ids": ids, "first": first, "target": ids[first:]})
            out += [fit[i * len(fit) // PER_KIND] for i in range(PER_KIND)] if len(fit) >= PER_KIND else fit
        for t in out:               # the most it has in common with the start of another text
            t["head"] = max((len(os.path.commonprefix([t["ids"], o["ids"]])) for o in out if o is not t), default=0)
        return out

    def _copies(self) -> dict | None:
        """The engine's counts of its 2-bit copies, once they stand still."""
        console = getattr(self.svc.engine, "console", None)
        if console is None:
            return None
        until, said = time.monotonic() + COUNT_S, None
        while time.monotonic() < until:
            now = console.expert_copies()
            if now is None:
                return None
            if said is not None and all(now[k] == said[k] for k in COUNTS):
                break
            said = now
            time.sleep(0.6)
        return now

    def _others(self, job: dict, since: float) -> bool:
        """Whether a request that is not the test's ran after `since` (the background's clock)."""
        hub = self.svc.background
        return hub.owners > 0 or hub.ended >= since or any(c.cancel not in job["calls"] for c in list(hub.calls.values()))

    def _stack(self, alias: str) -> list:
        """What the alias is made of beside the settings, and what else the figures hang on."""
        plan = getattr(self.svc, "lora_plan", None)
        a = plan.aliases.get(alias) if plan is not None else None
        return [os.path.basename(str(getattr(self.svc.engine, "model_path", ""))), sorted(a.adapters) if a else [], [list(w) for w in a.weights] if a else [], a.packs if a else "",
                self.svc.engine_settings.stored.get("q2-score")]

    def _outdated(self, alias: str, result: dict) -> bool:
        """Its adapters, packs or the engine's own settings are no longer those it was measured with. Whether the form's settings still are, the page sees."""
        try:
            return self._stack(alias) != result["stack"] or effective(self.svc, result["asked"]) != result["settings"]
        except ValueError:
            return True                 # its list of experts is gone

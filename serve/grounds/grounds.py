"""The owner's own backgrounds for the shared picture of a comparison: small programs that draw on a canvas, written, changed and mended by a model as background work, one at a time. It
stands still for requests, is limited and paused as the comparisons are (serve/compare/center.py). The contract of the API: README.md. Stdlib only."""
from __future__ import annotations

import re
import secrets
import threading
import time
from pathlib import Path

from serve.compare import check as checks
from serve.compare import patch as patches
from serve.compare.ask import Refused, Trouble, stream
from serve.grounds.check import code_of, fault
from serve.train.manager import Conflict
from serve.train.store import Invalid

GUIDE = Path(__file__).parent / "guide.md"
TRIES, TRIES_MOST = 5, 10                           # mendings for one wish, until the owner sets another number
BROKEN = {"script", "time", "none"}                 # faults of a version that does not draw at all
ATTEMPTS, AGAIN_S = 3, 5.0                          # an engine that fails to answer
LOOK_S = 0.5                                        # how often what must wait is looked at
MOST, PROMPT_MAX, NAME_MAX, CODE_MAX = 100, 4000, 60, 200_000
FAULTS_MAX, FAULT_MAX = 10, 300
BUSY, OWN = ("waiting", "writing", "checking", "mending"), ("hand", "back")
TOOLS = ("skills",)                                 # of the alias's: what it knows may be read; notes, knowledge, the web, folders and scripts stay off
KINDS = re.compile(r"[a-z]{1,20}")
WHOLE = "Answer with the whole code in one code block."
BEFORE = "Earlier tries had these faults, keep clear of them too:\n{}\n\n"
CHANGE = "Change the picture: {}\n\nChange only what this needs. {}"


class Run:
    def __init__(self, ident: str):
        self.id, self.cancel, self.call, self.alias, self.text, self.thought = ident, threading.Event(), None, "", "", 0


def _words(value, field: str, most: int, needed: bool = True) -> str:
    if not isinstance(value, str) or len(value) > most or needed and not value.strip():
        raise Invalid({field: f"a text of 1 to {most:,} characters"})
    return value.strip()


def _tries(asked: dict) -> int | None:
    n = asked.get("tries")
    if n is not None and (type(n) is not int or not 0 <= n <= TRIES_MOST):
        raise Invalid({"tries": f"a whole number from 0 to {TRIES_MOST}"})
    return n


def _marks(v: dict) -> set[tuple]:
    """Its faults, the same for the same fault at another place or with other figures."""
    return {(f["kind"], re.sub(r"\d+", "", f["text"])) for f in v["faults"]}


def _only(asked: dict, *names: str) -> None:
    if wrong := set(asked) - {*names}:
        raise Invalid({sorted(wrong)[0]: "there is no such field"})


class Grounds:
    """`check`: grounds.check.Check. `job`: who writes them (serve/helper.py), for a ground that names nobody. A ground is a dict as the store keeps it; `task` is what the model is to do: {"kind": "write" | "change" | "mend", "by": "patch" | "file", "on": the version
    it begins from or None, "since", "failed": how often the engine did not answer, "not_before"}. `begun`: the versions behind that number belong to the last wish."""

    def __init__(self, store, center, check, job, clock=time.time):
        self.store, self.center, self.check, self.job, self.clock = store, center, check, job, clock
        self.cv, self.places = threading.Condition(threading.RLock()), threading.Semaphore(1)
        self.all = {g["id"]: g for g in store.all()}
        self.run, self.closing, self.threads = None, False, []
        self.seq, self.told = int(time.time()), None    # rises over a restart too
        for g in self.all.values():
            if g["state"] == "writing":
                g["state"] = "waiting"
        center.followers.append(self.follow)

    def start(self) -> None:
        self.threads = [threading.Thread(target=self._work, args=x, daemon=True, name="grounds") for x in ((self._to_write, self._write), (self._to_check, self._look))]
        for t in self.threads:
            t.start()

    def close(self) -> None:
        """What was being written is asked anew after the start."""
        with self.cv:
            self.closing = True
            self._halt()
            self.cv.notify_all()
        for t in self.threads:
            t.join(5)

    def follow(self) -> None:
        """The setting of the comparisons has changed, or they are paused or go on."""
        with self.cv:
            if (run := self.run) is not None and (call := run.call) is not None:
                call.share = self.center.setting["when_busy"] == "share"
                call.pause(self.center.paused)
            self.cv.notify_all()

    # -- the caller holds cv --
    def _one(self, ident: str) -> dict:
        if ident not in self.all:
            raise KeyError("no such background")
        return self.all[ident]

    def _free(self, ident: str) -> dict:
        g = self._one(ident)
        if g["state"] in BUSY:
            raise Conflict("it is being written: stop it first")
        return g

    def _save(self, g: dict, codes: dict[int, str] | None = None) -> None:
        g["changed"] = self.clock()
        self.store.save(g, codes or {})
        self.cv.notify_all()

    def _halt(self) -> None:
        """Its thread finds that it is not wanted any more and writes nothing."""
        if (run := self.run) is not None:
            self.run = None
            run.cancel.set()
            if run.call is not None:
                run.call.drop()

    @staticmethod
    def _current(g: dict) -> dict | None:
        """The newest version, but not one of the model with faults or not yet looked at while there is another."""
        last = g["versions"][-1] if g["versions"] else None
        good = [v for v in g["versions"] if v["by"] in OWN or v["sound"] is not False and not (v is last and g["state"] == "checking")]
        return good[-1] if good else _best(g["versions"]) if last else None

    def _most(self, g: dict) -> int:
        return self.store.setting("tries", TRIES) if g.get("tries") is None else g["tries"]

    def _setting(self) -> dict:
        writer, missing = self._writer()
        return {"alias": self.job.choice(), "writer": writer, "gone": missing is not None, "tries": self.store.setting("tries", TRIES)}

    def _why(self, g: dict) -> str | None:
        if g["state"] not in ("waiting", "writing", "mending"):
            return g["why"]
        run = self.run
        if run is None or run.id != g["id"]:
            return "hand" if self.center.paused else "engine" if self.center.closed() else "queue" if run is not None or self.center.measures() else None
        call = run.call
        return None if call is None else call.stands or ("limit" if call.rests else None)

    def _writer(self, g: dict | None = None) -> tuple[str, str | None]:
        """(the alias that writes it now, the one that should but is not served any more)"""
        own = g and g["alias"]
        if own and self.center.served(own) is None:
            return own, None
        wanted, got = own or self.job.choice(), self.job.alias()
        return got, wanted if wanted and wanted != got else None

    def _row(self, g: dict) -> dict:
        run, now = self.run if self.run is not None and self.run.id == g["id"] else None, self._current(g)
        writer, missing = self._writer(g)
        return {**{k: g[k] for k in ("id", "name", "prompt", "alias", "state", "error", "wish", "mended", "at", "changed")}, "why": self._why(g), "writer": writer, "missing": missing, "tries": self._most(g), "written": len(run.text) if run else 0,
                "thought": run.thought if run else 0, "version": now and now["number"], "look": now is not None and now["by"] == "model" and not now["seen"] and g["state"] not in BUSY}

    def _add(self, g: dict, by: str, asked: str, code: str, **more) -> dict:
        v = {"number": len(g["versions"]) + 1, "by": by, "alias": None, "asked": asked, "at": self.clock(), "sound": None, "faults": [], "seen": by == "back", **more}
        g["versions"].append(v)
        self._save(g, {v["number"]: code})
        return v

    def _task(self, g: dict, kind: str, by: str, on: int | None) -> None:
        g.update(state="mending" if kind == "mend" else "waiting", why=None, error=None, task={"kind": kind, "by": by, "on": on, "since": self.clock(), "failed": 0, "not_before": 0.0})

    # -- what is asked --
    def list(self) -> dict:
        with self.cv:
            rows = sorted(map(self._row, self.all.values()), key=lambda r: -r["at"])
            shown = {"grounds": rows, "setting": self._setting()}
            if shown != self.told:
                self.told, self.seq = shown, self.seq + 1
            return {**shown, "seq": self.seq}

    def set(self, asked: dict) -> dict:
        _only(asked, "alias", "tries")
        tries = _tries(asked)
        if not asked or "tries" in asked and tries is None:
            raise Invalid({"tries": "alias or tries"})
        if "alias" in asked:
            if asked["alias"] is not None:
                self._served(asked["alias"])
            self.job.choose(asked["alias"])
        with self.cv:
            if tries is not None:
                self.store.set("tries", tries)
            return self._setting()

    def get(self, ident: str) -> dict:
        with self.cv:
            g = self._one(ident)
            row = self._row(g)
            return {**row, "code": self.store.code(ident, row["version"]) if row["version"] else None, "text": self.run.text if self.run is not None and self.run.id == ident else "", "versions": [dict(v) for v in g["versions"]]}

    def version(self, ident: str, n: int) -> dict:
        with self.cv:
            v = next((v for v in self._one(ident)["versions"] if v["number"] == n), None)
            if v is None:
                raise KeyError("no such version")
            return {**v, "code": self.store.code(ident, n)}

    def add(self, asked: dict) -> dict:
        _only(asked, "prompt", "alias", "name", "tries")
        prompt, alias, name = _words(asked.get("prompt"), "prompt", PROMPT_MAX), asked.get("alias"), asked.get("name")
        name = None if name is None else _words(name, "name", NAME_MAX)
        self._served(alias)
        with self.cv:
            if len(self.all) >= MOST:
                raise Conflict(f"there are {MOST} backgrounds already: delete one first")
            g = {"id": secrets.token_hex(6), "name": name or _short(prompt), "named": name is not None, "prompt": prompt, "alias": alias, "tries": _tries(asked), "wish": prompt, "mended": 0, "begun": 0, "at": self.clock(), "versions": []}
            self._task(g, "write", "file", None)
            self.all[g["id"]] = g
            self._save(g)
            return self.get(g["id"])

    def _served(self, alias) -> None:
        if alias is not None and (why := self.center.served(alias) if isinstance(alias, str) else "a name or null"):
            raise Invalid({"alias": why})

    def change(self, ident: str, asked: dict) -> dict:
        _only(asked, "prompt", "code")
        wish, code = _words(asked.get("prompt"), "prompt", PROMPT_MAX), asked.get("code")
        with self.cv:
            g = self._free(ident)
            if code is not None:
                self._by_hand(g, code)
            now = self._current(g)
            g.update(wish=wish, mended=0, begun=len(g["versions"]), **({} if now else {"prompt": wish}))
            self._task(g, *(("change", "patch", now["number"]) if now else ("write", "file", None)))
            self._save(g)
            return self.get(ident)

    def _by_hand(self, g: dict, code) -> bool:
        """A version of its own when it is not what the current one has."""
        if not isinstance(code, str) or not code.strip() or len(code) > CODE_MAX:
            raise Invalid({"code": f"a text of 1 to {CODE_MAX:,} characters"})
        now = self._current(g)
        if now is not None and self.store.code(g["id"], now["number"]) == code:
            return False
        self._add(g, "hand", "", code)
        return True

    def save(self, ident: str, asked: dict) -> dict:
        _only(asked, "code", "name", "alias", "tries")
        if not asked:
            raise Invalid({"code": "code, name, alias or tries"})
        tries = _tries(asked)
        self._served(asked.get("alias"))
        name = _words(asked["name"], "name", NAME_MAX) if "name" in asked else None
        with self.cv:
            g = self._free(ident) if "code" in asked else self._one(ident)
            if "code" in asked and self._by_hand(g, asked["code"]):
                g.update(state="checking", why=None, error=None)
            if name is not None:
                g.update(name=name, named=True)
            if "alias" in asked:
                g["alias"] = asked["alias"]
            if "tries" in asked:
                g["tries"] = tries
            self._save(g)
            return self.get(ident)

    def mend(self, ident: str, asked: dict) -> dict:
        """Go on mending, or with what the engine did not answer."""
        _only(asked, "tries")
        tries = _tries(asked)
        with self.cv:
            g = self._free(ident)
            now, over = self._current(g), g["state"] in ("failed", "stopped")
            mine = [v for v in g["versions"][g.get("begun", 0):] if v["by"] == "model"] if over else []
            if over and mine and mine[-1]["sound"] is None:
                g.update(state="checking", why=None, error=None)
            elif over and not mine:
                self._task(g, *(g["task"][k] for k in ("kind", "by", "on")))
            elif over and all(v["faults"] for v in mine) or now is not None and now["faults"]:
                if not mine:
                    g["begun"] = now["number"] - 1
                self._mending(g)
            else:
                raise Conflict("there is nothing to mend")
            g.update(mended=int(g["state"] == "mending"), **({} if tries is None else {"tries": tries}))
            self._save(g)
            return self.get(ident)

    def back(self, ident: str, asked: dict) -> dict:
        _only(asked, "version")
        with self.cv:
            g = self._free(ident)
            was = next((v for v in g["versions"] if v["number"] == asked.get("version")), None)
            if was is None:
                raise Invalid({"version": "the number of a version"})
            self._add(g, "back", f"Version {was['number']}", self.store.code(ident, was["number"]), sound=was["sound"], faults=was["faults"])
            g.update(state="done", why=None, error=None)
            self._save(g)
            return self.get(ident)

    def seen(self, ident: str, asked: dict) -> dict:
        """What the page saw in the pixels of the current version."""
        _only(asked, "version", "faults")
        rows = asked.get("faults")
        good = isinstance(rows, list) and all(isinstance(f, dict) and isinstance(f.get("text"), str) and f["text"].strip() and KINDS.fullmatch(str(f.get("kind"))) and type(f.get("line", 1)) in (int, type(None)) for f in rows)
        if not good:
            raise Invalid({"faults": "a list of {kind, text}"})
        with self.cv:
            g = self._one(ident)
            now = self._current(g)
            if now is None or now["number"] != asked.get("version") or g["state"] in BUSY or now["seen"]:
                return self.get(ident)
            now["seen"] = True
            if rows:
                now.update(sound=False, faults=[*now["faults"], *(fault(f["kind"], " ".join(f["text"].split())[:FAULT_MAX], f.get("line")) for f in rows)][:FAULTS_MAX])
                if now["by"] == "model" and g["state"] == "done":
                    self._faulty(g)
            self._save(g)
            return self.get(ident)

    def stop(self, ident: str) -> dict:
        with self.cv:
            g = self._one(ident)
            if g["state"] not in BUSY:
                raise Conflict("it is over")
            if self.run is not None and self.run.id == ident:
                self._halt()
            g.update(state="stopped", why=None, error=None)
            self._save(g)
            return self.get(ident)

    def delete(self, ident: str) -> dict:
        with self.cv:
            self._one(ident)
            if self.run is not None and self.run.id == ident:
                self._halt()
            del self.all[ident]
            self.store.delete(ident)
            self.cv.notify_all()
            return {"id": ident, "deleted": True}

    # -- the work: one thread asks the model, another looks at what was written --
    def _work(self, pick, do) -> None:
        while True:
            with self.cv:
                while not self.closing and (g := pick()) is None:
                    self.cv.wait(LOOK_S if any(g["state"] in BUSY for g in self.all.values()) else None)
                if self.closing:
                    return
                if do == self._write:
                    self.run = Run(g["id"])
            try:
                do(g)
            except Exception as exc:        # noqa: BLE001 - a full disk: said, and tried again
                print(f"[server] warning: backgrounds: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                time.sleep(LOOK_S)

    def _to_write(self) -> dict | None:
        if self.center.paused or self.center.closed() or self.center.measures():
            return None
        due = [g for g in self.all.values() if g["state"] in ("waiting", "mending") and g["task"]["not_before"] <= self.clock()]
        return min(due, key=lambda g: (g["state"] == "waiting", g["task"]["since"]), default=None)      # one that is mended goes first

    def _to_check(self) -> dict | None:
        return next((g for g in self.all.values() if g["state"] == "checking"), None)

    def _write(self, g: dict) -> None:
        run = self.run
        fail = finish = None
        if run is None:
            return
        try:
            finish = self._ask(g, run)
        except Refused as exc:
            fail = str(exc)
        except Exception as exc:            # noqa: BLE001 - Trouble, a connection that broke: tried again a few times; not counted when the background hub dropped it
            with self.cv:
                if self.run is run and not self.closing:
                    task = g["task"]
                    task["failed"] += not run.cancel.is_set() and not self.center.closed()
                    task["not_before"] = self.clock() + AGAIN_S
                    if task["failed"] >= ATTEMPTS:
                        fail = f"The engine did not answer: {str(exc) or type(exc).__name__}"[:500]
        with self.cv:
            if self.run is not run:
                return
            self.run = None
            if fail is not None:
                g.update(state="failed", why="engine", error=fail)
            elif finish is not None:
                self._keep(g, run.text, finish, run.alias)
            elif g["state"] == "writing":
                g["state"] = "waiting"
            self._save(g)

    def _messages(self, g: dict) -> list[dict]:
        task = g["task"]
        messages = [{"role": "system", "content": GUIDE.read_text()}, {"role": "user", "content": g["prompt"]}]
        if task["on"] is None:
            return messages
        code, on = self.store.code(g["id"], task["on"]), next(v for v in g["versions"] if v["number"] == task["on"])
        if task["kind"] == "change":
            ask = CHANGE.format(g["wish"], patches.FORM if task["by"] == "patch" else WHOLE)
        else:
            if g["wish"] != g["prompt"]:
                messages[-1]["content"] += f"\n\nChanged since: {g['wish']}"
            lines = code.split("\n")
            ask = checks.mending({"errors": [{**f, "source": lines[f["line"] - 1].strip()[:200] if f["line"] and f["line"] <= len(lines) else "", "line": f["line"] if f["line"] and f["line"] <= len(lines) else None} for f in on["faults"]]},
                                 patches.HOW if task["by"] == "patch" else self._before(g, on) + WHOLE)
        return [*messages, {"role": "assistant", "content": checks.fenced(code, "js")}, {"role": "user", "content": ask}]

    @staticmethod
    def _before(g: dict, on: dict) -> str:
        """The faults of this wish's other versions, each once, for a mending that begins anew."""
        seen, rows = _marks(on), []
        for v in reversed(g["versions"][g.get("begun", 0):]):
            for f in v["faults"]:
                if (mark := next(iter(_marks({"faults": [f]})))) not in seen:
                    seen.add(mark)
                    rows.append(f"- {f['text']}")
        return BEFORE.format("\n".join(rows[:FAULTS_MAX])) if rows else ""

    def _ask(self, g: dict, run: Run) -> str:
        """The finish of the answer; its text is in `run`."""
        center = self.center
        def add(thinking: str, text: str) -> None:
            with self.cv:
                if self.run is not run or run.cancel.is_set():
                    raise Trouble("dropped")
                run.thought += len(thinking)
                run.text += text
        with center.svc.background.call(run.cancel, "Background picture", self.places) as call:
            with self.cv:
                if self.run is not run:
                    raise Trouble("dropped")
                run.call, call.share, call.by_hand, call.tools = call, center.setting["when_busy"] == "share", center.paused, TOOLS
                run.alias = self._writer(g)[0]
                self.job.ran(run.alias)
                if g["state"] == "waiting":
                    g["state"] = "writing"
                # nothing of ours beside the messages: thinking, sampling, templates, adapters and experts are the alias's
                body = {"model": run.alias, "messages": self._messages(g), "stream": True, "stream_options": {"include_usage": True}}
            return stream(center.host, center.port, center.key(), body, call.id, run.cancel, add)[0]

    def _keep(self, g: dict, answer: str, finish: str, alias: str) -> None:
        """An answer of `alias` that is whole: a new version, to be looked at. The caller holds cv and saves."""
        task = g["task"]
        code, wrong = code_of(answer, finish)
        if task["by"] == "patch" and (patches.blocks(answer) != [] or code is None):
            got = patches.patched(self.store.code(g["id"], task["on"]), answer) if finish == "stop" else None
            if got is None or got[2]:           # a part of it does not fit: the whole code, for the same wish
                task["by"] = "file"
                g["state"] = "mending" if task["kind"] == "mend" else "waiting"
                return
            code = got[0]
        if code is None or len(code) > CODE_MAX:
            return self._again(g, wrong or fault("cut", "The code is too long"))
        first = not g["versions"]
        if first and not g["named"] and (m := re.match(r"\s*//[ \t]*(\S.{0,59}?)[ \t]*\n", code)):
            g["name"] = m[1]
        g["state"] = "checking"
        self._add(g, "model", "Mending" if task["kind"] == "mend" else g["wish"], code, alias=alias, on=task["on"])

    def _again(self, g: dict, wrong: dict) -> None:
        """There is no code to mend: asked once more for the same, as long as there are mendings left."""
        if g["mended"] >= self._most(g):
            return self._fail(g, wrong)
        g["mended"] += 1
        g["state"], g["task"]["by"] = "mending", "file"

    def _faulty(self, g: dict) -> None:
        if g["mended"] >= self._most(g):
            return self._fail(g, _best(g["versions"][g.get("begun", 0):])["faults"][0])
        g["mended"] += 1
        self._mending(g)

    def _mending(self, g: dict) -> None:
        """From the best version of this wish. By a patch, but whole when one did not help: none twice for the same version, nor after one that left a fault as it was."""
        rows = g["versions"][g.get("begun", 0):]
        best, last = _best(rows), rows[-1]
        was = next((v for v in rows if v["number"] == last.get("on")), None)
        stuck = any(v.get("on") == best["number"] for v in rows) or was is not None and _marks(was) & _marks(last)
        self._task(g, "mend", "file" if stuck else "patch", best["number"])

    @staticmethod
    def _fail(g: dict, wrong: dict) -> None:
        g.update(state="failed", why="faulty", error=f"{f'Still faulty after {g['mended']} mending{'s' * (g['mended'] != 1)}' if g['mended'] else 'Faulty'}: {wrong['text']}")

    def _look(self, g: dict) -> None:
        with self.cv:
            if g["state"] != "checking":
                return
            v = g["versions"][-1]
            code = self.store.code(g["id"], v["number"])
        sound, faults = self.check(code)
        with self.cv:
            if self.closing or self.all.get(g["id"]) is not g or g["state"] != "checking" or g["versions"][-1] is not v:
                return
            v.update(sound=sound, faults=faults[:FAULTS_MAX])
            if sound is False and v["by"] == "model":
                self._faulty(g)
            else:
                g.update(state="done", why=None, error=None)
            self._save(g)


def _best(rows: list[dict]) -> dict:
    """Without faults, else one that draws, with the fewest of them; the newest of several."""
    return min(rows, key=lambda v: (v["sound"] is False, any(f["kind"] in BROKEN for f in v["faults"]), len(v["faults"]), -v["number"]))


def _short(prompt: str) -> str:
    """A name until the model gives one."""
    line = " ".join(prompt.split())
    return line if len(line) <= 40 else line[:40].rsplit(" ", 1)[0] + "…"

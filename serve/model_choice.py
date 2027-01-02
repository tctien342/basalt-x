"""One chosen model out of those in the config file (`server.model-choice`), and the change to another one.

Without the option several entries of `models` make a router that loads whichever model a request names (serve/router.py). With
it one entry is in use and the others are only offered on the Engine page: a request cannot change the model, and the server is
in every way the one-model server it is with that entry alone.

A change ends this process's work as a stop does and starts the program again in place (`exec`: the same process id, so a
service manager sees no stop) with the other entry. The steps: new requests get a 503 with Retry-After, the running ones end,
the server stops, the RAM copy of the experts that the old engine left behind (`resident-keep`) is removed, the program starts.
Until the new model has loaded once the change is a trial: a start that fails goes back to the model before, by itself, and
the page says why. A process that is killed during a trial goes back at its next start.

Two packs of one model (`beside`) are changed without that: the server goes on, with its page, streams, chats and notes, and only the engine's process
is another one. The other pack is checked while the present one still serves; then new requests wait in the router's queue, the running ones end, the engine
stops, the service takes the other pack's side (`packs`, serve/server.py put_pack) and loads it. One that does not load goes back the same way, and the
requests that waited are answered by the pack before. The state file says the same as in a change with a new start, so a server that ends in the middle goes back too.

An entry's own `name` is what the choice calls it, else its alias, else its file. Two entries may so have one alias: two packs of one model, which clients,
adapters and settings go on with under the same names, while the totals, the closeness tests and the benchmark's rows are each pack's own.

A model whose file is not on the disk can be chosen when its entry says where the file comes from (`source`): it is fetched first, while the present model
goes on serving (serve/model_fetch.py), and then the change begins.

The choice is kept in `<config>.model.json`: {"model": the name in use, "before": the one to go back to (a trial only),
"started": the trial's start was tried, "failed": {"model", "why", "at"}, "took": {name: seconds the last change to it without a new start kept requests waiting}}."""
from __future__ import annotations

import contextlib
import json
import os
import signal
import struct
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

from serve.engine.flags import flag_value
from serve.model_fetch import Fetch, size_text

# What a model's port lacks of what the console offers, by architecture, in the page's words; an architecture not named lacks nothing. ARCH/LAYERS
# is one model of an architecture (Agnes-3.1-Pro: what was made for Flash-Next's 48 layers and plain RoPE).
_NOT_PORTED = ("Changing LoRAs while it runs", "Knowledge packs", "Search by meaning in notes and knowledge", "Thinking templates",
               "Training", "Profile view", "Looped model", "Context milestones")
LACKS = {"mistral5": (*_NOT_PORTED, "Expert lists", "Quality modes", "2-bit copies of experts", "Fast restart", "Thinking off", "Video"),
         "museglimmer": (*_NOT_PORTED, "Thinking off"),
         "qwen4exp/56": ("Training", "Looped model", "Expert lists made for Flash-Next", "2-bit copies of experts", "Context sizes by a RoPE tick")}
ENGINE_FREE_S = 60.0    # for a call of the server's own to leave the engine before a change
START_TRIES = 2         # of a pack's load: a second one for VRAM that is still being released, not a third for the requests that wait
CURRENT = None          # this process's ModelChoice, for `run`


def name_of(settings) -> str:
    """What the choice calls an entry (serve.config.model_settings)."""
    a = settings[0]
    return a.entry_name or a.alias or Path(a.model).name


# what a pack writes of itself: two of one shape would read each other's in silence
OWN_FILES = ("--conversation-cache-dir", "--expert-profile-save")


def check(settings: list[tuple]) -> None:
    """What the entries of a choice must not share; ValueError."""
    names = [name_of(s) for s in settings]
    if twice := next((n for n in names if names.count(n) > 1), None):
        raise ValueError(f'{twice!r} names two models: give each entry its own "name"')
    for flag in OWN_FILES:
        seen = {}
        for s, name in zip(settings, names):
            path = flag_value([*s[2], *s[3]], flag)
            if path and seen.setdefault(os.path.abspath(path), (name, s[0].model))[1] != s[0].model:
                raise ValueError(f"{seen[os.path.abspath(path)][0]!r} and {name!r} have the same {flag[2:]}: give each its own")


def beside(a, b) -> bool:
    """Whether the server can change between two entries (parsed options) and go on: they are packs of one model, and all that is set for the
    server's own side of it is the same. The engine's own words may differ, but not how it is started: several cards as a pool are several engines."""
    own = ("model", "entry_name", "source", "about", "skipped", "lora_plan", "decisions")
    rest = [{k: v for k, v in vars(x).items() if k not in own} for x in (a, b)]
    return a.alias == b.alias and rest[0] == rest[1] and getattr(a, "gpu_mode", None) != "pool" and not getattr(a, "adapters", None) \
        and _decisions(a) == _decisions(b)


def _decisions(a):
    d = getattr(a, "decisions", None)
    return d and (d.default, {k: vars(arm) for k, arm in d.arms.items()}, d.max_slots, d.own_slot)


class ModelChoice:
    def __init__(self, config: str, settings: list[tuple]):
        """`settings`: serve.config.model_settings of every entry. Reads the kept choice; the first entry when there is none. ValueError when two are at odds."""
        check(settings)
        beside = str(Path(config).with_suffix(""))
        self.path = beside + ".model.json"
        self.entries = [{"name": name_of(s), "alias": s[0].alias or Path(s[0].model).name, "file": s[0].model, "source": s[0].source,
                         "about": getattr(s[0], "about", ""),
                         "keep": flag_value([*s[2], *s[3]], "--resident-keep"), "options": s[0], "args": [*s[2], *s[3]]} for s in settings]
        plans = [getattr(s[0].lora_plan, "aliases", None) or {} for s in settings]
        self.names = [{e["alias"], e["name"], Path(e["file"]).name, *plan} for e, plan in zip(self.entries, plans)]      # what a request may call each by
        self.fetch = Fetch(beside + ".fetch.json", {e["name"]: (e["file"], e["source"]) for e in self.entries}, self._fetched)
        self.lock = threading.Lock()
        self.router = None
        self.leaving = threading.Event()        # the server is to stop and start again with what is kept now
        self.to = None                          # the change under way: {"model", "since"}, and "phase" in one that goes on without a new start
        self.packs = None                       # (prepare, put) of such a change, once the model is registered (serve/server.py)
        self.why = ""
        self.took = {}
        self.state = self._read()
        if "before" in self.state:
            if self.state.get("started"):       # the last start was the trial's and said neither yes nor no
                trial = self.state["model"]
                self._back("the server ended while the model was starting")
                self._release(trial)
            else:
                self.state["started"] = True
                self._release(self.state["before"])     # a release that ships with a trial: the one before it left the other pack's in RAM
            self._save()
        self._use(self.state["model"])

    def _use(self, name: str) -> None:
        self.name, self.index = name, self._names().index(name)
        self.alias = self.entries[self.index]["alias"]
        self.plain = self.alias == self.entries[0]["alias"]     # the same model as the first entry: its settings files go on

    def _names(self) -> list[str]:
        return [e["name"] for e in self.entries]

    def _read(self) -> dict:
        state = {}
        try:
            state = json.loads(Path(self.path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as e:
            print(f"[server] warning: model: {self.path} is not readable ({e})", flush=True)
        names = self._names()
        if not isinstance(state, dict) or state.get("model") not in names:
            return {"model": names[0]}
        if state.get("before", names[0]) not in names:
            del state["before"]
        took = state.pop("took", None)
        self.took = {k: v for k, v in took.items() if k in names and isinstance(v, (int, float))} if isinstance(took, dict) else {}
        return state

    def _save(self) -> None:
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(self.path)), suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({**self.state, **({"took": self.took} if self.took else {})}, f, indent=2)
        os.replace(tmp, self.path)

    def _back(self, why: str) -> None:
        print(f"[server] error: {self.state['model']} did not start ({why}), going back to {self.state['before']}", flush=True)
        self.state = {"model": self.state["before"], "failed": {"model": self.state["model"], "why": why, "at": time.time()}}

    def _release(self, name: str) -> None:
        """Give back the RAM that the engine of `name` left its experts in, unless the model in use now reads the same ones."""
        old, new = (next(e for e in self.entries if e["name"] == n) for n in (name, self.state["model"]))
        if old["keep"] and (old["keep"], old["file"]) != (new["keep"], new["file"]):
            try:
                os.unlink(old["keep"])
                print(f"[server] the experts of {name} no longer stay in RAM", flush=True)
            except FileNotFoundError:
                pass

    def owner_of(self, name) -> str | None:
        """The entry whose model a request's `name` belongs to when that one is not in use; None for a name of the model in use or of nobody."""
        if not isinstance(name, str):
            return None
        name = name.removesuffix(":looped").removesuffix("-ucen").removesuffix("-512k")
        if name in self.names[self.index]:
            return None
        return next((e["name"] for e, names in zip(self.entries, self.names) if e["alias"] != self.alias and any(name == n or name == n.removesuffix("-ucen") for n in names)), None)

    @property
    def trial(self) -> bool:
        return "before" in self.state

    def pick(self, settings: list[tuple]) -> list[tuple]:
        """The chosen entry's settings, alone; in its aliases those of the other models that are active for it (serve/engine/lora_shared.py)."""
        a = settings[self.index][0]
        if getattr(a, "lora_registry", None) and (others := self._registries(a.lora_registry)):
            from serve.engine.lora_shared import add_to_plan
            add_to_plan(a.lora_plan, a.lora_registry, self.alias, {alias: e["options"].lora_registry for alias, e in others.items()})
        return [settings[self.index]]

    def _registries(self, own: str) -> dict[str, dict]:
        """{alias: entry} of the other models that have a registry of aliases, each registry once. `own`: the one in use."""
        out, seen = {}, {os.path.abspath(own)}
        for e in self.entries:
            path = getattr(e["options"], "lora_registry", None)
            if path and e["alias"] != self.alias and os.path.abspath(path) not in seen:
                seen.add(os.path.abspath(path))
                out[e["alias"]] = e
        return out

    def title(self, alias: str) -> str:
        """What people call the model: its entry's name, of several packs the words that their names begin with alike."""
        return " ".join(os.path.commonprefix([e["name"].split() for e in self.entries if e["alias"] == alias])) or alias

    def share(self, lib) -> None:
        """Give the library of the model in use those of the other models: their aliases can be edited, and be active here."""
        from serve.engine.lora_library import LoraLibrary
        others = {}
        for alias, e in self._registries(lib.path).items():
            other = others[alias] = LoraLibrary(e["options"].lora_registry, None, engine_args=e["args"], skills=lib.skills)
            other.model, other.title, other.away, other.system_tools = alias, self.title(alias), True, lib.system_tools
        lib.model, lib.title, lib.others = self.alias, self.title(self.alias), others

    def look(self, registry) -> bool:
        """About once a second: whether the server is to stop for a change. Ends the trial once the model has loaded."""
        slot = registry.slots[0]
        svc = slot.svc
        with self.lock:                         # `_wait` writes the next choice under it: not to be taken for this process's trial
            if self.leaving.is_set() or self.to or not self.trial:
                return self.leaving.is_set()
            if registry.fatal is not None or svc is not None and svc.boot_error is not None:
                self.why = slot.error or str(registry.fatal or svc.boot_error)
            elif svc is not None and svc.loaded() and not svc.loading:
                self.state = {"model": self.name}
                self._save()
                print(f"[server] {self.name} is the model in use now", flush=True)
        return False

    def get(self) -> dict:
        with self.lock:
            to, failed, trial = self.to, self.state.get("failed"), self.trial and not self.leaving.is_set()
        router = self.router
        phase = "stopping" if self.leaving.is_set() else (to or {}).get("phase", "waiting")
        return {"available": True, "model": self.name, "trial": trial, "failed": failed,
                "switching": {**to, "phase": phase, "requests": router.running if router else 0} if to else None,
                "fetch": self.fetch.get(), "models": [self._row(e) for e in self.entries]}

    def _row(self, entry: dict) -> dict:
        if "arch" not in entry:
            from serve.engine.modelfile import ModelFile
            try:
                meta = json.loads(ModelFile(entry["file"]).read("meta"))
                kv = meta.get("gguf_kv") or {}
                arch = kv.get("general.architecture")
                one = f"{arch}/{kv.get(f'{arch}.block_count')}"
                entry["arch"] = one if one in LACKS else arch
            except (OSError, ValueError, KeyError, struct.error):
                pass                            # not there, or not a model file: asked again next time
        try:
            size = os.path.getsize(entry["file"])
        except OSError:
            size = None
        source = entry["source"] if size is None else None
        return {"name": entry["name"], "alias": entry["alias"], "about": entry["about"], "waits": self._beside(entry["name"]), "took": self.took.get(entry["name"]), "file": Path(entry["file"]).name, "bytes": size,
                "lacks": list(LACKS.get(entry.get("arch") or (source or {}).get("arch"), ())),
                "source": {"repo": source["repo"], "bytes": source["bytes"], "missing": self.fetch.missing(entry["name"]), "free": max(0, self.fetch.free(entry["file"]))} if source else None}

    def _beside(self, name: str) -> bool:
        """Whether a change to `name` lets requests wait instead of refusing them."""
        entry = self.entries[self._names().index(name)]
        return self.packs is not None and entry is not self.entries[self.index] and beside(self.entries[self.index]["options"], entry["options"])

    def _fetched(self, name: str) -> None:
        """The file is there now: the change that it was fetched for, once the server can."""
        while True:
            status, got = self.begin(name)
            if status == 200:
                return
            if not (self.trial or self.router is None or self.router.starting()):
                print(f"[server] warning: {name} is on the disk but was not changed to: {got['error']['message']}", flush=True)
                return
            time.sleep(1.0)

    def discard(self) -> tuple[int, dict]:
        """The owner's cancel of a fetch, or the end of what one that failed left behind."""
        self.fetch.discard()
        return 200, self.get()

    def begin(self, name, fetch: bool = False) -> tuple[int, dict]:
        """The page's choice. The model in use, while a change still waits, takes that change back. `fetch`: a file that is not there may be fetched first."""
        def error(status, message):
            return status, {"error": {"type": "invalid_request_error", "message": message}}
        with self.lock:
            if name not in self._names():
                return error(404, "no such model in the config file")
            if self.leaving.is_set():
                return error(409, "the server is stopping for a change already")
            if self.to and self.to.get("phase") == "changing":
                return error(409, f"the server is changing to {self.to['model']} already")
            if name == self.name:
                self.to = None                  # `_wait` sees it
                self.state.pop("failed", None)
                self._save()
            elif self.to:
                return error(409, f"a change to {self.to['model']} is waiting already")
            elif self.router.changing:
                return error(409, "the last change is being taken back; try again in a moment")
            elif self.trial or self.router.starting():
                return error(409, "the model is still starting; try again when it is up")
            elif not os.path.isfile(next(e["file"] for e in self.entries if e["name"] == name)):
                if self.fetch.source(name) is None:
                    return error(409, f"the file of {name} is not there")
                if fetch is not True:
                    return error(409, f"the file of {name} is not on the disk: {size_text(self.fetch.missing(name))} are to be fetched first (\"fetch\": true)")
                if why := self.fetch.start(name):
                    return error(409, why)
            elif under := self.fetch.name:
                return error(409, f"{under} is being fetched and changed to then; cancel that first")
            else:
                self.to = {"model": name, "since": time.time()}
                threading.Thread(target=self._change_beside if self._beside(name) else self._wait, args=(self.to,), daemon=True, name="model-choice").start()
        return 200, self.get()

    def _change_beside(self, change: dict) -> None:
        """A change between two packs of one model, without a new start of the server."""
        router, done = self.router, True
        print(f"[server] changing to {change['model']}: it is checked, then new requests wait while the running ones end", flush=True)
        change["phase"] = "checking"
        try:
            done = self._steps(change, router.services[0])
        except (Exception, SystemExit) as e:                # nothing was touched: the pack in use serves on
            with self.lock:
                if self.to is change:
                    self._failed(change["model"], self.name, str(e) or type(e).__name__)
        finally:
            with self.lock:
                if done and self.to is change:
                    self.to = None
            if router.changing:
                router.let_go()
        if not done:
            change["phase"] = "waiting"
            self._wait(change)

    def _steps(self, change: dict, svc) -> bool:
        """False when it takes a new start of the server after all."""
        router, name = self.router, change["model"]
        registry = getattr(getattr(svc, "lora_library", None), "path", None)
        adapters = lambda: Path(registry).read_bytes() if registry else None        # noqa: E731
        while True:
            seen, packs = adapters(), {n: self.packs[0](n) for n in (self.name, name)}
            if None in packs.values():
                return False
            if not router.changing and (why := router.hold_back(svc)):
                raise RuntimeError(why)
            change["phase"] = "waiting"
            while self.to is change and not router.ended(0.5):
                pass
            if self.to is not change or adapters() == seen:
                break                                       # else an adapter was changed meanwhile, and the start lines name the old files
        with self.lock:
            if self.to is not change:
                print("[server] the pack stays as it is", flush=True)
                return True
            change["phase"] = "changing"
            self.state = {"model": name, "before": self.name, "started": True}
            self._save()
        self._exchange(svc, packs, name)
        return True

    def _exchange(self, svc, packs: dict, name: str) -> None:
        """The engine of the pack in use ends and that of `name` loads; when it does not, the one before comes back."""
        before, began = self.name, time.monotonic()
        why = self._run_pack(svc, packs[name], name)
        with self.lock:
            if self.router.stopping:                        # the owner stopped the server: no verdict, the trial goes on at the next start
                self.state.pop("started", None)
                return self._save()
            if why is None:
                self.state, self.took[name] = {"model": name}, round(time.monotonic() - began, 1)
                self._save()
                return print(f"[server] {name} is the model in use now, after {self.took[name]:.0f} s", flush=True)
            self._failed(name, before, why)
        if self.name != before and (again := self._run_pack(svc, packs[before], before)):
            print(f"[server] error: {before} did not come back either: {again}; the next request tries again", flush=True)

    def _failed(self, name: str, before: str, why: str) -> None:
        print(f"[server] error: {name} did not start ({why}), {before} stays the model in use", flush=True)
        self.state = {"model": before, "failed": {"model": name, "why": why, "at": time.time()}}
        with contextlib.suppress(OSError):
            self._save()

    def _run_pack(self, svc, pack, name: str) -> str | None:
        """End the engine, put `pack` in its place and load it; why it does not run, or None. The experts that the engine left in RAM go in between: those
        of two packs do not fit beside each other."""
        try:
            until = time.monotonic() + ENGINE_FREE_S
            while svc.unload() == "busy":                   # a call of the server's own that ends now
                if time.monotonic() > until:
                    return "the engine stayed busy"
                time.sleep(0.1)
            old = self.name
            self._use(name)
            if old != name:
                self._release(old)
            self.packs[1](pack)
            tries, svc.start_tries = getattr(svc, "start_tries", None), START_TRIES
            try:
                svc.load()
            finally:
                svc.start_tries = tries
            return None
        except Exception as e:
            return str(e) or type(e).__name__

    def _wait(self, change: dict) -> None:
        """Let the running requests end, take no new ones, then have the server stop."""
        router = self.router
        print(f"[server] changing the model to {change['model']} when the running requests have ended", flush=True)
        router.hold(f"the server is changing its model to {change['model']}; try again shortly")
        while True:
            idle = router.idle(0.5)
            with self.lock:
                if self.to is not change:
                    break
                if idle:
                    self.state = {"model": change["model"], "before": self.name}
                    try:
                        self._save()
                    except OSError as e:
                        self.state = {"model": self.name, "failed": {"model": change["model"], "why": f"the choice was not kept: {e}", "at": time.time()}}
                        self.to = None
                        break
                    self.leaving.set()
                    return
        router.hold(None)
        print("[server] the model stays as it is", flush=True)

    def after(self, code) -> bool:
        """After the server has stopped: whether the program is to start again, with the model kept in the state file."""
        if not self.leaving.is_set():
            if not self.trial:
                return False
            if not code:                        # a stop by the owner is no verdict: the trial goes on at the next start
                self.state.pop("started", None)
                self._save()
                return False
            self._back(self.why or "the start failed, see the log")
            self._save()
        self._release(self.name)
        # a service manager's TERM that came during the change: the owner wants the server down (main's handler ignores further ones)
        return signal.getsignal(signal.SIGTERM) is not signal.SIG_IGN


def of(a, settings: list[tuple]) -> ModelChoice | None:
    """This process's choice, None without the option."""
    global CURRENT
    CURRENT = ModelChoice(a.config, settings) if a.model_choice and a.config else None
    return CURRENT


def run(main) -> int:
    """`main`, then the program again in place when the model is to change or a trial failed."""
    try:
        code = main()
    except SystemExit as e:                     # a check before the server listens
        code = e.code
    except Exception:
        traceback.print_exc()
        code = 1
    if CURRENT is not None and CURRENT.after(code):
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, [sys.executable, *sys.orig_argv[1:]])
    return code

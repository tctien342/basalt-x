"""The LoRA library: the registry (one JSON file), the engine's adapter status, and the flows that change them.

The registry (`registry.json`, written by tools/lora_registry.py and by this module) is the one list of adapters and aliases.
`expand_registry()` turns it into the `adapters`/`aliases` a model entry declares (serve/config.py does that for the entry's
`"lora_registry"` key): the served set is the adapters with status live|testing and the aliases with status live (testing:
hidden). `LoraLibrary` joins it with the engine's `LORA` status and runs the operations the LoRA page and /v1/lora offer:

  check    each hf adapter's repo head (HF API) against its pinned revision -> update.available; never updates by itself
  update   fetch the new full SHA's data files to a new dir, audit, convert, `LORA ADD <id>.<rev8> <file>`, canary on a hidden alias,
           switch the alias table to the new bit, write the registry, `LORA RETIRE` the old one; any failure retires the new one,
           keeps the old and records the error
  add      the same flow for a new registry entry (status testing, a hidden alias until the owner promotes it in the registry)
  load / unload   `LORA LOAD|UNLOAD <engine name>`

One operation (update, add, check) runs at a time, on its own thread; `describe()` shows its progress. The registry is written
with a backup (`registry.json.<UTC>`) and an atomic rename. Engine commands go through `engine.lora_command(text, timeout)` (the
pump's one `LORA` reply line, serve/engine/process.py); the fetch, audit, GGUF conversion, HTTP and canary calls are parameters so the
flows run on a mock. Wire format (src/models/qwen4exp/serve/README.md, "The LoRA adapter pool"): `LORA` answers one line
`LORA {"adapters": [{name, bit, state loaded|unloaded|retiring, pinned, hidden, runnable, bytes, idle_s, loads, last_load_ms, wait_ms,
...}]}`; LOAD, UNLOAD, ADD and RETIRE answer `LORA OK ...` (ADD: `OK added <name> bit <n> bytes <n>`); an error is `ERR LORA: <why>`.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import shutil
import threading
import time
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

from serve.engine.lora import NAME, AdapterError, Adapter, converted, parse_plan

DEFAULT_REGISTRY = "/srv/qwen38-models/qwen4-loras/registry.json"
SERVED = ("live", "testing")                 # adapter statuses the engine runs
MAX_LORA = 29                                # the engine's adapter bits (bit 0 is ucen, 30 the RoPE profile)
CHECK_EVERY_S = 6 * 3600
CHECK_WAIT_S = 120.0                         # an update or add that arrives during a revision check waits this long for it to end
SHA40 = re.compile(r"[0-9a-f]{40}")
CANARY_PROMPT = "Write two short sentences about the sea, then count from one to five in words."
CANARY_TOKENS = 64
SKIP_AUTO = ("auto", "internal")


class Busy(RuntimeError):
    """Another operation is running."""


class Refused(ValueError):
    """The request cannot be done (unknown adapter, nothing to update, ...)."""


# ---- the registry file ----

def load_registry(path: str) -> dict:
    reg = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(reg, dict) or reg.get("version") != 1 or not isinstance(reg.get("adapters"), dict) \
            or not isinstance(reg.get("aliases"), dict):
        raise AdapterError(f"{path}: not a LoRA registry (version 1 with adapters and aliases)")
    return reg


def save_registry(path: str, reg: dict, now: datetime | None = None) -> str | None:
    """Write `reg` to `path` through a temp file and an atomic rename, after copying the file there to
    `path.<UTC stamp>` (its name is returned); the old file stays whole if anything fails."""
    p, backup = Path(path), None
    data = json.dumps(reg, indent=1, ensure_ascii=False) + "\n"
    if p.exists():
        stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
        backup, n = f"{path}.{stamp}", 1
        while os.path.exists(backup):
            backup, n = f"{path}.{stamp}.{n}", n + 1
        shutil.copy2(path, backup)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return backup


def engine_name(entry: dict, ident: str) -> str:
    """The name the engine knows an adapter by: its id, or `<id>.<rev8>` after an update."""
    return entry.get("engine_name") or ident


def expand_registry(reg: dict) -> tuple[dict, dict]:
    """The registry's served set as the (adapters, aliases) dicts `parse_plan` takes, in registry order. AdapterError for a
    live alias that names an adapter that is not served, or more adapters than the engine has bits."""
    names, adapters = {}, {}
    for ident, e in reg["adapters"].items():
        if e.get("status") not in SERVED:
            continue
        name = names[ident] = engine_name(e, ident)
        if e.get("kind") == "ucen":
            adapters[name] = {"kind": "ucen"}
        else:
            if not e.get("path"):
                raise AdapterError(f"registry adapter {ident}: no path")
            adapters[name] = {"kind": "lora", "path": e["path"], "strength": e.get("strength", 1.0)}
    if sum(a["kind"] == "lora" for a in adapters.values()) > MAX_LORA:
        raise AdapterError(f"registry: {MAX_LORA} lora adapters at most are served (the engine's adapter bits)")
    aliases = {}
    for name, al in reg["aliases"].items():
        status = al.get("status")
        if status not in SERVED:
            continue
        for ident in al.get("adapters", []):
            if ident not in names:
                raise AdapterError(f"registry alias {name}: adapter {ident!r} is not served (status "
                                   f"{reg['adapters'].get(ident, {}).get('status', 'unknown')})")
        listed = [names[i] for i in al.get("adapters", [])]
        hidden, defaults = bool(al.get("hidden")) or status == "testing", al.get("defaults") or {}
        aliases[name] = {"adapters": listed, **({"hidden": True} if hidden else {"looped": al.get("looped") is True}),   # (a listed alias: `:looped` only on opt-in)
                         **({"defaults": defaults} if defaults else {})}
    return adapters, aliases


def launch_words(reg: dict) -> list[str]:
    """The engine words a registry adds: lazy loading, the pinned adapters and the idle unload."""
    words = ["--lora-lazy"]
    for ident, e in reg["adapters"].items():
        if e.get("status") in SERVED and e.get("kind") == "lora" and e.get("load") == "pinned":
            words += ["--lora-pin", engine_name(e, ident)]
    idle = reg.get("idle_s")
    if isinstance(idle, int) and not isinstance(idle, bool) and idle > 0:
        words += ["--lora-idle-s", str(idle)]
    return words


def registry_auto_choices(registry=None) -> list[tuple[str, str]]:
    """(alias, about) for the auto router: status live and auto_eligible yes, never an auto or internal alias, never a hidden one.
    `registry`: a dict, a path, or None for the default file."""
    reg = registry if isinstance(registry, dict) else load_registry(registry or DEFAULT_REGISTRY)
    return [(n, a.get("about") or a.get("purpose") or "") for n, a in reg["aliases"].items()
            if a.get("status") == "live" and a.get("auto_eligible") == "yes" and not a.get("hidden")
            and a.get("routing_mode") not in SKIP_AUTO]


# ---- the engine's LORA status ----

def parse_status(lines: list[str]) -> dict[str, dict]:
    """The engine's `LORA` reply (one line, `LORA ` stripped: {"lazy", "idle_s", "graph_drops", "adapters": [{name, bit, state
    loaded|unloaded|retiring, pinned, hidden, runnable, bytes, idle_s, loads, last_load_ms, wait_ms, modules, devices, kinds}]};
    src/models/qwen4exp/serve/README.md, "The LoRA adapter pool") -> {name: {bit, state, pinned, hidden, runnable, bytes, mapped, devices,
    idle_s, loads, load_ms, wait_ms}}. `bytes` is the size of the adapter's tables (also when unloaded), `mapped` the VRAM it holds now: the
    sum of the `mapped` of `devices` ("dev:mapped/bytes,..."; None when the engine reports no devices). ValueError for any other shape."""
    text = " ".join(l.strip() for l in lines if l.strip())
    try:
        obj = json.loads(text)
        rows = obj["adapters"]
        if not isinstance(rows, list):
            raise TypeError
    except (ValueError, KeyError, TypeError):
        raise ValueError(f"the engine's LORA status is not {{\"adapters\": [...]}}: {text[:120]!r}") from None
    out = {}
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("name"), str) or not isinstance(r.get("bit"), int):
            raise ValueError(f"the engine's LORA status has an adapter without name and bit: {str(r)[:120]!r}")
        out[r["name"]] = {"bit": r["bit"], "state": str(r.get("state")), "pinned": bool(r.get("pinned")), "hidden": bool(r.get("hidden")),
                          "runnable": bool(r.get("runnable")), "bytes": r.get("bytes"), "devices": str(r.get("devices") or ""),
                          "mapped": mapped_bytes(r.get("devices")), "idle_s": r.get("idle_s"), "loads": r.get("loads"),
                          "load_ms": r.get("last_load_ms"), "wait_ms": r.get("wait_ms")}
    return out


def mapped_bytes(devices) -> int | None:
    """The VRAM an adapter holds now, from the status `devices` text "dev:mapped/bytes,..." (None without devices)."""
    found = re.findall(r"(\d+):(\d+)/(\d+)", devices) if isinstance(devices, str) else []
    return sum(int(m) for _, m, _ in found) if found else None


def info_lora(status: dict[str, dict]) -> str:
    """INFO `lora=` text from a status, as the engine prints it: one item per bit in bit order, `name:r` runs, `name:-` given but not
    run, `name:x` retiring, `_:x` a free bit."""
    by_bit = {v["bit"]: (k, v) for k, v in status.items()}
    items = []
    for bit in range(max(by_bit, default=-1) + 1):
        if bit not in by_bit:
            items.append("_:x")
        else:
            name, v = by_bit[bit]
            items.append(f"{name}:{'x' if v['state'] == 'retiring' else 'r' if v.get('runnable') else '-'}")
    return ",".join(items)


# ---- the canary ----

def judge_canary(base: str, text: str, allow_same: bool = False) -> str | None:
    """Why a canary answer is not acceptable (None: acceptable): empty, garbage characters, a repetition loop, or
    identical to the base model's answer to the same greedy prompt."""
    t = (text or "").strip()
    if not t:
        return "empty output"
    bad = sum(1 for c in t if not (c.isprintable() or c in "\n\t"))
    if "\ufffd" in t or bad > 0.05 * len(t):
        return "garbage characters in the output"
    words = t.split()
    grams = [" ".join(words[i:i + 4]) for i in range(len(words) - 3)]
    if len(words) >= 12 and (len(set(words)) < 0.25 * len(words) or (grams and max(grams.count(g) for g in set(grams)) >= 4)):
        return "repetition loop in the output"
    raw = t.encode("utf-8")
    if len(raw) >= 120 and len(zlib.compress(raw)) < 0.12 * len(raw):
        return "repetition loop in the output"
    if not allow_same and t == (base or "").strip():
        return "the output equals the base model's"
    return None


# ---- the library ----

def stamp() -> str:
    """A UTC stamp for dir names, unique per call in practice (microseconds)."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def hf_json(url: str, timeout: float = 15.0):
    """One GET of the public HF API; no credential and nothing about this server is sent."""
    req = urllib.request.Request(url, headers={"User-Agent": "basalt-lora-library"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def http_ask(host: str, port: int, key=lambda: None, timeout: float = 600.0):
    """The canary's `ask(model, prompt)`: one greedy, thinking-off chat completion to this server's own port; its text."""
    import http.client

    def ask(model: str, prompt: str) -> str:
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                           "max_tokens": CANARY_TOKENS, "reasoning_effort": "none"})
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {key()}"} if key() else {})}
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            conn.request("POST", "/v1/chat/completions", body, headers)
            reply = conn.getresponse()
            data = reply.read()
            if reply.status != 200:
                raise RuntimeError(f"{model}: HTTP {reply.status}: {data[:160].decode(errors='replace')}")
            return json.loads(data)["choices"][0]["message"].get("content") or ""
        finally:
            conn.close()
    return ask


class LoraLibrary:
    """`engine`: has `.info` and `.lora_command(text, timeout)`. `replan(plan, kv)` installs an alias table (service_core.replan_lora);
    `plan()`/`kv()` read the live ones. `ask(model, prompt)` answers a greedy chat completion for the canary. `geometry()` is the
    model's Geometry and `cache` the converted-file cache (as server.lora_words). `fetch(repo, sha, files, dest)`, `audit(dir)`
    and `gguf(file, dest_dir, geometry, rslora)` are serve.engine.lora_audit / lora_gguf (looked up when first needed); `pack()` is
    the model's lora_audit.Pack (the audit's norms), None without."""

    def __init__(self, path: str, engine=None, *, replan=None, plan=None, kv=None, ask=None, geometry=None, cache=None,
                 fetch=None, audit=None, gguf=None, pack=None, http=hf_json, convert=converted, clock=time.time, every_s=CHECK_EVERY_S, check_wait_s=CHECK_WAIT_S):
        self.path, self.engine, self.every_s, self.check_wait_s = path, engine, every_s, check_wait_s
        self._replan, self._plan, self._kv = replan, plan or (lambda: None), kv or (lambda: {})
        self._ask, self._geometry, self.cache = ask, geometry, cache
        self._fetch, self._audit, self._gguf, self._pack, self._http, self._convert, self._clock = fetch, audit, gguf, pack, http, convert, clock
        self.models_dir = Path(path).parent
        self._op, self._rw, self.operation = threading.Lock(), threading.RLock(), None
        self.checked_at, self._seq, self._stop = None, 0, threading.Event()

    # -- reading --
    def registry(self) -> dict:
        return load_registry(self.path)

    def status(self) -> dict[str, dict]:
        """The engine's adapters ({} when the engine is not up or has no LORA command)."""
        if self.engine is None or not hasattr(self.engine, "lora_command"):
            return {}
        try:
            return parse_status(self.engine.lora_command("LORA", 15.0))
        except (OSError, ValueError, RuntimeError, TimeoutError):
            return {}

    def describe(self) -> dict:
        reg, st = self.registry(), self.status()
        aliases = {}
        for an, al in reg["aliases"].items():
            for ident in al.get("adapters", []):
                aliases.setdefault(ident, []).append(an)
        rows = []
        for ident, e in reg["adapters"].items():
            name = engine_name(e, ident)
            eng = st.get(name)
            src, upd = e.get("source") or {}, e.get("update") or {}
            state = ("absent" if eng is None else eng["state"]) if e.get("status") in SERVED else "not served"
            idle = None if eng is None else eng.get("idle_s")
            rows.append({"id": ident, "status": e.get("status"), "kind": e.get("kind"), "load": e.get("load"), "about": e.get("about") or "",
                         "source": {"type": src.get("type"), "repo": src.get("repo"), "subfolder": src.get("subfolder") or "",
                                    "format": src.get("format")},
                         "revision": src.get("revision") or "", "engine_name": name, "rank": e.get("rank"), "license": e.get("license") or "",
                         "engine": {"state": state, "bit": None if eng is None else eng["bit"],
                                    "vram_bytes": None if eng is None else eng["bytes"] if eng["mapped"] is None else eng["mapped"],
                                    "table_bytes": None if eng is None else eng["bytes"], "devices": None if eng is None else eng["devices"],
                                    "pinned": bool(eng and eng["pinned"]), "idle_s": idle, "loads": None if eng is None else eng["loads"],
                                    "load_ms": None if eng is None else eng["load_ms"], "wait_ms": None if eng is None else eng["wait_ms"],
                                    "last_used": None if idle is None else round(self._clock() - idle)},
                         "aliases": aliases.get(ident, []),
                         "looped": [an for an in aliases.get(ident, []) if reg["aliases"][an].get("looped") is True],   # (they serve NAME:looped too)
                         "update": {"available": bool(upd.get("available")), "latest": upd.get("latest"),
                                    "checked_at": upd.get("checked_at"), "error": upd.get("error")}})
        return {"registry": self.path, "engine_up": bool(st), "checked_at": self.checked_at, "operation": self.operation, "adapters": rows}

    # -- one operation at a time --
    def start(self, kind: str, ident: str, fn) -> dict:
        """Run `fn(step)` on a thread as the one operation. Busy when another runs, except that an update or add arriving during a
        revision check (the periodic one or POST /v1/lora/check; it only reads) waits up to `check_wait_s` for the check to end, and a
        check arriving during a check is that check (its operation is returned)."""
        if not self._op.acquire(blocking=False):
            running = self.operation or {}
            what = f"another operation is running ({running.get('kind')} {running.get('adapter')})"
            if running.get("kind") != "check" or running.get("state") != "running":
                raise Busy(what)
            if kind == "check":
                return running
            if not self._op.acquire(timeout=self.check_wait_s):
                raise Busy(f"{what}: still running after {self.check_wait_s:g} s")
        self._seq += 1
        op = self.operation = {"id": self._seq, "kind": kind, "adapter": ident, "state": "running", "step": "starting", "steps": [],
                               "error": None, "started": utc(), "finished": None}

        def step(name):
            op["step"] = name
            op["steps"].append(name)

        def run():
            try:
                fn(step)
                op["state"] = "done"
            except Exception as e:   # noqa: BLE001 - every failure is the operation's result
                op["state"], op["error"] = "failed", f"{op['step']}: {e}"
            finally:
                op["finished"] = utc()
                self._log(op)
                self._op.release()
        threading.Thread(target=run, name=f"lora-{kind}", daemon=True).start()
        return op

    def _log(self, op: dict) -> None:
        try:
            with open(self.models_dir / "library.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(op, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def wait(self, timeout: float = 30.0) -> None:
        """Block until the running operation ends (tests)."""
        if self._op.acquire(timeout=timeout):
            self._op.release()

    # -- engine commands --
    def cmd(self, text: str, timeout: float = 120.0) -> list[str]:
        if self.engine is None or not hasattr(self.engine, "lora_command"):
            raise RuntimeError("the engine has no LORA command")
        return self.engine.lora_command(text, timeout)

    def load(self, ident: str) -> list[str]:
        return self.cmd(f"LORA LOAD {self._name(ident)}")

    def unload(self, ident: str) -> list[str]:
        return self.cmd(f"LORA UNLOAD {self._name(ident)}")

    def _name(self, ident: str) -> str:
        e = self.registry()["adapters"].get(ident)
        if e is None or e.get("status") not in SERVED or e.get("kind") != "lora":
            raise Refused(f"{ident}: not a served lora adapter")
        return engine_name(e, ident)

    # -- check --
    def check(self) -> dict:
        """Compare each hf adapter's repo head with its pinned revision; update.latest / available / checked_at. Returns
        {id: error text} for the ones that could not be asked."""
        errors, now = {}, utc()
        with self._rw:
            reg = self.registry()
            for ident, e in reg["adapters"].items():
                src = e.get("source") or {}
                if e.get("status") not in SERVED or src.get("type") != "hf" or not src.get("repo"):
                    continue
                upd = e.setdefault("update", {})
                try:
                    latest = self._http(f"https://huggingface.co/api/models/{src['repo']}").get("sha")
                    if not isinstance(latest, str) or not SHA40.fullmatch(latest):
                        raise ValueError("no sha in the answer")
                    pinned = src.get("revision") or ""
                    upd.update(latest=latest, available=not (pinned and latest.startswith(pinned)), checked_at=now, error=None)
                except (OSError, ValueError) as ex:
                    errors[ident] = str(ex)[:200]
                    upd.update(checked_at=now, error=f"check failed: {str(ex)[:160]}")
            save_registry(self.path, reg)
        self.checked_at = now
        return errors

    def start_checks(self, first_after_s: float = 300.0) -> None:
        """The periodic check on a daemon thread."""
        def loop():
            wait = first_after_s
            while not self._stop.wait(wait):
                wait = self.every_s
                try:
                    self.start("check", "*", lambda step: (step("asking the HF API"), self.check()))
                except Busy:
                    pass
        threading.Thread(target=loop, name="lora-checks", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    # -- update and add --
    def update(self, ident: str) -> dict:
        reg = self.registry()
        e = reg["adapters"].get(ident)
        if e is None or e.get("kind") != "lora" or e.get("status") not in SERVED:
            raise Refused(f"{ident}: not a served lora adapter")
        upd = e.get("update") or {}
        if not upd.get("available") or not SHA40.fullmatch(upd.get("latest") or ""):
            raise Refused(f"{ident}: no update is available (run a check first)")
        return self.start("update", ident, lambda step: self._update(ident, upd["latest"], step))

    def add(self, spec: dict) -> dict:
        ident, repo = spec.get("id"), spec.get("repo")
        if not isinstance(ident, str) or not NAME.fullmatch(ident) or "." in ident:
            raise Refused('id: letters, digits, "-" and "_"')
        if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo):
            raise Refused('repo: "owner/name" on Hugging Face')
        for k in ("revision", "subfolder", "file", "alias"):
            if spec.get(k) is not None and not isinstance(spec[k], str):
                raise Refused(f"{k}: a string")
        sub, file = (spec.get("subfolder") or "").strip("/"), spec.get("file") or ""
        if ".." in sub.split("/") or "/" in file or (file and not file.endswith(".gguf")):
            raise Refused("subfolder or file: a repo path without '..'; file is a .gguf name")
        if spec.get("revision") and not SHA40.fullmatch(spec["revision"]):
            raise Refused("revision: a full 40-hex commit (leave it out for the repo head)")
        reg = self.registry()
        if ident in reg["adapters"]:
            raise Refused(f"{ident}: already in the registry")
        alias = spec.get("alias") or self._alias_for(reg, ident)
        if not NAME.fullmatch(alias) or alias in reg["aliases"]:
            raise Refused(f"alias {alias!r}: a free alias name")
        return self.start("add", ident, lambda step: self._add(ident, repo, spec.get("revision"), sub, file, alias, step))

    @staticmethod
    def _alias_for(reg: dict, ident: str) -> str:
        base = next((n for n, a in reg["aliases"].items() if not a.get("adapters") and a.get("status") == "live" and not a.get("hidden")), "model")
        return f"{base[:-5] if base.endswith('-base') else base}-{ident}"

    def _hooks(self):
        """(fetch, audit, gguf) from serve.engine.lora_audit / lora_gguf unless given: `fetch(repo, sha, paths, dest)` -> {path:
        {file, size, sha256}}; `audit(dir, strength=)` -> a verdict dict with `ok` and `errors`; `gguf(file, dest, geometry, rslora)`."""
        fetch, audit, gguf = self._fetch, self._audit, self._gguf
        if fetch is None or audit is None:
            from serve.engine import lora_audit
            fetch = fetch or lora_audit.fetch
            audit = audit or (lambda d, strength=1.0: lora_audit.audit(d, self._pack() if self._pack else None, strength=strength))
        if gguf is None:
            from serve.engine import lora_gguf
            gguf = lambda f, dest, geometry, rslora: lora_gguf.convert(f, dest, geometry, rslora=rslora)
        return fetch, audit, gguf

    def _stage(self, ident: str, repo: str, sha: str, sub: str, file: str, step, strength: float = 1.0, rslora: bool = False) -> tuple[Path, dict]:
        """Fetch + audit (+ GGUF -> PEFT) in a unique staging dir `<root>/.staging/<id>-<rev8>-<UTC>`, then publish it as `<root>/<id>-<rev8>`
        (`_publish`); a leftover dir of an earlier update, a crash or a failed attempt never blocks it. Returns (the PEFT dir, {file:
        {sha256, size}}). The staging dir is removed whatever happens."""
        fetch, audit, gguf = self._hooks()
        name = f"{ident}-{sha[:8]}"
        stage = self.models_dir / ".staging" / f"{name}-{stamp()}"
        names = [file] if file else ["adapter_config.json", "adapter_model.safetensors"]
        try:
            stage.mkdir(parents=True)
            data = stage / name
            step(f"fetching {len(names)} file(s) at {sha[:8]}")
            got = fetch(repo, sha, [f"{sub}/{n}" if sub else n for n in names], str(data))
            files = {v["file"]: {"sha256": v["sha256"], "size": v["size"]} for v in (got or {}).values()}
            peft = data
            if file:
                step("converting the GGUF to a PEFT adapter")
                peft = stage / (name + "-peft")
                gguf(str(data / file), str(peft), self._geometry(), rslora)
            step("auditing")
            verdict = audit(str(peft), strength=strength)
            if verdict is False or (isinstance(verdict, dict) and verdict.get("ok") is False):
                why = verdict.get("errors") if isinstance(verdict, dict) else None
                raise RuntimeError(f"the audit refused it: {'; '.join(map(str, why)) if isinstance(why, list) else why or verdict}")
            return self._publish(stage, name, bool(file), files, step), files
        finally:
            shutil.rmtree(stage, ignore_errors=True)
            try:
                (self.models_dir / ".staging").rmdir()          # only when no other attempt is staging
            except OSError:
                pass

    def _publish(self, stage: Path, name: str, gguf: bool, files: dict, step) -> Path:
        """Move the audited staging dirs to `<root>/<name>` (and `<name>-peft` for a GGUF). A final dir that already exists is reused only
        when every expected file is there with the expected sha256 (checked now); otherwise it is moved aside to `<root>/.stale/<dir>-<UTC>`
        (never deleted). A dir the registry references is never moved: that is an error."""
        final = self.models_dir / name
        if final.exists():
            if self._matches(final, files):
                step(f"reusing {final.name}: every file matches its sha256")
            else:
                self._aside(final, step)
                os.replace(stage / name, final)
        else:
            os.replace(stage / name, final)
        if not gguf:
            return final
        peft = self.models_dir / (name + "-peft")
        if peft.exists():                                       # a conversion of an earlier try: the fresh, audited one replaces it
            self._aside(peft, step)
        os.replace(stage / (name + "-peft"), peft)
        return peft

    @staticmethod
    def _matches(d: Path, files: dict) -> bool:
        for fname, meta in files.items():
            f = d / fname
            try:
                if not f.is_file() or f.stat().st_size != meta["size"]:
                    return False
                h, got = hashlib.sha256(), None
                with open(f, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
                got = h.hexdigest()
            except OSError:
                return False
            if got != meta["sha256"]:
                return False
        return True

    def _aside(self, d: Path, step) -> None:
        refs = {os.path.realpath(str(a.get("path"))) for a in self.registry()["adapters"].values() if a.get("path")}
        if os.path.realpath(str(d)) in refs:
            raise RuntimeError(f"{d} is referenced by the registry and is not what was fetched: not touched")
        to = self.models_dir / ".stale" / f"{d.name}-{stamp()}"
        to.parent.mkdir(parents=True, exist_ok=True)
        os.replace(d, to)
        step(f"moved the existing {d.name} aside to .stale/{to.name}")

    def _canary(self, alias: str, base: str, allow_same: bool, step) -> None:
        if self._ask is None:
            raise RuntimeError("no canary: the library has no way to ask the model")
        step(f"canary on {alias}")
        out, ref = self._ask(alias, CANARY_PROMPT), self._ask(base, CANARY_PROMPT)
        why = judge_canary(ref, out, allow_same)
        if why:
            raise RuntimeError(f"canary failed: {why}")

    def _base_alias(self, reg: dict) -> str:
        return next((n for n, a in reg["aliases"].items() if not a.get("adapters") and a.get("status") == "live"
                     and not a.get("hidden")), None) or next(iter(reg["aliases"]))

    def _install(self, reg: dict, new_kv: dict | None = None) -> None:
        """Make `reg`'s served set the service's alias table (kv: the new adapter's K/V flag by engine name)."""
        adapters, aliases = expand_registry(reg)
        plan = parse_plan(adapters, aliases)
        kv = {**self._kv(), **(new_kv or {})}
        if self._replan is not None:
            self._replan(plan, kv)

    def _wait_bit(self, name: str, step, timeout: float = 20.0) -> None:
        """The engine's INFO `lora=` lists `name` (it prints it after ADD); else it is written from the LORA status."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if name in str((getattr(self.engine, "info", None) or {}).get("lora") or "").replace(":", ",").split(","):
                return
            time.sleep(0.2)
        st = self.status()
        if name not in st:
            raise RuntimeError(f"the engine does not list {name} after ADD")
        self.engine.info["lora"] = info_lora(st)

    def _add_engine(self, name: str, file: str, pinned: bool) -> int:
        reply = self.cmd(f"LORA ADD {name} {file}" + (" pin" if pinned else ""), 300.0)
        m = re.search(r"\bbit[ =](\d+)", " ".join(reply))
        if not m:
            raise RuntimeError(f"LORA ADD answered {reply!r}, no bit")
        return int(m.group(1))

    def _retire(self, name: str) -> None:
        try:
            self.cmd(f"LORA RETIRE {name}", 60.0)
        except (OSError, ValueError, RuntimeError, TimeoutError):
            pass

    def _discard(self, peft: Path) -> None:
        """Remove the dirs a failed operation made (the PEFT dir, and the GGUF dir beside a converted one)."""
        shutil.rmtree(peft, ignore_errors=True)
        if peft.name.endswith("-peft"):
            shutil.rmtree(peft.with_name(peft.name[:-5]), ignore_errors=True)

    def _write(self, change) -> dict:
        """Read the registry, `change(reg)` it and write it again, under the registry lock (a check may write too)."""
        with self._rw:
            reg = self.registry()
            change(reg)
            save_registry(self.path, reg)
            return reg

    def _update(self, ident: str, sha: str, step) -> None:
        reg = self.registry()
        e = reg["adapters"][ident]
        src, old = e["source"], engine_name(e, ident)
        new = f"{ident}.{sha[:8]}"
        peft, files = self._stage(ident, src["repo"], sha, src.get("subfolder") or "", src.get("file") or "", step,
                                 float(e.get("strength", 1.0)), bool(e.get("rslora")))
        added = switched = False
        try:
            step("converting for the engine")
            efile, kv = self._convert(Adapter(new, "lora", str(peft), float(e.get("strength", 1.0))), self._geometry(), Path(self.cache))
            step(f"adding {new} to the engine")
            self._add_engine(new, str(efile), e.get("load") == "pinned")
            added = True
            self._wait_bit(new, step)
            canary = f"canary-{ident}-{sha[:8]}"
            trial = copy.deepcopy(reg)
            trial["adapters"][ident].update(engine_name=new, path=str(peft))
            trial["aliases"][canary] = {"adapters": [ident], "hidden": True, "status": "live"}
            self._install(trial, {new: kv})
            switched = True
            self._canary(canary, self._base_alias(reg), bool((e.get("canary") or {}).get("allow_same")), step)

            def promote(r):
                t = r["adapters"][ident]
                t.update(engine_name=new, path=str(peft), engine_bytes=efile.stat().st_size, checked=utc()[:10],
                         previous={"revision": src.get("revision"), "path": e.get("path"), "engine_name": old},
                         update={"latest": sha, "available": False, "checked_at": utc(), "error": None})
                t["source"] = {**t["source"], "revision": sha, "files": files}
            step("writing the registry and switching the alias table")
            self._install(self._write(promote), {new: kv})
        except BaseException as ex:
            if switched:
                self._install(reg, {})
            if added:
                self._retire(new)
            self._discard(peft)
            self._record_error(ident, str(ex))
            raise
        step(f"retiring {old}")
        self._retire(old)

    def _add(self, ident: str, repo: str, sha: str | None, sub: str, file: str, alias: str, step) -> None:
        if not sha:
            step("resolving the repo head")
            sha = self._http(f"https://huggingface.co/api/models/{repo}").get("sha")
            if not isinstance(sha, str) or not SHA40.fullmatch(sha):
                raise RuntimeError("the HF API gave no commit")
        reg = self.registry()
        if ident in reg["adapters"] or alias in reg["aliases"]:
            raise RuntimeError(f"{ident} or {alias} was added meanwhile")
        peft, files = self._stage(ident, repo, sha, sub, file, step)
        added = switched = False
        try:
            step("converting for the engine")
            efile, kv = self._convert(Adapter(ident, "lora", str(peft), 1.0), self._geometry(), Path(self.cache))
            step(f"adding {ident} to the engine")
            self._add_engine(ident, str(efile), False)
            added = True
            self._wait_bit(ident, step)
            entry = {"status": "testing", "kind": "lora", "load": "lazy",
                     "source": {"type": "hf", "repo": repo, "revision": sha, "subfolder": sub, "format": "gguf" if file else "peft",
                                **({"file": file} if file else {}), "files": files},
                     "path": str(peft), "strength": 1.0, "engine_bytes": efile.stat().st_size, "reason": "added from the LoRA page",
                     "about": "", "notes": "", "checked": utc()[:10], "update": {"latest": sha, "checked_at": utc(), "available": False}}
            al = {"adapters": [ident], "hidden": True, "display": alias, "purpose": "testing", "status": "testing",
                  "routing_mode": "manual", "auto_eligible": "no", "about": "", "trigger": "", "guard": "", "defaults": {}, "looped": False, "prefill": "base"}
            trial = copy.deepcopy(reg)
            trial["adapters"][ident], trial["aliases"][alias] = entry, al
            self._install(trial, {ident: kv})
            switched = True
            self._canary(alias, self._base_alias(reg), False, step)

            def put(r):
                r["adapters"][ident], r["aliases"][alias] = entry, al
            step("writing the registry")
            self._write(put)
        except BaseException:
            if switched:
                self._install(reg, {})
            if added:
                self._retire(ident)
            self._discard(peft)
            raise

    def _record_error(self, ident: str, message: str) -> None:
        try:
            self._write(lambda r: r["adapters"][ident].setdefault("update", {}).update(error=f"update failed {utc()}: {message[:300]}"))
        except (OSError, KeyError, ValueError):
            pass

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
  set      an adapter's default strength and about text, at once; its `bits` (16 or 8) as a `convert` operation from the files on disk
  remove   drop an adapter (and the aliases the caller names with it): retire, registry, then its files to `.removed/`
  load / unload   `LORA LOAD|UNLOAD <engine name>`

A registry adapter's `strength` (0..4, default 1.0) is its DEFAULT weight: the engine file is converted at 1.0, and an alias
that names no weight for it gets this one (`lweights=`). Its `bits` (16, the default, or 8) is how its
tables are stored on the cards. Any number of adapters is served: the engine holds those that
requests need in its adapter bits (serve.engine.lora_seats).

One operation (update, add, check, remove, convert) runs at a time, on its own thread; `describe()` shows its progress. The registry is written
with a backup (`registry.json.<UTC>`) and an atomic rename. Engine commands go through `engine.lora_command(text, timeout)` (the
pump's one `LORA` reply line, serve/engine/process.py); the fetch, audit, GGUF conversion, HTTP and canary calls are parameters so the
flows run on a mock. Wire format (src/models/qwen4exp/serve/README.md, "The LoRA adapter pool"): `LORA` answers one line
`LORA {"adapters": [{name, bit, state loaded|unloaded|retiring, pinned, hidden, runnable, bytes, idle_s, loads, last_load_ms, wait_ms,
...}]}`; LOAD, UNLOAD, ADD and RETIRE answer `LORA OK ...` (ADD: `OK added <name> bit <n> bytes <n>`); an error is `ERR LORA: <why>`.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import math
import os
import re
import shutil
import struct
import threading
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path

from serve import context_size, expert_modes, thinking_templates
from serve.note_spaces import space_name
from serve.engine.last_answer import LastAnswer
from serve.engine.lora import (MOST_PASSES, NAME, PEFT_KIND, AdapterError, Adapter, alias_defaults, converted, loop_info, loop_passes, loop_range,
                               looped_value, parse_plan, quant_error)
from serve.engine.lora_edit import Edits
from serve.engine.lora_shared import ENGINE_SETTINGS, Shared, adapters_of, defaults_of, looped_of, seen_by, settle, with_shared
from serve.engine.lora_seats import DEFAULT_R_CAP, START_ZERO, Seats, file_modules
from serve.engine.lora_trained import Trained
from serve import hf
from serve import skills as skills_mod

DEFAULT_REGISTRY = "/srv/qwen38-models/qwen4-loras/registry.json"
SERVED = ("live", "testing")                 # adapter statuses the engine runs
DEFAULT_ARENA_MIB = (256, 112)               # the engine's --lora-arena-mib default (CUDA0, CUDA1)
PROTECTED_ALIASES = frozenset({"qwen4", "qwen4-35b-base", "qwen4-35b-uncen", "qwen4-ucen"})
MAX_STRENGTH = 4.0                           # the engine's lweights bound
MAX_ABOUT = 500                              # characters of an adapter's about text from the API
CHECK_EVERY_S = 6 * 3600
CHECK_WAIT_S = 120.0                         # an update or add that arrives during a revision check waits this long for it to end
SHA40 = re.compile(r"[0-9a-f]{40}")
CANARY_PROMPT = "Write two short sentences about the sea, then count from one to five in words."
# asked in turn while the answers equal the base's: a mild adapter (a head-only language fix) can leave a plain English text as it is
CANARY_MORE = ("Viết ba câu tiếng Việt về một buổi sáng mùa thu ở Hà Nội.", "Write a short Python function that merges two sorted lists.")
CANARY_TOKENS = 64
SKIP_AUTO = ("auto", "internal")
AVATAR = re.compile(r"[a-z][a-z0-9-]{0,23}/[a-z][a-z0-9-]{0,23}")      # an alias's avatar: shape/colour; which ones there are the page knows
LONG_ALIAS_SUFFIX = "-512k"


class Busy(RuntimeError):
    """Another operation is running."""


class Refused(ValueError):
    """The request cannot be done (unknown adapter, nothing to update, ...)."""


class Conflict(Refused):
    """The registry's state forbids it (a 409); `aliases`: the aliases that use the adapter."""

    def __init__(self, message: str, aliases: list[str] | None = None):
        super().__init__(message)
        self.aliases = aliases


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


def default_strength(entry: dict) -> float:
    """The weight an alias uses for this adapter when it names none."""
    return entry.get("strength", 1.0)


def alias_mix(reg: dict, name: str) -> tuple:
    """The adapters an alias runs and how strong each is: another mix is another thing to judge."""
    al = reg["aliases"].get(name) or {}
    return tuple((i, engine_name(reg["adapters"][i], i), (al.get("weights") or {}).get(i, default_strength(reg["adapters"][i]))) for i in al.get("adapters", []))


def pack_strength(entry: dict) -> float:
    """A knowledge pack's default strength (serve/engine/ple_packs.py)."""
    return float(entry.get("strength", 1.0))


def alias_packs(reg: dict, alias: dict) -> dict[str, float]:
    """digest -> strength of the knowledge packs an alias has on; a strength of 0 is off."""
    out = {}
    for p in alias.get("packs") or []:
        entry = (reg.get("ple_packs") or {}).get(p["id"])
        if entry is not None and p.get("on"):
            out[entry["digest"]] = float(p.get("strength", pack_strength(entry)))
    return {d: s for d, s in out.items() if s > 0}


def bits_of(entry: dict) -> int:
    """16 or 8: how the adapter's tables are stored on the cards."""
    return entry.get("bits", 16)


def _bits(v) -> int:
    if type(v) is not int or v not in (8, 16):
        raise Refused("bits: 16 or 8")
    return v


def _number(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or not 0.0 <= v <= MAX_STRENGTH:
        raise Refused(f"{what}: a number from 0 to {MAX_STRENGTH:g}")
    return float(v)


def _about(v) -> str:
    if not isinstance(v, str) or len(v) > MAX_ABOUT:
        raise Refused(f"about: a string of at most {MAX_ABOUT} characters")
    return v


def live_names(reg: dict) -> list[str]:
    """The engine names of the live aliases' lora adapters, in registry alias order."""
    ads = reg["adapters"]
    return list(dict.fromkeys(engine_name(ads[i], i) for al in reg["aliases"].values() if al.get("status") == "live"
                              for i in al.get("adapters", []) if i in ads and ads[i].get("kind") == "lora"))


def expand_registry(reg: dict) -> tuple[dict, dict]:
    """The registry's served set as the (adapters, aliases) dicts `parse_plan` takes, in registry order. An alias's weights
    are its own, over the adapters' default strengths. AdapterError for a live alias that names an adapter that is not
    served."""
    names, adapters, strengths = {}, {}, {}
    for ident, e in reg["adapters"].items():
        if e.get("status") not in SERVED:
            continue
        name = names[ident] = engine_name(e, ident)
        if e.get("kind") == "ucen":      # a direction built into the pack has no path; a separate artifact names its file
            adapters[name] = {"kind": "ucen", **({"path": e["path"]} if e.get("path") else {})}
        else:
            if not e.get("path"):
                raise AdapterError(f"registry adapter {ident}: no path")
            adapters[name] = {"kind": "lora", "path": e["path"], "strength": 1.0, **({"bits": 8} if bits_of(e) == 8 else {})}
            if default_strength(e) != 1.0:
                strengths[ident] = default_strength(e)
    aliases = {}
    for name, al in reg["aliases"].items():
        status = al.get("status")
        if status not in SERVED:
            continue
        if shared := "elsewhere" in al:      # of several models (serve/engine/lora_shared.py): what this one lacks is kept, not served
            al = seen_by(al, reg)
        for ident in al.get("adapters", []):
            if ident not in names:
                raise AdapterError(f"registry alias {name}: adapter {ident!r} is not served (status "
                                   f"{reg['adapters'].get(ident, {}).get('status', 'unknown')})")
        listed = [names[i] for i in al.get("adapters", [])]
        hidden, defaults = bool(al.get("hidden")) or status == "testing", defaults_of(al)
        w = al.get("weights")
        defaulted = {names[i]: strengths[i] for i in al.get("adapters", []) if i in strengths}
        if isinstance(w, dict) or (w is None and defaulted):
            w = {**defaulted, **{names.get(i, i): v for i, v in (w or {}).items()}}
        aliases[name] = {"adapters": listed, **({"hidden": True} if hidden else {"looped": looped_of(al)}),   # (a listed alias: `:looped` only on opt-in)
                         **({"defaults": defaults} if defaults else {}), **({"shared": True} if shared else {}),
                         **({"weights": w} if w is not None else {}),
                         **({"packs": packs} if (packs := alias_packs(reg, al)) else {})}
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


def _flag_value(args, flag: str):
    """The last value of an engine flag in `args` (`--flag value` or `--flag=value`), else None."""
    out = None
    args = list(args or [])
    for i, a in enumerate(args):
        if not isinstance(a, str):
            continue
        if a == flag and i + 1 < len(args) and isinstance(args[i + 1], str):
            out = args[i + 1]
        elif a.startswith(flag + "="):
            out = a[len(flag) + 1:]
    return out


def _int_flag(args, flag: str, default: int) -> int:
    value = _flag_value(args, flag)
    try:
        n = int(value)
    except (TypeError, ValueError):
        return default
    return n if n > 0 else default


def alias_modules(entry: dict) -> set[str]:
    """The module names an adapter targets, from its registry `targets` text (e.g. "lm_head×1, q_proj×10")."""
    if entry.get("kind") == "ucen":
        return set()
    text = entry.get("targets")
    if not isinstance(text, str):
        return set()
    out = set()
    for part in re.split(r"[,;]", text):
        part = part.strip()
        if not part:
            continue
        name = re.split(r"[×*]", part, maxsplit=1)[0].strip()
        if re.fullmatch(r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*", name):
            out.add(name)
    return out


# the parts of the model the module names belong to, as people read them (the order they are listed in)
PARTS = (("attention", ("q_proj", "k_proj", "v_proj", "o_proj")), ("GDN", ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")),
         ("shared expert", ("shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert.down_proj")),
         ("routed experts", ("experts.gate_up_proj", "experts.down_proj")), ("output head", ("lm_head",)))


def module_facts(engine_file: str) -> dict:
    """What an adapter changes, from its engine file's module headers: the registry's `targets` ("q_proj×48, ..."), `rank` (the
    largest of a module) and `layers` (how many decoder layers it touches)."""
    names = {kind: name for name, kind in PEFT_KIND.items()}
    count, layers, rank = {}, set(), 0
    for kind, layer, r in file_modules(engine_file):
        name = names.get(kind, f"kind{kind}")
        count[name] = count.get(name, 0) + 1
        rank = max(rank, r)
        if layer >= 0:
            layers.add(layer)
    return {"targets": ", ".join(f"{n}×{c}" for n, c in sorted(count.items())), "rank": rank, "layers": len(layers)}


def changes_text(entry: dict) -> str:
    """`targets` in words: "attention, GDN; 48 layers; rank 16"."""
    if entry.get("kind") == "ucen":
        return "the residual stream (one direction removed)"
    mods = alias_modules(entry)
    words = ", ".join(word for word, names in PARTS if mods & set(names))
    if not words:
        return ""
    layers, rank = entry.get("layers"), entry.get("rank")
    return "; ".join([words, *([f"{layers} layer{'s' if layers > 1 else ''}"] if layers else []), *([f"rank {rank}"] if rank else [])])


def base_alias_name(reg: dict) -> str | None:
    """The model's base alias: the first live, listed alias with no adapters (else the first alias)."""
    return next((n for n, a in reg.get("aliases", {}).items()
                 if not a.get("adapters") and a.get("status") == "live" and not a.get("hidden")), None) \
        or next(iter(reg.get("aliases", {})), None)


def protected_name(reg: dict, name: str) -> bool:
    """A reserved alias: Qwen4's own (PROTECTED_ALIASES), or `<base alias minus -base>-uncen` of the registry's model."""
    base = base_alias_name(reg)
    return name in PROTECTED_ALIASES or (base is not None and name == f"{base.removesuffix('-base')}-uncen")


def alias_protection(reg: dict, name: str) -> str | None:
    """Why the Aliases page may not edit or delete `name` (None: it may): base/internal/canary/hidden aliases stay as they are."""
    al = reg.get("aliases", {}).get(name)
    if al is None:
        return None
    if protected_name(reg, name):
        return "a protected base alias"
    if name == base_alias_name(reg):
        return "the model's base alias"
    if name.startswith("canary-"):
        return "a canary alias"
    if al.get("status") not in SERVED:
        return f"a {al.get('status') or 'not served'} alias"
    if al.get("hidden") and al.get("status") != "testing":     # a hidden live alias (internal/canary); testing aliases stay editable
        return "a hidden alias"
    if al.get("routing_mode") in ("internal", "auto", "fallback"):
        return "a base/internal alias"
    return None


def parse_prompts(text: str, n: int) -> list[str]:
    """N short test prompts from the base model's answer: a JSON array (possibly fenced), else one per line."""
    raw = (text or "").strip()
    if not raw:
        return []
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    items = None
    try:
        obj = json.loads(raw)
        if isinstance(obj, list):
            items = obj
    except (ValueError, TypeError):
        pass
    if items is None:
        lo, hi = raw.find("["), raw.rfind("]")
        if lo >= 0 and hi > lo:
            try:
                obj = json.loads(raw[lo:hi + 1])
                if isinstance(obj, list):
                    items = obj
            except (ValueError, TypeError):
                pass
    if items is None:
        items = []
        for line in raw.splitlines():
            line = line.strip()
            line = re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", line).strip()
            line = line.strip(" \t\"'")
            if line and not line.startswith("[") and not line.startswith("]"):
                items.append(line)
    out = []
    for item in items:
        if isinstance(item, str):
            item = " ".join(item.split()).strip(" \t\"'")
            if item:
                out.append(item)
        if len(out) >= n:
            break
    return out


# ---- the engine's LORA status ----

def _status_obj(lines: list[str]) -> dict:
    text = " ".join(l.strip() for l in lines if l.strip())
    try:
        obj = json.loads(text)
        rows = obj["adapters"]
        if not isinstance(rows, list):
            raise TypeError
        return obj
    except (ValueError, KeyError, TypeError):
        raise ValueError(f"the engine's LORA status is not {{\"adapters\": [...]}}: {text[:120]!r}") from None


def parse_pool(lines: list[str]) -> tuple[dict[str, dict], list[dict]]:
    """The engine's `LORA` reply as (adapters, arena). `adapters` is `parse_status`; `arena` is the reported per-card arena
    (`{"dev", "total_mib", "free_mib"}`; [] when the engine has not carved it or a fake omits it)."""
    obj = _status_obj(lines)
    out = {}
    for r in obj["adapters"]:
        if not isinstance(r, dict) or not isinstance(r.get("name"), str) or not isinstance(r.get("bit"), int):
            raise ValueError(f"the engine's LORA status has an adapter without name and bit: {str(r)[:120]!r}")
        out[r["name"]] = {"bit": r["bit"], "state": str(r.get("state")), "pinned": bool(r.get("pinned")), "hidden": bool(r.get("hidden")),
                          "runnable": bool(r.get("runnable")), "bytes": r.get("bytes"), "devices": str(r.get("devices") or ""),
                          "mapped": mapped_bytes(r.get("devices")), "idle_s": r.get("idle_s"), "loads": r.get("loads"),
                          "load_ms": r.get("last_load_ms"), "wait_ms": r.get("wait_ms")}
    arena = []
    for a in obj.get("arena") or []:
        if not isinstance(a, dict) or not isinstance(a.get("dev"), int) or isinstance(a.get("dev"), bool):
            continue
        total = a.get("total_mib")
        if isinstance(total, bool) or not isinstance(total, (int, float)) or not math.isfinite(total) or total < 0:
            continue
        free = a.get("free_mib")
        arena.append({"dev": a["dev"], "total_mib": total,
                      "free_mib": free if isinstance(free, (int, float)) and not isinstance(free, bool) and math.isfinite(free) else None})
    return out, arena


def parse_status(lines: list[str]) -> dict[str, dict]:
    """The engine's `LORA` reply (one line, `LORA ` stripped: {"lazy", "idle_s", "graph_drops", "adapters": [{name, bit, state
    loaded|unloaded|retiring, pinned, hidden, runnable, bytes, idle_s, loads, last_load_ms, wait_ms, modules, devices, kinds}]};
    src/models/qwen4exp/serve/README.md, "The LoRA adapter pool") -> {name: {bit, state, pinned, hidden, runnable, bytes, mapped, devices,
    idle_s, loads, load_ms, wait_ms}}. `bytes` is the size of the adapter's tables (also when unloaded), `mapped` the VRAM it holds now: the
    sum of the `mapped` of `devices` ("dev:mapped/bytes,..."; None when the engine reports no devices). ValueError for any other shape."""
    return parse_pool(lines)[0]


def mapped_bytes(devices) -> int | None:
    """The VRAM an adapter holds now, from the status `devices` text "dev:mapped/bytes,..." (None without devices)."""
    found = re.findall(r"(\d+):(\d+)/(\d+)", devices) if isinstance(devices, str) else []
    return sum(int(m) for _, m, _ in found) if found else None


def device_bytes(devices) -> dict[int, int]:
    """Each card's table bytes, from the status `devices` text "dev:mapped/bytes,..."."""
    found = re.findall(r"(\d+):(\d+)/(\d+)", devices) if isinstance(devices, str) else []
    out = {}
    for dev, _, total in found:
        out[int(dev)] = out.get(int(dev), 0) + int(total)
    return out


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
            items.append(f"{name}:{'x' if v['state'] == 'retiring' else 'r' if v.get('runnable') and not v.get('hidden') else '-'}")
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
    """One GET of the HF API; only the owner's `hf-token`, when set, goes along (serve/hf.py)."""
    with hf.urlopen(url, headers={"User-Agent": "basalt-lora-library"}, timeout=timeout) as r:
        return json.loads(r.read())


def http_ask(host: str, port: int, key=lambda: None, timeout: float = 600.0):
    """`ask(model, prompt, max_tokens=CANARY_TOKENS)`: one greedy, thinking-off chat completion to this server's own port; its text. `own`: helper.Job.own."""
    import http.client

    from serve.background import HEADER, ONCE

    def ask(model: str, prompt: str, max_tokens: int = CANARY_TOKENS, own=lambda alias, says: says) -> str:
        says = own(model, {"temperature": 0, "max_tokens": int(max_tokens), "effort": "none"})
        body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                           **{"reasoning_effort" if k == "effort" else k: v for k, v in says.items() if v is not None},
                           "tool_choice": "none"})        # without the owner's preferences (Service.takes_notes)
        headers = {"Content-Type": "application/json", "x-session-id": "basalt-canary", HEADER: ONCE,      # not the owner's traffic
                   **({"Authorization": f"Bearer {key()}"} if key() else {})}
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


def _left_out(defaults: dict, looped: bool, routed: list[str]) -> list[str]:
    """Settings of an alias that its adapters or its looped form cannot follow. Every other mix of adapters and settings runs whole."""
    out, copies = [], [t for t, on in (("2-bit copies for missed experts", defaults.get("missed_q2") not in (None, "off")),
                                      ("Performance for short prompts", defaults.get("prompt_mode") == "performance")) if on]
    if looped:
        fast = [t for t, on in (("fewer or more experts for each word", bool(defaults.get("adaptive_k"))),
                                ("the preference for experts on a card", defaults.get("expert_prior") not in (None, "off")),
                                ("the performance quality mode", defaults.get("quality_mode") not in (None, "quality"))) if on]
        if fast + copies:
            out.append(f"looped: a reply that loops runs without {', '.join(fast + copies)}; every other reply uses all of it")
    if routed and copies:
        out.append(f"adapter {routed[0]!r}: it changes experts, and those are always read whole; {' and '.join(copies)} help only with the other experts")
    return out


class LoraLibrary(Edits, Trained, Shared):
    """`engine`: has `.info` and `.lora_command(text, timeout)`. `replan(plan, kv)` installs an alias table (service_core.replan_lora);
    `plan()`/`kv()` read the live ones. `ask(model, prompt, max_tokens=)` answers a greedy chat completion for the canary and
    test-prompt helper. `geometry()` is the model's Geometry and `cache` the converted-file cache (as server.lora_words).
    `fetch(repo, sha, files, dest)`, `audit(dir)` and `gguf(file, dest_dir, geometry, rslora)` are serve.engine.lora_audit / lora_gguf
    (looked up when first needed); `pack()` is the model's lora_audit.Pack (the audit's norms), None without.
    `engine_args`: the engine's command line (for `--lora-r-cap` / `--lora-arena-mib`), else the engine object's `spawn` args."""

    def __init__(self, path: str, engine=None, *, replan=None, plan=None, kv=None, ask=None, geometry=None, cache=None,
                 fetch=None, audit=None, gguf=None, pack=None, http=hf_json, convert=converted, quality=quant_error, clock=time.time, every_s=CHECK_EVERY_S,
                 check_wait_s=CHECK_WAIT_S, engine_args=None, skills=None, files=None):
        self.path, self.engine, self.every_s, self.check_wait_s = path, engine, every_s, check_wait_s
        self.skills = skills
        self._replan, self._plan, self._kv = replan, plan or (lambda: None), kv or (lambda: {})
        self._ask, self._geometry, self.cache = ask, geometry, cache
        self.tests_by = None                # the job (serve/helper.py) that suggests test prompts; None: the base alias does
        self._fetch, self._audit, self._gguf, self._pack, self._http, self._convert, self._clock = fetch, audit, gguf, pack, http, convert, clock
        self._quality = quality
        self._experts: dict[str, bool] = {}       # engine file -> it has routed-expert modules
        self._engine_args = list(engine_args) if engine_args is not None else None
        self.models_dir = Path(path).parent
        self.background = None                    # the server's (serve/background.py)
        self._op, self._rw, self.operation = threading.Lock(), threading.RLock(), None
        self._replies, self._replies_lock = {}, threading.Lock()      # alias -> [its mix, replies, the ones that repeated themselves]
        self.checked_at, self._seq, self._stop = None, 0, threading.Event()
        # engine name -> engine file (the start's, then every one converted since), and the K/V flags of those
        self.files, self._file_kv = dict(files or {}), {}
        self._pin_next: set[str] = set()      # engine names to pin that the registry does not hold yet (an update's)
        self.seats = Seats(self)
        self._shown = LastAnswer(lambda: parse_pool(self.engine.lora_command("LORA", 120.0)))
        self.loop_guard = lambda: None        # the engine's loop guard now (Service.guard_mode), for the alias form
        self.loop_choices = lambda: None      # the passes an alias can name and what runs (Service.loop_choices), for the alias form
        self.thinking_switch = lambda: False  # whether a chat of this model can change its thinking level without reading its prompt again
        self.folds = False            # the server folds long conversations (serve/folds.py)
        self.system_tools = None      # serve.system_tools.Tools: the switches an alias may set in `tools`
        self.chat_templates = None    # serve.chat_templates.Templates of the served model: which template an alias may have
        self.packs = None      # serve.engine.ple_packs.PackLibrary: the knowledge packs of the same aliases
        self.writer = None     # serve.engine.lora_writer.Writer: the base model's descriptions and generated aliases

    def other_pack(self, *, geometry, cache, pack, engine_args, files) -> None:
        """Another pack of the same model is in the engine from its next start on: what the constructor took from the pack before."""
        self._geometry, self.cache, self._pack = geometry, cache, pack
        self._engine_args = list(engine_args)
        self.files |= files or {}                 # those of an adapter that came meanwhile stay: they are made for the model's sizes, not for a pack

    # -- reading --
    def registry(self) -> dict:
        """The registry, and in it the aliases of other models that are active for this one (serve/engine/lora_shared.py); `_save` writes it."""
        return with_shared(load_registry(self.path), self.model, self._others())

    def status(self) -> dict[str, dict]:
        """The engine's adapters ({} when the engine is not up or has no LORA command)."""
        if self.engine is None or not hasattr(self.engine, "lora_command"):
            return {}
        try:
            return parse_status(self.engine.lora_command("LORA", 15.0))
        except (OSError, ValueError, RuntimeError, TimeoutError):
            return {}

    def shown(self) -> tuple[dict[str, dict], list[dict]]:
        """`_pool` for a page: the last answer while the engine is too busy for a new one. What changes something asks `status` or `_pool`."""
        if self.engine is None or not hasattr(self.engine, "lora_command"):
            return {}, []
        try:
            return self._shown.get()
        except (OSError, ValueError, RuntimeError, TimeoutError):
            return {}, []

    def prime(self, every_s: float = 2.0) -> None:
        """Have an answer of the engine before the first page asks, on a daemon thread."""
        def loop():
            while not self.shown()[0] and not self._stop.wait(every_s):
                pass
            if self.packs is not None:
                self.packs.prime()
        threading.Thread(target=loop, name="lora-prime", daemon=True).start()

    def replied(self, model: str, looped: bool) -> None:
        """Count a reply of an alias with adapters, and whether it repeated itself (the loop guard stepped in)."""
        name = model.removesuffix(":looped")
        try:
            mix = alias_mix(self.registry(), name)
        except (OSError, ValueError, KeyError):
            return
        if mix:
            with self._replies_lock:
                if (self._replies.get(name) or (None,))[0] != mix:
                    self._replies[name] = [mix, 0, 0]
                self._replies[name][1] += 1
                self._replies[name][2] += looped

    def _loops(self, reg: dict, names: list) -> list[dict]:
        """Of these aliases, as mixed now: the ones that repeated themselves since the server started."""
        with self._replies_lock:
            return [{"alias": n, "replies": seen[1], "loops": seen[2]} for n in names if (seen := self._replies.get(n)) and seen[2] and seen[0] == alias_mix(reg, n)]

    def describe(self) -> dict:
        reg, st = self.registry(), self.shown()[0]
        aliases = {}
        for an, al in reg["aliases"].items():
            for ident in al.get("adapters", []) if "home" not in al else ():      # one of another model stays when the adapter goes
                aliases.setdefault(ident, []).append(an)
        rows = []
        for ident, e in reg["adapters"].items():
            name = engine_name(e, ident)
            eng = st.get(name)
            src, upd = e.get("source") or {}, e.get("update") or {}
            unseated = "no seat" if st and e.get("kind") == "lora" else "absent"
            state = (unseated if eng is None else eng["state"]) if e.get("status") in SERVED else "not served"
            idle = None if eng is None else eng.get("idle_s")
            bits = None if e.get("kind") == "ucen" else bits_of(e)
            choice = e.get("kind") == "lora" and e.get("status") in SERVED and not self.has_experts(ident, e)
            have = (eng and eng["bytes"]) or e.get("engine_bytes")
            # the other choice's tables: what the converter counted once it has, else an estimate: 8-bit is about half, more at a
            # low rank (a scale per output row beside its `rank` bytes)
            known = (e.get("q8_error") or {}).get("bytes8" if bits == 16 else "bytes16")
            ratio = 0.52 + 1 / e["rank"] if e.get("rank") else 0.5
            other = None if not choice else known or (None if not have else round(have * ratio if bits == 16 else have / ratio))
            rows.append({"id": ident, "status": e.get("status"), "kind": e.get("kind"), "load": e.get("load"), "about": e.get("about") or "",
                         "strength": None if e.get("kind") == "ucen" else default_strength(e), "seated": eng is not None,
                         "bits": bits, "bits_choice": choice, "q8_error": e.get("q8_error"), "bits_error": e.get("bits_error"),
                         "table_bytes_other": other,
                         "source": {**({"job": src.get("job"), "version": src.get("version")} if src.get("type") == "trained" else {}),
                                    "type": src.get("type"), "repo": src.get("repo"), "subfolder": src.get("subfolder") or "",
                                    "format": src.get("format")},
                         "targets": e.get("targets") or "", "changes": changes_text(e), "engine_bytes": e.get("engine_bytes"),
                         "revision": src.get("revision") or "", "engine_name": name, "rank": e.get("rank"), "license": e.get("license") or "",
                         "engine": {"state": state, "bit": None if eng is None else eng["bit"],
                                    "vram_bytes": None if eng is None else eng["bytes"] if eng["mapped"] is None else eng["mapped"],
                                    "table_bytes": None if eng is None else eng["bytes"], "devices": None if eng is None else eng["devices"],
                                    "pinned": bool(eng and eng["pinned"]), "idle_s": idle, "loads": None if eng is None else eng["loads"],
                                    "load_ms": None if eng is None else eng["load_ms"], "wait_ms": None if eng is None else eng["wait_ms"],
                                    "last_used": None if idle is None else round(self._clock() - idle)},
                         "aliases": aliases.get(ident, []), "loops": self._loops(reg, aliases.get(ident, [])),
                         "looped": [an for an in aliases.get(ident, []) if looped_value(reg["aliases"][an].get("looped"))],   # (they serve NAME:looped too)
                         "update": {"available": bool(upd.get("available")), "latest": upd.get("latest"),
                                    "checked_at": upd.get("checked_at"), "error": upd.get("error")}})
        seats = {"total": self.seats.capacity() if st else None,
                 "used": sum(not v["hidden"] and n != START_ZERO for n, v in st.items()) if st else None}
        writer = self.writer
        return {"registry": self.path, "base_repo": (reg.get("base") or {}).get("repo") or "", "engine_up": bool(st), "checked_at": self.checked_at, "operation": self.operation, "seats": seats,
                "describing": writer.describing() if writer else None, "describe_errors": writer.errors() if writer else {},
                "adapters": rows}

    # -- aliases (the console's Aliases page) --
    def engine_args(self) -> list:
        if self._engine_args is not None:
            return list(self._engine_args)
        if self.engine is not None:
            spawn = getattr(self.engine, "spawn", None)
            if isinstance(spawn, (tuple, list)) and len(spawn) > 1 and isinstance(spawn[1], (tuple, list)):
                return list(spawn[1])
            args = getattr(self.engine, "args", None)
            if isinstance(args, (tuple, list)):
                return list(args)
        return []

    def r_cap(self) -> int:
        """The engine's live `--lora-r-cap` (engine info, else the engine command line, else its 1024 default)."""
        info = getattr(self.engine, "info", None) or {}
        for key in ("lora_r_cap", "lora-r-cap"):
            value = info.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
            if isinstance(value, str) and value.isdigit() and int(value) > 0:
                return int(value)
        return _int_flag(self.engine_args(), "--lora-r-cap", DEFAULT_R_CAP)

    def _pool(self) -> tuple[dict[str, dict], list[dict]]:
        if self.engine is None or not hasattr(self.engine, "lora_command"):
            return {}, []
        try:
            return parse_pool(self.engine.lora_command("LORA", 15.0))
        except (OSError, ValueError, RuntimeError, TimeoutError):
            return {}, []

    def _alias_row(self, reg: dict, name: str, plan=None) -> dict:
        al = reg["aliases"][name]
        status = al.get("status")
        ads = list(al.get("adapters") or [])
        live = set(getattr(plan, "aliases", {}) or {}) if plan is not None else set()
        served = status in SERVED and (name in live if live else True)
        weights = dict(al.get("weights") or {})
        effective = {i: weights.get(i, default_strength(reg["adapters"][i])) for i in ads
                     if reg["adapters"].get(i, {}).get("kind") == "lora"}
        defaults, looped, away = defaults_of(al), looped_of(al), al.get("elsewhere")
        refused = context_size.refusal(defaults.get("context"), context_size.cells(self.engine)) if away is None else None      # a shared one goes without
        return {"name": name, "adapters": ads, "weights": weights, "effective": effective, "display": al.get("display") or "",
                "purpose": al.get("purpose") or "", "about": al.get("about") or "", "trigger": al.get("trigger") or "",
                "guard": al.get("guard") or "", "instructions": al.get("instructions") or "",
                "skills": list(al.get("skills") or []), "notes": self._alias_notes(al), "note_space": al.get("note_space") or "", "avatar": al.get("avatar") or "", "knowledge": list(al.get("knowledge") or []), "tools": self._alias_tools(al), "status": status, "hidden": bool(al.get("hidden")) or status == "testing",
                "looped": looped, "prefill": al.get("prefill") or ("ucen" if "ucen" in ads else "base"),
                **({"loop_runs": held[1]} if (held := self._held(looped)) else {}),
                "routing_mode": al.get("routing_mode") or "", "auto_eligible": al.get("auto_eligible") or "",
                "defaults": defaults, "generated": al.get("generated"), "served": served and not refused, **({"refused": f"defaults.{refused}"} if refused else {}), "protected": alias_protection(reg, name),
                **({"home": al.get("home", self.model), "models": [al.get("home", self.model), *(away.get("models") or [])], "lacks": self.lacks(defaults),
                    "kept": {"order": adapters_of(al), "adapters": away.get("adapters") or [], "weights": away.get("weights") or {}, "packs": [p["id"] for p in away.get("packs") or [] if p.get("on")]}} if away is not None else {}),
                **({"chat_template_problem": why} if self.chat_templates is not None and (why := self.chat_templates.problem(defaults.get("chat_template"))) else {})}

    def _held(self, looped) -> tuple[int, int] | None:
        """(the passes an alias with `looped` asks for, the passes the running engine gives its replies), when they differ; else None.
        True asks for the passes of the setting `loop-depth`."""
        least, most = loop_range(getattr(self.engine, "info", None) or {})
        asked = (self.loop_choices() or {}).get("default") if looped is True else looped
        if not most or type(asked) is not int or not asked:
            return None
        runs = loop_passes(asked, 0, least, most)
        return (asked, runs) if runs != asked else None

    def _tool_defaults(self) -> dict[str, bool]:
        return self.system_tools.defaults() if self.system_tools is not None else {}

    def _alias_notes(self, al: dict) -> bool:
        """Whether the alias uses the saved notes. The switch `notes` among its `tools` is this same one: off is kept in `notes`, as ever, on against a default of
        off in `tools`."""
        return al.get("notes") is not False and (al.get("tools") or {}).get("notes", self._tool_defaults().get("notes", True))

    def _alias_tools(self, al: dict) -> dict[str, bool]:
        """What the alias has otherwise than the tools' defaults; a tool that is gone is left out."""
        defaults = self._tool_defaults()
        said = {**(al.get("tools") or {}), "notes": self._alias_notes(al)}
        return {name: on for name, on in said.items() if name in defaults and on != defaults[name]}

    def aliases(self) -> dict:
        """The registry's aliases with their stacks, metadata and whether the running alias table serves them. `others`: those of the other models that are
        not active for this one."""
        reg = self.registry()
        plan = self._plan()
        rows = [self._alias_row(reg, name, plan) for name in reg["aliases"]]
        _, arena = self.shown()
        info = getattr(self.engine, "info", None) or {}
        return {"aliases": rows, "base": base_alias_name(reg), "r_cap": self.r_cap(), "arena": arena, "context_choices": context_size.choices(context_size.cells(self.engine), self.folds), **({"modes": True} if info.get("modes") else {}),
                **({"missed_q2": True} if info.get("missed_q2") else {}), **({"layer_runs": int(info["runs"])} if info.get("runs") else {}), **({"thinking_switch": True} if self.thinking_switch() else {}), **({"loop_guard": mode} if (mode := self.loop_guard()) else {}),
                **({"loop": loop} if (loop := self.loop_choices()) else {}),
                **({"model": {"id": self.model, "title": self.title}, "others": [lib._rows_away(reg) for lib in self.others.values()]} if self.others else {}),
                "expert_modes": expert_modes.LIBRARY.rows() if expert_modes.LIBRARY is not None else []}

    def _rows_away(self, used: dict) -> dict:
        """This model's part of `others` in the answer of the running one's library, whose registry is `used`."""
        out = {"id": self.model, "title": self.title, "base": None, "aliases": []}
        try:
            reg = self.registry()
        except (OSError, ValueError) as e:
            return {**out, "error": str(e)[:200]}
        active = {n for n, al in used["aliases"].items() if al.get("home") == self.model}
        return {**out, "base": base_alias_name(reg), "aliases": [{**self._alias_row(reg, n), "served": False} for n in reg["aliases"] if n not in active]}

    def note_spaces(self) -> dict[str, list[str]]:
        """{namespace: the aliases whose notes are there} (serve/note_spaces.py); the shared notes are not in it."""
        out: dict[str, list[str]] = {}
        for name, al in self.registry()["aliases"].items():
            if space := al.get("note_space"):
                out.setdefault(space, []).append(name)
        return out

    def avatars(self) -> dict[str, str]:
        """{alias: the avatar that was picked for it}, for the model list; the others' follow from their names (ui/src/lib/avatar.ts)."""
        try:
            return {name: al["avatar"] for name, al in self.registry()["aliases"].items() if al.get("avatar")}
        except (OSError, ValueError):
            return {}

    def sources(self) -> dict[str, dict]:
        """{id: document} of the knowledge sources there are (serve/knowledge)."""
        center = self.system_tools.knowledge if self.system_tools is not None else None
        return {d["id"]: d for d in center.store.sources()} if center is not None else {}

    def check_knowledge(self, value) -> list[str]:
        """A list of knowledge sources to look things up in, of an alias or a request; ValueError for a bad one."""
        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
            raise ValueError("knowledge: a list of ids of knowledge sources")
        if value and (gone := [x for x in value if x not in self.sources()]):
            raise ValueError(f"knowledge: no source {gone[0][:60]!r} on this server")
        return list(dict.fromkeys(value))

    def knowledge(self) -> dict[str, list[str]]:
        """{source: the aliases that look things up in it}."""
        out: dict[str, list[str]] = {}
        for name, al in self.registry()["aliases"].items():
            for ident in al.get("knowledge") or []:
                out.setdefault(ident, []).append(name)
        return out

    def drop_knowledge(self, ident: str) -> None:
        """A knowledge source is deleted: it leaves the aliases' lists, also of the models that are not in use."""
        for lib in self.others.values():
            lib.drop_knowledge(ident)
        if ident not in self.knowledge():
            return
        with self.held_op():
            reg = self.registry()
            new = copy.deepcopy(reg)
            for al in new["aliases"].values():
                if ident in (al.get("knowledge") or []):
                    al["knowledge"] = [i for i in al["knowledge"] if i != ident]
                    if not al["knowledge"]:
                        del al["knowledge"]
            self.commit(reg, new)

    def alias_meta(self, name: str) -> dict:
        """The registry alias's prompt extras for a request that names it (the alias, or its NAME:looped / NAME-512k
        form): {instructions, skills, notes, note_space, knowledge, tools}. Empty for an unknown alias."""
        try:
            aliases = self.registry()["aliases"]
        except (OSError, ValueError):
            return {"instructions": "", "skills": [], "notes": True}
        base = name[:-len(":looped")] if isinstance(name, str) and name.endswith(":looped") else name
        cands = [name, base]
        if isinstance(base, str) and base.endswith(LONG_ALIAS_SUFFIX):
            cands.append(base[:-len(LONG_ALIAS_SUFFIX)])
        for c in cands:
            if isinstance(c, str) and c in aliases:
                al = aliases[c]
                return {"instructions": al.get("instructions") or "", "skills": list(al.get("skills") or []), "notes": al.get("notes") is not False, "note_space": al.get("note_space") or "", "knowledge": list(al.get("knowledge") or []), "tools": al.get("tools") or {}}
        return {"instructions": "", "skills": [], "notes": True}

    @staticmethod
    def _num_text(v):
        return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)

    def _alias_check(self, reg: dict, spec, name, *, creating: bool, current: dict | None) -> dict:
        errors, warnings = [], []
        if not isinstance(spec, dict):
            return {"ok": False, "errors": ["send a JSON object"], "warnings": [], "entry": None}
        allowed = {"name", "adapters", "display", "purpose", "about", "trigger", "status", "looped", "weights",
                   "instructions", "skills", "notes", "note_space", "avatar", "knowledge", "tools", "defaults"}
        extra = sorted(set(spec) - allowed)
        if extra:
            errors.append("send only " + ", ".join(sorted(allowed)) + f" (got {', '.join(extra)})")
        if not isinstance(name, str) or not NAME.fullmatch(name):
            errors.append('name: letters, digits, "-", "_" or "."')
        elif creating:
            base = base_alias_name(reg)
            if protected_name(reg, name) or (base and name == base) or name.startswith("canary-"):
                errors.append(f"name {name!r}: a reserved base/internal/canary alias")
            elif name in reg["aliases"]:
                errors.append(f"name {name!r}: an alias with this name already exists")
        else:
            if current is None:
                errors.append(f"alias {name!r} does not exist")
            else:
                prot = alias_protection(reg, name)
                if prot:
                    errors.append(f"alias {name!r} is {prot} and cannot be edited")
        if "adapters" in spec:
            ads = spec["adapters"]
        elif current is not None:
            ads = adapters_of(current)
        else:
            ads = []
        if not isinstance(ads, list) or not all(isinstance(x, str) for x in ads):
            errors.append("adapters: a list of adapter ids")
            ads = []
        unique, seen, away = [], {}, (current or {}).get("elsewhere")
        kept = []                               # of a shared alias: what this model does not have, and it has for another one
        for ident in ads:
            if ident in seen:
                errors.append(f"adapters: {ident!r} is listed twice")
                continue
            seen[ident] = True
            if ident in ((away or {}).get("adapters") or ()):
                kept.append(ident)
                continue
            unique.append(ident)
            e = reg["adapters"].get(ident)
            if e is None:
                errors.append(f"adapter {ident!r} does not exist")
            elif e.get("status") not in SERVED:
                errors.append(f"adapter {ident!r} is not served (status {e.get('status')})")
        if "weights" in spec:
            raw_w = spec["weights"]
            if not isinstance(raw_w, dict):
                errors.append("weights: an object {adapter: number}")
                raw_w = {}
        elif current is not None and (had_w := {**((away or {}).get("weights") or {}), **(current.get("weights") or {})}):
            raw_w = {k: v for k, v in had_w.items() if k in seen}   # dropped adapters lose their weight
        else:
            raw_w = {}
        clean_w = {}
        for k, v in raw_w.items():
            if not isinstance(k, str) or k not in seen:
                errors.append(f"weights: {k!r} is not one of the alias's adapters")
                continue
            e = reg["adapters"].get(k)
            if e is not None and e.get("kind") == "ucen":
                errors.append(f"weights.{k}: a ucen adapter has no weight")
                continue
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                errors.append(f"weights.{k}: a number")
                continue
            if not 0.0 <= float(v) <= 4.0:
                errors.append(f"weights.{k}: outside [0, 4]")
                continue
            w = float(v)
            if away is None and w == default_strength(e or {}):          # (another model may have another default)
                continue
            if w > 1.5:
                warnings.append(f"adapter {k!r}: weight {self._num_text(w)} is above 1.5 and may degrade output")
            if w == 0.0:
                warnings.append(f"adapter {k!r}: weight 0 turns the adapter off")
            clean_w[k] = w
        lm_head, routed, ranks = [], [], {}
        for ident in unique:
            e = reg["adapters"].get(ident)
            if e is None or e.get("status") not in SERVED or e.get("kind") == "ucen":
                continue
            mods = alias_modules(e)
            if "lm_head" in mods:
                lm_head.append(ident)
            if any(m == "experts" or m.startswith("experts.") for m in mods):
                routed.append(ident)
            rank = e.get("rank")
            if isinstance(rank, bool) or not isinstance(rank, (int, float)) or not math.isfinite(rank) or rank <= 0:
                warnings.append(f"adapter {ident!r}: no rank in the registry; its packed rank was not checked")
            elif not mods:
                warnings.append(f"adapter {ident!r}: no target modules in the registry; its packed rank was not checked")
            else:
                for m in mods:
                    ranks[m] = ranks.get(m, 0) + rank
        if len(lm_head) > 1:
            errors.append("at most one adapter targeting lm_head may be in a stack: " + ", ".join(lm_head))
        if len(routed) > 1:
            errors.append("at most one routed-expert adapter (targets experts.*) may be in a stack: " + ", ".join(routed))
        r_cap = self.r_cap()
        for m, total in sorted(ranks.items()):
            if total > r_cap:
                errors.append(f"packed rank for {m} is {self._num_text(total)}, over the engine's --lora-r-cap {r_cap}")
        st, arena = self.shown()                # not `_pool`: a busy engine answers between two chunks of a prompt, 5 to 30 s later, and somebody waits at a form
        if not arena:
            warnings.append("the engine reports no LoRA arena; the stack's table fit was not checked")
        else:
            per_card = {a["dev"]: 0 for a in arena}
            for ident in unique:
                e = reg["adapters"].get(ident)
                if e is None or e.get("status") not in SERVED or e.get("kind") == "ucen":
                    continue
                eng = st.get(engine_name(e, ident))
                devs = device_bytes(eng.get("devices")) if isinstance(eng, dict) else {}
                if devs:
                    for dev, b in devs.items():
                        if dev in per_card:
                            per_card[dev] += b
                        else:
                            warnings.append(f"adapter {ident!r}: CUDA{dev} is not in the reported LoRA arena")
                else:
                    b = eng.get("bytes") if isinstance(eng, dict) else None
                    if not isinstance(b, (int, float)) or isinstance(b, bool) or b <= 0:
                        b = e.get("engine_bytes")
                    if isinstance(b, (int, float)) and not isinstance(b, bool) and b > 0:
                        if len(per_card) == 1:
                            per_card[next(iter(per_card))] += int(b)
                        else:
                            for dev in per_card:
                                per_card[dev] += int(b)
                            warnings.append(f"adapter {ident!r}: per-card table bytes are not reported; counted on every card")
                    else:
                        warnings.append(f"adapter {ident!r}: table size is not reported; arena fit not checked")
            for a in arena:
                total_bytes = int(round(a["total_mib"] * 1048576))
                used = per_card.get(a["dev"], 0)
                if used > total_bytes:
                    errors.append(f"the stack's tables need {used / 1048576:.1f} MiB on CUDA{a['dev']} but the LoRA arena holds {a['total_mib']:g} MiB")
        vals = {}
        for k in ("display", "purpose", "about", "trigger"):
            if k in spec:
                v = spec[k]
                if v is None:
                    v = ""
                if not isinstance(v, str):
                    errors.append(f"{k}: a string")
                    v = ""
                vals[k] = v
            elif current is not None:
                vals[k] = current.get(k) or ""
            else:
                vals[k] = "explicit alias only" if k == "trigger" else ""
        status = spec.get("status", current.get("status") if current is not None else "live")
        if status not in ("live", "testing"):
            errors.append('status: "live" or "testing" (testing is hidden)')
        hidden = status == "testing"
        if "looped" in spec:
            looped = spec["looped"]
        elif current is not None and status == "live":
            looped = looped_of(current)
        else:
            looped = False
        if looped_value(looped) is not looped:
            errors.append(f"looped: false, true or a number of passes from 2 to {MOST_PASSES}")
            looped = False
        elif looped and status != "live":
            errors.append("looped: only a live, listed alias can opt into :looped")
        elif looped and not (away is not None and looped == looped_of(current)):
            info = getattr(self.engine, "info", None) or {}
            if "loop" in info and loop_info(info) < 2:
                errors.append("looped: the engine was started without the loop (loop depth 1)")
            if type(looped) is int and looped > (top := getattr(self.engine, "loop_most", MOST_PASSES)):
                errors.append(f"looped: the loop file of this model has no {looped} passes; {top} is the most")
            elif held := self._held(looped):
                asked, runs = held
                warnings.append(f"looped: the engine runs {runs} passes, so the replies of :looped run {runs}, not {asked}"
                                + (f"; {asked} counts from the engine's next start" if asked > runs else ""))
        # alias instructions (system prompt injection) and attached skills (lazy or force-loaded)
        if "instructions" in spec:
            raw_i = spec["instructions"]
            if raw_i is None:
                raw_i = ""
            if not isinstance(raw_i, str):
                errors.append("instructions: a string")
                raw_i = ""
            instructions = raw_i.strip()
            if len(instructions) > skills_mod.MAX_INSTRUCTIONS:
                errors.append(f"instructions: {len(instructions)} characters, over the "
                              f"{skills_mod.MAX_INSTRUCTIONS}-character limit")
        elif current is not None:
            instructions = current.get("instructions") or ""
        else:
            instructions = ""
        if "skills" in spec:
            raw_sk = spec["skills"]
        elif current is not None:
            raw_sk = current.get("skills") or []
        else:
            raw_sk = []
        clean_sk, forced_bytes, skill_lib = [], 0, None
        if not isinstance(raw_sk, list):
            errors.append('skills: a list of skill ids, or {"id": ..., "force": true} objects')
            raw_sk = []
        seen_sk = set()
        for item in raw_sk:
            if isinstance(item, str):
                sid, force = item, False
            elif isinstance(item, dict):
                extra_sk = sorted(set(item) - {"id", "force"})
                if extra_sk:
                    errors.append(f"skills: unknown field(s) {', '.join(extra_sk)} in an attached skill")
                sid, force = item.get("id"), item.get("force", False)
                if not isinstance(sid, str) or not sid.strip():
                    errors.append("skills: each attached skill needs an id")
                    continue
                if not isinstance(force, bool):
                    errors.append(f"skills.{sid}: force is true or false")
                    force = False
            else:
                errors.append("skills: each entry is a skill id or {id, force}")
                continue
            sid = sid.strip()
            if sid in seen_sk:
                errors.append(f"skills: {sid!r} is listed twice")
                continue
            seen_sk.add(sid)
            if skill_lib is None:
                skill_lib = self.skills
                if skill_lib is None:
                    skill_lib = skills_mod.SkillsLibrary()
            try:
                entry_sk = skill_lib.get(sid)
            except (OSError, ValueError) as exc:
                errors.append(f"skills: the skills library cannot be read: {str(exc)[:120]}")
                entry_sk = None
            if entry_sk is None:
                errors.append(f"skills: {sid!r} is not in the skills library")
            elif force:
                try:
                    forced_bytes += len(skill_lib.force_text(sid).encode("utf-8"))
                except (OSError, ValueError) as exc:
                    errors.append(f"skills.{sid}: cannot read SKILL.md: {str(exc)[:100]}")
            clean_sk.append({"id": sid, "force": True} if force else sid)
        if forced_bytes > skills_mod.MAX_FORCED_BYTES:
            errors.append(f"skills: forced skill text is {forced_bytes} bytes, over the "
                          f"{skills_mod.MAX_FORCED_BYTES}-byte cap")
        preset, had = self._tool_defaults(), self._alias_notes(current or {})
        tools = spec.get("tools", self._alias_tools(current or {}))      # the system tools it has otherwise than by default, which alone are stored
        if not isinstance(tools, dict) or not all(isinstance(on, bool) for on in tools.values()):
            errors.append("tools: an object of tool names, each true or false")
            tools = {}
        if unknown := sorted(set(tools) - set(preset)):
            errors.append(f"tools: no such tool: {', '.join(unknown)[:200]}")
        notes = tools.get("notes", preset.get("notes", True))      # the saved notes in its requests
        if "notes" in spec and ("tools" not in spec or spec["notes"] != had):      # a form that sends both means the one it changed
            notes = spec["notes"]
        if not isinstance(notes, bool):
            errors.append("notes: true or false")
        tools = {k: on for k, on in {**tools, "notes": notes}.items() if k in preset and on != preset[k]}
        try:
            note_space = space_name(spec.get("note_space", (current or {}).get("note_space")))
        except ValueError as e:
            errors.append(f"note_space: {e}")
            note_space = ""
        avatar = spec.get("avatar", (current or {}).get("avatar", ""))
        if avatar != "" and not (isinstance(avatar, str) and AVATAR.fullmatch(avatar)):
            errors.append('avatar: a shape and a colour as "mug/teal", or "" for the one that follows from the name')
            avatar = ""
        try:
            knowledge = self.check_knowledge(spec.get("knowledge", []) if "knowledge" in spec else [i for i in (current or {}).get("knowledge") or [] if i in self.sources()])
        except ValueError as e:
            errors.append(str(e))
            knowledge = []
        had_defaults = defaults_of(current or {})
        defaults = spec.get("defaults", had_defaults) or {}
        try:
            alias_defaults("alias", defaults)
        except AdapterError as e:
            errors.append(str(e).removeprefix("aliases.alias."))
            defaults = {}
        if self.away:
            moved = [k for k in ENGINE_SETTINGS if defaults.get(k) not in (None, had_defaults.get(k))]
            errors += [f"{k}: can be changed while {self.title} is in use only" for k in [f"defaults.{k}" for k in moved] + ["looped"] * (bool(looped) and looped != looped_of(current or {}))]
        elif (away is None or defaults.get("context") != had_defaults.get("context")) and (refused := context_size.refusal(defaults.get("context"), context_size.cells(self.engine))):
            errors.append(f"defaults.{refused}")
        if (mode := defaults.get("expert_mode")) not in (None, had_defaults.get("expert_mode")) and not self.away and not expert_modes.known(mode):
            errors.append(f"defaults.expert_mode: no list {mode!r} on this server")
        if (lead := defaults.get("thinking_template")) != had_defaults.get("thinking_template") and (gone := thinking_templates.unknown(lead)):
            errors.append(f"defaults.thinking_template: no template {gone[0]!r} on this server")
        if (shape := defaults.get("chat_template")) not in (None, had_defaults.get("chat_template")) and self.chat_templates is not None and (why := self.chat_templates.refusal(shape)):
            errors.append(f"defaults.chat_template: {why}")
        warnings += _left_out(defaults, bool(looped), routed)
        entry = None
        if creating:
            entry = {"adapters": list(unique), "hidden": hidden, "display": vals["display"], "purpose": vals["purpose"],
                     "status": status, "adapter_check": "OK", "routing_mode": "explicit", "auto_eligible": "no",
                     "about": vals["about"] or vals["purpose"], "trigger": vals["trigger"], "guard": "",
                     "defaults": defaults, "looped": looped, "prefill": "ucen" if "ucen" in unique else "base"}
            if instructions:
                entry["instructions"] = instructions
            if clean_sk:
                entry["skills"] = clean_sk
            if clean_w:
                entry["weights"] = clean_w
        elif current is not None:
            entry = copy.deepcopy(current)
            entry["adapters"] = list(unique)
            entry["hidden"] = hidden
            for k in ("display", "purpose", "about", "trigger"):
                entry[k] = vals[k]
            entry["status"] = status
            entry["looped"] = looped
            entry["defaults"] = defaults
            entry["prefill"] = "ucen" if "ucen" in unique else "base"
            if instructions:
                entry["instructions"] = instructions
            else:
                entry.pop("instructions", None)
            if clean_sk:
                entry["skills"] = clean_sk
            else:
                entry.pop("skills", None)
            if here_w := {i: w for i, w in clean_w.items() if i not in kept}:
                entry["weights"] = here_w
            else:
                entry.pop("weights", None)
            if away is not None:
                entry["elsewhere"] |= {"order": list(seen), "adapters": kept, "weights": {i: w for i, w in clean_w.items() if i in kept}}
                settle(entry, current, defaults, looped)
        if entry is not None:
            entry.pop("notes", None)
            entry.pop("tools", None)
            entry.pop("note_space", None)
            entry.pop("knowledge", None)
            entry.pop("avatar", None)
            if avatar:
                entry["avatar"] = avatar
            if knowledge:
                entry["knowledge"] = knowledge
            if note_space:
                entry["note_space"] = note_space
            if notes is False and preset.get("notes", True):
                entry["notes"] = False
            if tools := {k: on for k, on in tools.items() if k != "notes" or on}:
                entry["tools"] = tools
        return {"ok": not errors, "errors": errors, "warnings": warnings, "entry": entry, "name": name,
                "adapters": list(unique), "weights": clean_w, "status": status, "hidden": hidden, "looped": looped,
                "instructions": instructions, "skills": clean_sk, "notes": notes, "note_space": note_space, "avatar": avatar, "knowledge": knowledge, "tools": tools,
                "packed_rank": ranks, "r_cap": r_cap, "lm_head": lm_head, "routed_expert": routed, "arena": arena}

    def validate_alias(self, spec, name=None, creating: bool | None = None) -> dict:
        reg = self.registry()
        nm = name if name is not None else (spec.get("name") if isinstance(spec, dict) else None)
        current = reg["aliases"].get(nm) if isinstance(nm, str) else None
        if creating is None:
            creating = True                                   # validate as a new alias unless the caller says it edits one
        if creating:
            nm = spec.get("name") if isinstance(spec, dict) else name
            current = reg["aliases"].get(nm) if isinstance(nm, str) else None
        chk = self._alias_check(reg, spec, nm, creating=creating, current=None if creating else current)
        return {k: v for k, v in chk.items() if k != "entry"}

    @contextlib.contextmanager
    def held_op(self):
        """The library's one operation at a time and its registry, held for a change made at once; Busy when another runs."""
        if not self._op.acquire(blocking=False):
            running = self.operation or {}
            raise Busy(f"another operation is running ({running.get('kind')} {running.get('adapter')})")
        try:
            with self._rw:
                yield
        finally:
            self._op.release()

    def commit(self, reg: dict, new: dict) -> None:
        """Save `new` in the place of `reg` and serve its aliases; `reg` again when that fails."""
        try:
            parse_plan(*expand_registry(new))
        except AdapterError as e:
            raise Refused(str(e)) from None
        self._save(new, reg)
        try:
            self._install(new)
        except BaseException:
            self._save(reg, new)
            with contextlib.suppress(BaseException):
                self._install(reg)
            raise

    def _alias_write(self, kind: str, name: str, spec, creating: bool, extra: dict | None = None) -> dict:
        with self.held_op():
            reg = self.registry()
            current = None if creating else reg["aliases"].get(name)
            if not creating and current is None:
                raise Refused(f"no alias {name!r}")
            if not creating and isinstance(spec, dict) and "name" in spec and spec["name"] != name:
                raise Refused("name: an alias cannot be renamed; create a new one and delete this one")
            chk = self._alias_check(reg, spec, name, creating=creating, current=current)
            if not chk["ok"]:
                raise Refused("; ".join(chk["errors"]))
            newreg = copy.deepcopy(reg)
            newreg["aliases"][name] = {**chk["entry"], **(extra or {})}
            self.commit(reg, newreg)
            return self._alias_row(newreg, name, self._plan())

    def create_alias(self, spec: dict, extra: dict | None = None) -> dict:
        """`extra`: registry fields the form does not send (a generated alias's "generated")."""
        name = spec.get("name") if isinstance(spec, dict) else None
        return self._alias_write("alias-add", name, spec, True, extra)

    def update_alias(self, name: str, spec: dict) -> dict:
        return self._alias_write("alias-update", name, spec, False)

    def delete_alias(self, name: str) -> dict:
        with self.held_op():
            reg = self.registry()
            if name not in reg["aliases"]:
                raise Refused(f"no alias {name!r}")
            prot = alias_protection(reg, name)
            if prot:
                raise Refused(f"alias {name!r} is {prot} and cannot be deleted")
            if home := reg["aliases"][name].get("home"):
                self.others[home].delete_alias(name)
                self._install(self.registry())
                return {"name": name, "deleted": True}
            newreg = copy.deepcopy(reg)
            del newreg["aliases"][name]
            self.commit(reg, newreg)
            return {"name": name, "deleted": True}

    def test_prompts(self, spec: dict, n: int = 5) -> dict:
        """Ask the base alias (greedy, thinking off), or the one chosen for it, for n short test prompts for an alias, from its and its adapters' text."""
        if not isinstance(spec, dict):
            raise Refused("send a JSON object")
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 20:
            raise Refused("n: a whole number from 1 to 20")
        reg = self.registry()
        name = spec.get("name")
        if "adapters" in spec:
            ads = spec.get("adapters")
            if not isinstance(ads, list) or not all(isinstance(x, str) for x in ads):
                raise Refused("adapters: a list of adapter ids")
            for ident in ads:
                e = reg["adapters"].get(ident)
                if e is None or e.get("status") not in SERVED:
                    raise Refused(f"adapter {ident!r} is not served")
            meta = {k: spec.get(k) or "" for k in ("about", "purpose", "trigger", "display")}
            display = spec.get("display") or name or "the alias"
        else:
            if not isinstance(name, str) or name not in reg["aliases"]:
                raise Refused(f"no alias {name!r}")
            al = reg["aliases"][name]
            ads = list(al.get("adapters") or [])
            meta = al
            display = al.get("display") or name
        lines = [f"Alias: {name}" + (f" ({display})" if display and display != name else "")]
        for k in ("about", "purpose", "trigger"):
            v = meta.get(k)
            if isinstance(v, str) and v.strip():
                lines.append(f"{k}: {v.strip()[:300]}")
        for ident in ads:
            e = reg["adapters"].get(ident) or {}
            bits = [v.strip()[:240] for k in ("about", "reason", "notes") if isinstance((v := e.get(k)), str) and v.strip()]
            if bits:
                lines.append(f"- adapter {ident}: " + " | ".join(bits))
        prompt = (f"Write exactly {n} short, varied user test prompts to compare the base model with an alias. "
                  "Each prompt is one natural request that would show whether the alias's adapters change the answer. "
                  f"Answer with only a JSON array of {n} strings, no commentary.\n\n" + "\n".join(lines))
        base = self._base_alias(reg)
        if not base:
            raise Refused("the registry has no base alias to ask")
        if self._ask is None:
            raise RuntimeError("no ask: the library has no way to ask the model")
        job = self.tests_by
        try:
            text = self._ask(job.turn(), prompt, max_tokens=max(256, 96 * n), own=job.own) if job else self._ask(base, prompt, max_tokens=max(256, 96 * n))
        except TypeError as e:
            if "max_tokens" not in str(e):
                raise
            text = self._ask(base, prompt)
        prompts = parse_prompts(text, n)
        if not prompts:
            raise RuntimeError("the model returned no test prompts")
        return {"alias": name, "base": base, "prompts": prompts}

    # -- one operation at a time --
    def start(self, kind: str, ident: str, fn, first=None) -> dict:
        """Run `fn(step)` on a thread as the one operation. Busy when another runs, except that an update or add arriving during a
        revision check (the periodic one or POST /v1/lora/check; it only reads) waits up to `check_wait_s` for the check to end, and a
        check arriving during a check is that check (its operation is returned). `first()`, when given, runs here once the operation
        is ours; if it raises, there is no operation."""
        if not self._op.acquire(blocking=False):
            running = self.operation or {}
            what = f"another operation is running ({running.get('kind')} {running.get('adapter')})"
            if running.get("kind") != "check" or running.get("state") != "running":
                raise Busy(what)
            if kind == "check":
                return running
            if not self._op.acquire(timeout=self.check_wait_s):
                raise Busy(f"{what}: still running after {self.check_wait_s:g} s")
        if first is not None:
            try:
                first()
            except BaseException:
                self._op.release()
                raise
        if self.background is not None and kind != "check":
            self.background.drop_held()             # a held call would keep its adapters loaded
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
        name = self._name(ident)
        with self.seats.hold(lambda: [name]):
            return self.cmd(f"LORA LOAD {name}")

    def unload(self, ident: str) -> list[str]:
        name = self._name(ident)
        if name not in self.seats.sync():
            return [f"OK {name} holds no seat"]
        return self.cmd(f"LORA UNLOAD {name}")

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
            self._save(reg)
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
        strength = 1.0 if spec.get("strength") is None else _number(spec["strength"], "strength")
        about = "" if spec.get("about") is None else _about(spec["about"])
        bits = 16 if spec.get("bits") is None else _bits(spec["bits"])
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
        return self.start("add", ident, lambda step: self._add(ident, repo, spec.get("revision"), sub, file, alias, step, strength, about, bits))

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
            audit = audit or (lambda d, strength=1.0: lora_audit.audit(d, self._pack() if self._pack else None, strength=strength,
                                                                        expected_base=(self.registry().get("base") or {}).get("repo")))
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
        for prompt in (CANARY_PROMPT, *CANARY_MORE):
            out, ref = self._ask(alias, prompt), self._ask(base, prompt)
            why = judge_canary(ref, out, allow_same)
            if why is None or judge_canary(ref, out, True) is not None:     # accepted, or refused for more than being the same
                break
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
            with self.seats.cv:                   # a request reads one table for its adapters and its mask
                self._replan(plan, kv)

    # -- seating (serve.engine.lora_seats calls these) --
    def kv_flags(self) -> dict:
        """engine name -> whether the adapter changes the K/V."""
        return {**self._kv(), **self._file_kv}

    def add_engine(self, name: str) -> None:
        """`LORA ADD` the adapter the engine knows as `name` (pinned when the registry says so)."""
        entry = next((e for i, e in self.registry()["adapters"].items() if engine_name(e, i) == name), None)
        if name not in self.files:
            if entry is None or not entry.get("path"):
                raise ValueError(f"no file for adapter {name}")
            self._converted(name, entry["path"], bits_of(entry))
        self._add_engine(name, self.files[name], name in self._pin_next or bool(entry and entry.get("load") == "pinned"))

    def _converted(self, name: str, peft, bits: int = 16) -> Path:
        """The engine's file of a registry adapter (at strength 1.0, at `bits`), remembered under its engine name."""
        efile, self._file_kv[name] = self._convert(Adapter(name, "lora", str(peft), 1.0, bits), self._geometry(), Path(self.cache))
        if bits == 8 and self._file_experts(str(efile)):
            raise RuntimeError("a routed-expert adapter is 8-bit inside already: use it without bits")
        self.files[name] = str(efile)
        return efile

    def _add_engine(self, name: str, file: str, pinned: bool) -> int:
        reply = self.cmd(f"LORA ADD {name} {file}" + (" pin" if pinned else ""), 300.0)
        m = re.search(r"\bbit[ =](\d+)", " ".join(reply))
        if not m:
            raise RuntimeError(f"LORA ADD answered {reply!r}, no bit")
        return int(m.group(1))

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
            self._save(reg)
            return reg

    def _update(self, ident: str, sha: str, step) -> None:
        e = self.registry()["adapters"][ident]
        src, old, bits = e["source"], engine_name(e, ident), bits_of(e)
        new = self._new_name(ident, sha[:8], bits)
        peft, files = self._stage(ident, src["repo"], sha, src.get("subfolder") or "", src.get("file") or "", step,
                                 float(e.get("strength", 1.0)), bool(e.get("rslora")))

        def changes(t):
            t.update(previous={"revision": src.get("revision"), "path": e.get("path"), "engine_name": old},
                     update={"latest": sha, "available": False, "checked_at": utc(), "error": None})
            t["source"] = {**t["source"], "revision": sha, "files": files}
        try:
            self._switch(ident, new, peft, bits, step, changes)
        except BaseException as ex:
            self._discard(peft)
            self._record_error(ident, str(ex))
            raise

    def _add(self, ident: str, repo: str, sha: str | None, sub: str, file: str, alias: str, step,
             strength: float = 1.0, about: str = "", bits: int = 16, local: dict | None = None) -> None:
        """`local`: audited files already in place instead of a download (lora_trained: peft, files, rev, what of the
        entry differs, and the adapters its alias stacks under this one)."""
        if not sha:
            step("resolving the repo head")
            sha = self._http(f"https://huggingface.co/api/models/{repo}").get("sha")
            if not isinstance(sha, str) or not SHA40.fullmatch(sha):
                raise RuntimeError("the HF API gave no commit")
        reg = self.registry()
        if ident in reg["adapters"] or alias in reg["aliases"]:
            raise RuntimeError(f"{ident} or {alias} was added meanwhile")
        peft, files = self._stage(ident, repo, sha, sub, file, step, strength) if local is None else \
            (local["peft"], local["files"])
        # a name the engine may still hold (a removed adapter of this id) is not reused: it can hold other weights
        name = self._new_name(ident, sha[:8] if ident in self.files or ident in self.status() else "", bits)
        switched = False
        try:
            step("converting for the engine")
            efile = self._converted(name, peft, bits)
            kv = {name: self._file_kv[name]}
            step(f"adding {name} to the engine")
            try:
                facts = module_facts(str(efile))
            except (OSError, struct.error, AdapterError):
                facts = {}
            if not about and self.writer and local is None:        # a trained one has no model card
                step("describing it from its model card")
                about = self.writer.about_of(repo, sha, sub)
            entry = {**facts, "status": "testing", "kind": "lora", "load": "lazy",
                     "source": {"type": "hf", "repo": repo, "revision": sha, "subfolder": sub, "format": "gguf" if file else "peft",
                                **({"file": file} if file else {}), "files": files},
                     "path": str(peft), "strength": strength, "engine_bytes": efile.stat().st_size, "reason": "added from the LoRA page",
                     "about": about, "notes": "", "checked": utc()[:10], "update": {"latest": sha, "checked_at": utc(), "available": False},
                     **({"bits": 8, "q8_error": self._q8_error(name, peft)} if bits == 8 else {}),
                     **({"engine_name": name} if name != ident else {}), **(local["entry"] if local else {})}
            al = {"adapters": [*(local["adapters"] if local else ()), ident], "hidden": True, "display": alias, "purpose": "testing", "status": "testing",
                  "routing_mode": "manual", "auto_eligible": "no", "about": "", "trigger": "", "guard": "", "defaults": (local or {}).get("defaults") or {}, "looped": False, "prefill": "base"}
            with self.seats.hold(lambda: [name]):
                trial = copy.deepcopy(reg)
                trial["adapters"][ident], trial["aliases"][alias] = entry, al
                self._install(trial, kv)
                switched = True
                self._canary(alias, self._base_alias(reg), bool((entry.get("canary") or {}).get("allow_same")), step)

                def put(r):
                    r["adapters"][ident], r["aliases"][alias] = entry, al
                step("writing the registry")
                self._write(put)
        except BaseException:
            if switched:
                self._install(reg, {})
            self.seats.retire(name)
            self._discard(peft)
            raise

    def _record_error(self, ident: str, message: str) -> None:
        try:
            self._write(lambda r: r["adapters"][ident].setdefault("update", {}).update(error=f"update failed {utc()}: {message[:300]}"))
        except (OSError, KeyError, ValueError):
            pass

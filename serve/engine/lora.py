"""LoRA adapters for a model entry: the config's `adapters`/`aliases`, and the engine's LoRA file made from a PEFT adapter.

A model entry declares each adapter once and each alias as a list of them (docs: serve/README.md, "LoRA adapters"):

    "adapters": {"ucen": {"kind": "ucen"},
                 "multilingual": {"kind": "lora", "path": "/srv/.../multilingual", "strength": 1.0}},
    "aliases":  {"qwen4-35b-multi": ["multilingual"], "qwen4": {"adapters": [], "hidden": true}}

A `lora` adapter is a PEFT directory: only `adapter_config.json` and `adapter_model.safetensors` are read, as data (no
code, tokenizer or template of the repo is used). It is converted once into the engine's file (`--lora NAME=FILE`,
the engine's own LoRA file format): each module in the pack's tensor order, alpha / r x strength folded
into its scale, A and B as BF16. The file is cached by the hash of its inputs. A `ucen` adapter is the engine's
`--ucen-artifact` (its `path`, else the one the command line gives).

Each `lora` adapter owns one bit of a request's `lora=<hex>` mask, in the order declared. An alias is served only when
the engine runs every adapter it names (INFO `ucen=1`, INFO `lora=NAME:r,...`); the others are named and refused.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
CONVERTER_VERSION = 1           # bump when the conversion changes: the cache key includes it
MAX_ADAPTERS = 32
MAX_RANK = 64
# what an alias's "defaults" may set: sampling fields (numbers) and the thinking level; a request's own fields win
ALIAS_SAMPLING = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty")
ALIAS_EFFORT = ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max")
NAME = re.compile(r"[A-Za-z0-9._-]+")
HEADER_MAX = 64 << 20           # a safetensors header larger than this is refused unread

# the engine's module kinds (lora_file.hpp); KINDS_RUN: the ones this engine build applies
KIND = {"lm_head": 0, "q_proj": 1, "k_proj": 2, "v_proj": 3, "o_proj": 4, "in_proj_qkv": 5, "in_proj_z": 6,
        "in_proj_a": 7, "in_proj_b": 8, "out_proj": 9, "shared_expert.gate_proj": 10, "shared_expert.up_proj": 11,
        "shared_expert.down_proj": 12}
# the loop adapters (serve/engine/loop.py) also write the MoE router `mlp.gate` (kind 13, lora_file.hpp kRouter); a PEFT adapter
# never does (KIND is what a PEFT adapter may name)
LOOP_KIND = {**KIND, "router": 13}
ATTN_KINDS = {"q_proj", "k_proj", "v_proj", "o_proj"}
GDN_KINDS = {"in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"}
TARGET = re.compile(r"base_model\.model\.(?:model\.)?(?:language_model\.)?(?:"
                    r"layers\.(?P<layer>\d+)\.(?P<block>self_attn|linear_attn|mlp)\.(?P<mod>[a-z_]+(?:\.[a-z_]+)?)"
                    r"|(?P<head>lm_head))\.lora_(?P<ab>[AB])\.weight")
DTYPES = {"F32": np.dtype("<f4"), "F16": np.dtype("<f2"), "BF16": np.dtype("<u2")}


class AdapterError(ValueError):
    """An adapter or alias the server cannot use; the message names it."""


# ---- the config ----

@dataclass(frozen=True)
class Adapter:
    name: str
    kind: str                   # "ucen" | "lora"
    path: str | None = None
    strength: float = 1.0


@dataclass(frozen=True)
class Route:
    """An `auto` alias: the decision that picks, per request, which of `choices` (alias, about) runs it."""
    arm: str                    # the decisions arm that asks
    choices: tuple[tuple[str, str], ...]
    threshold: float = 0.35     # the top choice needs this much confidence, else the first choice (the default) runs
    timeout_s: float = 3.0
    cache: bool = False         # the task and the lettered options go into the decision's system text (a prefix the engine keeps)


@dataclass(frozen=True)
class Alias:
    name: str
    adapters: tuple[str, ...]
    hidden: bool = False
    defaults: tuple[tuple[str, object], ...] = ()   # sampling / reasoning_effort a request of this alias leaves out
    prefill: str = ""           # "base": the prompt is read by the base model; "ucen": by ucen alone; "": by every adapter
    route: Route | None = None  # an `auto` alias (config `{"router": {...}}`): it has no adapters of its own


@dataclass
class Plan:
    adapters: dict[str, Adapter] = field(default_factory=dict)    # declared order
    aliases: dict[str, Alias] = field(default_factory=dict)

    @property
    def loras(self) -> list[Adapter]:
        """The `lora` adapters in mask-bit order (the engine's --lora order)."""
        return [a for a in self.adapters.values() if a.kind == "lora"]

    @property
    def ucen(self) -> Adapter | None:
        return next((a for a in self.adapters.values() if a.kind == "ucen"), None)


def alias_defaults(name: str, spec) -> tuple[tuple[str, object], ...]:
    """An alias's `defaults`: sampling numbers and `reasoning_effort` (none = thinking off), as sorted pairs."""
    if not isinstance(spec, dict) or set(spec) - {*ALIAS_SAMPLING, "reasoning_effort"}:
        raise AdapterError(f"aliases.{name}.defaults: an object of {', '.join(ALIAS_SAMPLING)} and reasoning_effort")
    for k, v in spec.items():
        if k == "reasoning_effort":
            if v not in ALIAS_EFFORT:
                raise AdapterError(f"aliases.{name}.defaults.reasoning_effort: one of {', '.join(ALIAS_EFFORT)}")
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise AdapterError(f"aliases.{name}.defaults.{k}: a number")
    return tuple(sorted(spec.items()))


ROUTER_KEYS = ("arm", "choices", "threshold", "timeout_s", "cache")
MAX_CHOICES, MAX_ABOUT = 26, 400


def parse_route(name: str, spec) -> Route:
    """An alias's `router`: {"arm": ARM, "choices": [[alias, about], ...], "threshold": 0..1, "timeout_s": > 0}."""
    here = f"aliases.{name}.router"
    if not isinstance(spec, dict) or set(spec) - set(ROUTER_KEYS):
        raise AdapterError(f'{here}: an object of {", ".join(ROUTER_KEYS)}')
    arm, choices = spec.get("arm"), spec.get("choices")
    if not isinstance(arm, str) or not arm.strip():
        raise AdapterError(f'{here}.arm: the name of a decisions arm')
    if not isinstance(choices, list) or not 2 <= len(choices) <= MAX_CHOICES:
        raise AdapterError(f"{here}.choices: 2 to {MAX_CHOICES} pairs of [alias, about]")
    pairs = []
    for c in choices:
        if not (isinstance(c, list) and len(c) == 2 and all(isinstance(x, str) and x.strip() for x in c)) \
                or len(c[1]) > MAX_ABOUT:
            raise AdapterError(f"{here}.choices: each is [alias, about] (about: text of at most {MAX_ABOUT} characters)")
        pairs.append((c[0], c[1]))
    if len({a for a, _ in pairs}) != len(pairs):
        raise AdapterError(f"{here}.choices: an alias named twice")
    threshold, timeout = spec.get("threshold", 0.35), spec.get("timeout_s", 3.0)
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
        raise AdapterError(f"{here}.threshold: a number from 0 to 1")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise AdapterError(f"{here}.timeout_s: a number above 0")
    cache = spec.get("cache", False)
    if not isinstance(cache, bool):
        raise AdapterError(f"{here}.cache: true or false")
    return Route(arm, tuple(pairs), float(threshold), float(timeout), cache)


def parse_plan(adapters, aliases, here: Path | None = None) -> Plan:
    """The `adapters` and `aliases` of a model entry; AdapterError for anything malformed."""
    if not isinstance(adapters, dict) or not isinstance(aliases, dict) or not aliases:
        raise AdapterError('"adapters" must be an object and "aliases" a non-empty object')
    plan = Plan()
    for name, spec in adapters.items():
        if not NAME.fullmatch(name):
            raise AdapterError(f"adapters.{name}: a name of letters, digits, '-', '_' or '.'")
        if not isinstance(spec, dict) or set(spec) - {"kind", "path", "strength"}:
            raise AdapterError(f'adapters.{name}: an object of "kind", "path" and "strength"')
        kind, path, strength = spec.get("kind"), spec.get("path"), spec.get("strength", 1.0)
        if kind not in ("ucen", "lora"):
            raise AdapterError(f'adapters.{name}: "kind" is "ucen" or "lora"')
        if path is not None and (not isinstance(path, str) or not path.strip()):
            raise AdapterError(f'adapters.{name}: "path" names a file or directory')
        if kind == "lora" and path is None:
            raise AdapterError(f'adapters.{name}: a lora adapter needs "path" (its PEFT directory)')
        if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not math.isfinite(strength):
            raise AdapterError(f'adapters.{name}: "strength" is a number')
        if kind == "ucen" and strength != 1.0:
            raise AdapterError(f'adapters.{name}: a ucen adapter has no "strength"')
        if path is not None and here is not None:
            path = str(here / os.path.expanduser(path))
        plan.adapters[name] = Adapter(name, kind, path, float(strength))
    if sum(a.kind == "ucen" for a in plan.adapters.values()) > 1:
        raise AdapterError("adapters: at most one ucen adapter")
    if len(plan.loras) > MAX_ADAPTERS:
        raise AdapterError(f"adapters: at most {MAX_ADAPTERS} lora adapters")
    for name, spec in aliases.items():
        if not NAME.fullmatch(name):
            raise AdapterError(f"aliases.{name}: a name of letters, digits, '-', '_' or '.'")
        hidden, defaults, prefill, route = False, (), "", None
        if isinstance(spec, dict):
            if set(spec) - {"adapters", "hidden", "defaults", "prefill", "router"} or not isinstance(spec.get("hidden", False), bool):
                raise AdapterError(f'aliases.{name}: a list of adapters, or {{"adapters": [...], "hidden": true, '
                                   f'"defaults": {{...}}, "prefill": "base" | "ucen", "router": {{...}}}}')
            if "router" in spec:
                if set(spec) & {"adapters", "prefill", "hidden"}:
                    raise AdapterError(f"aliases.{name}: a router alias has no adapters, prefill or hidden")
                route = parse_route(name, spec["router"])
            defaults = alias_defaults(name, spec.get("defaults", {}))
            prefill = spec.get("prefill", "")
            if prefill not in ("", "base", "ucen"):
                raise AdapterError(f'aliases.{name}.prefill: "base" or "ucen"')
            hidden, spec = spec.get("hidden", False), spec.get("adapters", [])
        if not isinstance(spec, list) or not all(isinstance(x, str) for x in spec):
            raise AdapterError(f"aliases.{name}: a list of adapter names")
        for x in spec:
            if x not in plan.adapters:
                raise AdapterError(f"aliases.{name}: no adapter {x!r}")
        if len(set(spec)) != len(spec):
            raise AdapterError(f"aliases.{name}: an adapter named twice")
        if prefill and not spec:
            raise AdapterError(f"aliases.{name}.prefill: the alias has no adapter to decode apart")
        if prefill == "ucen" and not any(plan.adapters[x].kind == "ucen" for x in spec):
            raise AdapterError(f'aliases.{name}.prefill "ucen": the alias has no ucen adapter')
        if prefill == "ucen" and all(plan.adapters[x].kind == "ucen" for x in spec):
            raise AdapterError(f'aliases.{name}.prefill "ucen": the alias has no lora adapter to decode apart')
        plan.aliases[name] = Alias(name, tuple(spec), hidden, defaults, prefill, route)
    for al in plan.aliases.values():
        for choice, _ in (al.route.choices if al.route else ()):
            if choice not in plan.aliases:
                raise AdapterError(f"aliases.{al.name}.router.choices: no alias {choice!r}")
            if choice == al.name or plan.aliases[choice].route is not None:
                raise AdapterError(f"aliases.{al.name}.router.choices: {choice!r} is a router alias or itself")
    return plan


# ---- what the engine runs ----

@dataclass(frozen=True)
class Variant:
    """What a request for one alias sends: the ucen projection, the lora mask, and the conversation profile."""
    name: str
    adapters: tuple[str, ...]
    hidden: bool
    ucen: bool
    lora: int                   # one bit per `lora` adapter, in Plan.loras order
    kv: tuple[str, ...]         # the adapters that change the K/V: conversations are shared only within one such set
    refused: str | None         # why this engine cannot serve it (None: served)
    loop: int = 0               # the loop depth a `:looped` alias runs (the engine's INFO loop=); 0: a plain alias
    rope: int = 0               # 1: a `-512k` alias runs RoPE profile 1 (the engine's INFO rope_context_profiles=1); 0: profile 0
    defaults: tuple[tuple[str, object], ...] = ()   # the alias's sampling / reasoning_effort defaults (its config)
    pfbase: int = 0             # the engine's `pfbase=` bits: 1 the lora adapters, 2 ucen decode only (the prompt is read without them)
    route: Route | None = None  # an `auto` alias: the decision that picks the alias that runs a request


def lora_info(info: dict) -> dict[str, bool]:
    """The engine's INFO `lora=NAME:r,NAME:-`: each adapter it was given, and whether it runs it."""
    text = info.get("lora")
    out = {}
    for item in (text.split(",") if isinstance(text, str) and text else []):
        name, _, state = item.partition(":")
        out[name] = state == "r"
    return out


LOOPED = ":looped"
LONG = "-512k"                  # the suffix of an alias that runs RoPE profile 1 (the run's YaRN scaling, the longer context)


def loop_info(info: dict) -> int:
    """The engine's INFO `loop=N`: the passes it runs a looped request with; 0 when absent or off (0 or 1)."""
    n = info.get("loop")
    return n if isinstance(n, int) and not isinstance(n, bool) and n >= 2 else 0


def pfbase_info(info: dict) -> bool:
    """The engine's INFO `pfbase=1`: it can read a prompt apart from the adapters that decode it (`prefill` aliases)."""
    return info.get("pfbase") == 1


def rope_info(info: dict) -> bool:
    """The engine's INFO `rope_context_profiles=1`: it runs RoPE context profiles (the `-512k` aliases are served)."""
    return info.get("rope_context_profiles") == 1


def variants(plan: Plan, info: dict, kv_affecting: dict[str, bool], ucen_given: bool,
             loop_depth: int = 0, rope_given: bool = False) -> dict[str, Variant]:
    """Each alias as this engine can serve it, and each listed (not hidden) alias again as `NAME:looped`: the same
    adapters with the loop. `info`: the engine's INFO facts (empty before it loads); `kv_affecting`:
    per lora adapter, whether it has a module other than the head (its conversion); `ucen_given`: the engine was
    launched with --ucen-artifact (its start fails without INFO ucen=1); `loop_depth`: the depth the server started
    it with. Before the engine reports its adapters, an adapter is taken as run (the engine refuses to start on one
    it cannot apply), and before it reports anything the loop runs at `loop_depth`; once it does, `:looped` needs its
    INFO loop=N with N of 2 or more. With RoPE context profiles each listed alias also comes as `NAME-512k`: the same
    adapters on profile 1 (the plain alias is profile 0), and as `NAME-512k:looped` (profile 1 and the loop: the engine keys such a
    conversation by both bits). They exist when the engine reports INFO
    rope_context_profiles=1, and before it reports anything when it was started with them (`rope_given`); an engine
    without them has no such name. A `prefill` alias sends `pfbase=` (its decode-only adapters: the base prompt read, see
    `Alias.prefill`) and its `kv` leaves those adapters out; it is refused by an engine that reports INFO without
    `pfbase=1`, has no `:looped` run, and keeps its pfbase in `NAME-512k`. An alias with a `router` (`Variant.route`) is a plain
    base variant with no `:looped` or `-512k`; it is refused while any alias it chooses among is."""
    order = [a.name for a in plan.loras]
    engine = lora_info(info) if "lora" in info else None
    out = {}
    for al in plan.aliases.values():
        ucen, mask, kv, why, pfbase = False, 0, [], None, 0
        if al.prefill:
            lora_on = any(plan.adapters[n].kind == "lora" for n in al.adapters)
            ucen_on = any(plan.adapters[n].kind == "ucen" for n in al.adapters)
            pfbase = 1 if al.prefill == "ucen" else (1 if lora_on else 0) | (2 if ucen_on else 0)
        for name in al.adapters:
            ad = plan.adapters[name]
            if ad.kind == "ucen":
                ucen = True
                if not pfbase & 2:
                    kv.append(name)
                if not ucen_given and why is None:
                    why = f"adapter {name!r} (ucen) is not loaded"
                continue
            mask |= 1 << order.index(name)
            layers = kv_affecting.get(name, True)
            if layers and not pfbase & 1:
                kv.append(name)
            runs = engine.get(name, False) if engine is not None else True
            if not runs and why is None:
                why = (f"adapter {name!r} is not loaded" if engine is not None and name not in engine else
                       f"adapter {name!r} is not run by this engine")
        if pfbase and info and not pfbase_info(info) and why is None:
            why = "this engine does not read prompts apart from the decode adapters"     # before INFO: taken as served
        out[al.name] = Variant(al.name, al.adapters, al.hidden, ucen, mask, tuple(sorted(kv)), why, defaults=al.defaults,
                               pfbase=pfbase, route=al.route)
        if not al.hidden and al.route is None:
            depth = loop_info(info) if info else loop_depth
            looped = why or (None if depth else "the engine was started without the loop (loop depth 1)")
            if pfbase:
                looped = why or "an alias that reads its prompt apart from its adapters has no looped run"
            out[al.name + LOOPED] = Variant(al.name + LOOPED, al.adapters, False, ucen, mask, tuple(sorted(kv)),
                                            looped, depth, defaults=al.defaults, pfbase=pfbase)
            if rope_info(info) if info else rope_given:
                out[al.name + LONG] = Variant(al.name + LONG, al.adapters, False, ucen, mask, tuple(sorted(kv)), why, 0, 1,
                                              al.defaults, pfbase)
                out[al.name + LONG + LOOPED] = Variant(al.name + LONG + LOOPED, al.adapters, False, ucen, mask, tuple(sorted(kv)),
                                                       looped, depth, 1, al.defaults, pfbase)   # the run's YaRN scaling and the loop: both bits
    for name, v in list(out.items()):       # an auto alias is served while every alias it chooses among is
        if v.route is not None and v.refused is None:
            bad = next((f"{c!r}: {out[c].refused}" for c, _ in v.route.choices if out[c].refused is not None), None)
            if bad:
                out[name] = replace(v, refused=f"the choice alias {bad}")
    return out


# ---- PEFT to the engine's file ----

@dataclass(frozen=True)
class Geometry:
    """What the conversion needs of the model (its pack's meta)."""
    n_embd: int
    n_vocab: int
    n_layers: int
    attn_every: int             # full attention on layers l % attn_every == attn_every - 1
    v_heads: int                # GDN value heads, key heads and head width
    k_heads: int
    head: int

    @classmethod
    def from_meta(cls, meta: dict) -> "Geometry":
        kv = meta.get("gguf_kv") or {}
        arch = kv.get("general.architecture")
        try:
            # the head's rows: the GGUF output.weight, or a pack whose only head is its head_i8 section
            out = (meta.get("tensors") or {}).get("output.weight")
            vocab = int(max(out["shape"])) if out is not None else int(meta["head_i8"]["out"])
            return cls(int(kv[f"{arch}.embedding_length"]), vocab, int(kv[f"{arch}.block_count"]),
                       int(kv.get(f"{arch}.full_attention_interval", 4)), int(kv[f"{arch}.ssm.time_step_rank"]),
                       int(kv[f"{arch}.ssm.group_count"]), int(kv[f"{arch}.ssm.state_size"]))
        except (KeyError, StopIteration, TypeError, ValueError) as e:
            raise AdapterError(f"the model's geometry is not in its meta ({e}): LoRA adapters need it") from None

    def key(self) -> str:
        return ",".join(str(x) for x in (self.n_embd, self.n_vocab, self.n_layers, self.attn_every, self.v_heads,
                                          self.k_heads, self.head))


def gdn_block_source(v_heads: int, k_heads: int) -> np.ndarray:
    """The checkpoint's value head at each of the pack's positions (tools/convert/model_sections.py)."""
    j = np.arange(v_heads)
    return (j % k_heads) * (v_heads // k_heads) + j // k_heads


def gdn_index(n: int, first: int, g: Geometry, head: int | None = None) -> np.ndarray:
    """The checkpoint index of each of the pack's n positions: identity below `first`, value heads reordered above."""
    head = g.head if head is None else head
    idx = np.arange(n)
    blocks = (n - first) // head
    idx[first:] = first + (gdn_block_source(g.v_heads, g.k_heads)[:blocks, None] * head + np.arange(head)).reshape(-1)
    return idx


def gdn_permute(kind: str, a: np.ndarray, b: np.ndarray, g: Geometry) -> tuple[np.ndarray, np.ndarray]:
    """A GDN module's A (rank x in) and B (out x rank) in the pack's value-head order: the rows of B for in_proj_qkv's V block, in_proj_z,
    in_proj_a and in_proj_b (one row per head), the input columns of A for out_proj. AdapterError for a width that is not the geometry's."""
    qk = 2 * g.k_heads * g.head                   # GDN qkv: q and k rows, then the value heads
    if kind == "in_proj_qkv":
        if b.shape[0] != qk + g.v_heads * g.head:
            raise AdapterError(f"{b.shape[0]} rows")
        b = b[gdn_index(b.shape[0], qk, g)]
    elif kind == "in_proj_z":
        if b.shape[0] != g.v_heads * g.head:
            raise AdapterError(f"{b.shape[0]} rows")
        b = b[gdn_index(b.shape[0], 0, g)]
    elif kind in ("in_proj_a", "in_proj_b"):
        if b.shape[0] != g.v_heads:
            raise AdapterError(f"{b.shape[0]} rows")
        b = b[gdn_index(b.shape[0], 0, g, head=1)]
    elif kind == "out_proj":
        if a.shape[1] != g.v_heads * g.head:
            raise AdapterError(f"{a.shape[1]} columns")
        a = a[:, gdn_index(a.shape[1], 0, g)]
    return a, b


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Every tensor of a .safetensors file as float32, read as data; AdapterError for anything malformed."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise AdapterError(f"{path.name}: not a safetensors file")
        (hlen,) = struct.unpack("<Q", raw)
        if hlen < 2 or hlen > HEADER_MAX:
            raise AdapterError(f"{path.name}: bad header length")
        try:
            header = json.loads(f.read(hlen))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise AdapterError(f"{path.name}: unreadable header") from None
        body = f.read()
    if not isinstance(header, dict):
        raise AdapterError(f"{path.name}: unreadable header")
    out = {}
    for name, t in header.items():
        if name == "__metadata__":
            continue
        try:
            dt, shape, (lo, hi) = DTYPES[t["dtype"]], [int(x) for x in t["shape"]], t["data_offsets"]
        except (KeyError, TypeError, ValueError):
            raise AdapterError(f"{path.name}: {name}: unsupported dtype or entry") from None
        if len(shape) != 2 or min(shape) < 1 or not (0 <= lo <= hi <= len(body)) or hi - lo != dt.itemsize * shape[0] * shape[1]:
            raise AdapterError(f"{path.name}: {name}: bad shape or offsets")
        a = np.frombuffer(body, dtype=dt, count=shape[0] * shape[1], offset=lo).reshape(shape)
        a = read_bf16(a, shape) if t["dtype"] == "BF16" else a.astype(np.float32)
        out[name] = a
    return out


def read_bf16(u: np.ndarray, shape) -> np.ndarray:
    """BF16 bits as float32."""
    return (np.asarray(u).astype(np.uint32) << 16).view(np.float32).reshape(shape)


def to_bf16(a: np.ndarray) -> np.ndarray:
    """float32 to BF16 bits, round to nearest even."""
    u = np.ascontiguousarray(a, dtype=np.float32).view(np.uint32)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype("<u2")


@dataclass
class Module:
    kind: str
    layer: int                  # -1: the head
    scale: float
    a: np.ndarray               # rank x in, the pack's order
    b: np.ndarray               # out x rank


def peft_modules(src: Path, strength: float, g: Geometry) -> list[Module]:
    """The modules of a PEFT adapter directory in the pack's order; AdapterError for what the engine cannot apply."""
    try:
        cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise AdapterError(f"{src}: adapter_config.json: {e}") from None
    if not isinstance(cfg, dict) or cfg.get("peft_type", "LORA") != "LORA":
        raise AdapterError(f"{src}: not a LoRA adapter")
    for key in ("use_dora", "fan_in_fan_out", "rank_pattern", "alpha_pattern", "modules_to_save", "layers_to_transform"):
        if cfg.get(key):
            raise AdapterError(f"{src}: {key} is not supported")
    if cfg.get("bias", "none") != "none":
        raise AdapterError(f"{src}: LoRA biases are not supported")
    r, alpha = cfg.get("r"), cfg.get("lora_alpha")
    if not isinstance(r, int) or isinstance(r, bool) or not 1 <= r <= MAX_RANK or \
            not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha):
        raise AdapterError(f"{src}: r must be 1..{MAX_RANK} and lora_alpha a number")
    scale = (alpha / math.sqrt(r) if cfg.get("use_rslora") else alpha / r) * strength
    tensors = read_safetensors(src / "adapter_model.safetensors")
    pairs: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for name, t in tensors.items():
        m = TARGET.fullmatch(name)
        mod = None if m is None else ("lm_head" if m["head"] else m["mod"])
        block = {**dict.fromkeys(ATTN_KINDS, "self_attn"), **dict.fromkeys(GDN_KINDS, "linear_attn")}.get(mod, "mlp")
        if mod not in KIND or (not m["head"] and m["block"] != block):
            raise AdapterError(f"{src.name}: {name}: a target this engine cannot apply LoRA to")
        layer = -1 if m["head"] else int(m["layer"])
        pairs.setdefault((mod, layer), {})[m["ab"]] = t
    if not pairs:
        raise AdapterError(f"{src.name}: no LoRA tensors")
    out = []
    for (mod, layer), ab in sorted(pairs.items(), key=lambda kv: (kv[0][1], KIND[kv[0][0]])):
        where = f"{src.name}: {mod}" + ("" if layer < 0 else f" of layer {layer}")
        if set(ab) != {"A", "B"}:
            raise AdapterError(f"{where}: lora_A and lora_B both")
        a, b = ab["A"], ab["B"]
        if a.shape[0] != r or b.shape[1] != r:
            raise AdapterError(f"{where}: rank {a.shape[0]}/{b.shape[1]}, the config says {r}")
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise AdapterError(f"{where}: a non-finite weight")
        if layer >= g.n_layers:
            raise AdapterError(f"{where}: the model has {g.n_layers} layers")
        full = layer >= 0 and layer % g.attn_every == g.attn_every - 1
        if (mod in ATTN_KINDS and not full) or (mod in GDN_KINDS and full):
            raise AdapterError(f"{where}: layer {layer} has no {mod}")
        if mod in ("in_proj_a", "in_proj_b"):
            raise AdapterError(f"{where}: in_proj_a/in_proj_b adapters are not supported (the GDN gate inputs)")
        if mod == "lm_head" and (a.shape[1] != g.n_embd or b.shape[0] != g.n_vocab):
            raise AdapterError(f"{where}: {b.shape[0]} x {a.shape[1]}, the head is {g.n_vocab} x {g.n_embd}")
        try:
            a, b = gdn_permute(mod, a, b, g)
        except AdapterError as e:
            raise AdapterError(f"{where}: {e}") from None
        out.append(Module(mod, layer, scale, a, b))
    return out


def lora_bytes(modules: list[Module]) -> bytes:
    """The engine's LoRA file (lora_file.hpp) for these modules."""
    parts = [b"BSLTLORA", struct.pack("<II", FORMAT_VERSION, len(modules))]
    for m in modules:
        rank, n_in = m.a.shape
        parts.append(struct.pack("<IiIIIf", LOOP_KIND[m.kind], m.layer, rank, n_in, m.b.shape[0], m.scale))
        parts.append(to_bf16(m.a).tobytes())
        parts.append(to_bf16(m.b).tobytes())
    return b"".join(parts)


def converted(ad: Adapter, g: Geometry, cache: Path) -> tuple[Path, bool]:
    """The engine's file for a `lora` adapter, converted once and cached by the hash of its inputs; and whether it
    changes the K/V (a module other than the head)."""
    src = Path(ad.path)
    h = hashlib.sha256(f"{CONVERTER_VERSION}|{g.key()}|{ad.strength!r}|".encode())
    for part in ("adapter_config.json", "adapter_model.safetensors"):
        try:
            with open(src / part, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    h.update(chunk)
        except OSError as e:
            raise AdapterError(f"adapter {ad.name}: {e}") from None
    key = h.hexdigest()[:24]
    out, meta = cache / f"{ad.name}-{key}.bsltlora", cache / f"{ad.name}-{key}.json"
    try:
        kv = bool(json.loads(meta.read_text())["kv_affecting"])
        if out.is_file():
            return out, kv
    except (OSError, ValueError, KeyError, TypeError):
        pass
    modules = peft_modules(src, ad.strength, g)
    cache.mkdir(parents=True, exist_ok=True)
    kv = any(m.kind != "lm_head" for m in modules)
    for path, data in ((out, lora_bytes(modules)), (meta, json.dumps({"kv_affecting": kv}).encode())):
        tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return out, kv

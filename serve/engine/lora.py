"""LoRA adapters for a model entry: the config's `adapters`/`aliases`, and the engine's LoRA file made from a PEFT adapter.

A model entry declares each adapter once and each alias as a list of them (docs: serve/README.md, "LoRA adapters"):

    "adapters": {"ucen": {"kind": "ucen"},
                 "multilingual": {"kind": "lora", "path": "/srv/.../multilingual", "strength": 1.0}},
    "aliases":  {"qwen4-35b-multi": ["multilingual"], "qwen4": {"adapters": [], "hidden": true}}

A `lora` adapter is a PEFT directory: only `adapter_config.json` and `adapter_model.safetensors` are read, as data (no
code, tokenizer or template of the repo is used). It is converted once into the engine's file (`--lora NAME=FILE`,
the engine's own LoRA file format): each module in the pack's tensor order, alpha / r x strength folded
into its scale, A and B as BF16 (a routed-expert LoRA, `target_parameters` mlp.experts.{gate_up_proj,down_proj}, becomes Q8 modules of
kinds 14/15 and a version 2 file: serve/engine/lora_experts.py). An adapter with `"bits": 8` has its other modules at 8 bits too
(`q8_tables`, a version 3 file; `quant_error` says what that costs). The file is cached by the hash of its inputs. A `ucen` adapter is the engine's
`--ucen-artifact` (its `path`, else the one the command line gives).

Each `lora` adapter owns one bit of a request's `lora=<hex>` mask, in the order declared. An alias is served only when
the engine runs every adapter it names (INFO `ucen=1`, INFO `lora=NAME:r,...`); the others are named and refused. A
registry model's adapters take their bits on demand instead (serve.engine.lora_seats).
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import re
import struct
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from serve.engine.errors import AdapterNoRoom
from serve import chat_templates, context_size, expert_modes, thinking_modes, thinking_templates
from serve.mini_batch import MOST_BATCHES
from serve.engine.flags import EXPERT_PRIOR, MISSED_Q2, PROMPT_MODES, QUALITY_MODES, layer_runs

FORMAT_VERSION = 1
FORMAT_VERSION_EXPERTS = 2      # a file with routed-expert modules (kinds 14/15: serve/engine/lora_experts.py)
FORMAT_VERSION_Q8 = 3           # a file whose other modules are 8-bit (`q8_tables`); its expert modules are as in version 2
CONVERTER_VERSION = 1           # bump when the conversion changes: the cache key includes it
MAX_ADAPTERS = 32
MAX_RANK = 256                  # the engine's kMaxRank (qwen4exp lora_file.hpp)
# what an alias's "defaults" may set: sampling fields (numbers) and the thinking level; a request's own fields win
ALIAS_SAMPLING = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty", "repetition_penalty")
ALIAS_EFFORT = ("none", "off", "minimal", "low", "medium", "high", "xhigh", "max", thinking_modes.AUTO)
NAME = re.compile(r"[A-Za-z0-9._-]+")
HEADER_MAX = 64 << 20           # a safetensors header larger than this is refused unread

# the engine's module kinds (lora_file.hpp); KINDS_RUN: the ones this engine build applies
KIND = {"lm_head": 0, "q_proj": 1, "k_proj": 2, "v_proj": 3, "o_proj": 4, "in_proj_qkv": 5, "in_proj_z": 6,
        "in_proj_a": 7, "in_proj_b": 8, "out_proj": 9, "shared_expert.gate_proj": 10, "shared_expert.up_proj": 11,
        "shared_expert.down_proj": 12}
# the loop adapters (serve/engine/loop.py) also write the MoE router `mlp.gate` (kind 13, lora_file.hpp kRouter); a PEFT adapter
# never does (KIND is what a PEFT adapter may name)
LOOP_KIND = {**KIND, "router": 13}
# the routed experts' fused gate/up and down projections (PEFT target_parameters; serve/engine/lora_experts.py makes these modules)
EXPERT_KIND = {"experts.gate_up_proj": 14, "experts.down_proj": 15}
PEFT_KIND = {**KIND, **EXPERT_KIND}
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
    bits: int = 16              # the tables of its modules other than the routed experts' (always 8): 16 (BF16) or 8 (Q8)


@dataclass(frozen=True)
class Alias:
    name: str
    adapters: tuple[str, ...]
    hidden: bool = False
    defaults: tuple[tuple[str, object], ...] = ()   # sampling / reasoning_effort a request of this alias leaves out
    looped: bool | int | None = None  # `:looped` opt-in (the registry's `looped`, always explicit there): True, the passes of the setting
                                      # `loop-depth`, or 2 or 3, its own; None: not said, every listed alias has one
    packs: str = ""             # the knowledge packs that are on, as a request names them (packs_text)
    shared: bool = False        # of several models (serve/engine/lora_shared.py): a setting that the running engine lacks is left out, not refused
    weights: tuple[tuple[str, float], ...] = ()   # per-adapter factors != 1.0, sorted by adapter name (the alias plan's "weights")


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
    """An alias's `defaults`: sampling numbers, `reasoning_effort` (none = thinking off) and `quality_mode`, as sorted pairs."""
    if not isinstance(spec, dict) or set(spec) - {*ALIAS_SAMPLING, "reasoning_effort", "quality_mode", "expert_mode", "expert_reads", "adaptive_k", "expert_prior", "missed_q2", "prompt_mode", "layer_runs", "thinking_template", "chat_template", "thinking_switch", "thinking_modes", "auto_thinking", "max_tool_calls", "context", "loop_guard"}:
        raise AdapterError(f"aliases.{name}.defaults: an object of {', '.join(ALIAS_SAMPLING)}, reasoning_effort, quality_mode, expert_mode, expert_reads, adaptive_k, expert_prior, missed_q2, prompt_mode, layer_runs, thinking_template, chat_template, thinking_switch, thinking_modes, auto_thinking, max_tool_calls, context and loop_guard")
    for k, v in spec.items():
        if k == "reasoning_effort":
            if v not in ALIAS_EFFORT:
                raise AdapterError(f"aliases.{name}.defaults.reasoning_effort: one of {', '.join(ALIAS_EFFORT)}")
        elif k == "quality_mode":
            if v not in QUALITY_MODES:
                raise AdapterError(f"aliases.{name}.defaults.quality_mode: one of {', '.join(QUALITY_MODES)}")
        elif k in ("adaptive_k", "expert_reads"):
            try:
                getattr(expert_modes, k)(v)
            except ValueError as e:
                raise AdapterError(f"aliases.{name}.defaults.{e}") from None
        elif k == "layer_runs":
            try:
                if layer_runs(v) is None:
                    raise ValueError("layer_runs: a whole number")
            except ValueError as e:
                raise AdapterError(f"aliases.{name}.defaults.{e}") from None
        elif k == "context":
            try:
                context_size.check(v)
            except ValueError as e:
                raise AdapterError(f"aliases.{name}.defaults.{e}") from None
        elif k == "max_tool_calls":
            if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= MOST_BATCHES:
                raise AdapterError(f"aliases.{name}.defaults.max_tool_calls: a whole number from 1 to {MOST_BATCHES}")
        elif k == "missed_q2":
            if not isinstance(v, str) or v not in MISSED_Q2:
                raise AdapterError(f"aliases.{name}.defaults.missed_q2: one of {', '.join(MISSED_Q2)}")
        elif k == "expert_prior":
            if not isinstance(v, str) or v not in EXPERT_PRIOR:
                raise AdapterError(f"aliases.{name}.defaults.expert_prior: one of {', '.join(EXPERT_PRIOR)}")
        elif k == "prompt_mode":
            if v not in PROMPT_MODES:
                raise AdapterError(f"aliases.{name}.defaults.prompt_mode: one of {', '.join(PROMPT_MODES)}")
        elif k == "thinking_switch":
            if v not in ("on", "off"):
                raise AdapterError(f"aliases.{name}.defaults.thinking_switch: on or off")
        elif k == "loop_guard":
            if v not in ("observe", "off"):
                raise AdapterError(f"aliases.{name}.defaults.loop_guard: observe or off; left out it is as the engine")
        elif k in ("thinking_modes", "auto_thinking"):
            pass                                        # with the other fields, below
        elif k == "thinking_template":
            try:
                thinking_templates.alias_value(v)
            except ValueError as e:
                raise AdapterError(f"aliases.{name}.defaults.{e}") from None
        elif k == "chat_template":
            try:
                chat_templates.alias_value(v)
            except ValueError as e:
                raise AdapterError(f"aliases.{name}.defaults.{e}") from None
        elif k == "expert_mode":
            if not isinstance(v, str) or not expert_modes.ID.fullmatch(v):
                raise AdapterError(f"aliases.{name}.defaults.expert_mode: the name of a list (serve/expert_modes.py)")
        elif isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise AdapterError(f"aliases.{name}.defaults.{k}: a number")
    try:
        thinking_modes.check(spec)
    except ValueError as e:
        raise AdapterError(f"aliases.{name}.defaults.{e}") from None
    return tuple(sorted(spec.items()))


def parse_plan(adapters, aliases, here: Path | None = None) -> Plan:
    """The `adapters` and `aliases` of a model entry; AdapterError for anything malformed."""
    if not isinstance(adapters, dict) or not isinstance(aliases, dict) or not aliases:
        raise AdapterError('"adapters" must be an object and "aliases" a non-empty object')
    plan = Plan()
    for name, spec in adapters.items():
        if not NAME.fullmatch(name):
            raise AdapterError(f"adapters.{name}: a name of letters, digits, '-', '_' or '.'")
        if not isinstance(spec, dict) or set(spec) - {"kind", "path", "strength", "bits"}:
            raise AdapterError(f'adapters.{name}: an object of "kind", "path", "strength" and "bits"')
        kind, path, strength, bits = spec.get("kind"), spec.get("path"), spec.get("strength", 1.0), spec.get("bits", 16)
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
        if not isinstance(bits, int) or bits not in (8, 16):
            raise AdapterError(f'adapters.{name}: "bits" is 8 or 16')
        if kind == "ucen" and bits != 16:
            raise AdapterError(f'adapters.{name}: a ucen adapter has no "bits"')
        if path is not None and here is not None:
            path = str(here / os.path.expanduser(path))
        plan.adapters[name] = Adapter(name, kind, path, float(strength), bits)
    if sum(a.kind == "ucen" for a in plan.adapters.values()) > 1:
        raise AdapterError("adapters: at most one ucen adapter")
    for name, spec in aliases.items():
        if not NAME.fullmatch(name):
            raise AdapterError(f"aliases.{name}: a name of letters, digits, '-', '_' or '.'")
        hidden, defaults, looped, weight_spec, packs, shared = False, (), None, None, "", False
        if isinstance(spec, dict):
            if set(spec) - {"adapters", "hidden", "defaults", "looped", "weights", "packs", "shared"} or not isinstance(spec.get("hidden", False), bool) \
                    or looped_value(asked := spec.get("looped", False)) is not asked:
                raise AdapterError(f'aliases.{name}: a list of adapters, or {{"adapters": [...], "hidden": true, '
                                   f'"looped": true, 2 or 3, "defaults": {{...}}, "weights": {{adapter: factor}}}}')
            looped, shared = spec.get("looped"), spec.get("shared") is True
            defaults = alias_defaults(name, spec.get("defaults", {}))
            weight_spec = spec.get("weights")
            packs = packs_text(name, spec.get("packs", {}))
            hidden, spec = spec.get("hidden", False), spec.get("adapters", [])
        if not isinstance(spec, list) or not all(isinstance(x, str) for x in spec):
            raise AdapterError(f"aliases.{name}: a list of adapter names")
        for x in spec:
            if x not in plan.adapters:
                raise AdapterError(f"aliases.{name}: no adapter {x!r}")
        if len(set(spec)) != len(spec):
            raise AdapterError(f"aliases.{name}: an adapter named twice")
        weights = {}
        if weight_spec is not None:
            if not isinstance(weight_spec, dict):
                raise AdapterError(f"aliases.{name}.weights: an object {{adapter: factor}}")
            for k, v in weight_spec.items():
                if k not in spec:
                    raise AdapterError(f"aliases.{name}.weights: no adapter {k!r}")
                if plan.adapters[k].kind != "lora":
                    raise AdapterError(f"aliases.{name}.weights.{k}: a ucen adapter has no weight")
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise AdapterError(f"aliases.{name}.weights.{k}: a number")
                if not 0.0 <= float(v) <= 4.0:
                    raise AdapterError(f"aliases.{name}.weights.{k}: outside [0, 4]")
                if float(v) != 1.0:
                    weights[k] = float(v)   # absent / 1.0 = default: identity unchanged
        plan.aliases[name] = Alias(name, tuple(spec), hidden, defaults, looped, packs, shared, tuple(sorted(weights.items())))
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
    loop: int = 0               # the passes a `:looped` alias runs (loop_passes); 0: a plain alias
    rope: int = 0               # the engine's RoPE profile: 0 the model's own, 1 and 2 stretched (by its `defaults.context`, or 1 for a `-512k` alias)
    defaults: tuple[tuple[str, object], ...] = ()   # the alias's sampling / reasoning_effort defaults (its config)
    lweights: tuple[tuple[int, float], ...] = ()    # (bit, factor) for non-default adapter weights: the `lweights=` wire key
    packs: str = ""             # the knowledge packs: the `packs=` wire key's value


def lora_items(info: dict) -> list[tuple[str, str]]:
    """The engine's INFO `lora=NAME:r,NAME:-,NAME:x`, in order: each adapter and its state (r runs, - given but not run, x retired).
    The position is the adapter's bit of a request's `lora=` mask."""
    text = info.get("lora")
    return [(name, state) for name, _, state in (item.partition(":") for item in (text.split(",") if isinstance(text, str) and text else []))]


def lora_info(info: dict) -> dict[str, bool]:
    """The engine's INFO `lora=NAME:r,NAME:-`: each adapter it was given, and whether it runs it (`:x`, retired, does not)."""
    return {name: state == "r" for name, state in lora_items(info)}


def lora_bits(info: dict) -> dict[str, int]:
    """The mask bit of each adapter the engine lists: its position in INFO `lora=` (an empty name, a freed bit, keeps its place)."""
    return {name: bit for bit, (name, _) in enumerate(lora_items(info)) if name}


def mask_names(info: dict, mask: int) -> tuple[str, ...]:
    """The adapter each set bit of `mask` names in the engine's INFO `lora=` now."""
    items = lora_items(info)
    return tuple(items[b][0] if b < len(items) else "" for b in range(mask.bit_length()) if mask >> b & 1)


class Mask(int):
    """A request's `lora=` mask that remembers which adapter each of its bits named when it was made (check_mask)."""

    def __new__(cls, mask: int, info: dict):
        self = super().__new__(cls, mask)
        self.names = mask_names(info, mask)
        return self


def check_mask(engine, mask: int) -> None:
    """AdapterNoRoom (a 503) when a bit of a Mask names another adapter now: an engine restart goes back to the adapters
    of its start, so a request made before it must not reach the new engine with its old bits."""
    if isinstance(mask, Mask) and mask_names(engine.info, mask) != mask.names:
        raise AdapterNoRoom("the engine restarted and this request's LoRA adapters moved: send the request again")


def packs_text(alias: str, packs) -> str:
    """{digest: strength} as the `packs=` key's value, one spelling for one set (digest order, a strength's shortest digits)."""
    if not isinstance(packs, dict) or not all(isinstance(d, str) and re.fullmatch(r"[0-9a-f]{16}", d) for d in packs) or \
            not all(isinstance(s, (int, float)) and not isinstance(s, bool) and 0 < s <= 2 for s in packs.values()):
        raise AdapterError(f"aliases.{alias}.packs: an object {{digest: strength above 0 and up to 2}}")
    f32 = lambda s: struct.unpack("f", struct.pack("f", s))[0]          # (the engine's strength, and how it prints it)
    return ",".join(f"{d}:{f32(s):.9g}" for d, s in sorted(packs.items()))


def packs_word(packs: str) -> str:
    """The engine request's `packs=<digest>:<strength>,...` key; empty without knowledge packs."""
    return f" packs={packs}" if packs else ""


def lweights_word(lweights) -> str:
    """The engine request's `lweights=<bit>:<factor>,...` key (empty when every weight is 1.0): bit in the `lora=` mask."""
    return (" lweights=" + ",".join(f"{int(b)}:{float(w)!r}" for b, w in lweights)) if lweights else ""


LOOPED = ":looped"
MOST_PASSES = 3                 # the most passes an alias can ask for
LONG = "-512k"                  # the suffix of an alias that runs RoPE profile 1 (the run's YaRN scaling, the longer context)


def loop_info(info: dict) -> int:
    """The engine's INFO `loop=N`: the passes it runs a looped request with; 0 when absent or off (0 or 1)."""
    n = info.get("loop")
    return n if isinstance(n, int) and not isinstance(n, bool) and n >= 2 else 0


def loop_range(info: dict) -> tuple[int, int]:
    """(M, D): the fewest and the most passes a request may ask of the engine, its INFO `loop_min=M` and `loop=D`; without
    `loop_min`, M is D. (0, 0) without the loop."""
    most, least = loop_info(info), info.get("loop_min")
    return (least if type(least) is int and 2 <= least <= most else most), most


def looped_value(value):
    """An alias's `looped` as it counts: True (the passes of the setting `loop-depth`), the passes it names (2 or 3), or False,
    also for what is none of these."""
    return value if value is True or type(value) is int and 2 <= value <= MOST_PASSES else False


def loop_passes(looped, setting: int, least: int, most: int) -> int:
    """The passes of a `:looped` name: the alias's own number, else the setting's, held inside the engine's M..D; 0 without the loop."""
    return min(max(looped if type(looped) is int else setting, least), most)


def rope_info(info: dict) -> bool:
    """The engine's INFO `rope_context_profiles=1`: it runs RoPE context profiles (the `-512k` aliases are served)."""
    return info.get("rope_context_profiles") == 1


def variants(plan: Plan, info: dict, kv_affecting: dict[str, bool], ucen_given: bool,
             loop_depth: int = 0, rope_given: bool = False, on_demand: bool = False, cells: tuple[int, ...] = ()) -> dict[str, Variant]:
    """Each alias as this engine can serve it, and each listed (not hidden) alias again as `NAME:looped`: the same
    adapters with the loop (an alias with `looped` false, the registry's default, has none; `looped` unset, the config's own aliases,
    has one, as has `NAME-512k:looped`; a registry alias with `looped` true, 2 or 3 has `NAME:looped` only). `info`: the engine's INFO facts (empty before it loads); `kv_affecting`:
    per lora adapter, whether it has a module other than the head (its conversion); `ucen_given`: the engine was
    launched with --ucen-artifact (its start fails without INFO ucen=1); `loop_depth`: the passes of the setting
    `loop-depth` (the config's or the Engine page's; 0: off). Before the engine reports its adapters, an adapter is taken as run
    (the engine refuses to start on one it cannot apply), and before it reports anything the loop runs the alias's passes, else
    `loop_depth`'s; once it does, `:looped` needs its INFO loop=D with D of 2 or more, and runs `loop_passes` of its M..D. With RoPE context profiles each listed alias also comes as `NAME-512k`: the same
    adapters on profile 1 (the plain alias is profile 0), and as `NAME-512k:looped` (profile 1 and the loop: the engine keys such a
    conversation by both bits). They exist when the engine reports INFO
    rope_context_profiles=1, and before it reports anything when it was started with them (`rope_given`); an engine
    without them has no such name. `on_demand` (serve.engine.lora_seats): adapters are seated when a request needs them,
    so one without a bit is served (its bit is missing from the mask until it is seated); only one the engine lists and
    does not run is refused. `cells` (context_size.cells; empty: not known): an alias whose `defaults.context` does not fit them is
    refused; the `-512k` names have a context of their own and carry no such setting."""
    order = [a.name for a in plan.loras]
    engine = lora_info(info) if "lora" in info else None
    least, most = loop_range(info) if info else (2, MOST_PASSES) if loop_depth else (0, 0)
    unrunnable = {name for name, state in lora_items(info) if state == "-"}
    bits = lora_bits(info)
    out = {}
    for al in plan.aliases.values():
        ucen, mask, kv, why = False, 0, [], None
        wmap = dict(al.weights)
        lweights = []
        for name in al.adapters:
            ad = plan.adapters[name]
            if ad.kind == "ucen":
                ucen = True
                kv.append(name)
                if not ucen_given and why is None:
                    why = f"adapter {name!r} (ucen) is not loaded"
                continue
            bit = bits.get(name, None if on_demand else order.index(name))
            if bit is not None:
                mask |= 1 << bit     # the engine's bit (INFO lora= order), else the plan's
                if name in wmap:
                    lweights.append((bit, wmap[name]))
            layers = kv_affecting.get(name, True)
            if layers:
                kv.append(name)
            runs = name not in unrunnable if on_demand else engine.get(name, False) if engine is not None else True
            if not runs and why is None:
                why = (f"adapter {name!r} is not loaded" if engine is not None and name not in engine else
                       f"adapter {name!r} is not run by this engine")
        lweights = tuple(sorted(lweights))
        context, missing = dict(al.defaults).get("context"), why
        rope = context_size.profile(context)
        if why is None and (small := context_size.refusal(context, cells)):
            why = f"defaults.{small}"
        out[al.name] = Variant(al.name, al.adapters, al.hidden, ucen, mask, tuple(sorted(kv)), why, rope=rope, defaults=al.defaults,
                               lweights=lweights, packs=al.packs)
        if not al.hidden:
            depth = loop_passes(al.looped, loop_depth, least, most)
            no_loop = None if depth else "the engine was started without the loop (loop depth 1)"
            if al.looped is not False:
                out[al.name + LOOPED] = Variant(al.name + LOOPED, al.adapters, False, ucen, mask, tuple(sorted(kv)),
                                                why or no_loop, depth, rope=rope, defaults=al.defaults, lweights=lweights, packs=al.packs)
            if rope_info(info) if info else rope_given:
                own = tuple((k, v) for k, v in al.defaults if k != "context")
                out[al.name + LONG] = Variant(al.name + LONG, al.adapters, False, ucen, mask, tuple(sorted(kv)), missing, 0, 1,
                                               own, lweights=lweights, packs=al.packs)
                if al.looped is None:
                    out[al.name + LONG + LOOPED] = Variant(al.name + LONG + LOOPED, al.adapters, False, ucen, mask, tuple(sorted(kv)),
                                                           missing or no_loop, depth, 1, own, lweights=lweights, packs=al.packs)   # the run's YaRN scaling and the loop: both bits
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
    n_expert: int = 0           # routed experts per layer and their FFN width (0: not in the meta)
    n_ff_exp: int = 0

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
                       int(kv[f"{arch}.ssm.group_count"]), int(kv[f"{arch}.ssm.state_size"]),
                       int(kv.get(f"{arch}.expert_count", 0)), int(kv.get(f"{arch}.expert_feed_forward_length", 0)))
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


def read_safetensors(path: Path, skip=None) -> dict[str, np.ndarray]:
    """Every tensor of a .safetensors file as float32, read as data; AdapterError for anything malformed. `skip(name)`: a tensor to leave
    unread (its entry is still checked); each tensor is read on its own, never the whole file."""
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
        if not isinstance(header, dict):
            raise AdapterError(f"{path.name}: unreadable header")
        size = os.fstat(f.fileno()).st_size - 8 - hlen
        out = {}
        for name, t in header.items():
            if name == "__metadata__":
                continue
            try:
                dt, shape, (lo, hi) = DTYPES[t["dtype"]], [int(x) for x in t["shape"]], t["data_offsets"]
            except (KeyError, TypeError, ValueError):
                raise AdapterError(f"{path.name}: {name}: unsupported dtype or entry") from None
            if len(shape) != 2 or min(shape) < 1 or not (0 <= lo <= hi <= size) or hi - lo != dt.itemsize * shape[0] * shape[1]:
                raise AdapterError(f"{path.name}: {name}: bad shape or offsets")
            if skip is not None and skip(name):
                continue
            f.seek(8 + hlen + lo)
            a = np.frombuffer(f.read(hi - lo), dtype=dt).reshape(shape)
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
    bits: int = 16              # 16: A and B as BF16 in the file; 8: `q8_tables`

    @property
    def nbytes(self) -> int:
        """Its bytes in the engine's file: the header and its tables."""
        rank, n_in = self.a.shape
        return 24 + (q8_bytes(rank, n_in, self.b.shape[0]) if self.bits == 8 else 2 * (self.a.size + self.b.size))


def pattern_map(src: Path, value, key: str) -> dict[str, int | float]:
    """PEFT's `rank_pattern` / `alpha_pattern`: {module-name suffix: number}; AdapterError for anything else."""
    if not value:
        return {}
    ok = (lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= MAX_RANK) if key == "rank_pattern" else \
        (lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v))
    if not isinstance(value, dict) or not all(isinstance(k, str) and ok(v) for k, v in value.items()):
        raise AdapterError(f"{src}: {key} must map module names to " + (f"ranks of 1..{MAX_RANK}" if key == "rank_pattern" else "numbers"))
    return dict(value)


def pattern_value(pattern: dict, stem: str, default):
    """What PEFT's pattern gives the module `stem` (its name without `base_model.model.`): the key that equals the name or is a
    dot-bounded suffix of it (`q_proj`, `layers.3.self_attn.q_proj`; the longest wins), else `default`."""
    hits = [k for k in pattern if stem == k or stem.endswith("." + k)]
    return pattern[max(hits, key=len)] if hits else default


# Models of one shape whose layers do not stand for each other: the tensors of an adapter fit both, only its base's name tells them apart.
MODEL_LAYERS = {"qwen3.8-flash-next": 48, "agnes-3.1-pro": 56}
# (the adapter's layers, the model's): for each layer of the model the adapter's layer it was made from. Agnes-3.1-Pro is Flash-Next fine-tuned,
# its layers 20 to 23 written out three times.
LAYER_MAPS = {(48, 56): (*range(24), *range(20, 24), *range(20, 24), *range(24, 48))}
# What writes to the residual stream: each of n runs of a layer has 1/n of the original's weights there, so 1/n of an adapter's change too.
OUTPUT_KINDS = {"o_proj", "out_proj", "shared_expert.down_proj", "experts.down_proj"}


def layer_map(src: Path, cfg: dict, layers, g: Geometry) -> dict[int, list[int]] | None:
    """{the adapter's layer: the model's layers it goes to} for an adapter of another of MODEL_LAYERS that has a map to this one, None for the
    model's own. `layers`: those the adapter has (-1: the head). Whose it is its base's name says, or, when that is another name, its last
    layer. AdapterError without a map, and when neither says it."""
    if g.n_layers not in MODEL_LAYERS.values() or (last := max(layers, default=-1)) < 0:
        return None
    base = str(cfg.get("base_model_name_or_path") or "").rstrip("/")
    theirs = next((n for m, n in MODEL_LAYERS.items() if base.rpartition("/")[2].lower().startswith(m)), None) or \
        next((n for n in MODEL_LAYERS.values() if last == n - 1), None)
    if theirs is None and last < min(MODEL_LAYERS.values()) < g.n_layers:
        raise AdapterError(f"{src.name}: neither its base_model_name_or_path ({base or 'none'}) nor its last layer ({last}) says which model it is for: "
                           f"{' or '.join(MODEL_LAYERS)}")
    if theirs is None or theirs == g.n_layers:
        return None
    if (theirs, g.n_layers) not in LAYER_MAPS:
        raise AdapterError(f"{src.name}: made for {base or 'another model'} ({theirs} layers), the model here has {g.n_layers}: its layers would land on others")
    if last >= theirs:
        raise AdapterError(f"{src.name}: layer {last}, but {base} has {theirs} layers")
    to = {-1: [-1], **{n: [] for n in range(theirs)}}
    for here, there in enumerate(LAYER_MAPS[theirs, g.n_layers]):
        to[there].append(here)
    return to


def mapped(modules: list, to: dict[int, list[int]]) -> list:
    """`modules` (Module, lora_experts.ExpertModule) on the layers of a `layer_map`."""
    return [replace(m, layer=here, scale=m.scale / len(to[m.layer]) if m.kind in OUTPUT_KINDS else m.scale) for m in modules for here in to[m.layer]]


def ucen_file(path: str, g: Geometry, cache: Path) -> str:
    """The ucen artifact (FP32 [layers][n_embd][2]) for this model: the file itself, or its rows put on the model's layers by LAYER_MAPS, kept in
    `cache`. A projection takes the same part out of whatever a layer writes, so every run of a layer has the whole row. A file of any other
    size goes to the engine as it is, which refuses it."""
    row = g.n_embd * 2 * 4
    try:
        size = os.path.getsize(path)
        of = LAYER_MAPS.get((size // row, g.n_layers)) if size % row == 0 else None
        if of is None:
            return path
        rows = np.fromfile(path, dtype="<f4").reshape(-1, g.n_embd * 2)[list(of)].tobytes()
        out = cache / f"ucen-{hashlib.sha256(rows).hexdigest()[:24]}.f32le"
        if not out.is_file():
            cache.mkdir(parents=True, exist_ok=True)
            tmp = out.with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(rows)
            os.replace(tmp, out)
        return str(out)
    except OSError as e:
        raise AdapterError(f"ucen: {e}") from None


def peft_modules(src: Path, strength: float, g: Geometry) -> list[Module]:
    """The modules of a PEFT adapter directory in the pack's order; AdapterError for what the engine cannot apply."""
    try:
        cfg = json.loads((src / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise AdapterError(f"{src}: adapter_config.json: {e}") from None
    if not isinstance(cfg, dict) or cfg.get("peft_type", "LORA") != "LORA":
        raise AdapterError(f"{src}: not a LoRA adapter")
    for key in ("use_dora", "fan_in_fan_out", "modules_to_save", "layers_to_transform"):
        if cfg.get(key):
            raise AdapterError(f"{src}: {key} is not supported")
    if cfg.get("bias", "none") != "none":
        raise AdapterError(f"{src}: LoRA biases are not supported")
    r, alpha = cfg.get("r"), cfg.get("lora_alpha")
    if not isinstance(r, int) or isinstance(r, bool) or not 1 <= r <= MAX_RANK or \
            not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not math.isfinite(alpha):
        raise AdapterError(f"{src}: r must be 1..{MAX_RANK} and lora_alpha a number")
    ranks, alphas = (pattern_map(src, cfg.get(k), k) for k in ("rank_pattern", "alpha_pattern"))
    from serve.engine import lora_experts       # here: lora_experts imports this module
    wrap = lora_experts.wrappers(cfg)
    tensors = read_safetensors(src / "adapter_model.safetensors", skip=lora_experts.takes)
    experts = lora_experts.modules(src, wrap, g, strength, r, alpha, ranks, alphas, bool(cfg.get("use_rslora")))
    pairs: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    stems: dict[tuple[str, int], str] = {}
    for name, t in tensors.items():
        m = TARGET.fullmatch(name)
        mod = None if m is None else ("lm_head" if m["head"] else m["mod"])
        block = {**dict.fromkeys(ATTN_KINDS, "self_attn"), **dict.fromkeys(GDN_KINDS, "linear_attn")}.get(mod, "mlp")
        if mod not in KIND or (not m["head"] and m["block"] != block):
            raise AdapterError(f"{src.name}: {name}: a target this engine cannot apply LoRA to")
        layer = -1 if m["head"] else int(m["layer"])
        pairs.setdefault((mod, layer), {})[m["ab"]] = t
        stems[(mod, layer)] = name[len("base_model.model."):name.rindex(".lora_")]
    if not pairs and not experts:
        raise AdapterError(f"{src.name}: no LoRA tensors")
    to = layer_map(src, cfg, {layer for _, layer in pairs} | {m.layer for m in experts}, g)
    out = []
    for (mod, layer), ab in sorted(pairs.items(), key=lambda kv: (kv[0][1], KIND[kv[0][0]])):
        where = f"{src.name}: {mod}" + ("" if layer < 0 else f" of layer {layer}")
        if set(ab) != {"A", "B"}:
            raise AdapterError(f"{where}: lora_A and lora_B both")
        a, b = ab["A"], ab["B"]
        mr, ma = pattern_value(ranks, stems[(mod, layer)], r), pattern_value(alphas, stems[(mod, layer)], alpha)
        if a.shape[0] != mr or b.shape[1] != mr:
            raise AdapterError(f"{where}: rank {a.shape[0]}/{b.shape[1]}, the config says {mr}")
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise AdapterError(f"{where}: a non-finite weight")
        if layer >= g.n_layers:
            raise AdapterError(f"{where}: the model has {g.n_layers} layers")
        full = layer >= 0 and layer % g.attn_every == g.attn_every - 1
        if (mod in ATTN_KINDS and not full) or (mod in GDN_KINDS and full):
            raise AdapterError(f"{where}: layer {layer} has no {mod}")
        if mod == "lm_head" and (a.shape[1] != g.n_embd or b.shape[0] != g.n_vocab):
            raise AdapterError(f"{where}: {b.shape[0]} x {a.shape[1]}, the head is {g.n_vocab} x {g.n_embd}")
        try:
            a, b = gdn_permute(mod, a, b, g)
        except AdapterError as e:
            raise AdapterError(f"{where}: {e}") from None
        out.append(Module(mod, layer, (ma / math.sqrt(mr) if cfg.get("use_rslora") else ma / mr) * strength, a, b))
    out.extend(experts)
    if to is not None:
        out = mapped(out, to)
    out.sort(key=lambda m: (m.layer, PEFT_KIND[m.kind]))
    return out


def pad16(n: int) -> int:
    return (n + 15) // 16 * 16


def q8_bytes(rank: int, n_in: int, n_out: int) -> int:
    """The size of a module's 8-bit tables (lora_file.hpp q8_bytes)."""
    return pad16(rank * n_in + 2 * rank * (n_in // 32)) + pad16(n_out * rank) + pad16(4 * n_out)


def q8_balance(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A * c and B / c for the power of two c that puts max|A| in [64, 128): the same product, and A's f16 block scales stay clear of
    f16's subnormals, where an adapter with small A would have them rounded coarsely or to 0."""
    peak = float(np.abs(a).max())
    c = np.float32(2.0 ** min(max(6 - math.floor(math.log2(peak)), -64), 64)) if peak > 0 else np.float32(1)
    return a * c, b / c


def q8_arrays(a: np.ndarray, b: np.ndarray):
    """A (rank x in) and B (out x rank), balanced (`q8_balance`) and quantized as the routed experts' records are (lora_experts.q8_parts):
    (A int8, its f16 scale per 32 inputs, B int8, its f32 scale per output row), each flat. AdapterError for an input width the blocks of
    32 do not divide."""
    from serve.engine import lora_experts       # here: lora_experts imports this module
    rank, n_in = a.shape
    if n_in % lora_experts.BLOCK:
        raise AdapterError(f"input width {n_in} is not a multiple of {lora_experts.BLOCK}: this module cannot be stored at 8 bits")
    return [p[0] for p in lora_experts.q8_parts(*q8_balance(a, b), rank, 1)]


def q8_tables(a: np.ndarray, b: np.ndarray) -> bytes:
    """A module's 8-bit tables as the file and the card hold them: A and its scales | B | B's scales, each part padded to 16 bytes."""
    qa, d, qb, bd = q8_arrays(a, b)
    return b"".join(x.ljust(pad16(len(x)), b"\0") for x in (qa.tobytes() + d.tobytes(), qb.tobytes(), bd.tobytes()))


def q8_error(a: np.ndarray, b: np.ndarray) -> float:
    """||B'A' - BA||_F / ||BA||_F of a module's 8-bit tables A', B' (0 for a zero product). ||X Y||_F^2 = sum((X^T X) * (Y Y^T)), so
    only Grams of the rank's size are formed, and the difference is [B' - B, B'] [A; A' - A]."""
    qa, d, qb, bd = q8_arrays(a, b)
    a, b = (x.astype(np.float64) for x in q8_balance(a, b))
    a8 = (qa.reshape(a.shape[0], d.size // a.shape[0], -1) * d.reshape(a.shape[0], -1, 1).astype(np.float64)).reshape(a.shape)
    b8 = qb.reshape(b.shape) * bd.astype(np.float64)[:, None]

    def fro2(x, y):
        return max(float(((x.T @ x) * (y @ y.T)).sum()), 0.0)

    whole = fro2(b, a)
    return math.sqrt(fro2(np.hstack((b8 - b, b8)), np.vstack((a, a8 - a))) / whole) if whole else 0.0


def quant_error(ad: Adapter, g: Geometry) -> dict:
    """What 8 bits cost the adapter `ad`, over its modules other than the routed experts' (those are 8-bit either way): their count,
    their table bytes at 16 and at 8 bits, and the median and max `q8_error` (the module's scale does not move a relative error)."""
    modules = [m for m in peft_modules(Path(ad.path), 1.0, g) if isinstance(m, Module)]
    errors = [q8_error(m.a, m.b) for m in modules]
    return {"modules": len(modules), "bytes16": sum(2 * (m.a.size + m.b.size) for m in modules),
            "bytes8": sum(q8_bytes(*m.a.shape, m.b.shape[0]) for m in modules),
            "median": float(np.median(errors)) if errors else 0.0, "max": max(errors, default=0.0)}


def lora_chunks(modules: list[Module]):
    """The engine's LoRA file (lora_file.hpp) for these modules, in pieces. A routed-expert module (lora_experts.ExpertModule: it has
    `chunks()`) makes the file version 2; a file without one is version 1 as ever. 8-bit modules (`bits` 8) make it version 3, and
    then every module but the experts' is 8-bit."""
    experts = any(hasattr(m, "chunks") for m in modules)
    bits = {m.bits for m in modules if not hasattr(m, "chunks")}
    if len(bits) > 1:
        raise AdapterError("a LoRA file holds 8-bit or 16-bit modules, not both")
    version = FORMAT_VERSION_Q8 if bits == {8} else FORMAT_VERSION_EXPERTS if experts else FORMAT_VERSION
    yield b"BSLTLORA" + struct.pack("<II", version, len(modules))
    for m in modules:
        if hasattr(m, "chunks"):
            yield from m.chunks()
            continue
        rank, n_in = m.a.shape
        yield struct.pack("<IiIIIf", LOOP_KIND[m.kind], m.layer, rank, n_in, m.b.shape[0], m.scale) + \
            (q8_tables(m.a, m.b) if m.bits == 8 else to_bf16(m.a).tobytes() + to_bf16(m.b).tobytes())


def lora_bytes(modules: list[Module]) -> bytes:
    """The engine's LoRA file (lora_file.hpp) for these modules."""
    return b"".join(lora_chunks(modules))


def converted(ad: Adapter, g: Geometry, cache: Path) -> tuple[Path, bool]:
    """The engine's file for a `lora` adapter, converted once and cached by the hash of its inputs; and whether it
    changes the K/V (a module other than the head). The file's json also keeps the inputs' size, time and inode: inputs
    that have not changed since are not read to be hashed again."""
    src = Path(ad.path)
    how = f"{CONVERTER_VERSION}|{g.key()}|{ad.strength!r}|{'q8|' if ad.bits == 8 else ''}"
    parts = [src / "adapter_config.json", src / "adapter_model.safetensors"]
    h = hashlib.sha256(how.encode())
    try:
        of = [how, *([str(p), s.st_size, s.st_mtime_ns, s.st_ino] for p in parts for s in [p.stat()])]
        for meta in cache.glob(f"{glob.escape(ad.name)}-*.json"):
            try:
                kept = json.loads(meta.read_text())
                if kept.get("of") == of and meta.with_suffix(".bsltlora").is_file():
                    return meta.with_suffix(".bsltlora"), bool(kept["kv_affecting"])
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
        for p in parts:
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 22), b""):
                    h.update(chunk)
    except OSError as e:
        raise AdapterError(f"adapter {ad.name}: {e}") from None
    key = h.hexdigest()[:24]
    out, meta = cache / f"{ad.name}-{key}.bsltlora", cache / f"{ad.name}-{key}.json"

    def write(path: Path, chunks) -> None:
        tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
        try:
            with open(tmp, "wb") as f:
                for chunk in chunks:
                    f.write(chunk)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, path)

    try:
        kv = bool(json.loads(meta.read_text())["kv_affecting"])
        if out.is_file():
            write(meta, [json.dumps({"kv_affecting": kv, "of": of}).encode()])
            return out, kv
    except (OSError, ValueError, KeyError, TypeError):
        pass
    modules = peft_modules(src, ad.strength, g)
    for m in modules:
        if isinstance(m, Module):
            m.bits = ad.bits
    cache.mkdir(parents=True, exist_ok=True)
    kv = any(m.kind != "lm_head" for m in modules)
    write(out, lora_chunks(modules))
    write(meta, [json.dumps({"kv_affecting": kv, "of": of}).encode()])
    return out, kv

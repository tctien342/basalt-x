"""One alias for several models (LoraLibrary's `others`, `activate` and what its registry shows of them).

An alias lives in the registry of the model it was made for, its home, and may be active for other models too: they then serve it from there,
so there is one definition and an edit under any model changes that one. Its entry at home gets one more key, and only when it is needed:

    "elsewhere": {"models": [aliases of the models, as the config names them, that it is active for beside its home],
                  "adapters": [ids], "weights": {id: factor}, "packs": [...]      what was put in under another model and its home does not have,
                  "defaults": {...}, "looped": ...                                settings of the engine (ENGINE_SETTINGS) that were set under another model}

Everything else in the entry is what its home can serve, so a release that does not know the key runs the alias as it stands there, and keeps
the key. `seen_by` turns the entry round for another model: what that one has is in the usual fields, the rest in `elsewhere`. A library's
`registry()` has its own aliases and those of the others that are active for its model; these carry "home", which is in no file: `_save`
takes them back to where they live. What the running engine does not offer of an alias's settings is left out of its requests (`lacks`)."""
from __future__ import annotations

import copy
import dataclasses
import os

from serve import context_size, expert_modes
from serve.engine.lora import loop_range, looped_value, parse_plan

# what of an alias's `defaults` only the engine of its model can say yes to
ENGINE_SETTINGS = ("context", "quality_mode", "expert_mode", "expert_reads", "adaptive_k", "expert_prior", "missed_q2", "prompt_mode", "layer_runs")


def defaults_of(al: dict) -> dict:
    """All of an alias's `defaults`. One that stands in the usual place counts more: a release without `elsewhere` wrote it later."""
    return {**((al.get("elsewhere") or {}).get("defaults") or {}), **(al.get("defaults") or {})}


def looped_of(al: dict):
    return looped_value(al.get("looped")) or looped_value((al.get("elsewhere") or {}).get("looped"))


def adapters_of(al: dict) -> list[str]:
    """All of an alias's adapters, in the order they were given (`order`, in no file); from a file those that its home lacks come last."""
    away = al.get("elsewhere") or {}
    order = {ident: i for i, ident in enumerate(away.get("order") or [])}
    return sorted(dict.fromkeys([*(al.get("adapters") or []), *(away.get("adapters") or [])]), key=lambda i: order.get(i, len(order)))


def seen_by(al: dict, reg: dict) -> dict:
    """An alias with `elsewhere` as the model of `reg` has it: the adapters and packs of that registry in the usual fields, the others kept beside them."""
    from serve.engine.lora_library import SERVED
    away, known = dict(al.get("elsewhere") or {}), reg.get("ple_packs") or {}
    served = {i for i, e in reg["adapters"].items() if e.get("status") in SERVED}
    weights, packs = {**(away.get("weights") or {}), **(al.get("weights") or {})}, [*(al.get("packs") or []), *(away.get("packs") or [])]
    weighed = {i for i in served if reg["adapters"][i].get("kind") == "lora"}
    out = {**al, "adapters": [i for i in adapters_of(al) if i in served]}
    for key, here, rest in (("adapters", None, [i for i in adapters_of(al) if i not in served]),
                            ("weights", {i: w for i, w in weights.items() if i in weighed}, {i: w for i, w in weights.items() if i not in weighed}),
                            ("packs", [p for p in packs if p["id"] in known], [p for p in packs if p["id"] not in known])):
        if here:
            out[key] = here
        elif here is not None:
            out.pop(key, None)
        if rest:
            away[key] = rest
        else:
            away.pop(key, None)
    return {**out, "elsewhere": {**away, "order": adapters_of(al)}}


def settle(entry: dict, current: dict, defaults: dict, looped) -> None:
    """Write `defaults` and `looped` into `entry`, a shared alias that had those of `current`: an engine setting that was changed under another model than
    its home, where nobody can say now whether the home's engine has it, goes to `elsewhere`, and one that is there stays while it is the same."""
    away, was, home = entry["elsewhere"], defaults_of(current), "home" not in entry
    before = away.get("defaults") or {}
    kept = {k: v for k, v in defaults.items() if k in ENGINE_SETTINGS and (k in before if v == was.get(k) else not home)}
    entry["defaults"] = {k: v for k, v in defaults.items() if k not in kept}
    loop_kept = bool(looped) and ("looped" in away if looped == looped_of(current) else not home)
    entry["looped"] = False if loop_kept else looped
    for key, value in (("defaults", kept), ("looped", looped if loop_kept else None)):
        if value:
            away[key] = value
        else:
            away.pop(key, None)


def tidy(al: dict) -> dict:
    """The entry as it is written: without an `elsewhere` that says nothing."""
    away = {k: v for k, v in (al.get("elsewhere") or {}).items() if v and k != "order"}
    return {**{k: v for k, v in al.items() if k not in ("home", "elsewhere")}, **({"elsewhere": away} if away else {})}


def with_shared(reg: dict, model: str, others) -> dict:
    """`reg`, the registry of `model`, with its aliases as that model has them and, behind them, the active ones of `others` ((model, registry) pairs).
    A name that is there already stays what it is."""
    from serve.engine.lora_library import SERVED
    for name, al in reg["aliases"].items():
        if al.get("elsewhere"):
            reg["aliases"][name] = seen_by(al, reg)
    for home, other in others:
        for name, al in other["aliases"].items():
            if al.get("status") in SERVED and model in ((al.get("elsewhere") or {}).get("models") or ()) and name not in reg["aliases"]:
                reg["aliases"][name] = {**seen_by(copy.deepcopy(al), reg), "home": home}
    return reg


def add_to_plan(plan, path: str, model: str, others: dict[str, str]) -> None:
    """At a start: the aliases that are active for `model` but live in `others` ({model: registry file}) join the plan of its own registry (serve/config.py).
    One that cannot be read never stops the model that can."""
    from serve.engine.lora_library import expand_registry, load_registry
    there = []
    for home, file in others.items():
        try:
            there.append((home, load_registry(file)))
        except (OSError, ValueError) as e:
            print(f"[server] warning: the aliases of {home} are not read: {e}", flush=True)
    try:
        reg = with_shared(load_registry(path), model, there)
        if shared := [n for n, al in reg["aliases"].items() if "home" in al and n not in plan.aliases]:
            more = parse_plan(*expand_registry(reg)).aliases
            plan.aliases.update({n: more[n] for n in shared})
    except (OSError, ValueError) as e:
        print(f"[server] warning: no alias of another model is served: {e}", flush=True)


class Shared:
    model = title = ""          # the model of this registry as the config names it (`alias`), and for people
    away = False                # of a model that is not in use: there is no engine to ask, so what only it can answer stays as it is
    others: dict = {}           # {model: LoraLibrary} of the other models of the server's choice (serve/model_choice.py), `away` all of them
    _peeked = (None, None)

    def _peek(self) -> dict:
        """This registry for another library, read again when the file is another one; not to be changed."""
        from serve.engine import lora_library as ll
        st = os.stat(self.path)
        seen = (st.st_ino, st.st_mtime_ns, st.st_size)
        if self._peeked[0] != seen:
            self._peeked = (seen, ll.load_registry(self.path))
        return self._peeked[1]

    def _others(self):
        for home, lib in self.others.items():
            try:
                yield home, lib._peek()
            except (OSError, ValueError):
                continue

    def of(self, model: str | None, name: str | None = None):
        """The library that answers for alias `name` of `model`: this one for its own model and for what is active here, else that model's own.
        Refused for a model without a registry here."""
        from serve.engine import lora_library as ll
        if model is None or model == self.model or (self.registry()["aliases"].get(name) or {}).get("home") == model:
            return self
        if model not in self.others:
            raise ll.Refused(f"no aliases of a model {str(model)[:60]!r} on this server")
        return self.others[model]

    def _save(self, new: dict, old: dict | None = None) -> None:
        """Write this model's registry (with `old`, what was read: only when it changed), and each alias of another model that changed to its own."""
        from serve.engine import lora_library as ll

        def own(reg):
            return {**reg, "aliases": {n: tidy(a) for n, a in reg["aliases"].items() if "home" not in a}}
        if old is None or own(new) != own(old):
            ll.save_registry(self.path, own(new))
        if old is not None:
            for name, al in new["aliases"].items():
                if "home" in al and al != old["aliases"].get(name):
                    self.others[al["home"]]._take(name, al)

    def _take(self, name: str, al: dict) -> None:
        """An alias of this registry comes back from an edit under another model; what it has of this model is checked as an edit here is."""
        from serve.engine import lora_library as ll
        with self.held_op():
            reg = self.registry()
            if name not in reg["aliases"]:
                raise ll.Refused(f"{name!r} is no alias of {self.title} any more")
            al = seen_by({k: v for k, v in al.items() if k != "home"}, reg)
            check = self._alias_check(reg, {}, name, creating=False, current=al)
            if not check["ok"]:
                raise ll.Refused(f"{self.title}: " + "; ".join(check["errors"]))
            new = {**reg, "aliases": {**reg["aliases"], name: al}}
            parse_plan(*ll.expand_registry(new))
            self._save(new, reg)

    def activate(self, home: str, name: str, on: bool) -> dict:
        """Serve alias `name` of model `home` under this model too, or no longer: {"name", "active"}."""
        from serve.engine import lora_library as ll
        with self.held_op():
            lib = self.others.get(home)
            al = lib.registry()["aliases"].get(name) if lib else None
            if al is None:
                raise ll.Refused(f"no alias {name!r} of another model {str(home)[:60]!r}")
            reg = self.registry()
            there = (reg["aliases"].get(name) or {}).get("home") == home
            if on and not there:
                if why := ll.alias_protection(lib.registry(), name):
                    raise ll.Refused(f"alias {name!r} is {why} of {lib.title}: it stays with its model")
                if name in reg["aliases"] or ll.protected_name(reg, name):
                    raise ll.Conflict(f"{self.title} has an alias {name!r} of its own")
            if on != there:
                lib._active(name, self.model, on)
                try:
                    self._install(self.registry())
                except BaseException:
                    lib._active(name, self.model, not on)
                    self._install(self.registry())
                    raise
            return {"name": name, "active": on}

    def _active(self, name: str, model: str, on: bool) -> None:
        with self.held_op():
            reg = self.registry()
            new = copy.deepcopy(reg)
            away = new["aliases"][name].setdefault("elsewhere", {})
            away["models"] = [m for m in away.get("models") or [] if m != model] + [model] * on
            self._save(new, reg)

    def lacks(self, defaults: dict) -> list[str]:
        """The engine settings in `defaults` that the running engine does not have; before it has said what it has, only those that are known anyway."""
        info, has = getattr(self.engine, "info", None) or {}, set()
        if context_size.refusal(defaults.get("context"), context_size.cells(self.engine)):
            has.add("context")
        if not expert_modes.known(defaults.get("expert_mode", expert_modes.FULL)):
            has |= {"expert_mode", "expert_reads"}
        if info:
            has |= set() if info.get("modes") else {"quality_mode", "expert_prior", "adaptive_k"}
            has |= set() if info.get("missed_q2") else {"missed_q2", "prompt_mode"}
            has |= {"layer_runs"} if (defaults.get("layer_runs") or 0) > int(info.get("runs") or 0) else set()
        return [] if self.away else [k for k in ENGINE_SETTINGS if k in has and k in defaults]

    def for_engine(self, alias):
        """A shared alias of the plan (serve.engine.lora.Alias) without what the running engine lacks."""
        gone, info = self.lacks(dict(alias.defaults)), getattr(self.engine, "info", None) or {}
        return dataclasses.replace(alias, defaults=tuple((k, v) for k, v in alias.defaults if k not in gone),
                                   looped=False if info and not loop_range(info)[1] else alias.looped)

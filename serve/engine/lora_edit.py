"""The library's edits of an adapter it has (LoraLibrary's `set` and `remove`): its default strength, about text and table
bits, and its removal with the aliases that use it. `_switch` puts a new engine file in an adapter's place (an update's new
revision, or the same files at other bits) while the old one stays until the new one passed. Removal keeps the files (moved to `<models dir>/.removed/`) and goes retire, registry,
files, so a crash never leaves an alias naming a missing adapter. (serve.engine.lora_library imports this module, so its
names are read inside the methods.)"""
from __future__ import annotations

import copy
import os
import struct
from pathlib import Path

from serve.engine import lora_seats
from serve.engine.lora import AdapterError, parse_plan


class Edits:
    # -- default strength, about, status and bits --
    def set(self, ident: str, spec: dict) -> dict:
        """Change an adapter's default strength, about text and/or status (testing or live: the owner's judgement, what the
        console and the chat assistant say of it) now; running requests keep their weights. With other `bits` than it has,
        those still apply now and the `convert` operation is started: {"operation"}."""
        from serve.engine import lora_library as ll
        if not spec or set(spec) - {"strength", "about", "bits", "status"}:
            raise ll.Refused("send strength, about, status and/or bits")
        change = {}
        if "status" in spec:
            if spec["status"] not in ll.SERVED:
                raise ll.Refused('status: "testing" or "live"')
            change["status"] = spec["status"]
        if "strength" in spec:
            change["strength"] = ll._number(spec["strength"], "strength")
        if "about" in spec:
            change["about"] = ll._about(spec["about"])
        if "bits" in spec:
            bits = ll._bits(spec["bits"])
            if bits != ll.bits_of(self._convertible(self.registry(), ident)):
                first = (lambda: self._apply(ident, change)) if change else None
                return {"operation": self.start("convert", ident, lambda step: self._convert_bits(ident, bits, step), first)}
        if not self._op.acquire(blocking=False):
            running = self.operation or {}
            raise ll.Busy(f"another operation is running ({running.get('kind')} {running.get('adapter')})")
        try:
            return self._apply(ident, change)
        finally:
            self._op.release()

    def _apply(self, ident: str, change: dict) -> dict:
        """Write strength and about and install the table. The caller holds the operation lock."""
        from serve.engine import lora_library as ll
        reg = self.registry()
        e = reg["adapters"].get(ident)
        if e is None:
            raise ll.Refused(f"no adapter {ident!r}")
        if "strength" in change and e.get("kind") != "lora":
            raise ll.Refused(f"{ident}: a ucen adapter has no strength")
        if "status" in change and (e.get("kind") != "lora" or e.get("status") not in ll.SERVED):
            raise ll.Conflict(f"{ident}: only a served lora adapter is switched between testing and live")
        moved = change.get("strength", ll.default_strength(e)) != ll.default_strength(e)
        new = self._write(lambda r: r["adapters"][ident].update(change))
        if moved:
            try:
                self._install(new)
            except BaseException:
                self._write(lambda r: r["adapters"].__setitem__(ident, e))
                self._install(reg)
                raise
        now = new["adapters"][ident]
        return {"id": ident, "strength": None if now.get("kind") == "ucen" else ll.default_strength(now), "about": now.get("about") or "",
                "status": now.get("status"),
                "aliases": [n for n, a in new["aliases"].items()
                            if moved and ident in a.get("adapters", []) and ident not in (a.get("weights") or {})]}

    def _convertible(self, reg: dict, ident: str) -> dict:
        """The adapter's entry, or why its bits cannot be chosen (Conflict)."""
        from serve.engine import lora_library as ll
        e = reg["adapters"].get(ident)
        if e is None:
            raise ll.Refused(f"no adapter {ident!r}")
        if e.get("kind") != "lora" or e.get("status") not in ll.SERVED:
            raise ll.Conflict(f"{ident}: only a served lora adapter can be stored at other bits (ucen is one direction, not tables)")
        if self.has_experts(ident, e):
            raise ll.Conflict(f"{ident}: a routed-expert adapter is 8-bit inside already")
        return e

    def has_experts(self, ident: str, entry: dict) -> bool:
        """Whether the adapter has routed-expert modules, by its engine file's headers, else its registry `targets`."""
        from serve.engine import lora_library as ll
        file = self.files.get(ll.engine_name(entry, ident))
        found = self._file_experts(file) if file else None
        return any(m.startswith("experts.") for m in ll.alias_modules(entry)) if found is None else found

    def _file_experts(self, file: str) -> bool | None:
        """None: the engine file cannot be read. Engine files are named by their content, so the answer is kept."""
        if file not in self._experts:
            try:
                self._experts[file] = any(kind in lora_seats.EXPERT_KINDS for kind, _, _ in lora_seats.file_modules(file))
            except (OSError, struct.error, AdapterError):
                return None
        return self._experts[file]

    # -- a new engine file in an adapter's place --
    def _new_name(self, ident: str, rev: str, bits: int) -> str:
        """An engine name no adapter holds or held: `<id>[.<rev>][.q8]`, numbered when taken."""
        from serve.engine import lora_library as ll
        stem = ".".join(p for p in (ident, rev, "q8" if bits == 8 else "") if p)
        taken = {*self.files, *self.status(), *(ll.engine_name(e, i) for i, e in self.registry()["adapters"].items())}
        name, n = stem, 1
        while name in taken:
            n += 1
            name = f"{stem}.{n}"
        return name

    def _convert_bits(self, ident: str, bits: int, step) -> None:
        """The same files at other bits, from disk."""
        from serve.engine import lora_library as ll
        try:
            e = self._convertible(self.registry(), ident)
            self._switch(ident, self._new_name(ident, "", bits), Path(e["path"]), bits, step, lambda t: None)
        except BaseException as ex:
            why = f"switch to {bits}-bit failed {ll.utc()}: {str(ex)[:300]}"
            self._write(lambda r: r["adapters"][ident].update(bits_error=why))
            raise

    def _switch(self, ident: str, new: str, peft: Path, bits: int, step, changes) -> None:
        """Convert `peft` at `bits`, `LORA ADD` it as `new`, ask the canary through a hidden alias, switch the alias table,
        write the registry (`changes(entry)` says what else of it changes) and retire the old engine adapter, which running
        requests keep until they end. A failure retires `new` and leaves the old one in place."""
        from serve.engine import lora_library as ll
        reg = self.registry()
        e = reg["adapters"][ident]
        old, switched = ll.engine_name(e, ident), False
        try:
            step("converting for the engine")
            efile = self._converted(new, peft, bits)
            kv = {new: self._file_kv[new]}
            quality = self._q8_error(new, peft) if bits == 8 else None
            step(f"adding {new} to the engine")
            if e.get("load") == "pinned":
                self._pin_next.add(new)
            with self.seats.hold(lambda: [new]):
                canary = f"canary-{new.replace('.', '-')}"
                trial = copy.deepcopy(reg)
                trial["adapters"][ident].update(engine_name=new, path=str(peft), bits=bits)
                trial["aliases"][canary] = {"adapters": [ident], "hidden": True, "status": "live"}
                self._install(trial, kv)
                switched = True
                self._canary(canary, self._base_alias(reg), bool((e.get("canary") or {}).get("allow_same")), step)

                def promote(r):
                    t = r["adapters"][ident]
                    if str(peft) != e.get("path"):
                        t.pop("q8_error", None)          # (other files: the number was the old ones')
                    t.update(engine_name=new, path=str(peft), engine_bytes=efile.stat().st_size, checked=ll.utc()[:10])
                    t.pop("bits", None)
                    t.pop("bits_error", None)
                    if bits == 8:
                        t.update(bits=8, q8_error=quality)
                    changes(t)
                    if (t.get("source") or {}).get("type") == "trained":      # another version can change other modules
                        try:
                            t.update(ll.module_facts(str(efile)))
                        except (OSError, struct.error, ll.AdapterError):
                            pass
                step("writing the registry and switching the alias table")
                self._install(self._write(promote), kv)
        except BaseException:
            if switched:
                self._install(reg, {})
            self.seats.retire(new)
            raise
        step(f"retiring {old}")
        self.seats.retire(old)

    def _q8_error(self, name: str, peft) -> dict | None:
        """What the converter says 8 bits lose on this adapter (lora.quant_error), None when it cannot."""
        from serve.engine import lora_library as ll
        try:
            return self._quality(ll.Adapter(name, "lora", str(peft), 1.0, 8), self._geometry())
        except (OSError, ValueError):
            return None

    # -- remove --
    def remove(self, ident: str, aliases=None) -> dict:
        """Remove an adapter; `aliases` must name exactly the aliases that use it, which go with it."""
        from serve.engine import lora_library as ll
        if aliases is not None and (not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases)):
            raise ll.Refused("aliases: a list of alias names")
        named = list(aliases or [])
        self._removable(self.registry(), ident, named)
        return self.start("remove", ident, lambda step: self._remove(ident, named, step))

    @staticmethod
    def _removable(reg: dict, ident: str, named: list[str]) -> list[str]:
        """The aliases that go with the adapter, or why it stays (Refused)."""
        from serve.engine import lora_library as ll
        e = reg["adapters"].get(ident)
        if e is None:
            raise ll.Refused(f"no adapter {ident!r}")
        if e.get("kind") != "lora":
            raise ll.Conflict(f"{ident}: the ucen adapter cannot be removed")
        if e.get("load") == "pinned":
            raise ll.Conflict(f"{ident}: a pinned adapter cannot be removed")
        users = [n for n, a in reg["aliases"].items() if ident in a.get("adapters", []) and "home" not in a]      # (one of another model goes on without it)
        if set(named) != set(users):
            raise ll.Conflict(f"{ident}: aliases use it; name exactly them in \"aliases\" to delete them with it: {', '.join(users)}"
                           if users else f"{ident}: no alias uses it; send no \"aliases\"", users)
        for n in users:       # an alias that is not served is nobody's base: it goes unless its name is reserved
            why = ll.alias_protection(reg, n) if reg["aliases"][n].get("status") in ll.SERVED else \
                "a protected base alias" if ll.protected_name(reg, n) else None
            if why:
                raise ll.Conflict(f"{ident}: alias {n!r} is {why} and cannot be deleted", users)
        return users

    def _remove(self, ident: str, named: list[str], step) -> None:
        """Retire, then the registry, then the files: a crash never leaves an alias naming a missing adapter."""
        from serve.engine import lora_library as ll
        reg = self.registry()
        users = self._removable(reg, ident, named)
        entry = reg["adapters"][ident]

        def drop(r):
            r["adapters"].pop(ident)
            for n in users:
                r["aliases"].pop(n, None)
        new = copy.deepcopy(reg)
        drop(new)
        parse_plan(*ll.expand_registry(new))
        step("switching the alias table")
        self._install(new)
        try:
            if entry.get("status") in ll.SERVED:
                step(f"retiring {ll.engine_name(entry, ident)}")
                self.seats.retire(ll.engine_name(entry, ident))
            step("writing the registry")
            new = self._write(drop)
        except BaseException:
            self._install(reg)
            raise
        self._move_removed(entry, new, step)

    def _move_removed(self, entry: dict, reg: dict, step) -> None:
        """The removed entry's dirs under the models dir to `.removed/<dir>-<UTC>` (never deleted); one the registry still
        names stays."""
        from serve.engine import lora_library as ll
        refs = {os.path.realpath(str(a.get("path"))) for a in reg["adapters"].values() if a.get("path")}
        dirs = []
        for path in (entry.get("path"), (entry.get("previous") or {}).get("path")):
            if path:
                d = Path(path)
                dirs += [d, d.with_name(d.name[:-5])] if d.name.endswith("-peft") else [d]
        for d in dict.fromkeys(dirs):
            if not d.is_dir() or d.resolve().parent != self.models_dir.resolve() or os.path.realpath(d) in refs:
                continue
            to = self.models_dir / ".removed" / f"{d.name}-{ll.stamp()}"
            to.parent.mkdir(parents=True, exist_ok=True)
            os.replace(d, to)
            step(f"moved {d.name} to .removed/{to.name}")

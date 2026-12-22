"""The library's edits of an adapter it has (LoraLibrary's `set` and `remove`): its default strength and about text, and its
removal with the aliases that use it. Removal keeps the files (moved to `<models dir>/.removed/`) and goes retire, registry,
files, so a crash never leaves an alias naming a missing adapter. (serve.engine.lora_library imports this module, so its
names are read inside the methods.)"""
from __future__ import annotations

import copy
import os
from pathlib import Path

from serve.engine.lora import parse_plan


class Edits:
    # -- default strength and about --
    def set(self, ident: str, spec: dict) -> dict:
        """Change an adapter's default strength and/or about text now; running requests keep their weights."""
        from serve.engine import lora_library as ll
        if not spec or set(spec) - {"strength", "about"}:
            raise ll.Refused("send strength and/or about")
        change = {}
        if "strength" in spec:
            change["strength"] = ll._number(spec["strength"], "strength")
        if "about" in spec:
            change["about"] = ll._about(spec["about"])
        if not self._op.acquire(blocking=False):
            running = self.operation or {}
            raise ll.Busy(f"another operation is running ({running.get('kind')} {running.get('adapter')})")
        try:
            reg = self.registry()
            e = reg["adapters"].get(ident)
            if e is None:
                raise ll.Refused(f"no adapter {ident!r}")
            if "strength" in change and e.get("kind") != "lora":
                raise ll.Refused(f"{ident}: a ucen adapter has no strength")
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
                    "aliases": [n for n, a in new["aliases"].items()
                                if moved and ident in a.get("adapters", []) and ident not in (a.get("weights") or {})]}
        finally:
            self._op.release()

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
        users = [n for n, a in reg["aliases"].items() if ident in a.get("adapters", [])]
        if set(named) != set(users):
            raise ll.Conflict(f"{ident}: aliases use it; name exactly them in \"aliases\" to delete them with it: {', '.join(users)}"
                           if users else f"{ident}: no alias uses it; send no \"aliases\"", users)
        for n in users:       # an alias that is not served is nobody's base: it goes unless its name is reserved
            why = ll.alias_protection(reg, n) if reg["aliases"][n].get("status") in ll.SERVED else \
                "a protected base alias" if n in ll.PROTECTED_ALIASES else None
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

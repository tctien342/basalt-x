"""The knowledge packs of a model: rows of its per-layer embedding table replaced per alias (the files: serve/engine/ple_pack_file.py).

They live in the LoRA registry (serve/engine/lora_library.py): `ple_packs` (id -> entry with its versions) and an alias's `packs`
([{id, on, strength?}]); the files are `<registry dir>/packs/<id>/<version>.plepatch`, never edited. An alias's packs that are on, at
their strengths, become the `packs=` key of its requests (serve/engine/lora.py), and `ready` has the engine load them and mix the
set (`PLEPACK`, src/models/qwen4exp/serve/README.md) before a request or a changed alias uses it.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

import numpy as np

from serve.engine import lora_audit
from serve.engine.errors import EngineError
from serve.engine.lora import NAME, parse_plan
from serve.engine.last_answer import LastAnswer
from serve.engine.lora_library import SERVED, SHA40, Conflict, Refused, expand_registry, pack_strength, stamp, utc
from serve.engine.ple_pack_file import PackError, convert, digest, read_pack, stock_rows, table_identity, write_pack

FILE_MAX = 1 << 30                          # a downloaded file
SETS_MAX = 16                               # packs one alias has on (the engine's kPlePacks)
STRENGTH_MAX = 2.0
VERSION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,39}")
LINK = re.compile(r"https://huggingface\.co/([A-Za-z0-9._-]+/[A-Za-z0-9._-]+)/(?:blob|resolve)/([A-Za-z0-9._-]+)/([A-Za-z0-9._/-]+)")
READY_S = 60.0


def _strength(v) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= STRENGTH_MAX:
        raise Refused("strength: a number from 0 to 2")
    return round(float(v), 6)


def _text(v, what: str, most: int = 500) -> str:
    if not isinstance(v, str) or len(v) > most or any(ord(c) < 32 and c not in "\n\t" for c in v):
        raise Refused(f"{what}: text of at most {most} characters")
    return v.strip()


class PackLibrary:
    """The packs of a LoRA library `lib` (serve.engine.lora_library.LoraLibrary: its registry, its one operation at a time, its
    engine). `model`: the model file (serve.engine.lora_audit.Pack)."""

    def __init__(self, lib, model):
        self.lib, self.model, self.table = lib, model, table_identity(model)
        self.dir = lib.models_dir / "packs"
        self._ready: set[tuple] = set()          # (engine process, set text): what that engine has mixed
        self._lock = threading.Lock()
        self._ids: dict[str, np.ndarray] = {}    # digest -> its row ids, for `shared`
        self._shown = LastAnswer(self.status)    # for the page

    # -- the engine --
    def _engine_up(self) -> bool:
        e = self.lib.engine
        return e is not None and hasattr(e, "pack_command") and e.alive() and getattr(e, "asleep", False) is not True

    def status(self) -> dict:
        return json.loads(self.lib.engine.pack_command("PLEPACK", 30.0))

    def ready(self, text: str, reg: dict | None = None) -> None:
        """Return once the engine has the set `text` ("<digest>:<strength>,..."): its packs loaded and mixed. A restarted engine
        gets them again here. EngineError when it cannot."""
        key = (getattr(self.lib.engine, "gen", 0), text)
        if key in self._ready:
            return
        with self._lock:
            files = None
            end, wait = time.monotonic() + READY_S, 0.01
            asked = False
            while True:
                st = self.status()
                mine = next((s for s in st["sets"] if s["packs"] == text), None)
                if asked and mine is not None and mine["state"] != "mixing":
                    if mine["state"] == "failed":
                        raise EngineError(f"knowledge packs: {mine.get('error')}")
                    self._ready = {k for k in self._ready if k[0] == key[0]} | {key}
                    return
                if not asked:
                    have = {p["digest"] for p in st["packs"] if p["state"] != "failed"}
                    for d in (item[:16] for item in text.split(",")):
                        if d not in have:
                            files = files or self._files(reg or self.lib.registry())
                            if d not in files:
                                raise EngineError(f"knowledge packs: no file of {d}")
                            self.lib.engine.pack_command(f"PLEPACK ADD {d} {files[d]}", 30.0)
                    self.lib.engine.pack_command(f"PLEPACK SET {text}", 30.0)
                    asked = True
                    continue
                if time.monotonic() > end:
                    raise EngineError(f"knowledge packs: the engine did not finish them in {READY_S:g} s")
                time.sleep(wait)
                wait = min(2 * wait, 0.25)

    @staticmethod
    def _files(reg: dict) -> dict[str, str]:
        return {v["digest"]: v["file"] for e in (reg.get("ple_packs") or {}).values() for v in e["versions"]}

    def _forget(self, reg: dict, digests) -> None:
        """DROP what the engine holds of `digests` that no pack in `reg` serves now."""
        used = {e["digest"] for e in (reg.get("ple_packs") or {}).values()}
        for d in set(digests) - used:
            self._ready = {k for k in self._ready if d not in k[1]}
            if self._engine_up():
                try:
                    self.lib.engine.pack_command(f"PLEPACK DROP {d}", 30.0)
                except (OSError, ValueError, RuntimeError, TimeoutError):
                    pass                          # it was not loaded

    # -- reading --
    def prime(self) -> None:
        """Have an answer of the engine before the first page asks."""
        try:
            if self._engine_up():
                self._shown.get()
        except (OSError, ValueError, RuntimeError, TimeoutError):
            pass

    def describe(self) -> dict:
        reg = self.lib.registry()
        st = self._shown.get() if self._engine_up() else {"packs": [], "sets": []}
        engine = {p["digest"]: p for p in st["packs"]}
        used = {}
        for name, al in reg["aliases"].items():
            for p in al.get("packs") or []:
                used.setdefault(p["id"], []).append({"alias": name, "on": bool(p.get("on"))})
        packs = {}
        for ident, e in (reg.get("ple_packs") or {}).items():
            p = engine.get(e["digest"]) or {}
            packs[ident] = {**e, "strength": pack_strength(e), "state": p.get("state", "not loaded"), "error": p.get("error"),
                            "read": p.get("read", 0), "hit": p["used"] / p["read"] if p.get("read") else None,
                            "used_by": used.get(ident, [])}
        aliases = {n: [{**p, "strength": p.get("strength", pack_strength(reg["ple_packs"][p["id"]]))} for p in al["packs"]]
                   for n, al in reg["aliases"].items() if al.get("packs")}
        return {"table": self.table, "packs": packs, "aliases": aliases, "operation": self.lib.operation}

    def shared(self, uses: list[tuple[str, float]]) -> dict:
        """What the packs of `uses` (id, strength) have in common: rows changed in all, rows more than one changes, and per pair how
        many, with the stronger of the two (None: equal)."""
        packs, ids = self.lib.registry().get("ple_packs") or {}, {}
        for ident, _ in uses:
            if ident not in packs:
                raise Refused(f"no pack {ident!r}")
            e = packs[ident]
            if e["digest"] not in self._ids:
                self._ids[e["digest"]] = read_pack(e["file"])[2]
            ids[ident] = self._ids[e["digest"]]
        _, n = np.unique(np.concatenate(list(ids.values())), return_counts=True) if ids else (None, np.zeros(0, int))
        pairs = []
        for i, (a, sa) in enumerate(uses):
            for b, sb in uses[i + 1:]:
                both = len(np.intersect1d(ids[a], ids[b], assume_unique=True))
                if both:
                    pairs.append({"a": a, "b": b, "rows": both, "stronger": a if sa > sb else b if sb > sa else None})
        return {"rows": len(n), "shared": int((n > 1).sum()), "pairs": pairs}

    def alias_uses(self, alias: str) -> list[tuple[str, float]]:
        reg = self.lib.registry()
        if alias not in reg["aliases"]:
            raise Refused(f"no alias {alias!r}")
        rows = [(p["id"], p.get("strength", pack_strength(reg["ple_packs"][p["id"]]))) for p in reg["aliases"][alias].get("packs") or []
                if p.get("on")]
        return [(i, s) for i, s in rows if s > 0]

    # -- changing --
    def _change(self, change) -> dict:
        """`change(reg)` on a copy of the registry; the engine gets the sets the aliases need after it, then the registry and the
        alias table switch together. A request that already runs keeps the set it began with."""
        with self.lib.held_op():
            return self._change_held(change)

    def _change_held(self, change) -> dict:
        with self.lib._rw:
            reg = self.lib.registry()
            new = copy.deepcopy(reg)
            out = change(new)
            if self._engine_up():
                before = {a.packs for a in parse_plan(*expand_registry(reg)).aliases.values()}
                for text in {a.packs for a in parse_plan(*expand_registry(new)).aliases.values()} - before - {""}:
                    self.ready(text, new)
            self.lib.commit(reg, new)
            self._forget(new, [e["digest"] for e in (reg.get("ple_packs") or {}).values()])
            return out

    def add_file(self, path, ident: str, version: str | None = None, *, activate: bool = True, **facts) -> dict:
        """Check a local .plepatch or .pleo file and keep it as a version of pack `ident` (a new pack, or the next version of one);
        `activate`: it becomes the version the aliases read. `facts`: name, about, origin {type, ..}, licence, languages, count
        ("facts"), tests, strength, status. Returns the entry."""
        with self.lib.held_op():
            return self._add_file(path, ident, version, activate, facts)

    def _add_file(self, path, ident, version, activate, facts) -> dict:
        if not isinstance(ident, str) or not NAME.fullmatch(ident) or "." in ident:
            raise Refused('id: letters, digits, "-" and "_"')
        unknown = set(facts) - {"name", "about", "origin", "licence", "languages", "facts", "tests", "strength", "status"}
        if unknown:
            raise Refused(f"unknown: {', '.join(sorted(unknown))}")
        try:
            manifest, ids, rows, seen = convert(path, self.table, lambda ids: stock_rows(self.model, ids))
        except PackError as e:
            raise Refused(f"the pack was refused: {e}") from None
        have = (self.lib.registry().get("ple_packs") or {}).get(ident)
        versions = have["versions"] if have else []
        version = version or f"v{len(versions) + 1}"
        if not VERSION.fullmatch(version) or any(v["version"] == version for v in versions):
            raise Refused(f"version {version!r}: a new one of letters, digits, '.', '_' and '-'")
        name = digest(ids, rows)
        same = next((v["version"] for v in versions if v["digest"] == name), None)
        if same:
            raise Refused(f"its rows are those of version {same}")
        # what the caller says, else what the file says of itself (untrusted text: shown, never followed)
        said = {k: manifest[k] for k in ("name", "about", "licence") if isinstance(manifest.get(k), str)}
        said = {k: "".join(c for c in v if ord(c) >= 32 or c in "\n\t")[:500] for k, v in said.items()} if not have else {}
        given = {k: v for k, v in facts.items() if v is not None}
        meta = {**said, **given}
        entry = {**(have or {"status": "testing", "name": ident, "about": "", "licence": "", "languages": []}),
                 **{k: _text(meta[k], k) for k in ("name", "about", "licence") if k in meta},
                 **{k: meta[k] for k in ("languages", "status") if k in meta}}
        if entry["status"] not in SERVED:
            raise Refused('status: "testing" or "live"')
        strength = given.get("strength", None if have else manifest.get("strength"))
        if strength is not None:
            entry["strength"] = _strength(strength)
        file = self.dir / ident / f"{version}.plepatch"
        row = {"version": version, "file": str(file), "digest": name, "rows": len(ids), "bytes": int(len(ids) * (8 + rows.shape[1])),
               "added_at": utc(), "origin": given.get("origin") or {"type": "upload", "file": Path(path).name}, "facts": given.get("facts"),
               "tests": given.get("tests"), **seen}
        write_pack(file, {**{k: v for k, v in manifest.items() if k not in ("row_dim", "n_rows")}, "id": ident,
                          **{k: entry[k] for k in ("name", "about", "licence", "languages")}, "origin": row["origin"],
                          "facts": row["facts"]}, self.table, ids, rows)
        entry["versions"] = [*versions, row]
        if activate or not have:
            entry.update({k: v for k, v in row.items() if k != "added_at"})

        def change(reg):
            reg.setdefault("ple_packs", {})[ident] = entry
            return copy.deepcopy(entry)
        try:
            return self._change_held(change)
        except BaseException:
            file.unlink(missing_ok=True)
            raise

    def set_version(self, ident: str, version: str) -> dict:
        def change(reg):
            e = self._entry(reg, ident)
            row = next((v for v in e["versions"] if v["version"] == version), None)
            if row is None:
                raise Refused(f"{ident} has no version {version!r}")
            e.update({k: v for k, v in row.items() if k != "added_at"})
            return copy.deepcopy(e)
        return self._change(change)

    def edit(self, ident: str, **facts) -> dict:
        """name, about, strength (the default an alias without its own uses), status, and `tests` of the version in use."""
        def change(reg):
            e = self._entry(reg, ident)
            if not facts or set(facts) - {"name", "about", "strength", "status", "tests"}:
                raise Refused("send name, about, strength, status or tests")
            for k in ("name", "about"):
                if k in facts:
                    e[k] = _text(facts[k], k)
            if "strength" in facts:
                e["strength"] = _strength(facts["strength"])
            if "status" in facts:
                if facts["status"] not in SERVED:
                    raise Refused('status: "testing" or "live"')
                e["status"] = facts["status"]
            if "tests" in facts:
                e["tests"] = next(v for v in e["versions"] if v["version"] == e["version"])["tests"] = facts["tests"]
            return copy.deepcopy(e)
        return self._change(change)

    @staticmethod
    def _entry(reg: dict, ident: str) -> dict:
        e = (reg.get("ple_packs") or {}).get(ident)
        if e is None:
            raise Refused(f"no pack {ident!r}")
        return e

    def set_alias(self, alias: str, packs) -> list[dict]:
        """The packs of an alias, each {id, on, strength?}; without `strength` the pack's default is used."""
        def change(reg):
            if alias not in reg["aliases"]:
                raise Refused(f"no alias {alias!r}")
            if not isinstance(packs, list) or any(not isinstance(p, dict) or set(p) - {"id", "on", "strength"} or
                                                  not isinstance(p.get("on"), bool) for p in packs):
                raise Refused("packs: a list of {id, on, strength?}")
            rows = []
            for p in packs:
                self._entry(reg, p.get("id"))
                if any(r["id"] == p["id"] for r in rows):
                    raise Refused(f"{p['id']} is named twice")
                rows.append({"id": p["id"], "on": p["on"], **({"strength": _strength(p["strength"])} if p.get("strength") is not None else {})})
            on = [reg["ple_packs"][r["id"]]["digest"] for r in rows if r["on"]]
            if len(on) > SETS_MAX:
                raise Refused(f"at most {SETS_MAX} packs can be on together")
            if len(set(on)) != len(on):
                raise Refused("two of the packs hold the same rows")
            al = reg["aliases"][alias]
            al.pop("packs", None)
            if rows:
                al["packs"] = rows
            return rows
        return self._change(change)

    def remove(self, ident: str) -> dict:
        """Take the pack from the registry and its files to `.removed/`; refused while an alias has it on."""
        def change(reg):
            self._entry(reg, ident)
            on = [n for n, al in reg["aliases"].items() if any(p["id"] == ident and p.get("on") for p in al.get("packs") or [])]
            if on:
                raise Conflict(f"{ident} is on in {', '.join(on)}: switch it off there first", on)
            del reg["ple_packs"][ident]
            for al in reg["aliases"].values():
                if al.get("packs"):
                    al["packs"] = [p for p in al["packs"] if p["id"] != ident]
            return {"id": ident, "removed": True}
        out = self._change(change)
        folder = self.dir / ident
        if folder.is_dir():
            to = self.lib.models_dir / ".removed" / f"pack-{ident}-{stamp()}"
            to.parent.mkdir(parents=True, exist_ok=True)
            os.replace(folder, to)
        return out

    # -- from Hugging Face --
    def import_hf(self, spec: dict) -> dict:
        """{link} or {repo, file, revision?}, with id?, name?, about?: fetch the one file at its full commit and add it (an
        operation of the library; its state is in `describe`)."""
        if set(spec) - {"link", "repo", "revision", "file", "id", "name", "about"}:
            raise Refused("send link, or repo, file and revision; and id, name, about")
        repo, rev, file = spec.get("repo"), spec.get("revision"), spec.get("file")
        if spec.get("link") is not None:
            m = LINK.fullmatch(spec["link"]) if isinstance(spec["link"], str) else None
            if m is None or repo or file:
                raise Refused("link: https://huggingface.co/OWNER/NAME/blob/REVISION/FILE")
            repo, rev, file = m.groups()
        if not isinstance(repo, str) or not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", repo):
            raise Refused('repo: "owner/name" on Hugging Face')
        if not isinstance(file, str) or not file.endswith((".pleo", ".plepatch")) or ".." in file.split("/"):
            raise Refused("file: a .plepatch or .pleo file of the repository")
        if rev is not None and (not isinstance(rev, str) or not VERSION.fullmatch(rev)):
            raise Refused("revision: a commit or a branch")
        ident = spec.get("id") or re.sub(r"[^A-Za-z0-9_-]+", "-", Path(file).stem).strip("-")[:60]
        if not isinstance(ident, str) or not NAME.fullmatch(ident) or "." in ident:
            raise Refused('id: letters, digits, "-" and "_"')
        said = {k: _text(spec[k], k) for k in ("name", "about") if spec.get(k) is not None}

        def run(step):
            step("asking Hugging Face for the commit")
            info = self.lib._http(f"https://huggingface.co/api/models/{repo}" + (f"/revision/{rev}" if rev else ""))
            sha = info.get("sha")
            if not isinstance(sha, str) or not SHA40.fullmatch(sha):
                raise RuntimeError("the HF API gave no commit")
            licence = (info.get("cardData") or {}).get("license")
            stage = self.lib.models_dir / ".staging" / f"pack-{ident}-{sha[:8]}-{os.getpid()}"
            try:
                step(f"fetching {file} at {sha[:8]}")
                got = (self.lib._fetch or lora_audit.fetch)(repo, sha, [file], str(stage), max_bytes=FILE_MAX)
                step("checking and adding it")
                self._add_file(stage / got[file]["file"], ident, sha[:8], True,
                               {**said, "licence": licence if isinstance(licence, str) else None,
                                "origin": {"type": "hf", "repo": repo, "revision": sha, "file": file, "sha256": got[file]["sha256"]}})
            finally:
                shutil.rmtree(stage, ignore_errors=True)
        return self.lib.start("pack-import", ident, run)

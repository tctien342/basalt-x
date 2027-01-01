"""Expert modes: a request, or an alias by default (`defaults.expert_mode`), may let the router pick among a part of each layer's experts
only. The lists are those that published "pruned" models kept (for code, for everyday use, ...); the model file stays whole, and what is
not on the list is simply never picked (engine: kernels/expert_set.hpp).

A list is a file `<id>.json` in the folder `expert-modes` beside the model's adapters:
{"name", "about", "source", "n_expert": 512, "layers": {"0": [expert numbers], ...}}. `full` is the whole model and has no file.
`auto-<n>` is no list: the prompt is read with all experts, and the engine then chooses the n of each layer that its picks call for
(serve/expert_keep.hpp of the engine); there with the predictor's file `predictor.keep` in the same folder. `auto-<least>-<most>`: that
number then follows the reply, between the two (steps of 32).

The engine names a list by the digest of its table; its conversations are kept apart by that digest."""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

ID = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
FULL = "full"
AUTO = {"auto-384": 384, "auto-256": 256, "auto-192": 192}
MOVING = re.compile(r"auto-(\d{3})-(\d{3})")
LEAST, MOST, STEP, START = 128, 512, 32, 256     # the bounds a moving number may have; where it starts, if they let it
ADAPT_K = range(10, 17)                          # `adaptive_k`: the most experts a token may use in the last layers (the engine's wide count is 16)
ADAPT = {"fast": (32 + 10, 2), "faster": (64 + 10, 1)}    # `adaptive_k` by name -> the engine's adaptk= (kernels/route_trim.hpp), the fewest experts
PREDICTOR = "predictor.keep"
READS = ("list", "full")                  # `expert_reads`: what the prompt is read with under a list; `full` holds only the reply to it
KEEP = "keep"                             # before the number in what `digest` gives for one of AUTO
LIBRARY: "Library | None" = None          # the server's (serve/server.py); None: no model with expert modes


def auto(mode) -> tuple[int, int, int] | None:
    """(start, least, most) of an `auto-...` mode, bounds 0 for a number that stays; None for anything else."""
    if mode in AUTO:
        return AUTO[mode], 0, 0
    m = MOVING.fullmatch(mode) if isinstance(mode, str) else None
    if m is None:
        return None
    least, most = int(m[1]), int(m[2])
    if not LEAST <= least < most <= MOST or least % STEP or most % STEP:
        return None
    return min(max(START, least), most), least, most


def adaptive_k(value) -> int | str | None:
    """A request's or an alias's `adaptive_k`, 0 for off; ValueError."""
    if value is None:
        return None
    if isinstance(value, str) and value in ADAPT or type(value) is int and (value == 0 or value in ADAPT_K):
        return value
    raise ValueError(f"adaptive_k: 0 (off), {ADAPT_K[0]} to {ADAPT_K[-1]}, {' or '.join(ADAPT)}")


def adapt_word(value: int | str) -> int:
    """The engine's adaptk= for an `adaptive_k`."""
    return ADAPT[value][0] if isinstance(value, str) else int(value)


def expert_reads(value) -> str | None:
    """A request's or an alias's `expert_reads`; ValueError. It says nothing with `full` or `auto-...`, which read with all experts anyway."""
    if value is not None and value not in READS:
        raise ValueError(f"expert_reads: {' or '.join(READS)}, not {value!r}")
    return value


def digest_of(table: bytes) -> str:
    """FNV-1a, as the engine's expert_set_digest."""
    h = 14695981039346656037
    for b in table:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def table_of(d: dict, layers: int, experts: int) -> bytes:
    """The engine's table of a list, layers x experts bytes with 1 = kept; ValueError names what is wrong."""
    rows = d.get("layers")
    if not isinstance(rows, dict) or set(rows) != {str(i) for i in range(layers)}:
        raise ValueError(f"layers: one list for each of the {layers} layers")
    out = bytearray(layers * experts)
    for key, ids in rows.items():
        if not isinstance(ids, list) or not all(type(e) is int and 0 <= e < experts for e in ids) or len(set(ids)) != len(ids) or not ids:
            raise ValueError(f"layer {key}: different expert numbers from 0 to {experts - 1}")
        for e in ids:
            out[int(key) * experts + e] = 1
    return bytes(out)


def known(ident) -> bool:
    if ident == FULL:
        return True
    try:
        return isinstance(ident, str) and LIBRARY is not None and bool(LIBRARY.digest(ident))
    except (ValueError, OSError):
        return False


def listed(ident) -> bool:
    """The whole model or a list: what a LoRA can be trained on."""
    return auto(ident) is None and known(ident)


def choices() -> list[dict]:
    """What a training job's form offers: the whole model and every list."""
    return [{"value": FULL, "label": "Full model", "help": "All experts: for an adapter that any alias can use."},
            *({"value": r["id"], "label": r["name"], "help": r["about"]} for r in (LIBRARY.rows() if LIBRARY is not None else ()) if r["id"] not in AUTO)]


def shown(mode: str | None, k: int | str | None = None, now: str | None = None) -> dict | None:
    """What a slot at work says of its experts; None with the whole model and its own number a token. `kept`: how many a layer, on average
    over the layers of a list. `now`: the engine's `<experts a layer>:<experts a token>` of the last tokens, for the numbers that move."""
    if LIBRARY is None:
        return None
    kept, used = (float(x) for x in now.split(":")) if now else (0.0, 0.0)
    out = _set_shown(mode, kept)
    if k:
        out = {**(out or {"kept": LIBRARY.experts, "of": LIBRARY.experts}), "k": {"least": ADAPT[k][1] if isinstance(k, str) else 7, "most": 10 if isinstance(k, str) else k, "mean": used or None}}
    return out


LEFT = ((1, "adaptive_k"), (2, "quality_mode"), (4, "wide"), (16, "missed_q2"), (32, "expert_prior"))     # the engine's left_slot bits: settings that a reply's windows did not follow


def left_out(bits) -> list[str]:
    return [name for bit, name in LEFT if int(bits or 0) & bit]


def _set_shown(mode: str | None, kept: float) -> dict | None:
    if mode in (None, FULL):
        return None
    if (a := auto(mode)) is not None:
        start, least, most = a
        return {"name": "Auto", "auto": True, "kept": round(kept) if kept else start, "of": LIBRARY.experts, **({"least": least, "most": most} if least else {})}
    try:
        row = LIBRARY._entry(mode)[3]
    except (KeyError, ValueError, OSError):
        return None
    return {"name": row["name"], "auto": False, "kept": round(row["kept"] / LIBRARY.layers), "of": LIBRARY.experts}


def for_decision(defaults: dict) -> dict:
    """The sampling part of a decision under an alias with these defaults: its answer is the prompt's last row, which `auto` and
    `expert_reads: full` read with all experts. `layer_runs` counts for it as for a reply."""
    mode = defaults.get("expert_mode")
    return with_digest({"expert_mode": None if auto(mode) is not None or defaults.get("expert_reads") == "full" else mode, "layer_runs": defaults.get("layer_runs")})


def with_digest(sampling: dict | None) -> dict | None:
    """A request's sampling with `_experts`, the engine's name of the list its `expert_mode` names; never the client's own word."""
    out = {k: v for k, v in sampling.items() if k != "_experts"} if sampling and "_experts" in sampling else sampling
    mode = (out or {}).get("expert_mode")
    if mode is None or mode == FULL:
        return out
    if LIBRARY is None:
        raise ValueError("expert_mode: this server has no expert modes")
    return {**out, "_experts": LIBRARY.digest(mode)}


class Library:
    def __init__(self, folder: Path, engine, scratch: Path, layers: int, experts: int):
        self.dir, self.engine, self.scratch, self.layers, self.experts = Path(folder), engine, Path(scratch), layers, experts
        self.lock = threading.Lock()
        self._read: dict[str, tuple] = {}         # id -> ((mtime, size), digest, table, row for the page)
        self._there: list[str] = []               # digests the engine of `_gen` has, the one used last at the end
        self._gen = None
        self._predictor = None                    # (mtime, size) of the predictor the engine has

    def _entry(self, ident: str) -> tuple:
        """KeyError for an unknown list, ValueError for a broken file."""
        if not ID.fullmatch(ident):
            raise KeyError(ident)
        path = self.dir / f"{ident}.json"
        try:
            st = path.stat()
        except OSError:
            raise KeyError(ident) from None
        have = self._read.get(ident)
        if have is None or have[0] != (st.st_mtime_ns, st.st_size):
            d = json.loads(path.read_text())
            table = table_of(d, self.layers, self.experts)
            sizes = [len(v) for v in d["layers"].values()]
            row = {"id": ident, "name": str(d.get("name") or ident), "about": str(d.get("about") or ""), "source": str(d.get("source") or ""),
                   "kept": sum(sizes), "of": self.layers * self.experts, "fewest": min(sizes), "most": max(sizes)}
            have = self._read[ident] = ((st.st_mtime_ns, st.st_size), digest_of(table), table, row)
        return have

    def _predictor_stat(self) -> tuple | None:
        try:
            st = (self.dir / PREDICTOR).stat()
        except OSError:
            return None
        return st.st_mtime_ns, st.st_size

    def rows(self) -> list[dict]:
        out = [{"id": k, "name": f"Auto, {n} a layer", "about": f"Reads the prompt with all experts, then answers with the {n} of {self.experts} in each layer that this prompt calls for.",
                "source": "KEEP, arXiv 2611.36547, fitted on this model", "kept": n * self.layers, "of": self.layers * self.experts, "fewest": n, "most": n}
               for k, n in AUTO.items() if n <= self.experts] if self._predictor_stat() else []
        if out and self.experts == MOST:
            out.insert(0, {"id": f"auto-{LEAST}-{MOST}", "name": "Auto, as few as it can", "about": f"Reads the prompt with all experts, starts the answer with the {START} of each layer that it calls for, and then follows the answer: more when it asks for others, fewer when it does not need them.",
                           "source": "KEEP, arXiv 2611.36547, fitted on this model", "kept": START * self.layers, "of": self.layers * self.experts, "fewest": LEAST, "most": MOST})
        for path in sorted(self.dir.glob("*.json")):
            try:
                out.append(self._entry(path.stem)[3])
            except (KeyError, ValueError, OSError, AttributeError) as e:
                print(f"[server] expert mode {path.name}: {e}", flush=True)
        return out

    def job_of(self, ident: str) -> str | None:
        """The training job that made the list `ident`; None for one that no job made, KeyError when there is none."""
        if not ID.fullmatch(ident) or not (path := self.dir / f"{ident}.json").is_file():
            raise KeyError(ident)
        try:
            d = json.loads(path.read_text())
        except ValueError:
            return None
        return d.get("job") if isinstance(d, dict) else None

    def save(self, ident: str, d: dict) -> None:
        """The list `d` of a training job (`d["job"]`) as `ident`, whole or not at all; in the place of an older one of the same job only. ValueError."""
        if not ID.fullmatch(ident) or ident == FULL or ident.startswith("auto-"):
            raise ValueError(f"{ident!r} cannot name a list")
        if not d.get("job"):
            raise ValueError("a list to save names the job that made it")
        if d.get("n_expert") != self.experts:
            raise ValueError(f"the list is for {d.get('n_expert')} experts a layer, this model has {self.experts}")
        table_of(d, self.layers, self.experts)
        with self.lock:
            try:
                if self.job_of(ident) != d["job"]:
                    raise ValueError(f"there is another list {ident!r}")
            except KeyError:
                pass
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.dir / f"{ident}.json.tmp"
            tmp.write_text(json.dumps(d, ensure_ascii=False))
            os.replace(tmp, self.dir / f"{ident}.json")
            self._read.pop(ident, None)

    def remove(self, ident: str, used_by: list[str]) -> None:
        """Take a job's list away. `used_by`: the aliases and LoRA jobs that name it, by their names; with any it stays (ValueError), as one that no job made does."""
        if self.job_of(ident) is None:
            raise ValueError(f"no training job made the list {ident!r}: it stays")
        if used_by:
            raise ValueError(f"the list {ident!r} is in use: {', '.join(used_by)}")
        with self.lock:
            (self.dir / f"{ident}.json").unlink()
            self._read.pop(ident, None)

    def path(self, ident: str) -> str:
        """The file of a list there is."""
        self._entry(ident)
        return str(self.dir / f"{ident}.json")

    def digest(self, ident: str | None) -> str | None:
        """What the engine calls the list `ident`; None for the whole model. ValueError for one there is not."""
        if ident is None or ident == FULL:
            return None
        if (a := auto(ident)) is not None:
            if self._predictor_stat() is None:
                raise ValueError(f"expert_mode: {ident} needs a predictor, and this server has none")
            return KEEP + (":".join(map(str, a)) if a[1] else str(a[0]))
        try:
            return self._entry(ident)[1]
        except KeyError:
            raise ValueError(f"expert_mode: no list {ident!r} on this server") from None

    def ready(self, digest: str) -> None:
        """Return once the engine has the list; an engine that was started again gets it again."""
        with self.lock:
            gen = (id(self.engine), getattr(self.engine, "gen", 0))
            if self._gen != gen:
                self._predictor = None
                self._gen, self._there = gen, [s["digest"] for s in json.loads(self.engine.expert_command("EXPSET"))["sets"]]
            if digest.startswith(KEEP):
                if (now := self._predictor_stat()) != self._predictor:
                    self.engine.expert_command(f"EXPSET PREDICTOR {self.dir / PREDICTOR}")
                    self._predictor = now
                return
            if digest in self._there:
                self._there.remove(digest)
                self._there.append(digest)
                return
            table = next((e[2] for e in self._read.values() if e[1] == digest), None)
            if table is None:
                raise ValueError("expert_mode: the list is gone")
            self.scratch.mkdir(parents=True, exist_ok=True)
            file = self.scratch / f"{digest}.bin"
            file.write_bytes(table)
            try:
                self.engine.expert_command(f"EXPSET ADD {digest} {file}")
            except ValueError as e:
                if "places are taken" not in str(e) or not self._there:
                    raise
                self.engine.expert_command(f"EXPSET DROP {self._there.pop(0)}")
                self.engine.expert_command(f"EXPSET ADD {digest} {file}")
            self._there.append(digest)

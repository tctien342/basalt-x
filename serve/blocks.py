"""The code blocks of a flow: what the owner's Python does to the rows between a source and the training, one block after the other (serve/prepare.py runs them).
A script is {"blocks": [{"id", "name", "text", "sha", "workers", "batch"?, "asks"?, "off"?}], "sha", "read"?}. A block's text has `prepare(row)`, or `prepare_rows(rows)` for `batch` rows
together (0: all of them). `read`: rows taken from the source at most. From before there were blocks a script is {"text", "sha", "workers", "asks"?}: one block. Stdlib only."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
from pathlib import Path

from serve.train.data import DataError

SCRIPT_MAX = 32 << 10               # the text of a block
BLOCKS_MAX = 20
NAME_MAX = 60
WORKERS = (1, 24, 8)                # processes of a block: least, most, default
TOGETHER = 48                       # of all blocks: with more, each gets its share
BATCH = (0, 10_000, 0)              # rows at a time; 0: all
READ = (1, 1_000_000)
ASKS = {"row": (1, 50, 4), "run": (1, 100_000, 5000)}       # questions to a model, of a row and of all: least, most, default
FIELDS = ("id", "name", "text", "sha", "workers", "batch", "asks", "off")
KEPT_FILE, KEPT_ALL = 512 << 20, 2 << 30    # bytes of a block's kept results, and of those of a place

_ID = re.compile(r"[a-z0-9-]{1,24}")
_ASKS, _BATCH = re.compile(r"\bask\b"), re.compile(r"^(async )?def prepare_rows\b", re.M)


def checksum(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def every(script: dict | None) -> list[dict]:
    """The blocks of a script, whatever its age."""
    if not script:
        return []
    return script["blocks"] if "blocks" in script else [{"id": "b1", "name": "", **{k: v for k, v in script.items() if k in FIELDS}}]


def on(script: dict | None) -> list[dict]:
    return [b for b in every(script) if not b.get("off")]


def asks(script: dict | None) -> bool:
    return any(b.get("asks") for b in on(script))


def _whole(value, bounds, what: str) -> int:
    if type(value) is not int or not bounds[0] <= value <= bounds[1]:
        raise DataError(f"{what}: {bounds[0]}-{bounds[1]}")
    return value


def _block(value) -> dict:
    if not isinstance(value, dict) or set(value) - set(FIELDS) or not isinstance(value.get("text"), str):
        raise DataError('script: a block is {"text": the Python text with prepare(row), "id"?, "name"?, "workers"?, "batch"?, "asks"?, "off"?}')
    text, name, ident = value["text"].replace("\r\n", "\n"), value.get("name") or "", value.get("id")
    if len(text.encode(errors="replace")) > SCRIPT_MAX:
        raise DataError(f"script: at most {SCRIPT_MAX >> 10} KiB a block")
    if not isinstance(name, str) or len(name) > NAME_MAX:
        raise DataError(f"script: name: at most {NAME_MAX} characters")
    if not isinstance(ident, str) or not _ID.fullmatch(ident):
        raise DataError("script: id: small letters, digits and -")
    out = {"id": ident, "name": " ".join(name.split()), "text": text, "sha": checksum(text), "workers": _whole(value.get("workers", WORKERS[2]), WORKERS, "script: workers")}
    if _BATCH.search(text):
        out["batch"] = _whole(value.get("batch", BATCH[2]), BATCH, "script: batch")
    if _ASKS.search(text):
        most = {**{k: v[2] for k, v in ASKS.items()}, **(value.get("asks") or {})}
        if set(most) != set(ASKS) or any(type(most[k]) is not int or not v[0] <= most[k] <= v[1] for k, v in ASKS.items()):
            raise DataError("script: asks: " + ", ".join(f"{k} {v[0]}-{v[1]}" for k, v in ASKS.items()))
        out["asks"] = most
    return {**out, **({"off": True} if value.get("off") else {})}


def written(value) -> dict:
    """{"blocks", "read"?} as a draft keeps it, empty blocks included. DataError says what is wrong with it."""
    value = {"text": value} if isinstance(value, str) else value or {}
    if isinstance(value, dict) and "blocks" not in value and "text" in value:
        value = {"blocks": [{k: v for k, v in value.items() if k != "sha"}]}
    if not isinstance(value, dict) or set(value) - {"blocks", "sha", "read"} or not isinstance(value.get("blocks", []), list):
        raise DataError('script: {"blocks": [..], "read"?}, or {"text"} for one block')
    blocks = value.get("blocks", [])
    if len(blocks) > BLOCKS_MAX:
        raise DataError(f"script: at most {BLOCKS_MAX} blocks")
    given = [str(b["id"]) for b in blocks if isinstance(b, dict) and b.get("id")]
    if len(set(given)) < len(given):
        raise DataError("script: id: no two the same")
    free = (i for n in range(1, 2 * BLOCKS_MAX) if (i := f"b{n}") not in given)
    out = [_block(b if not isinstance(b, dict) or b.get("id") else {**b, "id": next(free)}) for b in blocks]
    return {"blocks": out, **({"read": _whole(value["read"], READ, "script: read")} if value.get("read") is not None else {})}


def sha(script: dict) -> str:
    """What the rows hang on. One plain block has the sum of its text, as before there were blocks."""
    some = on(script)
    if len(some) == 1 and "batch" not in some[0] and not script.get("read"):
        return some[0]["sha"]
    return checksum(json.dumps([[[b["sha"], b.get("batch")] for b in some], script.get("read")]))


def checked(value) -> dict | None:
    """A script as a source or a job keeps it, with "sha"; None when no block is left that does something."""
    if value in (None, "", {}):
        return None
    got = written(value)
    some = [b for b in on(got) if b["text"].strip()]
    if not some:
        return None
    if len(some) < len(on(got)):
        n = next(n for n, b in enumerate(got["blocks"], 1) if not b.get("off") and not b["text"].strip())
        raise DataError(f"script: block {n} is empty: write it, switch it off or take it away")
    return {**got, "sha": sha(got)}


def record(script: dict, told: dict) -> dict:
    """What is written down of the blocks that made something: their names and texts, the checksum, and which models answered in them (`told`: the run's counts)."""
    return {"blocks": [{k: b[k] for k in ("name", "text")} for b in on(script)], "sha": script["sha"], "by": (told.get("asked") or {}).get("by") or []}


def title(script: dict, block: dict) -> str:
    """How an error names a block; nothing where there is only one without a name."""
    some = every(script)
    n = next(n for n, b in enumerate(some, 1) if b["id"] == block["id"])
    return "" if len(some) == 1 and not block["name"] else f'block {n}{f", {block["name"]}" if block["name"] else ""}'


class Kept:
    """What a block made of each row (or of each batch), found again by the row itself: after a change only what is new to a block goes through it. A line each: the row's sum, a space, JSON."""

    def __init__(self, folder: Path, name: str):
        folder.mkdir(parents=True, exist_ok=True)
        self.path, self.at = folder / f"{name}.jsonl", {}
        self.file = open(self.path, "a+b")
        try:
            fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)       # its places in the file are its own
        except OSError:
            self.file.close()
            raise
        self.file.seek(0)
        end = 0
        for line in self.file:
            if not line.endswith(b"\n"):            # the server ended while it was written
                break
            self.at[line[:40]] = (end, len(line))
            end += len(line)
        self.file.truncate(end)
        self.end = end
        os.utime(self.path)

    def get(self, key: bytes) -> list | None:
        if (at := self.at.get(key)) is None:
            return None
        self.file.seek(at[0])
        return json.loads(self.file.read(at[1])[41:])

    def put(self, key: bytes, value: list) -> None:
        line = key + b" " + json.dumps(value, ensure_ascii=False).encode(errors="replace") + b"\n"
        if self.end + len(line) <= KEPT_FILE and key not in self.at:
            self.file.seek(self.end)            # reading and writing share one buffer: after a `get` it stands in the middle of the file
            self.file.write(line)
            self.at[key] = (self.end, len(line))
            self.end += len(line)

    def close(self) -> None:
        self.file.close()


def kept(folder: Path, name: str) -> Kept | None:
    """None while another run has them: that one keeps, this one does without."""
    try:
        return Kept(folder, name)
    except BlockingIOError:
        return None


def tidy(folder: Path, using: set) -> None:
    """The oldest kept results go when a place has too many; not those of the blocks that ran just now."""
    files = sorted(((s := p.stat()).st_mtime, s.st_size, p) for p in folder.glob("*.jsonl"))
    total = sum(size for _, size, _ in files)
    for _, size, path in files:
        if total <= KEPT_ALL:
            return
        if path.name not in using:
            path.unlink(missing_ok=True)
            total -= size

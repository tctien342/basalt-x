"""Training data: rows from an upload or from a pinned Hugging Face dataset revision (data files only, over the hub's
HTTP API: no dataset script, no pickle, no remote code), kept as `data/raw.jsonl`, mapped to chat rows
`{"messages": [...]}`, checked and split into `train.jsonl` / `eval.jsonl`. Text in the rows is data, never an
instruction. Parquet is read by read_parquet.py in the train venv. Stdlib only."""
from __future__ import annotations

import csv
import fnmatch
import hashlib
import io
import json
import os
import re
import subprocess
import threading
import urllib.error
from contextlib import closing
from pathlib import Path
from urllib.parse import quote

from serve import aside, hf
from serve.train import origin as origin_mod
from serve.train.store import write_lines

ROWS_MAX = 100_000
ROW_BYTES_MAX = 1 << 20
UPLOAD_MAX = 1 << 30               # one upload
JSON_MAX = 256 << 20               # a whole-document .json file (jsonl has no such limit)
HF_BYTES_MAX = 2 << 30             # all files of one import
PREVIEW_BYTES_MAX = 200 << 20      # a parquet file fetched whole for the preview
PREVIEW_ROWS = 20
COUNT_BYTES_MAX = 20 << 20          # a split of one file up to this size is read whole for its row count
CARD_MAX = 2 << 20                 # a README; a longer one is refused, not read in part
TEXT_PROMPT = "Write a passage."     # the user turn of a row that is plain text only
PREVIEW_CHARS = 2000
CARD_CHARS = 4000
COUNT_SAMPLE = 5000                # rows tokenized for the histogram of a big set
BUCKETS = (128, 256, 512, 1024, 2048, 4096, 8192, 16384)
TYPES = ("jsonl", "json", "csv", "parquet", "txt")
REPO = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*/[A-Za-z0-9_-][A-Za-z0-9._-]*")
REVISION = re.compile(r"[A-Za-z0-9._/-]{1,100}")
READER = Path(__file__).with_name("read_parquet.py")
MAPPING_KEYS = ("messages", "system", "user", "input", "assistant")
_SPEAKERS = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "system": "system"}


class DataError(ValueError):
    pass


def file_type(name: str) -> str:
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext not in TYPES:
        raise DataError(f"a {', '.join('.' + t for t in TYPES)} file")
    return ext


# -- files to rows --
def read_rows(path, kind: str, python: str, limit: int = ROWS_MAX):
    """Up to `limit` dict rows of one file."""
    path = str(path)
    n = 0
    try:
        for row in _rows(path, kind, python, limit):
            if not isinstance(row, dict):
                raise DataError("every row must be an object with named columns")
            # plain text has no question: it gets a fixed one, shown in the preview like any column
            yield {"prompt": TEXT_PROMPT, "text": row["text"]} if set(row) == {"text"} else row
            n += 1
            if n >= limit:
                return
    except (UnicodeDecodeError, csv.Error, json.JSONDecodeError) as e:
        raise DataError(f"the {kind} file cannot be read at row {n + 1}: {str(e)[:120]}") from None


def part_rows(there, python: str, limit: int = ROWS_MAX):
    """Up to `limit` rows of the files that the server lays down one after another: its "part" gives [path, kind], None after the last. For a step in a process of its own (serve/aside.py)."""
    while limit > 0 and (part := there("part")):
        for row in read_rows(*part, python, limit):
            limit -= 1
            yield row


def _rows(path: str, kind: str, python: str, limit: int):
    if kind == "parquet":
        out = path + ".rows.jsonl"
        try:
            done = subprocess.run([python, "-I", str(READER), path, out, str(limit)], capture_output=True, text=True, timeout=600)
            if done.returncode != 0:
                last = (done.stderr.strip().splitlines() or ["the reader failed"])[-1]
                raise DataError(f"the parquet file cannot be read: {last[:160]}")
            with open(out, encoding="utf-8") as f:
                for line in f:
                    yield json.loads(line)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise DataError(f"the parquet reader did not run: {str(e)[:120]}") from None
        finally:
            if os.path.exists(out):
                os.unlink(out)
    elif kind == "jsonl":
        with open(path, "rb") as f:
            while True:
                line = f.readline(ROW_BYTES_MAX + 1)
                if not line:
                    return
                if len(line) > ROW_BYTES_MAX:
                    raise DataError(f"a row is longer than {ROW_BYTES_MAX >> 20} MiB")
                if line.strip():
                    yield json.loads(line.decode("utf-8-sig"))
    elif kind == "json":
        if os.path.getsize(path) > JSON_MAX:
            raise DataError(f"a .json file of at most {JSON_MAX >> 20} MiB (use .jsonl for more)")
        with open(path, encoding="utf-8-sig") as f:
            doc = json.load(f)
        if isinstance(doc, dict):
            doc = next((doc[k] for k in ("data", "rows", "examples") if isinstance(doc.get(k), list)), None)
        if not isinstance(doc, list):
            raise DataError("a .json file holds a list of objects")
        yield from doc
    elif kind == "csv":
        csv.field_size_limit(ROW_BYTES_MAX)
        with open(path, encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                row.pop(None, None)
                yield row
    else:                                       # txt: one row per block between empty lines
        block: list[str] = []
        with open(path, encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    block.append(line.rstrip("\n"))
                    if sum(map(len, block)) > ROW_BYTES_MAX:
                        raise DataError(f"a block is longer than {ROW_BYTES_MAX >> 20} MiB")
                elif block:
                    yield {"text": "\n".join(block)}
                    block = []
        if block:
            yield {"text": "\n".join(block)}


def clip(value, chars: int = PREVIEW_CHARS):
    if isinstance(value, str):
        return value if len(value) <= chars else value[:chars] + "…"
    if isinstance(value, list):
        return [clip(v, chars) for v in value[:40]]
    if isinstance(value, dict):
        return {k: clip(v, chars) for k, v in value.items()}
    return value


def describe_rows(rows: list[dict]) -> dict:
    """{"columns", "preview", "mapping_guess"} of the first rows."""
    columns = list(dict.fromkeys(k for r in rows[:200] for k in r))
    return {"columns": columns, "preview": [clip(r) for r in rows[:PREVIEW_ROWS]], "mapping_guess": guess(columns)}


def guess(columns: list[str]) -> dict:
    low = {c.lower(): c for c in columns}
    for name in ("messages", "conversations", "conversation"):
        if name in low:
            return {"messages": low[name]}
    system = {"system": low["system"]} if "system" in low else {}
    for user, assistant in (("prompt", "completion"), ("prompt", "response"), ("instruction", "output"), ("instruction", "response"), ("question", "answer"),
                            ("question", "response"), ("problem", "solution"), ("problem", "answer"),
                            ("query", "response"), ("input", "output"), ("user", "assistant"), ("prompt", "text")):
        if user in low and assistant in low:
            extra = {"input": low["input"]} if user == "instruction" and "input" in low else {}
            return {**system, "user": low[user], **extra, "assistant": low[assistant]}
    return {}


# -- rows to chat rows --
def check_mapping(mapping, columns: list[str]) -> dict:
    if not isinstance(mapping, dict) or set(mapping) - set(MAPPING_KEYS) or not all(isinstance(v, str) for v in mapping.values()):
        raise DataError('mapping: {"messages": column}, or {"user": column, "assistant": column, "system"?, "input"?}')
    mapping = {k: v for k, v in mapping.items() if v}
    if "messages" in mapping:
        if set(mapping) != {"messages"}:
            raise DataError("mapping: a messages column stands alone")
    elif "assistant" not in mapping or "user" not in mapping:
        raise DataError('mapping: a "user" and an "assistant" column')
    missing = [v for v in mapping.values() if v not in columns]
    if missing:
        raise DataError(f"mapping: no column {', '.join(missing)}")
    return mapping


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(p, dict) and isinstance(p.get("text"), str) for p in value):
        return "".join(p["text"] for p in value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    raise DataError("not text")


def to_messages(row: dict, mapping: dict) -> list[dict]:
    """The row's chat turns; DataError (its message is the issue's kind) when it has none that can be trained on."""
    if "messages" in mapping:
        value = row.get(mapping["messages"])
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except ValueError:
                raise DataError("messages: not a list") from None
        if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
            raise DataError("messages: not a list")
        out = []
        for m in value:
            role = m.get("role") if "role" in m else _SPEAKERS.get(m.get("from"))
            out.append({"role": role, "content": _text(m.get("content", m.get("value")))})
    else:
        user = _text(row.get(mapping["user"]))
        if "input" in mapping and _text(row.get(mapping["input"])).strip():
            user = f"{user}\n\n{_text(row.get(mapping['input']))}"
        out = [{"role": "user", "content": user}, {"role": "assistant", "content": _text(row.get(mapping["assistant"]))}]
        if "system" in mapping and _text(row.get(mapping["system"])).strip():
            out.insert(0, {"role": "system", "content": _text(row.get(mapping["system"]))})
    check_turns(out)
    return out


def made_messages(row: dict) -> list[dict]:
    """The chat turns of a row that the owner's script made: {"messages"} or {"text"}, else columns whose names say what they are, as a script that only chooses rows leaves them."""
    if "messages" in row:
        return to_messages(row, {"messages": "messages"})
    if "text" in row:
        return to_messages({"prompt": TEXT_PROMPT, "text": row["text"]}, {"user": "prompt", "assistant": "text"})
    if mapping := guess(list(row)):
        return to_messages(row, mapping)
    raise DataError("it has neither messages nor text")


def made_row(row: dict) -> dict:
    """What is kept of a row that the owner's script made: its turns, "by": who answered in it, "held_out": it is never trained on."""
    return {"messages": made_messages(row), **({"by": row["by"]} if "by" in row else {}), **({"held_out": True} if row.get("held_out") is True else {})}


def check_turns(messages: list[dict]) -> None:
    if any(m["role"] not in ("system", "user", "assistant") for m in messages):
        raise DataError("unsupported role")
    if any(not m["content"].strip() for m in messages):
        raise DataError("empty turn")
    turns = messages[1:] if messages and messages[0]["role"] == "system" else messages
    if not turns or turns[-1]["role"] != "assistant":
        raise DataError("no assistant turn at the end")
    if any(m["role"] != ("user" if i % 2 == 0 else "assistant") for i, m in enumerate(turns)):
        raise DataError("turns do not alternate user and assistant")


def _key(text: str) -> str:
    return hashlib.sha1(" ".join(text.split()).lower().encode()).hexdigest()


def prepare(folder, raw_rows, mapping: dict | None, *, limit: int, eval_share: float, max_len: int, seed: int,
            count_tokens, synthetic: list[dict] = (), tag: str | None = None, made: bool = False) -> dict:
    """Map, check, drop (bad, duplicate, over-long), split and write train.jsonl / eval.jsonl into `folder`. Rows that
    share their first user turn land on the same side of the split, so nothing of the held-out prompts is trained on.
    A script that chose some itself ("held_out") has its choice instead of `eval_share`.
    `tag`: the column with the number of a row's source; it stays on the row as `source` and is counted (`by_source`). `made`: our own file, whose `by` says which model a script asked for the row."""
    issues: dict[str, list] = {}

    def issue(kind: str, row: int) -> None:
        issues.setdefault(kind, [0, row])[0] += 1

    kept, seen, total = [], set(), 0
    for i, row in enumerate(raw_rows if mapping is not None else ()):
        if len(kept) >= limit:
            break
        total += 1
        try:
            messages = to_messages(row, mapping)
        except DataError as e:
            issue(str(e), i)
            continue
        key = _key(json.dumps(messages, ensure_ascii=False))
        if key in seen:
            issue("duplicate", i)
            continue
        seen.add(key)
        kept.append((i, {"messages": messages, **({"source": row[tag]} if tag else {}), **({k: row[k] for k in ("by", "held_out") if made and row.get(k)})}))
    for row in synthetic:
        total += 1
        key = _key(json.dumps(row["messages"], ensure_ascii=False))
        if key not in seen:
            seen.add(key)
            kept.append((-1, {"messages": row["messages"], "synthetic": True}))

    step = max(1, -(-len(kept) // COUNT_SAMPLE))
    hist, rows, counted, sampled = [0] * (len(BUCKETS) + 1), [], 0, 0
    for n, (i, row) in enumerate(kept):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in row["messages"])
        sample = n % step == 0
        size = count_tokens(text) if sample or len(text) > max_len else None
        if size is not None and size > max_len:
            issue("longer than max_len", i)
            continue
        if sample:
            hist[next((b for b, top in enumerate(BUCKETS) if size <= top), len(BUCKETS))] += 1
            counted, sampled = counted + size, sampled + 1
        rows.append(row)

    groups: dict[str, list] = {}
    for row in rows:
        first = next(m["content"] for m in row["messages"] if m["role"] == "user")
        groups.setdefault(_key(first), []).append(row)
    order = sorted(groups, key=lambda k: hashlib.sha1(f"{seed}:{k}".encode()).hexdigest())
    want, train, held = round(len(rows) * eval_share), [], []
    chosen = any(r.get("held_out") for r in rows)
    for k in order:
        # (synthetic rows are never held out: a test on the model's own writing says little)
        side = held if (any(r.get("held_out") for r in groups[k]) if chosen else len(held) < want and not any(r.get("synthetic") for r in groups[k])) else train
        side.extend(groups[k])
    if not train:
        train, held = held, []
    os.makedirs(folder, exist_ok=True)
    write_lines(os.path.join(folder, "train.jsonl"), train)
    write_lines(os.path.join(folder, "eval.jsonl"), held)
    if eval_share and rows and not held:
        issues["no rows could be held out"] = [1, -1]
    scale = len(rows) / sampled if sampled else 0
    last = max((i for i, n in enumerate(hist[:len(BUCKETS)]) if n), default=-1)
    examples, by_source = rows[:5], {}
    if tag:                                     # two rows of every source, not five of the first
        parts: dict = {}
        for r in rows:
            parts.setdefault(r.get("source"), []).append(r)         # None: the synthetic rows
        examples = [r for part in parts.values() for r in part[:2]]
        by_source = {"by_source": {i: {"train": sum(r.get("source") == i for r in train), "eval": sum(r.get("source") == i for r in held)}
                                   for i in parts if i is not None}}
    return {**by_source, "rows": total, "train": len(train), "eval": len(held), "synthetic": sum(1 for r in rows if r.get("synthetic")),
            "tokens": round(counted * scale), "train_tokens": round(counted * scale * len(train) / max(1, len(rows))),
            "histogram": [[top, round(hist[i] * scale)] for i, top in enumerate(BUCKETS[:last + 1])],
            "issues": [{"level": "warn", "message": f"{k} (first: row {v[1] + 1})" if v[1] >= 0 else k, "count": v[0]}
                       for k, v in sorted(issues.items(), key=lambda kv: -kv[1][0])],
            "examples": [clip(r) for r in examples]}


# -- the hub --
def _hub_json(url: str):
    try:
        with hf.urlopen(url, timeout=30) as r:
            return json.loads(r.read(32 << 20))
    except urllib.error.HTTPError as e:
        why = {401: "not found, or it needs a Hugging Face token", 403: "access to it was refused (gated dataset?)",
               404: "not found"}.get(e.code, f"HTTP {e.code}")
        raise DataError(f"Hugging Face: {why}") from None
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as e:
        raise DataError(f"Hugging Face could not be read: {str(getattr(e, 'reason', e))[:120]}") from None


def _data_file(path: str) -> bool:
    name = path.rsplit("/", 1)[-1].lower()
    return name.rsplit(".", 1)[-1] in TYPES and not name.startswith((".", "readme", "dataset_info", "dataset_infos", "config."))


def _split_of(path: str) -> str:
    m = re.search(r"(?:^|[/_.\-])(train|validation|valid|val|dev|test)(?=[_.\-/]|$)", path.lower())
    return {None: "train", "valid": "validation", "val": "validation", "dev": "validation"}.get(m and m.group(1), m and m.group(1))


def layout(info: dict) -> dict:
    """{config: {split: [(path, size)]}} of a dataset's data files: from the card's `configs`, else from the names."""
    files = {s["rfilename"]: s.get("size") or 0 for s in info.get("siblings") or [] if _data_file(s.get("rfilename", ""))}
    out: dict = {}
    card = (info.get("cardData") or {}).get("configs")
    for c in card if isinstance(card, list) else []:
        entries = c.get("data_files") if isinstance(c, dict) else None
        entries = [entries] if isinstance(entries, str) else entries
        for e in entries or []:
            split, patterns = (e.get("split", "train"), e.get("path")) if isinstance(e, dict) else ("train", e)
            for pattern in [patterns] if isinstance(patterns, str) else patterns or []:
                for path, size in files.items():
                    if fnmatch.fnmatchcase(path, str(pattern).replace("**/", "*").replace("**", "*")):
                        got = out.setdefault(str(c.get("config_name", "default")), {}).setdefault(str(split), [])
                        if (path, size) not in got:
                            got.append((path, size))
    if not out:
        tops = {p.split("/")[0] for p in files if "/" in p}
        many = len(tops) > 1 and tops != {"data"}
        for path, size in files.items():
            config = path.split("/")[0] if many and "/" in path else "default"
            out.setdefault(config, {}).setdefault(_split_of(path), []).append((path, size))
    return {c: {s: sorted(v) for s, v in splits.items()} for c, splits in out.items()}


def hub_dataset(repo: str, revision: str | None) -> dict:
    if not isinstance(repo, str) or not REPO.fullmatch(repo):
        raise DataError('repo: "owner/name" of a Hugging Face dataset')
    if revision and (not REVISION.fullmatch(revision) or ".." in revision):
        raise DataError("revision: a commit, branch or tag")
    info = _hub_json(f"https://{hf.HOST}/api/datasets/{repo}/revision/{quote(revision or 'main', safe='')}?blobs=true")
    if not re.fullmatch(r"[0-9a-f]{40}", str(info.get("sha"))):
        raise DataError("Hugging Face gave no commit for this dataset")
    return info


def card(info: dict) -> str:
    """The README of the pinned revision, "" when there is none. A card that cannot be read is an error: what it says
    about the rows' origin decides whether they may be used."""
    if not any(s.get("rfilename") == "README.md" for s in info.get("siblings") or []):
        return ""
    url = f"https://{hf.HOST}/datasets/{info['id']}/resolve/{info['sha']}/README.md"
    try:
        with hf.urlopen(url, timeout=30) as r:
            text = r.read(CARD_MAX + 1)
    except urllib.error.HTTPError as e:
        raise DataError(f"Hugging Face: HTTP {e.code} for the dataset's card" + (" (a token may be needed)" if e.code in (401, 403) else "")) from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise DataError(f"the dataset's card could not be read: {str(getattr(e, 'reason', e))[:120]}") from None
    if len(text) > CARD_MAX:
        raise DataError(f"the dataset's card is longer than {CARD_MAX >> 20} MiB")
    return text.decode("utf-8", "replace")


def stated(info: dict, config: str, split: str) -> tuple[list[str], int | None]:
    """(columns, rows) of one split as the card's `dataset_info` states them; ([], None) when it does not."""
    entries = (info.get("cardData") or {}).get("dataset_info")
    entries = [e for e in (entries if isinstance(entries, list) else [entries]) if isinstance(e, dict)]
    entry = next((e for e in entries if str(e.get("config_name", "default")) == config), entries[0] if len(entries) == 1 else {})
    columns = [str(f["name"]) for f in entry.get("features") or [] if isinstance(f, dict) and f.get("name")]
    rows = next((s.get("num_examples") for s in entry.get("splits") or [] if isinstance(s, dict) and s.get("name") == split), None)
    return columns, rows if type(rows) is int else None


def choose(info: dict, config: str | None, split: str | None) -> tuple[dict, str, str]:
    tree = layout(info)
    if not tree:
        raise DataError("no data files (parquet, jsonl, json, csv, txt) in this dataset; loading scripts are not run")
    config = config or ("default" if "default" in tree else sorted(tree)[0])
    if config not in tree:
        raise DataError(f"no config {config!r}; there are: {', '.join(sorted(tree)[:20])}")
    split = split or ("train" if "train" in tree[config] else sorted(tree[config])[0])
    if split not in tree[config]:
        raise DataError(f"no split {split!r}; there are: {', '.join(sorted(tree[config]))}")
    return tree, config, split


def download(repo: str, sha: str, path: str, dest, max_bytes: int, head: int | None = None) -> int:
    """One file of a pinned revision into `dest` (`head`: only its first bytes); the bytes written."""
    url = f"https://{hf.HOST}/datasets/{repo}/resolve/{sha}/{quote(path)}"
    got = 0
    try:
        with hf.urlopen(url, headers={"Range": f"bytes=0-{head - 1}"} if head else None, timeout=120) as r, open(dest, "wb") as f:
            while chunk := r.read(1 << 20):
                got += len(chunk)
                if got > max_bytes:
                    raise DataError(f"the files are larger than {max_bytes >> 20} MiB")
                f.write(chunk)
                if head and got >= head:
                    break
    except urllib.error.HTTPError as e:
        raise DataError(f"Hugging Face: HTTP {e.code} for {path[:80]}" + (" (a token may be needed)" if e.code in (401, 403) else "")) from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise DataError(f"the download failed: {str(getattr(e, 'reason', e))[:120]}") from None
    return got


def inspect(spec: dict, staging, python: str) -> dict:
    """What the page shows before an import: the pinned revision, configs, splits, licence and the first rows."""
    repo = spec.get("repo")
    info = hub_dataset(repo, spec.get("revision"))
    tree, config, split = choose(info, spec.get("config"), spec.get("split"))
    meta = info.get("cardData") or {}
    files, text = tree[config][split], card(info)
    columns, count = stated(info, config, split)
    out = {"repo": repo, "revision": info["sha"], "config": config, "split": split, "configs": sorted(tree),
           "splits": sorted(tree[config]), "licence": meta.get("license"), "files": len(files),
           "bytes": sum(s for _, s in files), "columns": columns, "rows": count, "preview": [], "mapping_guess": guess(columns),
           "gated": bool(info.get("gated")), "origin": origin_mod.read_origin(info, text), "card": origin_mod.plain_card(text)[:CARD_CHARS]}
    whole = len(files) == 1 and files[0][1] <= COUNT_BYTES_MAX and count is None
    if (got := _first_rows(repo, info["sha"], files[0], staging, python, ROWS_MAX if whole else 200)) is None:
        out["note"] = f"no preview: the first file is {files[0][1] >> 20} MiB"
        return out
    rows, cut = got
    if whole and not cut and len(rows) < ROWS_MAX:
        out["rows"] = len(rows)
    return {**out, **describe_rows(rows)}


def _first_rows(repo: str, sha: str, file: tuple[str, int], staging, python: str, count: int) -> tuple[list[dict], bool] | None:
    """(the first rows of a data file, whether only its first MiB was read); None when it is too large to look into."""
    path, size = file
    kind = file_type(path)
    head = 1 << 20 if kind in ("jsonl", "csv", "txt") and size > 1 << 20 else None
    if head is None and size > PREVIEW_BYTES_MAX:
        return None
    os.makedirs(staging, exist_ok=True)
    dest = os.path.join(staging, f"preview-{sha[:12]}-{os.getpid()}-{threading.get_ident()}.{kind}")
    try:
        download(repo, sha, path, dest, PREVIEW_BYTES_MAX, head)
        if head:                                # a cut file: drop its last, partial line
            data = Path(dest).read_bytes()
            Path(dest).write_bytes(data[:data.rfind(b"\n") + 1])
        return list(read_rows(dest, kind, python, min(count, 200) if head else count)), head is not None
    finally:
        if os.path.exists(dest):
            os.unlink(dest)


def sample(spec: dict, staging, python: str) -> list[dict]:
    """The first rows of a dataset as they are, to try a script on."""
    info = hub_dataset(spec.get("repo"), spec.get("revision"))
    if why := origin_mod.refusal(spec["repo"], origin_mod.read_origin(info, card(info))):
        raise DataError(why)
    tree, config, split = choose(info, spec.get("config"), spec.get("split"))
    if (got := _first_rows(spec["repo"], info["sha"], tree[config][split][0], staging, python, PREVIEW_ROWS)) is None:
        raise DataError("its first file is too large to look into")
    return got[0]


def hub_parts(repo: str, sha: str, files: list, folder, budget: int):
    """[path, kind] of each of a dataset's `files`, `budget` bytes in all at most. A file is in `folder` only until the next is asked for."""
    for i, (path, _) in enumerate(files):
        kind = file_type(path)
        dest = os.path.join(folder, f"part-{i}.{kind}")
        try:
            budget -= download(repo, sha, path, dest, budget)
            yield [dest, kind]
        finally:
            if os.path.exists(dest):
                os.unlink(dest)


def fetch_dataset(spec: dict, folder, python: str) -> dict:
    """All files of the chosen split into `folder`/raw.jsonl: {"revision", "config", "split", "licence", "columns",
    "preview", "mapping_guess", "raw_rows"}."""
    repo = spec.get("repo")
    info = hub_dataset(repo, spec.get("revision"))
    tree, config, split = choose(info, spec.get("config"), spec.get("split"))
    files, origin = tree[config][split], origin_mod.read_origin(info, card(info))
    if why := origin_mod.refusal(repo, origin):
        raise DataError(why)
    if sum(s for _, s in files) > HF_BYTES_MAX:
        raise DataError(f"the split is larger than {HF_BYTES_MAX >> 30} GiB")
    with closing(hub_parts(repo, info["sha"], files, folder, HF_BYTES_MAX)) as parts:
        got = store_raw(folder, parts, python)
    return {"revision": info["sha"], "config": config, "split": split,
            "licence": (info.get("cardData") or {}).get("license"), "origin": origin, **got}


def store_raw(folder, parts, python: str) -> dict:
    """Write the rows of the files `parts` ([path, kind] each) as `folder`/raw.jsonl (atomically): {"raw_rows", "columns", "preview", "mapping_guess"}."""
    os.makedirs(folder, exist_ok=True)
    parts = iter(parts)
    return aside.call("serve.train.data:_store", {"folder": str(folder), "python": python}, {"part": lambda: next(parts, None)})


def _store(there, folder: str, python: str) -> dict:
    tmp = os.path.join(folder, "raw.jsonl.tmp")
    first, n = [], 0
    try:
        with io.open(tmp, "w", encoding="utf-8") as f:
            for row in part_rows(there, python):
                line = json.dumps(row, ensure_ascii=False, default=str)
                if len(line) > ROW_BYTES_MAX:
                    raise DataError(f"a row is longer than {ROW_BYTES_MAX >> 20} MiB")
                f.write(line + "\n")
                if len(first) < 200:
                    first.append(json.loads(line))
                n += 1
        os.replace(tmp, os.path.join(folder, "raw.jsonl"))
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return {"raw_rows": n, **describe_rows(first)}

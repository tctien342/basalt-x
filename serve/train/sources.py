"""A training set of several datasets: the search on the hub, the check of each wanted source (pinned commit, licence,
origin, size) and its rows, mapped and filtered, as `data/source-<key>.jsonl`. `prepare` (data.py) then merges them.
A source is {repo, revision, config, split, mapping, limit, filters, script}; its text is data, never an instruction. `script`: the owner's function that makes the
rows (serve/prepare.py) instead of `mapping`; its rows are checked like all others."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import unicodedata
from contextlib import closing, nullcontext
from urllib.parse import urlencode

from serve import aside, hf, prepare
from serve.train import data as data_mod
from serve.train import origin as origin_mod
from serve.train.data import DataError
from serve.train.store import Invalid, iter_lines, read_json, read_lines, write_text
from serve.util.lazy import Lazy

SOURCES_MAX = 8
SOURCE_BYTES_MAX = 1 << 30          # the files of one source; decided from their sizes, before anything is downloaded
SCAN_MAX = 1_000_000                # rows read of one source to find the wanted ones
LIMIT_DEFAULT = 1000
SEARCH_MAX = 20
WRITTEN_MAX, WRITTEN_CHARS = 200, 20_000        # rows the model wrote in the chat, and one turn of them
WANTED = ("repo", "revision", "config", "split", "mapping", "limit", "filters", "script")
FILTERS = ("min_chars", "max_chars", "language", "where")
# a language by its script, else by its commonest words
_SCRIPTS = {"ja": r"[\u3040-\u30ff]", "ko": r"[\uac00-\ud7af]", "zh": r"[\u4e00-\u9fff]", "ru": r"[\u0400-\u04ff]", "ar": r"[\u0600-\u06ff]",
            "hi": r"[\u0900-\u097f]", "th": r"[\u0e00-\u0e7f]"}
_WORDS = {"en": "the and of to is in that for with are you this", "vi": "và là của có không được cho các một những người để với trong",
          "fr": "le la les des est une dans que pour et vous qui", "de": "der die das und ist nicht ein eine mit für zu den",
          "es": "el los las que una es para por con del como y", "pt": "o os que uma não para com do da em como é",
          "it": "il che di una per non sono con della è gli del", "id": "yang dan di untuk dengan ini itu dari adalah tidak dalam pada"}
_WORDS = {k: frozenset(v.split()) for k, v in _WORDS.items()}
LANGUAGES = (*_WORDS, *_SCRIPTS)


def language_of(text: str) -> str | None:
    """The language of `text`, None when it is too short or mixed to say."""
    text = unicodedata.normalize("NFC", text[:4000])
    letters = sum(c.isalpha() for c in text)
    for name, script in _SCRIPTS.items():
        if letters and len(re.findall(script, text)) > (0.1 if name == "ja" else 0.3) * letters:
            return name
    words = re.findall(r"[^\W\d_]+", text.lower())
    score = sorted(((sum(w in common for w in words), name) for name, common in _WORDS.items()), reverse=True)
    return score[0][1] if score[0][0] >= max(1, 0.04 * len(words)) and score[0][0] > score[1][0] else None


# -- search --
def licence_of(info: dict) -> str | None:
    value = (info.get("cardData") or {}).get("license") or \
        next((t[8:] for t in info.get("tags") or [] if str(t).startswith("license:")), None)
    return ", ".join(map(str, value)) if isinstance(value, list) else value and str(value)


def readable(info: dict) -> tuple[str, str]:
    """("yes" | "check" | "no", why): whether the importer can read a dataset, from the hub's listing alone."""
    if why := origin_mod.refusal(info["id"], origin_mod.read_origin(info, str(info.get("description") or ""))):
        return "no", why
    tags = [str(t) for t in info.get("tags") or []]              # (the listing has no file names, only this)
    formats = [t[7:] for t in tags if t.startswith("format:")]
    if formats and not set(formats) & {"parquet", "json", "csv", "text"}:
        return "no", f"its files are of the type {', '.join(formats)}: only parquet, jsonl, json, csv and txt are read"
    if info.get("gated"):
        return "check", "gated: the Hugging Face account of the stored token must have been given access"
    if media := [t[9:] for t in tags if t in ("modality:image", "modality:audio", "modality:video")]:
        return "check", f"holds {' and '.join(media)}: only its text columns can be used"
    columns = data_mod.stated(info, "default", "train")[0]
    if not formats or not columns:
        return "check", f"the listing does not name its {'columns' if formats else 'file types'}: inspect it"
    if data_mod.guess(columns):
        return "yes", "its columns are recognised"
    return "check", f"say in a mapping which column is the question and which the answer: {', '.join(columns[:12])}"


def search(spec: dict) -> dict:
    """{"query"?, "language"?, "limit"?}: datasets of the hub, the most downloaded first."""
    query, language, limit = spec.get("query") or "", spec.get("language"), spec.get("limit", 10)
    errors = {}
    if set(spec) - {"query", "language", "limit"}:
        errors["body"] = "query, language and limit"
    if not isinstance(query, str) or len(query) > 200:
        errors["query"] = "a text of at most 200 characters"
    if language is not None and not (isinstance(language, str) and re.fullmatch(r"[a-z]{2,3}", language)):
        errors["language"] = 'a language code such as "vi"'
    if type(limit) is not int or not 1 <= limit <= SEARCH_MAX:
        errors["limit"] = f"1-{SEARCH_MAX}"
    if errors:
        raise Invalid(errors)
    asked = {"search": query, "sort": "downloads", "direction": -1, "limit": limit, "full": "true",
             **({"filter": f"language:{language}"} if language else {})}
    got = data_mod._hub_json(f"https://{hf.HOST}/api/datasets?{urlencode(asked)}")
    out = []
    for info in got if isinstance(got, list) else []:
        if not isinstance(info, dict) or not data_mod.REPO.fullmatch(str(info.get("id"))):
            continue
        tags = [str(t) for t in info.get("tags") or []]
        languages = [t[9:] for t in tags if t.startswith("language:")]
        reads, why = readable(info)
        out.append({"repo": info["id"], "downloads": info.get("downloads"), "likes": info.get("likes"), "licence": licence_of(info),
                    "languages": languages[:8] + ([f"+{len(languages) - 8} more"] if len(languages) > 8 else []),
                    "size": next((t[16:] for t in tags if t.startswith("size_categories:")), None),
                    "updated": str(info.get("lastModified") or "")[:10], "revision": info.get("sha"),
                    "gated": bool(info.get("gated")), "reads": reads, "reason": why})
    return {"datasets": out}


# -- the check of a set --
def check_filters(value) -> dict:
    if value in (None, {}):
        return {}
    if not isinstance(value, dict) or set(value) - set(FILTERS):
        raise DataError(f"filters: {', '.join(FILTERS)}")
    out = {k: v for k, v in value.items() if v is not None}
    for key in ("min_chars", "max_chars"):
        if key in out and (type(out[key]) is not int or not 0 <= out[key] <= data_mod.ROW_BYTES_MAX):
            raise DataError(f"filters: {key}: a whole number of characters")
    if out.get("min_chars", 0) > out.get("max_chars", data_mod.ROW_BYTES_MAX):
        raise DataError("filters: min_chars is above max_chars")
    if out.get("language") not in (None, *LANGUAGES):
        raise DataError(f"filters: language: one of {', '.join(LANGUAGES)}")
    where = out.get("where", {})
    if not isinstance(where, dict) or len(where) > 5 or not all(isinstance(v, (str, int, float, bool)) for v in where.values()):
        raise DataError("filters: where: {column: the value its rows must have}")
    return out


def _leading(files: list) -> list:
    """The first files that stay within the size limit of a source."""
    out, total = [], 0
    for path, size in files:
        total += size
        if total > SOURCE_BYTES_MAX:
            break
        out.append((path, size))
    if not out:
        raise DataError(f"its first file is {files[0][1] >> 20} MiB; a source may download {SOURCE_BYTES_MAX >> 20} MiB")
    return out


def resolve(want: dict) -> dict:
    """One wanted source, pinned and checked: what the approval shows and the job keeps. DataError says why it cannot be used."""
    if not isinstance(want, dict) or set(want) - set(WANTED):
        raise DataError(f"a source has {', '.join(WANTED)}")
    limit = want.get("limit", LIMIT_DEFAULT)
    if type(limit) is not int or not 1 <= limit <= data_mod.ROWS_MAX:
        raise DataError(f"limit: 1-{data_mod.ROWS_MAX}")
    if any(want.get(k) is not None and not isinstance(want[k], str) for k in ("revision", "config", "split")):
        raise DataError("revision, config and split are texts")
    filters = check_filters(want.get("filters"))
    info = data_mod.hub_dataset(want.get("repo"), want.get("revision"))
    origin = origin_mod.read_origin(info, data_mod.card(info))
    if why := origin_mod.refusal(want["repo"], origin):
        raise DataError(why)
    tree, config, split = data_mod.choose(info, want.get("config"), want.get("split"))
    columns, rows = data_mod.stated(info, config, split)
    script = prepare.checked(want.get("script"))
    mapping = {"messages": "messages"} if script else want.get("mapping") or data_mod.guess(columns)
    if not mapping or not isinstance(mapping, dict):
        raise DataError("mapping: say which column holds what (inspect the dataset to see its columns)")
    # columns the card does not name show once the rows are here (`fetch`)
    mapping = data_mod.check_mapping(mapping, columns if columns and not script else list(mapping.values()))
    files = tree[config][split]
    planned = _leading(files)
    return {"repo": want["repo"], "revision": info["sha"], "config": config, "split": split, "mapping": mapping, "limit": limit, **({"script": script} if script else {}),
            "filters": filters, "licence": licence_of(info), "origin": origin, "available": rows,
            "bytes": sum(s for _, s in planned), "files": [len(planned), len(files)]}


def resolve_all(wanted) -> list[dict]:
    if not isinstance(wanted, list) or not 1 <= len(wanted) <= SOURCES_MAX:
        raise Invalid({"sources": f"a list of 1-{SOURCES_MAX} datasets"})
    out, errors = [], {}
    for i, want in enumerate(wanted):
        try:
            out.append(resolve(want))
        except DataError as e:
            errors[f"sources[{i}]"] = str(e)
    if not errors and len({key(s) for s in out}) < len(out):
        errors["sources"] = "the same source is in the list twice"
    if not errors and sum(s["limit"] for s in out) > data_mod.ROWS_MAX:
        errors["sources"] = f"the limits add up to more than {data_mod.ROWS_MAX} rows"
    if errors:
        raise Invalid(errors)
    return out


def check_written(rows) -> list[dict]:
    """Rows the local model wrote in the chat, [{"user", "assistant", "system"?}], as chat rows marked synthetic."""
    if not isinstance(rows, list) or len(rows) > WRITTEN_MAX:
        raise Invalid({"rows": f"a list of at most {WRITTEN_MAX}"})
    out = []
    for i, row in enumerate(rows):
        turns = [(k, row.get(k)) for k in ("system", "user", "assistant") if k != "system" or row.get(k)] if isinstance(row, dict) else []
        if not turns or set(row) - {"system", "user", "assistant"} or \
                not all(isinstance(t, str) and t.strip() and len(t) <= WRITTEN_CHARS for _, t in turns):
            raise Invalid({f"rows[{i}]": f'{{"user", "assistant", "system"?}}, each a text of at most {WRITTEN_CHARS} characters'})
        out.append({"messages": [{"role": k, "content": t} for k, t in turns], "synthetic": True})
    return out


# -- the rows --
def key(source: dict) -> str:
    """Names a source's files: anything that changes its rows changes the name, so an unchanged source is not fetched again."""
    return hashlib.sha1(json.dumps([source[k] for k in WANTED if k != "script"] + ([source["script"]["sha"]] if source.get("script") else []), sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def files_of(source: dict) -> tuple[str, str]:
    return f"source-{key(source)}.jsonl", f"source-{key(source)}.json"


ELSEWHERE = "another value in a filtered column"


def _elsewhere(row: dict, filters: dict) -> bool:
    return any(str(row.get(k)) != str(v) for k, v in filters.get("where", {}).items())


def _refused(row: dict, source: dict) -> tuple[str | None, list]:
    """(why the row is left out or None, its chat turns)."""
    filters, script = source["filters"], source.get("script")
    if not script and _elsewhere(row, filters):
        return ELSEWHERE, []
    if origin_mod.by_claude(row):
        return "written by Claude, its row says", []
    try:
        messages = data_mod.made_messages(row) if script else data_mod.to_messages(row, source["mapping"])
    except DataError as e:
        return str(e), []
    answer = sum(len(m["content"]) for m in messages if m["role"] == "assistant")
    if answer < filters.get("min_chars", 0):
        return "answer too short", []
    if answer > filters.get("max_chars", data_mod.ROW_BYTES_MAX):
        return "answer too long", []
    if "language" in filters and language_of("\n".join(m["content"] for m in messages if m["role"] != "system")) != filters["language"]:
        return "another language, or too short to tell", []
    return None, messages


def leading_parts(source: dict, folder):
    """The leading files of a dataset's split ({"repo", "revision", "config", "split"}) as `data.hub_parts`."""
    info = data_mod.hub_dataset(source["repo"], source["revision"])
    files = _leading(data_mod.choose(info, source["config"], source["split"])[0][source["config"]][source["split"]])
    if shutil.disk_usage(folder).free < 4 * max(s for _, s in files) + (2 << 30):
        raise DataError("not enough free disk for this dataset")
    yield from data_mod.hub_parts(source["repo"], source["revision"], files, folder, SOURCE_BYTES_MAX)


def through(run, rows, dropped: dict, filters: dict = {}):
    """`rows` through the owner's script, `run(rows)`, or as they are without one: a context with the rows. What a script may not see (`prepare.ours`) and what `filters` leaves out by a column is counted in `dropped`."""
    if run is None:
        return nullcontext(rows)

    def fitting():
        for row in rows:
            if _elsewhere(row, filters):
                dropped[ELSEWHERE] = dropped.get(ELSEWHERE, 0) + 1
            else:
                yield row
    return closing(run(prepare.ours(fitting(), dropped)))


def fetch(source: dict, folder, python: str, scripts=None) -> dict:
    """The source's first `limit` fitting rows into its file (unless it is there): {"read", "kept", "dropped": {why: rows}, "prepared": what its script did}. `scripts`: serve/prepare.py's."""
    if (done := read_json(os.path.join(folder, files_of(source)[1]))) is not None:
        return done
    lent, served = scripts.lent(source["script"]) if source.get("script") else (None, {})
    with closing(leading_parts(source, folder)) as parts:
        return aside.call("serve.train.sources:_take", {"source": source, "folder": str(folder), "python": python, "lent": lent}, {"part": lambda: next(parts, None), **served})


def _take(there, source: dict, folder: str, python: str, lent: dict | None) -> dict:
    rows_file, done_file = (os.path.join(folder, n) for n in files_of(source))
    read, kept, dropped, columns = 0, 0, {}, set()
    tmp = rows_file + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as out, closing(data_mod.part_rows(there, python, SCAN_MAX)) as got:
            run = prepare.runner(there, lent)
            with through(run, got, dropped, source["filters"]) as given:
                for row in given:
                    if read < 200:
                        columns.update(row)
                    read += 1
                    why, messages = _refused(row, source)
                    if why:
                        dropped[why] = dropped.get(why, 0) + 1
                        continue
                    out.write(json.dumps(data_mod.made_row(row) if run else {"messages": messages}, ensure_ascii=False) + "\n")
                    kept += 1
                    if kept >= source["limit"]:
                        break
                told = {"prepared": (did := given.told()), "origin": origin_mod.with_answers(source.get("origin"), did)} if run else {}
        if not kept and not run and (missing := {*source["mapping"].values(), *source["filters"].get("where", {})} - columns):
            raise DataError(f"no column {', '.join(sorted(missing))}; there are: {', '.join(sorted(columns)[:20])}")
        os.replace(tmp, rows_file)
    except DataError as e:
        raise DataError(f"{source['repo']}: {e}") from None
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    done = {"read": read, "kept": kept, "dropped": dropped, **told}
    write_text(done_file, json.dumps(done))
    return done


def names(sources: list[dict]) -> list[str]:
    """What the blocks over a whole set call its datasets, in the column `source`."""
    repos = [s["repo"] for s in sources]
    return [r if repos.count(r) == 1 else f"{r}, {s['config']}, {s['split']}" for r, s in zip(repos, sources)]


def of_set(row: dict, named: list[str]) -> dict:
    """What is kept of a row that the blocks over a whole set made: its dataset's number stays with it, for the licence, the origin and the counts."""
    if row.get("source") not in named:
        raise DataError('its dataset is not named: keep the column source, as return {**row, "messages": ...} does')
    return {**data_mod.made_row(row), "source": named.index(row["source"])}


def merged(files: list, named: list[str]):
    """The rows of a set's datasets in turn, each with its dataset's name."""
    for file, name in zip(files, named):
        for row in iter_lines(file):
            yield {**row, "source": name}


def made(there, raw: str | list, out: str, limit: int, lent: dict, named: list | None = None) -> dict:
    """The script over the rows of `raw` into `out`, up to `limit` rows that hold: what it did. `raw` with `named`: the files of a set, with their datasets' names: "of" counts for each the rows that hold and, by model, those with an answer in them. A step of serve/aside.py."""
    dropped, kept, of = {}, 0, {}
    with open(out, "w", encoding="utf-8") as f, through(prepare.runner(there, lent), merged(raw, named) if named else iter_lines(raw), dropped) as run:
        for row in run:
            try:
                good = of_set(row, named) if named else data_mod.made_row(row)
                f.write(json.dumps(good, ensure_ascii=False) + "\n")
            except DataError as exc:
                dropped[str(exc)] = dropped.get(str(exc), 0) + 1
                continue
            if named:                               # who wrote them is told for each dataset
                told = of.setdefault(named[good["source"]], {"out": 0, "asked": {}})
                told["out"] += 1
                if by := row.get("by"):
                    told["asked"][by["model"]] = told["asked"].get(by["model"], 0) + 1
            kept += 1
            if kept >= limit:
                break
        return {**run.told(), "dropped": dropped, **({"of": of} if named else {})}


def split(there, folder: str, files: list[str], synthetic: str, model: str | None, tag: str | None = None, **how) -> dict:
    """`data.prepare` over the rows of `files` in turn, with a `tag` each with the number of its file. `model`: the model file whose tokenizer counts; without one the server does. A step of serve/aside.py."""
    def rows():
        for i, file in enumerate(files):
            for row in iter_lines(file):
                yield {tag: i, **row} if tag else row          # a row that went through blocks over the whole set has its number already
    if model:
        from serve.engine.modelfile import ModelFile, tokenizer_files
        from serve.server import tokenizer_of
        tok = Lazy(lambda: tokenizer_of(tokenizer_files(ModelFile(model))))
        count = lambda text: len(tok.get().encode(text, parse_special=True))
    else:
        count = lambda text: there("count", text)
    return data_mod.prepare(folder, rows(), count_tokens=count, synthetic=read_lines(synthetic), tag=tag, **how)


def _made(of: dict) -> dict:
    return {"script": of["script"]["sha"]} if of.get("script") else {}


def provenance(data: dict) -> list[dict]:
    """Where a job's rows came from, for the test report: one entry a dataset, a file, or what a model wrote."""
    used = lambda d: (d.get("train") or 0) + (d.get("eval") or 0)
    source, written, out = data.get("source"), data.get("synthetic") or 0, []
    if source == "mix":
        out = [{**{k: s.get(k) for k in ("repo", "revision", "config", "split", "licence", "origin")}, "rows": used(s), **_made(s), **({"set_script": data["script"]["sha"]} if data.get("script") else {})} for s in data["sources"]]
    elif source == "hf":
        out = [{**{k: data.get(k) for k in ("repo", "revision", "config", "split", "licence", "origin")}, "rows": used(data) - written, **_made(data)}]
    elif source == "upload":
        out = [{"file": data.get("file"), "rows": used(data) - written, **({"origin": data["origin"]} if data.get("origin") else {}), **_made(data)}]
    return out + ([{"written_by": data.get("written_by") or "the judge model", "rows": written}] if written else [])

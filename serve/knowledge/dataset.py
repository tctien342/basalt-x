"""A Hugging Face dataset as a knowledge source, read with the client and the row readers of the adapters' side (serve/train/data.py, sources.py).
Rows with a question and a short answer, or with a subject, a relation and an object, are facts as they stand: they are kept as one table, the page of the
source, and no model picks anything. Rows of one long text are pages and go the way of a documentation page. What is not for a pack (long answers) is refused.
The rows that the owner's script makes (serve/prepare.py), of a dataset or of any source's pages, are taken here too, by the same checks.
A dataset's text is a stranger's: data, never an instruction. Stdlib only."""
from __future__ import annotations

import hashlib
import re
import tempfile
from contextlib import closing, nullcontext
from itertools import chain, islice
from urllib.parse import unquote, urlsplit

from serve import aside, hf, prepare
from serve.knowledge import corpus as cp
from serve.knowledge import pages as pg
from serve.train import data as data_mod
from serve.train import origin as origin_mod
from serve.train import sources
from serve.train.data import DataError
from serve.train.store import Invalid

ROWS = {"facts": 5000, "text": 2000}        # most rows of a source, by what a row is
ROWS_DEFAULT = 1000
EARLY = 200                                 # rows after which a set of long answers is given up
TEXT_MIN = 40
CONFLICT = "its question has another answer in another row"
# which column holds what, by the names that datasets use; the first that is there
COLUMNS = {"messages": ("messages", "conversations", "conversation"), "question": ("question", "query", "prompt", "instruction", "problem", "input"),
           "answer": ("answer", "answers", "solution", "object", "obj", "target", "output", "response", "completion"), "subject": ("subject", "subj", "head", "entity"),
           "relation": ("relation", "predicate", "property", "prop"), "text": ("text", "content", "passage", "article", "document", "body", "markdown", "context"), "title": ("title", "name")}
CLAUDE = "its text was written by Claude: it can be looked up, and nothing may be trained on it"
MADE = "the script's row has neither an answer nor a text"
NEEDS = "say which columns hold the question and the answer, or subject, relation and answer, or a text"
LONG = "its answer is long: a pack learns a name, a value, at most 4 words"
NO_NAME = "its question names nothing that a pack could be woken by"
NOTHING = "the script leaves nothing"
HINT = ("most of its answers are long. A pack learns short answers to a name; long answers, instructions and style are for an adapter: "
        "make one under Training from the same dataset")
_STARTS = cp._FILLER | frozenset("whose whom during name according which since between among besides define describe list give tell explain identify complete choose yes true".split())
_JOINS = frozenset("of the and in for de la le von van der da di du del al el to on at & y".split())
_QUOTED = re.compile(r"[\"“«]([^\"“”«»]{2,80})[\"”»]|`([^`]{2,80})`")
_DATE = re.compile(r"(?:(?:january|february|march|april|may|june|july|august|september|october|november|december|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b|[\d\s,.%-])+", re.I)


def is_rows(doc: dict | None) -> bool:
    """The source's page is a table of finished facts."""
    return any(((doc or {}).get(k) or {}).get("shape") == "facts" for k in ("dataset", "prepared"))


def refused(doc: dict) -> str | None:
    """Why nothing may be learnt from the source: its owner noted that Claude wrote it, or a newer card says that of its rows."""
    return CLAUDE if doc.get("origin_note") == "claude" else (doc.get("dataset") or {}).get("refused")


def wanted(doc: dict) -> bool:
    """Whether a pack is made of the source. Its owner chooses (`wants_pack`), and until then it is only looked up; one from before the choice goes on with what it has learnt."""
    said = doc.get("wants_pack")
    return not refused(doc) and bool(doc.get("learn") or doc.get("learnt") if said is None else said)


# -- the link and what the owner chose --
def of_link(link: str) -> dict | None:
    """{"repo", "ref", "config", "split"} of a dataset's page on Hugging Face, None for any other link."""
    parts = urlsplit(link)
    bits = [unquote(b) for b in parts.path.split("/") if b]
    if parts.hostname not in (hf.HOST, "www." + hf.HOST, "hf.co") or bits[:1] != ["datasets"]:
        return None
    if len(bits) < 3 or not data_mod.REPO.fullmatch("/".join(bits[1:3])):
        raise DataError(f"a dataset's link names its owner and itself: https://{hf.HOST}/datasets/owner/name")
    more = bits[4:] + [None, None]
    ref, config, split = more[0] if bits[3:4] in (["tree"], ["blob"]) else None, *(more[:2] if bits[3:4] == ["viewer"] else (None, None))
    return {"repo": "/".join(bits[1:3]), "ref": ref, "config": config, "split": split}


def link_of(at: dict) -> str:
    return f"https://{hf.HOST}/datasets/{at['repo']}"


def checked(at: dict, spec) -> dict:
    """What a source keeps: the link's dataset with the owner's {"config"?, "split"?, "columns"?, "rows"?}."""
    errors, spec = {}, {} if spec is None else spec
    if not isinstance(spec, dict) or set(spec) - {"config", "split", "columns", "rows"}:
        raise Invalid({"dataset": "config, split, columns and rows"})
    if any(spec.get(k) is not None and not isinstance(spec[k], str) for k in ("config", "split")):
        errors["dataset"] = "config and split are texts"
    columns, rows = spec.get("columns"), spec.get("rows", ROWS_DEFAULT)
    if columns is not None:
        if not isinstance(columns, dict) or set(columns) - set(COLUMNS) or not all(v is None or isinstance(v, str) for v in columns.values()):
            errors["columns"] = f"{{{', '.join(COLUMNS)}: the name of a column}}"
        else:
            columns = {k: v for k, v in columns.items() if v}
            if shape_of(columns) is None:
                errors["columns"] = NEEDS
    most = ROWS["text"] if isinstance(columns, dict) and "text" in columns else ROWS["facts"]
    if type(rows) is not int or not 1 <= rows <= most:
        errors["rows"] = f"1-{most}"
    if errors:
        raise Invalid(errors)
    return {**at, "config": spec.get("config") or at["config"], "split": spec.get("split") or (None if spec.get("config") else at["split"]), "columns": columns, "rows": rows}


def shape_of(columns: dict) -> str | None:
    """"facts" or "text", None when the columns are not enough or do not go together."""
    has = set(columns)
    if "text" in has:
        return "text" if has <= {"text", "title"} else None
    if "messages" in has:
        return "facts" if has <= {"messages"} else None
    return "facts" if "answer" in has and "title" not in has and ("question" in has or {"subject", "relation"} <= has) else None


def known(names: list[str]) -> dict:
    """{what: column} of all names that say something, also when they are not enough."""
    low = {n.lower(): n for n in names}
    return {what: low[n] for what, some in COLUMNS.items() if (n := next((n for n in some if n in low), None))}


def guess(names: list[str]) -> dict:
    """{what: column} as far as the names tell; {} when they do not."""
    got = known(names)
    for some in (("messages",), ("question", "answer", "subject", "relation"), ("text", "title")):
        if shape_of(one := {k: got[k] for k in some if k in got}):
            return one
    return {}


# -- a row as a fact --
def _one(value) -> str:
    """The text of a cell. Sets with several right answers list them, or keep them under "text" or "value": the first counts."""
    if isinstance(value, dict):
        value = next((value[k] for k in ("text", "value", "name") if k in value), None)
    if isinstance(value, list):
        return next((text for v in value if (text := _one(v))), "")
    return " ".join(str(value).split()) if isinstance(value, (str, int, float)) else ""


def name_in(question: str, answer: str) -> str:
    """What a question calls by name, found without a model: what stands in quotes, else the longest run of words with a capital. "" in a set that writes all small."""
    runs, run, end = [], [], 0
    for m in re.finditer(r"[^\s?!,;:()\[\]\"“”«»`]+", question):
        word = re.sub(r"['’]s$|[.'’]+$", "", m[0])
        big = word[:1].isupper() and word != "I" and not (word.lower() in _STARTS and (m.start() == 0 or question[:m.start()].rstrip()[-1:] in ".?!:"))
        if run and question[end:m.start()].strip():                             # a comma, say, ends a name
            runs.append(run)
            run = []
        if big or run and (word.lower() in _JOINS or word[:1].isdigit()):
            run.append((m.start(), m.start() + len(word), big or word[:1].isdigit()))
        elif run:
            runs.append(run)
            run = []
        end = m.start() + len(word)
    found = []
    for run in [*runs, run]:
        while run and not run[-1][2]:
            run.pop()
        while run and question[run[0][0]:run[0][1]].lower() in ("the", "a", "an"):           # a name wakes a pack by its end, with or without it
            run.pop(0)
        if run:
            found.append(question[run[0][0]:run[-1][1]])
    quoted = [a or b for a, b in _QUOTED.findall(question)]
    found = [n.strip(" .,") for n in (*quoted, *sorted(found, key=lambda n: (len(n.split()), len(n)), reverse=True))]
    return next((n for n in found if re.search(r"[^\W\d]", n) and not _DATE.fullmatch(n) and _apart(n, answer)), "")


def _written(subject: str, question: str) -> re.Match | None:
    """Where the question names the subject, as the question writes it."""
    return re.search(rf"(?<!\w){re.escape(subject)}(?!\w)", question, re.I) if subject else None


def _apart(name: str, answer: str) -> bool:
    name, answer = cp.plain(name), cp.plain(answer)
    return not cp.has(name, answer) and not cp.has(answer, name)


def fact(row: dict, columns: dict) -> tuple[str, str, str]:
    """(name, question, answer) of a row; DataError says why it cannot be one."""
    if "messages" in columns:                       # its first question: a later one may lean on what was said before
        turns = [m["content"] for m in data_mod.to_messages(row, columns) if m["role"] != "system"]
        question, answer, subject, relation = " ".join(turns[0].split()), " ".join(turns[1].split()), "", ""
    else:
        question, answer, subject, relation = (_one(row.get(columns[k])) if k in columns else "" for k in ("question", "answer", "subject", "relation"))
    subject = subject.replace("_", " ").strip()
    question, answer = _sound(question or (f"{subject}: {relation.replace('_', ' ')}?" if subject and relation else ""), answer)
    at = _written(subject, question)
    name = at[0] if at and _apart(at[0], answer) else name_in(question, answer)
    if not name:
        raise DataError(NO_NAME)
    return name, question, answer


def fact_made(row: dict) -> tuple[str, str, str, str]:
    """(name, question, answer, sentence or "") of a fact that the owner's script made: {"subject", "answer", "question"?, "fact"?}. The name is the one it says, spelt as in the question."""
    subject, answer, question, said = (_one(row.get(k)) for k in ("subject", "answer", "question", "fact"))
    if not question and (left := cp.gap(said, answer)):
        question = f"Fill the gap: {left}"
    question, answer = _sound(question, answer)
    if (at := _written(subject, question)) is None:
        raise DataError("its question does not hold its subject")
    subject = at[0]
    if said and not (cp.writes(said, subject) and cp.has(cp.plain(said), cp.plain(answer))):
        raise DataError("its fact does not say both its subject and its answer")
    if at.start() == 0 and at.end() >= len(question.rstrip(" ?.")) or all(w in _STARTS for w in re.findall(r"\w+", subject.lower().replace("’", "'").replace("'s", ""))):
        raise DataError("its subject is no name")
    if not _apart(subject, answer):
        raise DataError("its subject and its answer hold one another")
    return subject, question, answer, said


def _sound(question: str, answer: str) -> tuple[str, str]:
    """Both, as far as they can be a fact's at all; DataError says why not."""
    answer = answer[:-1] if re.fullmatch(r"[^.]+\.", answer) else answer
    if not question or not re.search(r"\w", answer):
        raise DataError("no question or no answer in it")
    if len(cp.plain(answer)) > cp.ANSWER_MAX or len(answer.split()) > cp.ANSWER_WORDS:
        raise DataError(LONG)
    if cp.plain(answer) in ("yes", "no", "true", "false"):
        raise DataError("its answer is a yes or no")
    if cp.has(cp.plain(question), cp.plain(answer)):
        raise DataError("its question holds the answer")
    return question, answer


# -- the table: the page of a source of facts --
_HEAD = "| Name | Question | Answer |\n|---|---|---|"


def table(rows: list[tuple]) -> str:
    """Of (name, question, answer) or, from a script, (name, question, answer, sentence or "", the model that had a part in it or "")."""
    cell = lambda text: text.replace("\\", "\\\\").replace("|", "\\|")
    wide = next((n for n in (5, 4) if any(len(row) >= n and row[n - 1] for row in rows)), 3)
    head = "".join(f" {name} |" for name in ("Fact", "Answered by")[:wide - 3])
    rows = [row[:wide] for row in rows]
    return "\n".join([_HEAD.replace("\n", head + "\n") + "---|" * (wide - 3), *(f"| {' | '.join(map(cell, row))} |" for row in rows)])


def lines(text: str) -> list[str]:
    return text.split("\n")[2:]


def facts(text: str) -> list[dict]:
    """The candidates of a table, as `corpus.pick` gives them: rows with one name and one answer are wordings of one fact. "row": it is finished, and `lang` is what it is written in."""
    out: dict[tuple, dict] = {}
    for line in lines(text):
        name, question, answer, *more = (re.sub(r"\\(.)", r"\1", c) for c in re.findall(r" ((?:\\.|[^|\\])*) \|", line))
        said = "".join(more[:1]) or f"{question} {answer}"
        f = out.setdefault((cp.plain(name), cp.plain(answer)), {"fact": said, "subject": name, "quote": said, "answer": answer, "old": "", "version": "", "ask": [], "central": False,
                                                                "row": True, "checked": True, "by": None, "forms": {}, **({"answered": more[1]} if len(more) > 1 and more[1] else {})})
        f["ask"].append(question)
    lang = sources.language_of(" ".join(q for f in out.values() for q in f["ask"][:1])[:4000]) or "en"
    return [{**f, "ident": hashlib.sha1("|".join(key).encode()).hexdigest()[:12], "section": n, "lang": lang} for n, (key, f) in enumerate(out.items())]


# -- reading --
class Mixed(DataError):
    """Facts and texts out of one script."""


class Taken:
    """The rows of a dataset as far as they are taken: `add` each, then `end`. Without `columns` they are rows that the owner's script made: facts or texts, as the first one is."""

    def __init__(self, columns: dict | None, limit: int):
        self.columns, self.limit, self.shape = columns, limit, columns and shape_of(columns)
        self.read, self.kept, self.dropped, self.chars = 0, [], {}, 0
        self.said: dict[str, str] = {}              # question: its answer

    def drop(self, why: str, n: int = 1) -> None:
        self.dropped[why] = self.dropped.get(why, 0) + n

    def full(self) -> bool:
        return len(self.kept) >= self.limit or self.shape == "facts" and self.read >= EARLY and self.long()

    def long(self) -> bool:
        return self.dropped.get(LONG, 0) * 2 > self.read

    def add(self, row: dict) -> None:
        self.read += 1
        try:
            if origin_mod.by_claude(row):
                raise DataError("written by Claude, its row says")
            if self.columns is None and self._shape(row) != self.shape:
                raise Mixed("the script makes facts and texts: one source is one of the two")
            if self.shape == "text":
                names = self.columns or {"text": "text", "title": "title"}
                text = pg.tidy(str(row.get(names["text"]) or ""))
                if len(text) < TEXT_MIN:
                    raise DataError("its text is too short")
                return self.kept.append((_one(row.get(names.get("title")))[:200], text, _by(row) if self.columns is None else ""))
            got = (*(fact_made(row) if "subject" in row else (*fact(row, guess(list(row))), "")), _by(row)) if self.columns is None else fact(row, self.columns)
            question, answer = cp.plain(got[1]), cp.plain(got[2])
            if self.said.setdefault(question, answer) != answer:
                self.said[question] = ""            # neither is taken
            self.kept.append(got)
        except Mixed:
            raise
        except DataError as exc:
            self.drop(str(exc))

    def _shape(self, row: dict) -> str:
        """What a made row is; the first one says it for all."""
        got = "facts" if "answer" in row else "text" if "text" in row else shape_of(guess(list(row)))
        if got is None:
            raise DataError(MADE)
        if self.shape is None:
            self.shape, self.limit = got, min(self.limit, ROWS[got])
        return got

    def end(self) -> None:
        """Out goes what only the whole set shows: a question with two answers, and rows that stand there twice."""
        if self.shape == "facts":
            sure = [k for k in self.kept if self.said[cp.plain(k[1])]]
            once = list(dict.fromkeys(sure))
            for why, n in ((CONFLICT, len(self.kept) - len(sure)), ("the same row again", len(sure) - len(once))):
                if n:
                    self.drop(why, n)
            self.kept = once

    def wrong(self) -> str | None:
        """Why this is nothing for a pack, or None."""
        if self.shape == "facts" and self.long():
            return HINT
        if self.read and not self.kept:
            return f"none of its {self.read:,} rows can be used: {max(self.dropped, key=self.dropped.get)}"
        return None

    def told(self) -> dict:
        return {"read": self.read, "kept": len(self.kept), "dropped": self.dropped}


def _take(rows, columns: dict, limit: int) -> Taken:
    got = Taken(columns, limit)
    for row in rows:
        got.add(row)
        if got.full():
            break
    got.end()
    return got


def resolve(want: dict) -> dict:
    """{"commit", "licence", "title", "of": what goes into `want`} of the dataset as it is now. "refused" in it: why it may not be used."""
    info = data_mod.hub_dataset(want["repo"], want["ref"])
    origin = origin_mod.read_origin(info, data_mod.card(info))
    _, config, split = data_mod.choose(info, want["config"], want["split"])
    title = str((info.get("cardData") or {}).get("pretty_name") or want["repo"].split("/")[1])
    return {"commit": info["sha"], "licence": sources.licence_of(info), "title": " ".join(re.sub(r"[/\\]", " ", title).split())[:60],
            "of": {"config": config, "split": split, "origin": origin, "refused": origin_mod.refusal(want["repo"], origin)}}


def look(want: dict, inspected: dict) -> dict:
    """What the page shows of `data.inspect`'s answer before the dataset is added: the columns, what the first rows give, and `why` it is nothing for a pack."""
    got = inspected
    if why := origin_mod.refusal(want["repo"], got["origin"]):
        raise DataError(why)
    columns = want["columns"] or guess(got["columns"])
    if missing := set(columns.values()) - set(got["columns"]):
        raise Invalid({"columns": f"there is no column {', '.join(sorted(missing))}; there are: {', '.join(got['columns'][:20])}"})
    taken = _take(got["preview"], columns, len(got["preview"])) if columns else None
    samples = [dict(zip(("name", "question", "answer") if taken.shape == "facts" else ("title", "text"), (t[:300] for t in k))) for k in taken.kept[:3]] if taken else []
    return {**{k: got[k] for k in ("repo", "config", "split", "configs", "splits", "origin")}, "available": got["rows"], "names": got["columns"], "columns": columns, **({} if columns else {"known": known(got["columns"])}), "shape": shape_of(columns), "rows": want["rows"],
            "samples": samples, "tried": taken and taken.told(), "why": (taken.wrong() if taken else NEEDS) or None}


def read(want: dict, commit: str, folder, python: str, stop, at, lent=(None, {})) -> tuple[dict, list[dict], dict | None]:
    """(what `want` becomes: with columns, shape and counts, the pages [{"key", "title", "text"}], what the script did) of `commit`. `stop()`: whether to end; `at(rows read)`;
    `lent`: the owner's script over them (`Scripts.lent`), without one the columns count."""
    pages = []

    def halt() -> bool:
        if stop():
            raise DataError("stopped; the next check begins again")
        return False
    source = {"repo": want["repo"], "revision": commit, "config": want["config"], "split": want["split"]}
    with tempfile.TemporaryDirectory(prefix=".dataset-", dir=folder) as tmp, closing(sources.leading_parts(source, tmp)) as parts:
        want, told = aside.call("serve.knowledge.dataset:_read", {"want": want, "python": python, "lent": lent[0]}, {"part": lambda: next(parts, None), "at": at, "page": pages.append, **lent[1]}, halt)
    return want, pages, told


def _read(there, want: dict, python: str, lent: dict | None) -> tuple[dict, dict | None]:
    run = prepare.runner(there, lent)
    with closing(data_mod.part_rows(there, python, sources.SCAN_MAX)) as rows:
        first = list(islice(rows, EARLY))
        names = list(dict.fromkeys(k for row in first for k in row))
        columns = None if run else want["columns"] or guess(names)
        if not run and not columns:
            raise DataError(f"{NEEDS}; it has: {', '.join(names[:20])}")
        if missing := set((columns or {}).values()) - set(names):
            raise DataError(f"it has no column {', '.join(sorted(missing))} any more; it has: {', '.join(names[:20])}")

        def every():
            for n, row in enumerate(chain(first, rows)):
                if n % 100 == 0:
                    there("at", n)
                yield row
        taken = Taken(columns, min(want["rows"], ROWS[shape_of(columns)]) if columns else want["rows"])
        with closing(run(prepare.ours(every(), taken.dropped))) if run else nullcontext(every()) as given:
            for row in given:
                taken.add(row)
                if taken.full():
                    break
            told = given.told() if run else None
        taken.end()
    if why := taken.wrong() or (None if taken.read else "it has no rows" if not run else NOTHING):
        raise DataError(why)
    for page in _pages(taken):                      # one by one: a long line would hold up the server that reads it
        there("page", page)
    return {**want, "columns": columns, "shape": taken.shape, **taken.told()}, told


def prepared(pages: dict[str, dict], run) -> tuple[list[dict], dict]:
    """([{"key", "title", "text", "url"}], what the script did) of a source's {key: {"url", "title"}} and the script's `run` over them in this order: a made text is called like its page, unless the script says otherwise."""
    taken, of, keys = Taken(None, ROWS["facts"]), [], list(pages)
    with closing(run) as given:
        for n, by, row in given.items():
            had = len(taken.kept)
            if not taken.full():
                taken.add({"title": pages[keys[n]]["title"], **prepare.marked(row, by)})
            of += [keys[n]] * (len(taken.kept) - had)
        told = given.told()
    taken.end()
    if why := taken.wrong() or (None if taken.read else NOTHING):
        raise DataError(why)
    out, seen = _pages(taken), {}
    if taken.shape == "text":
        for page, key in zip(out, of):
            seen[key] = seen.get(key, 0) + 1
            page.update(key=key if seen[key] == 1 else f"{key} ({seen[key]})", url=pages[key]["url"] or None)
    return out, {**told, "shape": taken.shape, **{k: v for k, v in taken.told().items() if k != "read"}}


def tried(rows: list[dict]) -> dict:
    """What the checks say of rows that a script made: {"kept", "dropped", "why": nothing of it can be used}."""
    taken = Taken(None, ROWS["facts"])
    try:
        for row in rows:
            taken.add(row)
    except Mixed as exc:
        return {"kept": 0, "dropped": taken.dropped, "why": str(exc)}
    taken.end()
    return {"kept": len(taken.kept), "dropped": taken.dropped, "shape": taken.shape, "why": taken.wrong() or (None if taken.read else NOTHING)}


def _by(row: dict) -> str:
    """The model whose answer went into a made row, as serve/prepare.py says it."""
    by = row.get("by")
    return f"{by['model']} at {by['at']}, {by['date']}" if by else ""


def _pages(taken: Taken) -> list[dict]:
    if taken.shape == "facts":
        return [{"key": "rows", "title": "Rows", "text": table(taken.kept)}]
    pages, seen = [], {}
    for n, (title, text, by) in enumerate(taken.kept, 1):       # by its title where it has one: a row that moves stays the same page
        title = title or f"Row {n}"
        seen[title] = seen.get(title, 0) + 1
        title = title if seen[title] == 1 else f"{title} ({seen[title]})"
        pages.append({"key": title, "title": title, "text": text, "answered": by})
    return pages

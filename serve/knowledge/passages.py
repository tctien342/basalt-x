"""A page's text in passages for looking things up (index.py). A passage is a stretch of the page as the store has it, so the index keeps where it begins
and ends and no second copy; `lead` is what the stretch lacks to be read alone (the head of a table or the opening of a code block that was cut)."""
from __future__ import annotations

import datetime as dt
import re
from typing import NamedTuple

FULL, WHOLE, SMALL = 1000, 2400, 250        # characters: a passage is closed at FULL; a table or code block stays whole up to WHOLE; below SMALL a section goes together with the next
OVERLAP = 200                               # at most, of the paragraph before, when a section is divided
HEADING_MAX = 300
_HEADING = re.compile(r"(#{1,6})\s+(.*?)\s*#*\s*$")
_FENCE = re.compile(r"\s*(```+|~~~+)")
_ITEM = re.compile(r"\s{0,3}(?:[-*+]|\d{1,3}[.)])\s")
_DAY = re.compile(r"(?<!\d)(20\d\d)-(\d\d)-(\d\d)(?!\d)")
_SENTENCE = re.compile(r"(?<=[.!?…。])\s+")


class Passage(NamedTuple):
    start: int
    end: int
    path: tuple     # the headings above it, the page's own title among them
    lead: str = ""


class _Block(NamedTuple):
    start: int
    end: int
    kind: str       # heading, code, table, text
    path: tuple


def bare(title: str) -> str:
    """A title without the sign that documentation sites hang on it as a link to itself."""
    return title.strip().rstrip("¶\uf0c1").rstrip()


def _title(heading: str) -> str:
    return bare(re.sub(r"[`*]|\]\([^)]*\)|\[", "", heading))


def _blocks(text: str) -> list[_Block]:
    """The page's paragraphs, list items, tables, code blocks and headings, in order; blank lines belong to none."""
    out, path, at, last = [], [], 0, 0      # `last`: where the line before ended
    open_: list | None = None               # [start, kind, the fence that ends it] of the block being read

    def close(end: int) -> None:
        nonlocal open_
        if open_:
            out.append(_Block(open_[0], end, open_[1], tuple(t for _, t in path)))
            open_ = None
    for line in text.splitlines(keepends=True):
        start, at = at, at + len(line)
        bare, end = line.strip(), start + len(line.rstrip())
        if open_ and open_[1] == "code":
            if bare.startswith(open_[2]) and not bare.strip(open_[2][0]):
                close(end)
        elif m := _FENCE.match(line):
            close(last)
            open_ = [start, "code", m[1]]
        elif not bare:
            close(last)
        elif m := _HEADING.match(line):
            close(last)
            path[:] = [p for p in path if p[0] < len(m[1])] + [(len(m[1]), _title(m[2]))]
            out.append(_Block(start, end, "heading", tuple(t for _, t in path)))
        else:
            kind = "table" if bare.startswith("|") else "text"
            if open_ and (open_[1] != kind or kind == "text" and _ITEM.match(line)):
                close(last)
            open_ = open_ or [start, kind, ""]
        last = end
    close(len(text.rstrip()))
    return out


def _divided(text: str, block: _Block) -> list[Passage]:
    """A block over WHOLE, cut at its lines, or at sentences where a line is that long. Each later part of a table or code block has its first lines as `lead`."""
    raw = text[block.start:block.end]
    lead = "\n".join(raw.split("\n", 2)[:2]) + "\n" if block.kind == "table" else raw.split("\n", 1)[0] + "\n" if block.kind == "code" else ""
    lead = lead if len(lead) <= FULL else ""
    ends = [m.end() for m in re.finditer(r"\n" if block.kind != "text" else r"\n|(?<=[.!?…。])\s+", raw)] + [len(raw)]
    out, start, last = [], 0, 0
    for end in ends:
        while end - start > FULL:
            cut = last if last > start else min(end, start + FULL)      # a line without an end: cut where it is
            out.append((start, cut))
            start = last = cut
        last = end
    out.append((start, len(raw)))
    return [Passage(block.start + a, block.start + b, block.path, lead if n else "") for n, (a, b) in enumerate(out) if raw[a:b].strip()]


def _common(a: tuple, b: tuple) -> tuple:
    n = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return a[:n]


def cut(text: str) -> list[Passage]:
    """The passages of a page. A heading stays with what follows it, and a line that ends in a colon with what it announces."""
    out: list[Passage] = []
    now: list[_Block] = []

    def size() -> int:
        return now[-1].end - now[0].start if now else 0

    def close(more: bool = False) -> None:
        """`more`: the section goes on, so the next passage begins with the end of this one."""
        nonlocal now
        said = [b for b in now if b.kind != "heading"]
        if not said:
            now = now if more else []
            return
        path = said[0].path
        for b in said:
            path = _common(path, b.path)
        out.append(Passage(now[0].start, now[-1].end, path))
        tail, now = now[-1], []
        if more and tail.kind == "text":
            start = tail.start
            if tail.end - start > OVERLAP:          # the last whole sentence of it, if that is short enough
                cuts = [m.end() for m in _SENTENCE.finditer(text[tail.start:tail.end])]
                start = tail.start + cuts[-1] if cuts and tail.end - tail.start - cuts[-1] <= OVERLAP else tail.end
            if start < tail.end:
                now = [tail._replace(start=start)]

    blocks = _blocks(text)
    for n, b in enumerate(blocks):
        if b.kind == "heading":
            if now and (any(x.kind != "heading" for x in now) and size() >= SMALL or len(now[0].path) > len(b.path)):
                close()
            now.append(b)
            continue
        if b.end - b.start > WHOLE or b.kind == "text" and b.end - b.start > FULL * 1.5:
            head = [x for x in now if x.kind == "heading"] if not any(x.kind != "heading" for x in now) else []
            if not head:
                close()
            parts, now = _divided(text, b), []
            if head and parts:
                parts[0] = parts[0]._replace(start=head[0].start)
            out += parts
            continue
        announced = now and now[-1].kind == "text" and text[now[-1].start:now[-1].end].rstrip().endswith(":") and b.kind != "text"
        if now and b.end - now[0].start > FULL and any(x.kind != "heading" for x in now) and not (announced and b.end - now[0].start <= WHOLE):
            close(more=now[-1].path == b.path)
        now.append(b)
    close()
    return out


def day(text: str) -> float | None:
    """The first date (YYYY-MM-DD) in it, as seconds."""
    for m in _DAY.finditer(text):
        try:
            return dt.datetime(int(m[1]), int(m[2]), int(m[3]), tzinfo=dt.timezone.utc).timestamp()
        except ValueError:
            continue
    return None


def heading(path: tuple, title: str) -> str:
    """The headings above a passage, without the page's own title."""
    said = [p for p in path if p and p != title]
    return " > ".join(said)[:HEADING_MAX]

"""Whether the code of a background does what it must, as far as that can be said without pixels: it runs in the browser of the comparisons (serve/compare/check.py), in the jail, on a
stand-in for the canvas (stand_in.js) that notes what is asked of it. What only pixels show, the page looks at and sends back (`Grounds.seen`). Stdlib only."""
from __future__ import annotations

import json
import re
from pathlib import Path

RUNS, LARGE = 7, 2                                  # of stand_in.js: how many, and the finished picture
CORNERS = ("top left", "top right", "bottom right", "bottom left")
# The names the code shall not have. The page's frame wraps it in the same way (grounds-api, part 4): the code begins in line 2.
HIDDEN = "document, window, self, globalThis, fetch, XMLHttpRequest, WebSocket, importScripts, setTimeout, setInterval, requestAnimationFrame, postMessage"
PAGE = "<!doctype html><script>ground$begin(function ({}) {{ return (function () {{\n{}\nreturn ground }})() }}{})</script>"
_FENCE = re.compile(r"[ \t]{0,3}(`{3,}|~{3,})(.*)$")
_OURS = re.compile(r"\bfunction\s+ground\s*\(|\bground\s*=")


def fault(kind: str, text: str, line: int | None = None) -> dict:
    return {"kind": kind, "text": text[:300], "line": line}


def code_of(answer: str, finish: str | None) -> tuple[str | None, dict | None]:
    """(the code in an answer, None) or (None, the fault): the longest code block with the function in it, or the whole answer when it has no block."""
    closed, still, mark = [], [], None
    for line in answer.split("\n"):
        m = _FENCE.match(line)
        if mark is None:
            if m:
                mark, still = m[1], []
        elif m and m[1][0] == mark[0] and len(m[1]) >= len(mark) and not m[2].strip():
            closed.append("\n".join(still))
            mark = None
        else:
            still.append(line)
    if found := [b for b in closed if _OURS.search(b)]:
        return max(found, key=len).strip("\n"), None
    if finish == "length" or mark is not None and _OURS.search("\n".join(still)):
        return None, fault("cut", "The answer ended before the code did")
    if not closed and mark is None and re.match(r"\s*(?://|/\*|function\s+ground\b|const\b|let\b)", answer) and _OURS.search(answer):
        return answer.strip("\n"), None
    return None, fault("none", "There is no function ground(x, at) in the answer")


class Check:
    """`checker`: serve.compare.check.Checker, for its browser and jail."""

    def __init__(self, checker):
        self.checker, self.watch = checker, (Path(__file__).parent / "stand_in.js").read_text()

    def __call__(self, code: str, stop=None) -> tuple[bool | None, list[dict]]:
        """(sound: None when it could not look at all of it, the faults)"""
        inside = re.sub(r"<(?=/script|!--|script)", r"\\x3c", code, flags=re.I)        # the page's own tags; in a string it means the same
        look = lambda only="": self.checker.run(PAGE.format(HIDDEN, inside, only), "html", stop, self.watch)      # noqa: E731
        seen = look()
        if seen is not None and seen["hangs"]:          # all together or one of them? Only one drawing that has no end is a fault for sure
            seen = look(f", {LARGE}")
            if seen is not None and seen["hangs"]:
                return False, [fault("time", "It works on and on: one drawing of 3200 x 2000 pixels took more than 5 seconds without an end. Aim for less than one, and give every loop an end")]
        if seen is None:
            return None, []
        for e in seen["errors"]:
            if e["compile"]:
                return False, [fault("script", e["text"].removeprefix("Uncaught "), e["line"] - 1 if e["line"] and e["line"] > 1 else None)]
        runs = [json.loads(x) for x in seen["touched"] if x.startswith("{")]
        return self.judge(runs)

    def judge(self, runs: list[dict]) -> tuple[bool | None, list[dict]]:
        for r in runs:
            if "error" in r:
                if self._ours(r):
                    return None, []
                line = r["line"] - 1 if r["line"] and r["line"] > 1 else None
                if r["error"] == "ReferenceError: ground is not defined":
                    return False, [fault("none", "There is no function ground(x, at) in the code")]
                return False, [fault("script", f"{r['error']} (picture of {r['w']} x {r['h']}{'' if r.get('cards', 1) else ', where at.cards is empty'})", line)]
        faults = []
        if any(r["words"] for r in runs):
            faults.append(fault("text", "It writes words. A background has none: take fillText and strokeText out"))
        if len(runs) > 1 and runs[0]["hash"] != runs[1]["hash"]:
            faults.append(fault("same", "The same seed gives another picture the second time. Take chance only from at.random(), and nothing from the clock"))
        if bare := next((r for r in runs if not r["paints"] or r["flat"]), None):
            faults.append(fault("empty", f"Nothing is painted but one plain colour at {bare['w']} x {bare['h']}" if bare["paints"] else f"Nothing is painted at {bare['w']} x {bare['h']}"))
        elif holes := next((r for r in runs if not all(r["corners"])), None):
            where = " and ".join(name for name, there in zip(CORNERS, holes["corners"]) if not there)
            faults.append(fault("holes", f"Nothing is painted at the {where} of a picture of {holes['w']} x {holes['h']}: the base must cover 0,0 to at.w, at.h"))
        if faults and any(r["read"] for r in runs):         # what it read from the stand-in was not real
            return None, []
        return (False, faults) if faults else (True if len(runs) == RUNS else None, [])

    def _ours(self, r: dict) -> bool:
        """Whether an error may come from this browser or the stand-in and not from the code."""
        name = re.match(r"ReferenceError: (\w+) is not defined", r["error"])
        return name[1] in self.checker.gaps.missing[""] if name else r["read"]

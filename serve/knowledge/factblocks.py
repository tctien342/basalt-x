"""The owner's code blocks behind the facts (serve/prepare.py), before the model sorts them. A block may change a fact or leave it out; what a page says stays the measure: a changed fact must still be borne out by its line,
and it is sorted and checked like the others. A fact that the owner pinned, edited or dropped by hand goes round them.

What they did stays with the fact as "blocks": {"was": the fact as it was picked, which is what they get again next time, "did": what came of it, "why"?: it is left out}."""
from __future__ import annotations

import copy
import hashlib
import json
from collections import Counter

from serve.knowledge import corpus as cp

GIVEN = ("fact", "answer", "subject", "old", "ask", "quote")            # of a fact, as it was picked
MADE = ("base", "sifted", "refused", "out", "checked", "first", "fault")  # by the steps after them: done again for a fact that is another now
LEFT, SPLIT = "your blocks left it out", "your blocks made several of it: a fact can be changed or left out, not divided"
NO_ID = 'a row came back without its id, so nobody can tell which fact it is: keep it, as return {**row, "fact": ...} does'
COLUMNS = ("fact", "answer", "subject", "question")                     # that they may change


def by_hand(f: dict) -> bool:
    return any(f.get(k) for k in ("pin", "edited", "drop"))


def row(f: dict, page: dict, place: str) -> dict:
    """What the blocks get of a fact. Its `id` finds it when it comes back, from a batch of rows too."""
    was = (f.get("blocks") or {}).get("was") or f
    return {"id": hashlib.sha1(f"{page['key']}|{f['ident']}".encode()).hexdigest()[:12],
            "fact": was["fact"], "answer": was["answer"], "subject": was["subject"], "question": was["ask"][0], "line": was["quote"], "place": place, "url": page.get("url") or ""}


def _changed(was: dict, given: dict, got: dict, subject: str) -> dict:
    """{} when it is as it was; else what is new of the fact. ValueError when it cannot stand."""
    new = {k: got.get(k) for k in COLUMNS}
    if all(new[k] == given[k] for k in COLUMNS):
        return {}
    if not all(isinstance(new[k], str) and new[k].strip() for k in ("fact", "answer", "question")):
        raise ValueError("a fact needs the columns fact, answer and question")
    if len(new["fact"]) > 600 or len(new["question"]) > 600:
        raise ValueError("its sentence or question is longer than 600 characters")
    made = cp.edited({**was, "subject": new["subject"] if isinstance(new["subject"], str) else ""}, new["fact"], new["answer"], subject)
    return {**{k: made[k] for k in ("fact", "answer", "subject", "old")}, "ask": [new["question"].strip(), *was["ask"][1:]]}


def apply(f: dict, given: dict, got: list[dict], failed: str | None, subject: str) -> bool:
    """Puts what the blocks made of a fact into it: `got` the rows that came out of its one. Whether the fact is another now."""
    had = f.get("blocks") or {}
    was = had.get("was") or {k: f[k] for k in GIVEN if k in f}
    try:
        new, why = (_changed(was, given, got[0], subject), None) if len(got) == 1 else ({}, f"your blocks failed on it: {failed}" if failed else SPLIT if got else LEFT)
    except ValueError as exc:
        new, why = {}, f"your blocks changed it: {exc}"
    did = "" if not new and not why else json.dumps([new, why], ensure_ascii=False)
    other = did != had.get("did", "")
    if other:
        undo(f)
        f.update(new)
    f["blocks"] = {"was": was, "did": did, **({"why": why} if why else {})}
    return other


def undo(f: dict) -> bool:
    """The fact as it was picked, for the steps after it to begin with. Whether the blocks had made another of it."""
    had = f.pop("blocks", None)
    if had:
        f.update(had["was"])
    for k in MADE:
        f.pop(k, None)
    f["forms"] = {}
    return bool(had and had["did"])


def let_go(f: dict) -> bool:
    """The blocks are gone: only a fact that they had made another of, or left out, begins anew. Whether it does."""
    if f["blocks"]["did"]:
        return undo(f)
    del f["blocks"]
    return False


def left_out(f: dict) -> str | None:
    return (f.get("blocks") or {}).get("why")


def settle(some: list[tuple[dict, dict]], made: list[dict], failed: dict[int, str], subject: str) -> list[bool]:
    """Puts the rows `made` into the facts of `some` [(the fact, the row the blocks got)]; `failed`: {number: why}. For each whether it is another now.
    ValueError when a row does not say which fact it is: nothing is touched then, as nobody could tell what was lost."""
    of = {given["id"]: [] for _, given in some}
    for x in made:
        if not isinstance(x.get("id"), str) or x["id"] not in of:
            raise ValueError(NO_ID)
        of[x["id"]].append(x)
    return [apply(f, given, of[given["id"]], failed.get(n), subject) for n, (f, given) in enumerate(some)]


def tried(some: list[tuple[dict, dict]], subject: str):
    """The check of a try over `some`: the same `settle` as at a writing, on copies. -> {"kept", "dropped", "why": it cannot be used}."""
    def check(made: list[dict]) -> dict:
        copies = [(copy.deepcopy(f), given) for f, given in some]
        try:
            settle(copies, made, {}, subject)
        except ValueError as exc:
            return {"kept": 0, "dropped": {str(exc): len(made)}, "why": str(exc)}
        back = {x["id"] for x in made}
        dropped = Counter(left_out(f) for f, given in copies if given["id"] in back and left_out(f))
        kept = len(back) - sum(dropped.values())
        return {"kept": kept, "dropped": dict(dropped), "why": None if kept else next(iter(dropped), "no fact came out")}
    return check

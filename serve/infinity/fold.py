"""One fold: where to cut (`plan`), into which pieces the old part goes (`pieces`), and the new state with its gates (`build`). Pure."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import replace

from . import history, summary, tree
from .budget import Budget
from .render import Fact, MESSAGE, Pin, State, TAG, clean, clip, fact_line, flow_room, keep_facts, ledger

LOWEST = 64                 # tokens: a message is not clipped below this


class Refused(Exception):
    """A gate does not let the fold through: the conversation keeps what it had."""


def _size(sizes: list[int], rows: list, i: int, limits: tuple) -> int:
    return min(sizes[i], MESSAGE + (limits[0] if rows[i].source["role"] in history.RESULT else limits[1]))


def plan(rows: list, sizes: list[int], lo: int, budget: Budget) -> tuple[int, tuple]:
    """(the turn before which to cut, the limits of the messages behind it). The verbatim end gets what fits its budget, back to where no call loses its result, and to the
    last reading of a file that it changes. The cut stays at `lo` when all behind it hangs together; then smaller limits have to do."""
    ok, n, most = history.cuts(rows), len(rows), budget.tail + budget.step // 2
    limits = (budget.spill, budget.tail)
    behind = [0] * (n + 1)
    for i in range(n - 1, lo - 1, -1):
        behind[i] = behind[i + 1] + _size(sizes, rows, i, limits)
    at = n - 1
    while at > lo and behind[at - 1] <= budget.tail:
        at -= 1
    back = next((i for i in range(at, lo, -1) if ok[i]), None)
    cut = back if back and behind[back] <= most else next((i for i in range(at + 1, n) if ok[i]), back or lo)
    edited = {path for t in rows[cut:] for path, new in summary.read_or_edited(t) if new}
    if edited:
        reads = {path: i for i, t in enumerate(rows[lo:cut], lo) for path, new in summary.read_or_edited(t) if path in edited and not new}
        for i in sorted(reads.values()):
            if (to := next((k for k in range(i, lo, -1) if ok[k]), None)) and behind[to] <= most:
                cut = min(cut, to)
                break
    while sum(_size(sizes, rows, i, limits) for i in range(cut, n)) > most and max(limits) > LOWEST:
        limits = tuple(max(LOWEST, x // 2) if x == max(limits) else x for x in limits)
    return cut, limits


def pieces(rows: list, sizes: list[int], lo: int, cut: int, budget: Budget) -> list[int]:
    """The ends of the pieces of lo..cut that the model takes one by one."""
    ok, ends, size, last = history.cuts(rows[:cut]), [], 0, lo
    limits = (budget.spill, budget.tail)
    for i in range(lo, cut):
        one = _size(sizes, rows, i, limits)
        if size + one > budget.due and last > (ends[-1] if ends else lo):
            ends.append(last)
            size = sum(_size(sizes, rows, k, limits) for k in range(last, i))
        size += one
        if ok[i + 1]:
            last = i + 1
    return [*ends, cut] if cut > lo else []


def name(task: dict) -> str:
    return f"m{task['src'][0]}-{task['src'][1] - 1}"


def open_tasks(old: State | None, ledgers: list[dict]) -> dict[str, str]:
    """id -> title of the tasks that a later piece may go on with."""
    out = {n.name: n.titles[0] for n in old.open} if old else {}
    for ledger_ in ledgers:
        for t in ledger_["tasks"]:
            out.pop(t.get("continues"), None)
            if t["status"] == "open":
                out[name(t)] = t["title"]
    return dict(list(out.items())[-10:])


def rules(old: State | None, ledgers: list[dict]) -> dict[str, str]:
    """number -> quote of the user's rules in force."""
    return {f"m{p.seq}.{i}": p.quote for i, p in enumerate(_pins(old, ledgers), 1)}


def _pins(old: State | None, ledgers: list[dict]) -> list[Pin]:
    pins = list(old.pins) if old else []
    for ledger_ in ledgers:
        gone = {r["rule"] for r in ledger_["revoked"]}
        pins = [p for i, p in enumerate(pins, 1) if f"m{p.seq}.{i}" not in gone]
        pins += [Pin(r["quote"], r["src_seq"]) for r in ledger_["rules"] if TAG not in r["quote"] and all(p.quote != r["quote"] for p in pins)]
    return pins


def _facts(old: State | None, ledgers: list[dict], rows: list, start: int, cut: int, shown: str) -> list[Fact]:
    facts = {f.slot: f for f in (old.facts if old else ())}

    def add(f: dict):
        new = Fact(clean(f["key"]), clean(f["value"]), f["quote"], f["src_seq"], f["src_seq"])
        if new.slot not in facts or facts[new.slot].seq <= new.seq:
            facts.pop(new.slot, None)
            facts[new.slot] = new
    for ledger_ in ledgers:
        for f in ledger_["facts"]:
            add(f)
    bodies = [history.body(t.source) for t in rows[start:]]
    for path in dict.fromkeys(path for t in rows[cut:] for path, _ in summary.read_or_edited(t)):        # what the work uses right now has to be in the notes
        if path not in shown and all(path not in f.value for f in facts.values()):
            if (at := next((i for i in range(cut - 1, start - 1, -1) if path in bodies[i - start]), None)) is not None:
                add({"key": "file", "value": path[:summary.VALUE], "quote": path[:summary.QUOTE], "src_seq": at})
    ends, whole = [], "\n".join(bodies)
    for b in bodies:
        ends.append((ends[-1] if ends else -1) + len(b) + 1)
    out = []
    for f in facts.values():
        found = whole.rfind(f.value)
        last = start + bisect_left(ends, found) if found >= 0 and len(f.value) > 1 else f.last
        out.append(f._replace(last=max(f.last, last)))
    return out


def _clean(task: dict) -> dict:
    return {**task, **{k: clean(task[k]) for k in ("title", "outcome", "why")}, "avoid": [clean(a) for a in task["avoid"]], "now": {k: clean(v) for k, v in task.get("now", {}).items()}}


def build(old: State | None, ledgers: list[dict], rows: list, cut: int, limits: tuple, budget: Budget, count) -> State:
    """The state at `cut`. Refused: a gate is closed."""
    old = old or State(0, budget.base)
    tasks = [_clean(t) for ledger_ in ledgers for t in ledger_["tasks"]]
    new = [tree.leaf(*t["src"], t, count, budget.node) for t in tasks]
    went_on = {t["continues"] for t in tasks if "continues" in t}
    on = lambda nodes: tuple(tree.continued(n, count) if n.status == "open" and n.name in went_on else n for n in nodes)
    store, flow = on(old.store), on((*old.flow, *new))
    pins = _pins(old, ledgers)
    asked = next((i for i in range(cut - 1, -1, -1) if rows[i].source["role"] == "user"), None) if all(t.source["role"] != "user" for t in rows[cut:]) else None
    state = State(cut, budget.base, store, flow, tuple(n for n in (*old.open, *new) if n.status == "open" and n.name not in went_on), stowed=old.stowed, pins=tuple(pins),
                  ask=None if asked is None else (asked, clip(clean(rows[asked].source["content"]), budget.ask, f"m{asked}", count)), limits=limits, lines=budget.flow // 4)
    room = flow_room(state, budget, count)
    if tree.total(flow) > room:
        store, flow = tree.shrink(store, flow, room * 6 // 10, count)
    facts, stowed = keep_facts(_facts(old, ledgers, rows, old.cut, cut, "\n".join(n.text for n in flow)), budget.facts, count)
    state = replace(state, store=store, flow=flow, facts=facts, stowed=old.stowed + stowed)
    gates(old, new, state, room, budget, count)
    return state


def gates(old: State, new: list, state: State, room: int, budget: Budget, count) -> None:
    try:
        tree.check(state.store, state.flow, state.cut)
    except AssertionError as exc:
        raise Refused(str(exc)) from None
    dead = lambda nodes: sum(n.dead for n in nodes)
    if dead((*state.store, *state.flow)) != dead((*old.store, *old.flow, *new)):
        raise Refused("failed directions got lost")
    if tree.total(state.flow) > room:
        raise Refused(f"the notes take {tree.total(state.flow):,} tokens, {room:,} are allowed")
    if sum(count(fact_line(f)) + 1 for f in state.facts) > budget.facts:
        raise Refused("the facts are over their budget")
    text = ledger(state, count)
    if any(p.quote not in text for p in state.pins):
        raise Refused("a rule of the user is not in the notes word for word")

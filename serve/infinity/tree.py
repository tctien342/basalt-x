"""The nodes of a folded conversation and the one operation on them. Pure: sizes come from a `count` function, no model, no file.

A node covers the turns lo..hi-1. Level 1 is one task of a ledger (serve/infinity/summary.py), shown with its details or as a label; a node of level n + 1 stands for 4 to 8
neighbours of level n and is always a label. Labels are written by code from what the tasks themselves say (titles, failed directions), never from other labels.
`flow` is what the context shows, oldest first; `store` is what was pushed out of it. Together they cover 0..cut without a gap."""
from __future__ import annotations

from dataclasses import dataclass, replace

FOLD = 100                  # tokens of a label without its failed directions
FAN = 8
AVOID = 24                  # tokens of one failed direction
TITLE = 40
STORE = 60                  # tokens kept for the line about the store, there or not
TITLES = 8
MARKS = {"verified": "✓", "claimed": "~", "failed": "✗", "open": "…", "paused": "‖", "continued": "→"}
CLOSED = ("verified", "claimed", "failed", "continued")


@dataclass(frozen=True, slots=True)
class Node:
    lo: int
    hi: int
    level: int
    status: str
    titles: tuple           # of the tasks in it: the first and the last ones
    avoid: tuple            # failed directions: all up to level 2, then the last three
    dead: int               # how many there are in all of it
    tally: tuple            # tasks by status, in the order of MARKS
    label: str
    short: int              # tokens of the label
    detail: str = ""
    size: int = 0           # tokens of the details
    shown: bool = False     # with its details
    outcome: str = ""
    why: str = ""
    now: tuple = ()         # doing, next, blockers
    kids: tuple = ()        # nodes, or their numbers in the store
    id: int | None = None

    @property
    def tokens(self) -> int:
        return self.size if self.shown else self.short

    @property
    def text(self) -> str:
        return self.detail if self.shown else self.label

    @property
    def closed(self) -> bool:
        return self.status in CLOSED

    @property
    def name(self) -> str:
        return f"m{self.lo}-{self.hi - 1}"


def line(text: str) -> str:
    return " ".join(text.split())


def cut(text: str, limit: int, count) -> str:
    """The start of `text` in at most `limit` tokens."""
    if count(text) <= limit:
        return text
    lo, hi = 0, min(len(text), 2 * limit)
    while hi < len(text) and count(text[:hi] + "…") <= limit:             # not all of a long text for every guess
        lo, hi = hi, min(len(text), 2 * hi)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if count(text[:mid] + "…") <= limit else (lo, mid - 1)
    return text[:lo].rstrip() + "…" if lo else ""


def _tally(tally: tuple) -> str:
    return " ".join(f"{n}{mark}" for n, mark in zip(tally, MARKS.values()) if n)


def _label(node: Node, count, limit: int) -> Node:
    """`node` with its label: the head in at most FOLD tokens, the failed directions behind it, all of it in at most `limit`."""
    tasks = sum(node.tally)
    mark = MARKS["paused" if node.status == "open" else node.status] if tasks == 1 else f"{tasks} tasks {_tally(node.tally)}"
    more = node.dead - len(node.avoid)
    tail = f" | avoid: {'; '.join(node.avoid)}" + (f" (+{more} more, open #{node.name})" if more else "") if node.avoid else ""
    said = "; ".join(node.titles) + (f": {node.outcome}" if tasks == 1 and node.outcome else "")
    for room in (FOLD, limit - count(tail), 0):
        head = cut(said, room - 20, count) if said and room > 20 else ""
        text = f"[#{node.name} {mark}{' ' if head else ''}{head}{tail}]"
        if (size := count(text)) <= limit:
            break
    return replace(node, label=text, short=size)


def leaf(lo: int, hi: int, task: dict, count, limit: int) -> Node:
    """A task of the ledger as a node whose details take at most `limit` tokens."""
    status = task["status"]
    avoid = tuple(cut(line(a), AVOID, count) for a in task["avoid"] if line(a))
    node = Node(lo, hi, 1, status, (cut(line(task["title"]), TITLE, count),), avoid, len(avoid), tuple(int(status == s) for s in MARKS), "", 0,
                outcome=line(task["outcome"]), why=line(task["why"]), now=tuple(line((task.get("now") or {}).get(k, "")) for k in ("doing", "next", "blockers")))
    node = _label(node, count, limit)
    head, dead = f"[#{node.name} {MARKS[status]} {node.titles[0]}", "".join(f"\n  avoid: {a}" for a in avoid) + "]"
    left, text = limit - count(head) - count(dead) - 8, head
    for name, said in (("outcome", node.outcome), ("why", node.why)):
        if said and left > 12:
            said = f"\n  {name}: {cut(said, left - 6, count)}"
            text, left = text + said, left - count(said)
    text += dead
    size = count(text)
    return replace(node, detail=text, size=size, shown=node.short < size <= limit)


def continued(node: Node, count) -> Node:
    """An open task that a later one went on with."""
    return _label(replace(node, status="continued", tally=tuple(int(s == "continued") for s in MARKS), shown=False, id=None, now=()), count, max(node.short, FOLD))


def group(kids: list[Node], count) -> Node:
    assert all(a.hi == b.lo and a.level == b.level for a, b in zip(kids, kids[1:])), "only neighbours of one level are folded"
    level, titles, avoid = kids[0].level + 1, [t for k in kids for t in k.titles if t], [a for k in kids for a in k.avoid]
    states = {k.status for k in kids}
    node = Node(kids[0].lo, kids[-1].hi, level, states.pop() if len(states) == 1 else "claimed", tuple(titles[:1] + titles[1:][-(TITLES - 1):]), tuple(avoid if level < 3 else avoid[-3:]),
                sum(k.dead for k in kids), tuple(map(sum, zip(*(k.tally for k in kids)))), "", 0, kids=tuple(kids))
    return _label(node, count, sum(k.short for k in kids) - 1)


def total(flow) -> int:
    return STORE + sum(n.tokens for n in flow)


def _run(flow: list[Node]) -> tuple[int, int] | None:
    """The oldest FAN/2..FAN closed neighbours of the lowest level that has such; not the newest node."""
    best, i, last = None, 0, len(flow) - 1
    while i < last:
        j = i
        while j < last and j - i < FAN and flow[j].closed and flow[j].level == flow[i].level:
            j += 1
        if j - i >= FAN // 2 and (best is None or flow[i].level < flow[best[0]].level):
            best = i, j
        i = max(j, i + 1)
    return best


def shrink(store, flow, target: int, count) -> tuple[tuple, tuple]:
    """(store, flow) with the flow in `target` tokens, or with its newest node alone, which is never touched."""
    store, flow = list(store), list(flow)
    now = total(flow)
    while now > target and len(flow) > 1:
        old = flow[:-1]
        if (i := next((i for i, n in enumerate(old) if n.shown and n.closed), None)) is not None:       # 1. a closed task: its details go
            flow[i] = replace(flow[i], shown=False)
        elif run := _run(flow):                                                                          # 2. closed neighbours of one level
            flow[run[0]:run[1]] = [group(flow[run[0]:run[1]], count)]
        elif (i := next((i for i, n in enumerate(old) if n.shown), None)) is not None:                   # 3. an open one: paused
            flow[i] = replace(flow[i], shown=False)
        else:                                                                                            # 4. the oldest goes to the store
            store.append(flow.pop(0))
        was, now = now, total(flow)
        assert now < was, "a round of shrink must make the flow smaller"
    return tuple(store), tuple(flow)


def grow(store, flow, target: int, kids) -> tuple[tuple, tuple]:
    """The other way, for a larger budget: the newest nodes open first. `kids(node)` gives the nodes inside one."""
    store, flow, now = list(store), list(flow), total(flow)
    while True:
        for i in range(len(flow) - 1, -1, -1):
            n = flow[i]
            if n.kids:
                new = [replace(k, shown=False) for k in kids(n)]
            elif not n.shown and n.size > n.short:
                new = [replace(n, shown=True)]
            else:
                continue
            break
        else:
            if not store or now + store[-1].tokens > target:
                return tuple(store), tuple(flow)
            flow.insert(0, store.pop())
            now += flow[0].tokens
            continue
        if now - n.tokens + sum(k.tokens for k in new) > target:
            return tuple(store), tuple(flow)
        flow[i:i + 1] = new
        now = total(flow)


def check(store, flow, end: int) -> None:
    """Invariant 1: store and flow cover 0..end in order, without a gap or an overlap."""
    at = 0
    for n in (*store, *flow):
        assert n.lo == at < n.hi, f"the notes have a gap or an overlap at turn {at}"
        at = n.hi
    assert at == end, f"the notes end at turn {at}, the cut is at {end}"

"""How many tokens each part of a folded conversation may take. All of it follows from the alias's base and the measured size of what never changes (system text and tools)."""
from __future__ import annotations

from typing import NamedTuple

NATIVE = 262144             # up to here the upper limits stay; above they grow with the base
LEAST = 10_000              # below this a fold has no room to work in
GROW = 1.0                  # THE THRESHOLD: a fold is due when the verbatim end has grown by this many steps over its budget


class Budget(NamedTuple):
    base: int
    out: int                # left free for the reply
    room: int               # U: what the conversation may take
    pins: int
    facts: int
    flow: int
    tail: int
    step: int
    hard: int               # the line that no request may pass
    node: int               # a node with its details
    spill: int              # one result of a tool, once a conversation is folded
    ask: int                # the user's last request, when the cut went past it
    fixed: int = 0          # the system text and the tools

    @property
    def due(self) -> int:
        """The verbatim end that makes a fold due."""
        return self.tail + int(GROW * self.step)


def budget(base: int, fixed: int) -> Budget:
    """ValueError: the system text and the tools leave too little."""
    grown = max(1.0, base / NATIVE)

    def share(part: float, low: int, high: int) -> int:
        return int(max(low, min(high * grown, part * room)))
    out = int(max(2000, min(16000 * grown, .06 * base)))
    room = base - out - fixed
    if room < LEAST:
        raise ValueError(f"the system text and the tools take {fixed:,} of {base:,} tokens: {max(room, 0):,} are left for the conversation, Infinity needs {LEAST:,}")
    return Budget(base, out, room, share(.05, 500, 8000), share(.08, 1000, 12000), share(.12, 1500, 30000), share(.25, 3000, 50000), share(.25, 3000, 50000), int(.9 * room),
                  share(.02, 200, 1500), share(.10, 1000, 16000), share(.05, 500, 8000), fixed)

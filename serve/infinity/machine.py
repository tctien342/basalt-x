"""The states of one fold, as code without side effects: serve/infinity/core.py asks it before every step it writes down.

idle -> plan -> summarize -> verify -> warm -> ready -> swapped, and abort from any of them but the last: the conversation then goes on with what it had.
`summarize` comes again for each piece. `warm` is the time in which the engine reads the folded prompt ahead."""
from __future__ import annotations

NEXT = {"idle": ("plan",), "plan": ("summarize", "abort"), "summarize": ("summarize", "verify", "abort"), "verify": ("warm", "abort"), "warm": ("ready", "abort"),
        "ready": ("swapped", "abort"), "swapped": (), "abort": ()}
WORKING = ("plan", "summarize", "verify", "warm")       # something is left to do in the background
USABLE = ("ready", "swapped")
SHOWN = {"plan": "plan", "summarize": "folding", "verify": "folding", "warm": "folding", "ready": "ready", "swapped": "swapped"}     # for `context_fold`


def move(now: str, to: str) -> str:
    if to not in NEXT[now]:
        raise ValueError(f"a fold does not go from {now} to {to}")
    return to

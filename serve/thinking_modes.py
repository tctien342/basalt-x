"""The thinking modes of an alias, and `auto`: who chooses one of them for a message.

    defaults.thinking_modes    ["off", "low", "xhigh"]: what a request of this alias can run in; absent: whatever the model knows, as ever
    defaults.reasoning_effort  the default: one of them, or "auto"
    defaults.auto_thinking     {"by": "decision" | "model", "start": one of them}: the alias has `auto`, as its default or for a client that sends it

A request that names no mode, or one the alias has not, runs in the default (`ServicePrompt.thinking_kwargs`). `auto` by
- "decision": the decision model picks a mode before the reply is read (serve/thinking_pick.py); `start` when it is not sure, late or away;
- "model": the conversation begins in `start` and the model changes it with the private tool `internal_set_thinking` (Switcher). The mode
  then stays until the model changes it again. After HINT_AFTER user messages without a change one line reminds it (`hint`).

Both tell the model its level the way a change of level in a running chat does (`ServicePrompt._thinking_switch`), so both need
`defaults.thinking_switch` on. What a conversation has lies in the note store's `notices`, by alias and by the fingerprint of its
messages (`conversation_keys`): a client that does not send the private call back, a restart and a branch all find it."""
from __future__ import annotations

import threading
from typing import NamedTuple

from serve.mini_batch import THINKING_TOOL as TOOL

MODES = ("off", "minimal", "low", "medium", "high", "xhigh", "max")      # lowest first
KINDS = ("decision", "model")
AUTO = "auto"
CHANGES = 2                 # by the model, for one user message
HINT_AFTER = 4              # user messages without a change before the model is reminded, and between two reminders
SWITCH_FIRST = "auto thinking tells the model its level inside a running chat: turn on `thinking_switch` first"
_OFF_NAMES = ("none", "off")


def _named(level):
    return "off" if level in _OFF_NAMES else level


def check(defaults: dict) -> None:
    """ValueError, beginning with the field, for modes of an alias that do not fit together."""
    modes, auto, effort = defaults.get("thinking_modes"), defaults.get("auto_thinking"), _named(defaults.get("reasoning_effort"))
    if modes is not None:
        if not isinstance(modes, (list, tuple)) or not modes or not all(isinstance(m, str) and m in MODES for m in modes) or len(set(modes)) != len(modes):
            raise ValueError(f"thinking_modes: a list of different ones of {', '.join(MODES)}")
        if effort != AUTO and effort not in modes:
            raise ValueError("reasoning_effort: the default must be one of thinking_modes, or auto")
    if auto is None:
        if effort == AUTO:
            raise ValueError("reasoning_effort: auto needs auto_thinking, which says who chooses")
        return
    if not isinstance(auto, dict) or set(auto) != {"by", "start"} or auto["by"] not in KINDS:
        raise ValueError(f'auto_thinking: {{"by": {" or ".join(KINDS)}, "start": a mode}}')
    if modes is None or len(modes) < 2:
        raise ValueError("auto_thinking: thinking_modes must name at least two modes to choose from")
    if auto["start"] not in modes:
        raise ValueError("auto_thinking: start must be one of thinking_modes")
    if defaults.get("thinking_switch") == "off":
        raise ValueError(f"auto_thinking: {SWITCH_FIRST}")


class AliasModes(NamedTuple):
    """An alias's modes on the model that runs, by the names of `ServicePrompt.thinking_levels`."""
    levels: tuple[str, ...]     # lowest first
    default: str                # one of them, or "auto"
    start: str                  # the fixed one: the default, or what auto begins with and falls back to
    by: str | None              # who chooses in auto; None: the alias has no auto (here)


# ---- the model changes it itself ----

_USE = {"off": "off: small talk, thanks, a plain yes or no", "minimal": "minimal: a trivial request", "low": "low: a known fact, a short translation, an edit that is spelled out",
        "medium": "medium: ordinary work with a few steps", "high": "high: a cause that is unclear, parts that depend on each other",
        "xhigh": "xhigh: a cause that is unclear, parts that depend on each other", "max": "max: only a hard problem that xhigh did not settle"}


def guide(levels, start: str) -> str:
    """What stands in the fixed part of the prompt about the tool: the same for every request of the alias."""
    begin = "Thinking is off when a conversation begins: when a request needs it, call this before the first word of your answer, also without thinking. " if start == "off" else ""
    return (f'{TOOL} (level: {", ".join(levels)}): sets how much you think from here on; it stays until you change it. A conversation begins with {start}. {begin}'
            f'{"; ".join(_USE[level] for level in levels)}. Change it as soon as you see that the present request needs clearly more or clearly less, also down again after '
            f'a hard one; otherwise leave it, most messages need no change. At most {CHANGES} changes for one user message. Never mention it to the user. ')


class Switcher:
    """The tool of one reply. `keep(mode, changes)` stores a change for the conversation."""

    def __init__(self, levels, mode: str, changes: int = 0, fixed: bool = False, keep=lambda mode, changes: None):
        self.levels, self.mode, self.changes, self.fixed, self.keep = tuple(levels), mode, changes, fixed, keep
        self.over = False                       # the server closed this reply's thinking: it only answers now
        self.moved: str | None = None           # the mode before a change that the reply has not followed yet
        self.lock = threading.Lock()            # two items of one batch

    def change(self, args: dict) -> dict:
        """The result row; ValueError with what the model is told when nothing changes for a reason it can mend or must accept."""
        if set(args) != {"level"} or not isinstance(args["level"], str):
            raise ValueError(f"{TOOL} takes level: {', '.join(self.levels)}")
        level = _named(args["level"].strip().lower())
        with self.lock:
            if self.fixed:
                raise ValueError(f"the level of this message was chosen for you: go on with {self.mode}")
            if self.over:
                raise ValueError("the thinking of this reply is over: write the answer")
            if level not in self.levels:
                raise ValueError(f"level must be one of {', '.join(self.levels)}; it stays {self.mode}")
            if level == self.mode:
                return {"value": f"it is {level} already"}
            if self.changes >= CHANGES:
                raise ValueError(f"changed {CHANGES} times for this message already: go on with {self.mode}")
            self.keep(level, self.changes + 1)
            self.moved = self.moved or self.mode
            self.mode, self.changes = level, self.changes + 1
            return {"value": f"it is {level} from here on"}

    def take(self) -> str | None:
        """The mode before the change a batch just made, once; None when it made none (or came back to it)."""
        with self.lock:
            was, self.moved = self.moved, None
            return was if was != self.mode else None


class Kept(NamedTuple):
    """What a conversation has where a request goes on from."""
    mode: str | None            # None: never changed
    at: int                     # the message whose reply changed it last, -1 for none
    changes: int                # made for the present user message so far


def _rows(kind: str, alias: str, keys) -> list[str]:
    return [f"thinking-{kind}:{alias}:{k}" for k in keys]


def recall(store, alias: str, keys, asked_at: int) -> Kept:
    """The last change before the end of `keys`; `asked_at`: the place of the present user message. A change that an earlier reply to these very messages made is
    forgotten: the reply is written anew from where the conversation stood."""
    names = _rows("mode", alias, keys)
    rows = store.notices(names)
    if rows.get(names[-1], (0, ""))[1]:
        store.notice_put(names[-1], 0, "")
    at = next((i for i in range(len(names) - 2, -1, -1) if rows.get(names[i], (0, ""))[1]), -1)
    if at < 0:
        return Kept(None, -1, 0)
    changes, mode = rows[names[at]]
    return Kept(mode, at, changes if at >= asked_at else 0)


def keep(store, alias: str, key: str, mode: str, changes: int) -> None:
    store.notice_put(_rows("mode", alias, [key])[0], changes, mode)


def hints(store, alias: str, keys, users: list[int], mode: str | None, since: int = -1) -> dict[int, str]:
    """{place: the reminder that stands there}, with a new one at the present message when it is time. `users`: the places of the user's messages; `mode`: the present one, None
    when no reminder may come (another way to choose, or a round that only brings tool results); `since`: where it was changed last, -1 for the beginning."""
    names = _rows("hint", alias, keys)
    rows = store.notices(names)
    out = {i: rows[n][1] for i, n in enumerate(names) if rows.get(n, (0, ""))[1]}
    last = len(keys) - 1
    if mode is None or last in out or not users or users[-1] != last:
        return out
    after = max([since, *out], default=-1)
    if sum(after < i < last for i in users) >= HINT_AFTER:
        for_n = sum(since < i < last for i in users)
        out[last] = (f"[Note of the server, not of the user: thinking has been {mode} for the last {for_n} messages. If the request above needs clearly more or less, change it with "
                     f"{TOOL}; if not, go on. Do not answer or mention this note.]")
        store.notice_put(names[-1], 0, out[last])
    return out


# ---- what the reply, the slot and the log say ----

class Ran:
    """The mode of one reply. `row` is None for a reply that has nothing to say beyond its effort."""

    def __init__(self, mode: str, asked=None, by: str | None = None, why: str | None = None, picked: dict | None = None):
        self.mode, self.asked, self.by, self.why, self.picked = mode, asked, by, why, picked
        self.steps = [{"mode": mode, "at": 0}]

    def moved(self, mode: str, at: int) -> None:
        self.mode = mode
        self.steps.append({"mode": mode, "at": at})

    def row(self) -> dict | None:
        """{"mode": what runs, "asked": what the client named or None, "auto": who chose or None, "why": None, or why it is not what was asked or not a pick,
        with "decision" also p, probabilities, ms, model; with "model" also steps: [{mode, at: tokens of the reply before it}]}."""
        if self.by is None and self.why is None:
            return None
        return {"mode": self.mode, "asked": self.asked, "auto": self.by, "why": self.why,
                **(self.picked or {}), **({"steps": [dict(s) for s in self.steps]} if self.by == "model" else {})}

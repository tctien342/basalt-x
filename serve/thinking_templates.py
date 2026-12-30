"""Thinking templates: a reply's thinking led through a few headings, by request (`thinking_template`) or by alias
(`defaults.thinking_template`); off by default. A list of 2 to 8 names in place of one lets the decision model pick one of them, or none,
for each user message (serve/thinking_pick.py). The model begins the first phase by itself, on the prompt of any other request: that
phase's heading is only its name (one put in there was taken for the start of a sample and answered with an invented problem). The
server writes each later heading at a paragraph's end once the phase before has used its share of the target. It never cuts a
paragraph, never closes the thinking of its own accord but for `total_cap` (a loop), and the model may close it at any time.

A template is a file `<name>.json` in the folder beside the config (`path_of`), read again when it changes: {"title", "about" (when to use it: the
decision model reads that), "target_tokens",
"phases": [{"text", "share"}], "max_defers", "total_cap", "cap_grace"}. A reply keeps the template it began with. A broken file keeps its
last good version and is named in `broken`. `free` is no template: nothing is done.

`ThinkingSteer` holds the rules for one reply; `Service.run` feeds it the thinking's tokens and writes what it asks for."""
from __future__ import annotations

import collections
import json
import math
import os
import re
import statistics
import threading
from dataclasses import dataclass, field
from pathlib import Path

NAME = re.compile(r"[a-z0-9-]{1,40}")
FREE = "free"
PHASES, TEXT, TITLE, ABOUT = 6, 200, 80, 400        # the most phases; characters of a heading, a title and the line that says when to use it
AMONG = (2, 8)                                      # names in a list to pick from
LIMITS = {"target_tokens": (1, 200_000), "max_defers": (0, 100), "total_cap": (100, 1_000_000), "cap_grace": (0, 100_000)}
SAFETY = {"max_defers": 3, "total_cap": 16000, "cap_grace": 1000}
CONTROL = re.compile(r"</?think>|</?tool_call>|</?tool_response>|<\|[^|<>\s]+\|>")
KEPT = 200                                          # replies a template's median is made of
HANDOVER = "Considering the limited time by the user, I have to give the solution based on the thinking directly now."
# The last heading leads to the answer: one about verifying opened a phase without an end (10,454 tokens of a target of 1,500, 2026-12-26).
SHIPPED = {
    "code": {"title": "Write code", "about": "Writing new code or changing existing code: a function, a script, a feature, a refactoring.", "target_tokens": 1200, "phases": [
        {"text": "What the code must do, and what it must fit into:", "share": 0.25}, {"text": "Now the cases it has to handle:", "share": 0.25},
        {"text": "Now the shape of the code to write in the answer:", "share": 0.50}]},
    "fix-bug": {"title": "Fix a bug", "about": "Something in a program fails: an error, a crash or a wrong result, and the cause has to be found.", "target_tokens": 1500, "phases": [
        {"text": "Symptom:", "share": 0.15}, {"text": "Now the likely cause and the evidence for it:", "share": 0.50},
        {"text": "Now the smallest fix:", "share": 0.35}], "total_cap": 3000, "cap_grace": 500},   # the cap is what shortens it: 100 s for 500 s, 3 of 3 right (2026-12-26)
    "deep-analyze": {"title": "Deep analysis", "about": "A hard question without a ready answer: comparing options, finding out why something happens, judging a design or a plan.",
                     "target_tokens": 2500, "phases": [
        {"text": "What is really asked, and what the answer depends on:", "share": 0.20}, {"text": "Now the possible answers and what speaks for each:", "share": 0.40},
        {"text": "Now what speaks against the strongest one:", "share": 0.25}, {"text": "The answer this leads to:", "share": 0.15}]},
    "agent-step": {"title": "One agent step", "about": "An agent with tools in the middle of a longer task has to choose its next action.", "target_tokens": 400, "phases": [
        {"text": "Current state:", "share": 0.35}, {"text": "Next action and why:", "share": 0.65}]},
    "harness": {"title": "Harness agent", "about": "An agent in a harness with tools, in the middle of a task: reading files, running commands, changing code or answering, whatever the next step is.",
                "target_tokens": 600, "phases": [
        {"text": "What the last result says about the task:", "share": 0.50}, {"text": "Back to what the user asked last. The next step for it is:", "share": 0.50}], "total_cap": 4000, "cap_grace": 500},
    "chat": {"title": "Chat", "about": "Small talk, a simple question, a translation or a short text: little thinking is needed.", "target_tokens": 500, "phases": [
        {"text": "What the user wants:", "share": 0.20}, {"text": "Now the key points:", "share": 0.80}]},
}
INSIDE = ("reasoning", "mini", "skill")              # the parser's states inside the thinking: a private call written there is no end of it
LIBRARY: "Library | None" = None                    # the server's (serve/server.py)


class TemplateError(ValueError):
    """What is wrong with a template; `field` names the place ("phases.1.share")."""

    def __init__(self, field: str, message: str):
        super().__init__(message)
        self.field = field


class InUse(ValueError):
    """The template of an alias cannot go; `used_by` names them."""

    def __init__(self, used_by: list[str]):
        super().__init__(f"in use by {', '.join(used_by)}")
        self.used_by = used_by


@dataclass(frozen=True)
class Template:
    name: str
    title: str
    about: str
    target_tokens: int
    phases: tuple[tuple[str, float], ...]
    max_defers: int = SAFETY["max_defers"]
    total_cap: int = SAFETY["total_cap"]
    cap_grace: int = SAFETY["cap_grace"]
    updated: float = field(default=0.0, compare=False)

    def row(self) -> dict:
        return {"name": self.name, "title": self.title, "about": self.about, "target_tokens": self.target_tokens,
                "phases": [{"text": t, "share": s} for t, s in self.phases],
                "max_defers": self.max_defers, "total_cap": self.total_cap, "cap_grace": self.cap_grace}


def _line(doc: dict, key: str, most: int) -> str:
    value = doc.get(key)
    if value is None:
        return ""
    if not isinstance(value, str) or len(value) > most or len(value.splitlines()) > 1:
        raise TemplateError(key, f"{key}: one line of at most {most} characters")
    return value.strip()


def parse(name, doc, updated: float = 0.0) -> Template:
    """The template a JSON object describes; TemplateError."""
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise TemplateError("name", "name: 1 to 40 of a-z, 0-9 and -")
    if name == FREE:
        raise TemplateError("name", "name: free means no template")
    if not isinstance(doc, dict):
        raise TemplateError("", "a template is a JSON object")
    if unknown := sorted(set(doc) - {"name", "title", "about", "phases", *LIMITS, "updated", "used_by", "stats"}):
        raise TemplateError(unknown[0], f"{unknown[0]}: no such field")
    if doc.get("name") not in (None, name):
        raise TemplateError("name", f"name: {doc['name']!r} stands in the template {name}")
    numbers = {}
    for key, (least, most) in LIMITS.items():
        value = doc.get(key)
        if value is None and key in SAFETY:
            value = SAFETY[key]
        if type(value) is not int or not least <= value <= most:
            raise TemplateError(key, f"{key}: a whole number from {least} to {most}")
        numbers[key] = value
    rows, phases = doc.get("phases"), []
    if not isinstance(rows, list) or not 1 <= len(rows) <= PHASES:
        raise TemplateError("phases", f"phases: 1 to {PHASES} of them")
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) - {"text", "share"}:
            raise TemplateError(f"phases.{i}", f"phases.{i}: an object of text and share")
        text, share = row.get("text"), row.get("share")
        if not isinstance(text, str) or not text.strip() or len(text) > TEXT or len(text.splitlines()) > 1:
            raise TemplateError(f"phases.{i}.text", f"phases.{i}.text: one line of 1 to {TEXT} characters")
        if CONTROL.search(text) or "```" in text:
            raise TemplateError(f"phases.{i}.text", f"phases.{i}.text: no control token such as </think>, and no ```")
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not math.isfinite(share) or not 0 < share <= 1:
            raise TemplateError(f"phases.{i}.share", f"phases.{i}.share: a number above 0 and up to 1")
        phases.append((text.strip(), float(share)))
    if abs(sum(s for _, s in phases) - 1) > 0.01 + 1e-9:
        raise TemplateError("phases", f"phases: the shares add up to {sum(s for _, s in phases):.2f}, not 1")
    return Template(name, _line(doc, "title", TITLE) or name, _line(doc, "about", ABOUT), phases=tuple(phases), updated=updated, **numbers)


def alias_value(value) -> None:
    """An alias's `defaults.thinking_template`: a name, a list of names to pick from, or None or `free` for none; ValueError. Whether there
    are such templates is asked when it is set (`unknown`): one that goes missing later must not keep the server from starting."""
    if isinstance(value, list):
        names_of(value)
    elif value is not None and (not isinstance(value, str) or not NAME.fullmatch(value)):
        raise ValueError("thinking_template: the name of a template (serve/thinking_templates.py), a list of names to pick from, or null")


def names_of(value: list) -> list[str]:
    """A list of templates to pick from, checked; ValueError."""
    if not AMONG[0] <= len(value) <= AMONG[1] or not all(isinstance(n, str) and NAME.fullmatch(n) for n in value) or len(set(value)) < len(value):
        raise ValueError(f"thinking_template: a list to pick from has {AMONG[0]} to {AMONG[1]} different names of templates")
    if FREE in value:
        raise ValueError("thinking_template: free is not a template; no template can always be picked")
    return value


def unknown(value) -> list[str]:
    """The names in an alias's value that this server has no template for."""
    return [n for n in (value if isinstance(value, list) else [value]) if n not in (None, FREE) and (LIBRARY is None or LIBRARY.get(n) is None)]


def resolve(asked, default=None) -> "Template | tuple[Template, ...] | None":
    """The template of a request that asks for `asked` (a name, `free`, a whole template, None: the alias's `default`), several for a list
    of names, of which one or none will be picked; ValueError."""
    if asked is None:
        if default in (None, FREE):
            return None
        if gone := unknown(default):
            print(f"[server] warning: the alias's thinking template {', '.join(gone)} is not there: "
                  + ("the others are" if isinstance(default, list) else "the reply thinks without one"), flush=True)
        if isinstance(default, list):
            return tuple(t for n in default if (t := LIBRARY.get(n) if LIBRARY is not None else None) is not None) or None
        return LIBRARY.get(default) if LIBRARY is not None else None
    if isinstance(asked, dict):
        try:
            return parse(asked.get("name") or "draft", asked)
        except TemplateError as e:
            raise TemplateError(e.field, f"thinking_template: {e}") from None
    if not isinstance(asked, (str, list)):
        raise ValueError("thinking_template: a name, a list of names, \"free\" or a template")
    if asked == FREE:
        return None
    if gone := unknown(names_of(asked) if isinstance(asked, list) else asked):
        raise ValueError(f"thinking_template: no template {gone[0]!r} on this server")
    return tuple(LIBRARY.get(n) for n in asked) if isinstance(asked, list) else LIBRARY.get(asked)


def path_of(config: str | None) -> str | None:
    """`<config>.thinking-templates`; no config: nowhere, the server then has the shipped ones only and saves none."""
    return str(Path(config).with_suffix("")) + ".thinking-templates" if config else None


class Library:
    """The templates of the folder, and what the replies led by each came to since the server started."""

    def __init__(self, folder: str | None):
        self.folder = Path(folder) if folder else None
        self.lock = threading.RLock()
        self.templates: dict[str, Template] = {}
        self.broken: dict[str, str] = {}            # file name -> why
        self.seen: dict[str, tuple] = {}            # file name -> (mtime, size, inode) when it was read
        self.replies: dict[str, dict] = {}
        if self.folder is None:
            self.templates = {name: parse(name, doc) for name, doc in SHIPPED.items()}
        elif not self.folder.exists():
            self.folder.mkdir(parents=True)
            for name, doc in SHIPPED.items():
                self._write(parse(name, doc))

    def _write(self, t: Template) -> None:
        doc = t.row()
        del doc["name"]
        new = self.folder / f".{t.name}.{os.getpid()}.new"
        new.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(new, self.folder / f"{t.name}.json")

    def _look(self) -> None:
        """Read what changed in the folder; lock held."""
        if self.folder is None:
            return
        try:
            now = {e.name: (s.st_mtime_ns, s.st_size, s.st_ino) for e in os.scandir(self.folder)
                   if e.name.endswith(".json") and not e.name.startswith(".") and (s := e.stat())}
        except OSError as e:
            print(f"[server] warning: thinking templates: {e}", flush=True)
            return
        for gone in set(self.seen) - set(now):
            del self.seen[gone]
            self.broken.pop(gone, None)
            self.templates.pop(gone[:-5], None)
        for file, stamp in now.items():
            if self.seen.get(file) == stamp:
                continue
            self.seen[file] = stamp
            try:
                doc = json.loads((self.folder / file).read_text(encoding="utf-8"))
                self.templates[file[:-5]] = parse(file[:-5], doc, stamp[0] / 1e9)
                self.broken.pop(file, None)
            except (OSError, ValueError) as e:
                self.broken[file] = str(e)[:300]
                kept = "its last good version stays" if file[:-5] in self.templates else "it is left out"
                print(f"[server] warning: thinking template {file}: {str(e)[:200]}; {kept}", flush=True)

    def get(self, name) -> Template | None:
        with self.lock:
            self._look()
            return self.templates.get(name)

    def save(self, name: str, doc) -> Template:
        t = parse(name, doc)
        if self.folder is None:
            raise TemplateError("", "this server has no config file, so it has no folder for templates")
        with self.lock:
            self._write(t)
            self._look()
            return self.templates[name]

    def delete(self, name: str, used_by: list[str]) -> bool:
        """False: there is none."""
        with self.lock:
            self._look()
            if self.folder is None or not (self.folder / f"{name}.json").exists():
                return False
            if used_by:
                raise InUse(used_by)
            (self.folder / f"{name}.json").unlink()
            self.replies.pop(name, None)
            self._look()
            return True

    def replied(self, t: Template, report: dict) -> None:
        """A reply led by `t` ended; a template that only came with its request has no account."""
        with self.lock:
            if self.templates.get(t.name) != t:
                return
            s = self.replies.setdefault(t.name, {"replies": 0, "inserts": 0, "defers": 0, "capped": 0, "tokens": collections.deque(maxlen=KEPT)})
            s["replies"] += 1
            s["inserts"] += report["inserts"]
            s["defers"] += report["defers"]
            s["capped"] += report["capped"]
            s["tokens"].append(report["thinking_tokens"])

    def row(self, t: Template, used_by: dict[str, list[str]]) -> dict:
        with self.lock:
            s = self.replies.get(t.name) or {}
            tokens = list(s.get("tokens", ()))
        return {**t.row(), "updated": round(t.updated), "used_by": used_by.get(t.name, []),
                "stats": {**{k: s.get(k, 0) for k in ("replies", "inserts", "defers", "capped")},
                          "thinking_tokens_median": round(statistics.median(tokens)) if tokens else None}}

    def rows(self, used_by: dict[str, list[str]]) -> tuple[list[dict], list[dict]]:
        """(the templates, the broken files)."""
        with self.lock:
            self._look()
            return ([self.row(t, used_by) for _, t in sorted(self.templates.items())],
                    [{"file": f, "why": why} for f, why in sorted(self.broken.items())])


HEDGE = re.compile(r"\b(wait|but|hmm|actually|however)\b", re.I)
LIST_ITEM = re.compile(r"\s*([-*+]|\d+[.)])\s")
SENTENCE = re.compile(r"(?<=[.!?])\s+")


class ThinkingSteer:
    """One reply's way through a template. `feed` takes each thinking token the model wrote, in order, and returns (text to
    write now, whether to close the thinking), ("", False) for nothing. The caller answers with `wrote()` once the text stands in the
    reply. `events` collects what happened, as the stream reports it.
    With a `choice` (thinking_pick.Choice) `template` holds the candidates and which one leads is not known yet: the thinking is only
    counted, and the engine holds where the shortest first phase could end. When the choice is there its template takes over in its first
    phase, or none does; a thinking that ends before that has none."""

    def __init__(self, template: "Template | tuple[Template, ...]", choice=None):
        self.choice, self.among, self.template = choice, template if choice is not None else (), None
        self.texts, self.budgets, self.spent = [], [], []
        self.i = self.used = self.total = self.waited = 0       # the phase, its tokens, all tokens, the phase's defers
        self.pending = choice is not None
        self.picked: dict | None = None                         # what the report says of the choice
        if choice is None:
            self._led_by(template)
        self.inserts = self.defers = self.selfs = self.answer = 0
        self.capped = self.done = False
        self.text, self.opened = "", 0                          # the thinking so far; where the last heading ends in it
        self.asked: tuple[str, bool] | None = None              # what feed() asked for and wrote() has not confirmed
        self.events: list[dict] = []

    def _event(self, kind: str, phase: int, text: str = "", used: int = 0, **more) -> None:
        self.events.append({"kind": kind, "phase": phase, "text": text, "at": self.total, "used": used, **more})

    def take(self) -> list[dict]:
        out, self.events = self.events, []
        return out

    def _led_by(self, template: Template) -> None:
        self.template = template
        self.texts = [t for t, _ in template.phases]
        self.budgets = [template.target_tokens * s for _, s in template.phases]
        self.spent = [self.total] + [0] * (len(self.texts) - 1)

    def start(self) -> None:
        """The thinking begins, in the model's own words: nothing is written."""
        if self.template is not None:
            self._event("start", 0)

    def look(self) -> None:
        """Take the choice over once it is there."""
        if self.pending and self.choice.settled.is_set():
            self._settle(self.choice.row())

    def _settle(self, picked: dict) -> None:
        self.pending, self.picked = False, {"from": [t.name for t in self.among], **picked}
        name = picked["name"]
        self._event("pick", 0, name=name, p=picked["p"], why=picked["why"])
        if (template := next((t for t in self.among if t.name == name), None)) is not None:
            self._led_by(template)
            self.start()

    def _why_wait(self) -> str:
        last = self.text.rstrip().rsplit("\n", 1)[-1]
        sentence = SENTENCE.split(last)[-1]
        return "question" if sentence.endswith("?") else "hedge" if HEDGE.search(sentence) else "list" if LIST_ITEM.match(last) else ""

    def token(self, piece: str, before: str, after: str) -> None:
        """One token the model wrote, with the parser's state before and after it."""
        self.look()
        if after not in INSIDE and not self.done:
            self.close()
        elif before == after == "reasoning":
            self.feed(piece)
        elif self.done:
            self.answer += 1

    def feed(self, piece: str) -> tuple[str, bool]:
        if self.done:
            return "", False
        self.text += piece
        self.used += 1
        self.total += 1
        t = self.template
        if t is None:
            return "", False
        self.spent[self.i] += 1
        at_break = self.text.endswith("\n\n") and self.text.count("```") % 2 == 0
        if self.total >= t.total_cap and (at_break or self.total >= t.total_cap + t.cap_grace):
            self.asked = (("" if self.text.endswith("\n\n") else "\n\n") + HANDOVER, True)
            return self.asked
        if self.i + 1 >= len(self.texts):
            return "", False
        following = self.texts[self.i + 1]
        begin = self.text.rfind("\n\n") + 2 if "\n\n" in self.text else 0
        if begin >= self.opened and self.text[begin:].lstrip().lower().startswith(following.lower()):
            used = self.used
            self._advance()
            self.selfs += 1
            self._event("self", self.i, used=used)
            return "", False
        if not at_break or self.used < self.budgets[self.i]:
            return "", False
        if self.waited < t.max_defers and (why := self._why_wait()):
            self.waited += 1
            self.defers += 1
            self._event("defer", self.i, used=self.used, why=why)
            return "", False
        self.asked = (following + "\n", False)
        return self.asked

    def wrote(self) -> None:
        """What feed() asked for stands in the reply."""
        (text, close), self.asked = self.asked, None
        used = self.used
        self.inserts += 1
        self.text += text
        if close:
            self.capped = True
            self._event("cap", self.i, text, used)
            return
        self._advance()
        self._event("insert", self.i, text, used)

    def unasked(self) -> None:
        """Something else ended the pass, or closes the thinking, at the token feed() asked at."""
        self.asked = None

    def _advance(self) -> None:
        self.i += 1
        self.used = self.waited = 0
        self.opened = len(self.text)

    def reopened(self) -> None:
        """The model's private call was answered and it thinks on in a new turn: the same phase, a new paragraph."""
        self.text, self.opened, self.asked = "", 0, None

    def heard(self, text: str) -> None:
        """The user's words stand in the thinking now (serve/steering.py), a paragraph of nobody's phase."""
        self.text += text
        self.opened = len(self.text)

    def close(self) -> None:
        """The thinking ended, whoever ended it."""
        if not self.done:
            self.look()
            if self.pending:
                self._settle({**self.choice.row(), "name": None, "why": "late"})
            self.done, self.asked = True, None
            if self.template is not None:
                self._event("done", self.i, used=self.used)

    def room(self) -> int | None:
        """The most tokens the thinking may still get before it is closed; None when it is over."""
        return None if self.done or self.template is None else max(1, self.template.total_cap + self.template.cap_grace - self.total)

    def hold(self) -> tuple[int, int] | None:
        """For the engine's `think_hold`: (from which of the next tokens on a paragraph's end matters, what the text so far leaves open:
        1 a code block, 2 a line break at its end); None when none matters any more."""
        self.look()
        if self.done or (self.template is None and not self.pending):
            return None
        if self.pending:
            after = math.ceil(min(t.target_tokens * t.phases[0][1] if len(t.phases) > 1 else t.total_cap for t in self.among)) - self.total
            return max(1, after), self._open()
        after = self.template.total_cap - self.total
        if self.i + 1 < len(self.texts):
            after = min(after, math.ceil(self.budgets[self.i] - self.used))
        return max(1, after), self._open()

    def _open(self) -> int:
        return self.text.count("```") % 2 | (2 if self.text.endswith("\n") else 0)

    def now(self) -> dict:
        """`report` of a reply under way, with `pending`: it is still being picked, and `phase`: the one the thinking is in, None before and after."""
        return {**self.report(), "pending": self.pending, "phase": None if self.done or self.template is None else self.i}

    def report(self) -> dict:
        """The reply's account, for its last chunk and the request log. `picked`: only when it was picked from a list."""
        return {"name": self.template.name if self.template is not None else None, **({"picked": self.picked} if self.picked else {}), "phases": [{"text": t, "budget": round(b), "tokens": n} for t, b, n in zip(self.texts, self.budgets, self.spent)],
                "inserts": self.inserts, "defers": self.defers, "self": self.selfs, "capped": self.capped,
                "thinking_tokens": self.total, "answer_tokens": self.answer}

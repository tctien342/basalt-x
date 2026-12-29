"""The owner's environment variables, API keys among them, one store for all: a tool, a skill and
the commands of the working folder each pick the ones they get by name, and get no other. They are kept in the file of the tools (serve/system_tools.py; mode 0600, not encrypted) and go to a run inside its script, over a pipe: the arguments of a
process are readable by everybody on the machine. A hidden value is taken out of what a run gives back (`Hider`), so that a model or a log does not get it by accident. That is
no wall: a command that means to can write a value differently, or send it away when it has a network. Stdlib only."""
from __future__ import annotations

import json
import re
from urllib.parse import quote, quote_plus

from serve.train.store import Invalid

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")
OWN = re.compile(r"PATH|HOME|PWD|USER|LOGNAME|SHELL|IFS|ENV|TMPDIR|BASH.*|LD_.*|PYTHON.*")        # what the run itself needs as it is
FOLDER = re.compile(r"(?:^|_)(?:DIR|DIRECTORY|FOLDER)$", re.I)
_PLACE = re.compile(r"/[^/\0\n][^\0\n]*")
_SYSTEM = re.compile(r"/(?:tmp|usr|etc|proc|sys|dev|bin|sbin|lib|lib64)(?:/|$)")
MOST, VALUE_MAX, ABOUT_MAX = 64, 16 << 10, 200
HIDDEN_MIN = 8                              # a shorter value would be cut out of ordinary words


def checked(spec: dict, was: dict | None) -> dict:
    """The entry that `spec` makes of `was`; what is not said stays. Invalid says what is wrong."""
    wrong = {k: "unknown field" for k in set(spec) - {"name", "value", "hidden", "about"}}
    now = {**({"hidden": True, "about": ""} if was is None else {k: was[k] for k in ("value", "hidden", "about")}), **{k: spec[k] for k in ("value", "hidden", "about") if k in spec}}
    name, value = spec.get("name"), now.get("value")
    if not isinstance(name, str) or not NAME.fullmatch(name):
        wrong["name"] = "letters, digits and _, at most 64, not a digit first"
    elif OWN.fullmatch(name):
        wrong["name"] = "the run sets this one itself"
    if not isinstance(now["hidden"], bool):
        wrong["hidden"] = "true or false"
    if not isinstance(value, str) or not value or "\0" in value or len(value.encode("utf-8", "replace")) > VALUE_MAX:
        wrong["value"] = f"a text of at most {VALUE_MAX >> 10} KiB"
    elif now["hidden"] is True and len(value.strip()) < HIDDEN_MIN:
        wrong["value"] = f"under {HIDDEN_MIN} characters it cannot be hidden: it would be cut out of ordinary words"
    if not isinstance(now["about"], str) or len(now["about"]) > ABOUT_MAX:
        wrong["about"] = f"at most {ABOUT_MAX} characters"
    if wrong:
        raise Invalid(wrong)
    return now


def in_jail(name: str, value: str) -> str:
    """The value as a run in the jail gets it: a variable that names a folder (IMAGE_DIR=/image) names one below /tmp there, as nothing else can be written.
    The system's own folders stay. The page says the same beside the field (Environment.tsx, `inSandbox`)."""
    if not FOLDER.search(name) or not _PLACE.fullmatch(value) or _SYSTEM.match(value):
        return value
    return "/tmp/" + value.strip("/")


def pick_error(names) -> str | None:
    """What is wrong with the variables that a tool or skill picks. One that is not there (any more) is none: a script says it better, and it may come back."""
    if not isinstance(names, list) or len(names) > MOST or len(set(map(str, names))) != len(names) or not all(isinstance(n, str) and NAME.fullmatch(n) and not OWN.fullmatch(n) for n in names):
        return "a list of names of variables, each once"
    return None


class Hider:
    """Puts "[NAME hidden]" in the place of every hidden value, also as an address or JSON writes it."""

    def __init__(self, entries: dict[str, dict]):
        self.names = {form: name for name, e in entries.items() if e["hidden"] for value in (e["value"], e["value"].strip())
                      for form in (value, quote(value, safe=""), quote(value), quote_plus(value), json.dumps(value)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1])}
        self.found = re.compile("|".join(map(re.escape, sorted(self.names, key=len, reverse=True)))) if self.names else None

    def __call__(self, said):
        """`said`, a text or JSON, without them."""
        if self.found is None:
            return said
        if isinstance(said, str):
            return self.found.sub(lambda m: f"[{self.names[m[0]]} hidden]", said)
        if isinstance(said, dict):
            return {self(k): self(v) for k, v in said.items()}
        return [self(v) for v in said] if isinstance(said, (list, tuple)) else said

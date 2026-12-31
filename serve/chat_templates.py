"""Chat templates of the owner's own (the console's Chat templates page), beside the model's original: by alias (`defaults.chat_template`) or by request (`chat_template`,
and on the console's own requests `chat_template_source`, an unsaved draft). Without one a prompt is made as ever.

`Library` keeps them, a file `<id>.json` each in the folder beside the config (`path_of`): {name, about, family, base_sha, rev, updated, source, versions: [{rev, at,
sha, note, source}]}, read again when it changes. A file that cannot be read keeps its last good state and is named in `broken`.

`Templates` is a service's side: whether a template fits this model and passes the checks (serve/template_check.py), and the renderer that stands in the place of
`Service.template` for one request (`made`). It renders in a process with limits (serve/template_box.py). Whatever goes wrong at a request, the original is rendered:
the log says it once, `problem` tells the page. After a render that took too long, or a process that died, the template rests for REST_S, so that not every reply waits for it."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from serve import frontend, template_box

ID = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
ORIGINAL = "original"
TAKEN = frozenset((ORIGINAL, "new", "check", "render", "words", "samples", "docs"))     # the routes' own words
NAME, ABOUT, NOTE, SOURCE = 80, 400, 200, 128 << 10         # characters
VERSIONS = 100                                              # kept of each, the newest
REST_S = 600.0
LIBRARY: "Library | None" = None                            # the server's (serve/server.py)


class Wrong(ValueError):
    """What is wrong with what was sent; `field` names it."""

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field


class Moved(ValueError):
    """Another version was saved meanwhile; `now` is it, None when the template is gone."""

    def __init__(self, now: "Template | None"):
        super().__init__("it was changed meanwhile" if now else "it was deleted meanwhile")
        self.now = now


def sha_of(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8", "surrogatepass")).hexdigest()


@dataclass(frozen=True)
class Template:
    id: str
    name: str
    about: str
    family: str
    base_sha: str
    rev: int
    updated: float
    source: str
    versions: tuple[dict, ...]          # with their sources, the oldest first; the last is this one
    sha: str


def _text(field: str, value, most: int, lines: bool = False) -> str:
    if value is None:
        return ""
    if not isinstance(value, str) or len(value) > most or not lines and len(value.splitlines()) > 1:
        raise Wrong(field, f"{'a text' if lines else 'one line'} of at most {most:,} characters")
    return value if lines else value.strip()


def _read(ident: str, doc) -> Template:
    """A file's template; ValueError."""
    if not isinstance(doc, dict):
        raise ValueError("not a JSON object")
    try:
        t = Template(ident, str(doc["name"]), str(doc.get("about") or ""), str(doc["family"]), str(doc["base_sha"]), int(doc["rev"]), float(doc["updated"]), doc["source"],
                     tuple({"rev": int(v["rev"]), "at": float(v["at"]), "sha": str(v["sha"]), "note": str(v.get("note") or ""), "source": str(v["source"])} for v in doc["versions"]), sha_of(doc["source"]))
    except (KeyError, TypeError, AttributeError) as e:
        raise ValueError(f"a field is missing or wrong: {e}") from None
    return t


def alias_value(value) -> None:
    """An alias's `defaults.chat_template`: an id; ValueError. Whether it is there and may be used is asked when it is set (`Templates.refusal`)."""
    if not isinstance(value, str) or not ID.fullmatch(value) or value in TAKEN - {"new"}:
        raise ValueError("chat_template: the id of a template of the Chat templates page; left out it is the original")


def path_of(config: str | None) -> str | None:
    """`<config>.chat-templates`; no config: nowhere, and none can be saved."""
    return str(Path(config).with_suffix("")) + ".chat-templates" if config else None


class Library:
    def __init__(self, folder: str | None):
        self.folder, self.lock = Path(folder) if folder else None, threading.RLock()
        self.templates: dict[str, Template] = {}
        self.broken: dict[str, str] = {}
        self.seen: dict[str, tuple] = {}            # file name -> (mtime, size, inode) when it was read

    def _look(self) -> None:
        """Read what changed in the folder; lock held."""
        if self.folder is None:
            return
        try:
            now = {e.name: (s.st_mtime_ns, s.st_size, s.st_ino) for e in os.scandir(self.folder) if e.name.endswith(".json") and not e.name.startswith(".") and (s := e.stat())}
        except FileNotFoundError:
            now = {}
        except OSError as e:
            print(f"[server] warning: chat templates: {e}", flush=True)
            return
        for gone in set(self.seen) - set(now):
            del self.seen[gone]
            self.broken.pop(gone[:-5], None)
            self.templates.pop(gone[:-5], None)
        for file, stamp in now.items():
            if self.seen.get(file) == stamp:
                continue
            self.seen[file], ident = stamp, file[:-5]
            try:
                if not ID.fullmatch(ident) or ident in TAKEN:
                    raise ValueError("no name for a template")
                self.templates[ident] = _read(ident, json.loads((self.folder / file).read_text(encoding="utf-8")))
                self.broken.pop(ident, None)
            except (OSError, ValueError) as e:
                self.broken[ident] = str(e)[:300]
                print(f"[server] warning: chat template {file}: {str(e)[:200]}; {'its last good version stays' if ident in self.templates else 'it is left out'}", flush=True)

    def get(self, ident) -> Template | None:
        with self.lock:
            self._look()
            return self.templates.get(ident)

    def all(self) -> tuple[list[Template], dict[str, str]]:
        with self.lock:
            self._look()
            return [t for _, t in sorted(self.templates.items())], dict(sorted(self.broken.items()))

    def save(self, ident: str, doc: dict, family: str, base_sha: str) -> Template:
        """A new version, the first or the one after `doc["rev"]`; Wrong, Moved."""
        if not isinstance(ident, str) or not ID.fullmatch(ident):
            raise Wrong("id", "1 to 40 of a-z, 0-9 and -, not - first")
        if ident in TAKEN:
            raise Wrong("id", f"{ident} is taken, choose another")
        if unknown := sorted(set(doc) - {"name", "about", "source", "note", "rev"}):
            raise Wrong(unknown[0], "no such field")
        name, about, note = _text("name", doc.get("name"), NAME) or ident, _text("about", doc.get("about"), ABOUT), _text("note", doc.get("note"), NOTE)
        source, rev = doc.get("source"), doc.get("rev")
        if not isinstance(source, str) or not source.strip():
            raise Wrong("source", "the text of the template")
        _text("source", source, SOURCE, lines=True)
        if rev is not None and type(rev) is not int:
            raise Wrong("rev", "the number of the version that was read, null for a new template")
        if self.folder is None:
            raise Wrong("id", "this server has no config file, so it has no folder for templates")
        with self.lock:
            now = self.get(ident)
            if rev != (now.rev if now else None):
                raise Moved(now)
            at, sha = time.time(), sha_of(source)
            versions = [*(now.versions if now else ()), {"rev": (rev or 0) + 1, "at": at, "sha": sha, "note": note, "source": source}][-VERSIONS:]
            row = {"name": name, "about": about, "family": family, "base_sha": base_sha, "rev": (rev or 0) + 1, "updated": at, "source": source, "versions": versions}
            self.folder.mkdir(parents=True, exist_ok=True)
            new = self.folder / f".{ident}.{os.getpid()}.new"
            new.write_text(json.dumps(row, indent=1) + "\n", encoding="utf-8")
            os.replace(new, self.folder / f"{ident}.json")
            self._look()
            return self.templates[ident]

    def delete(self, ident: str) -> bool:
        """False: there is none."""
        with self.lock:
            self._look()
            if self.folder is None or not (self.folder / f"{ident}.json").exists():
                return False
            (self.folder / f"{ident}.json").unlink()
            self._look()
            return True


def tools_place(dialect, template) -> str:
    """What this template writes right before the line of its first tool, when the tools begin the system turn and each ends its line: the server's own part of a prompt
    goes before it (Dialect.own_part_before is that text of the original). "": there is no such place."""
    if not dialect.own_part_before:
        return ""
    talk, names = [{"role": "user", "content": "hi"}], ("first-tool-to-look-for", "other-tool-to-look-for")
    tools = [{"name": n, "description": "", "parameters": {"type": "object", "properties": {}}} for n in names]
    opens, off = dialect.system_turn.split("{}")[0], dialect.template_kwargs({"enable_thinking": False})
    one, two, full = template.render(talk, tools=tools[:1], **off), template.render(talk, tools=tools, **off), template.render(talk, tools=tools[:1])
    if not one.startswith(opens) or names[0] not in one:
        return ""
    at = one.find(names[0])
    begin, end = one.rfind("\n", 0, at) + 1, one.find("\n", at) + 1
    place = one[len(opens):begin]
    if len(place.strip()) < 4 or not end or one[:end] != two[:end] or two.find(names[1]) < end:
        return ""
    return place if full.find(place) == full.find(names[0]) - (at - begin) - len(place) else ""


def keeps_thinking(template, **settings) -> bool:
    """Whether the thinking of an older reply stands in a prompt."""
    return "old-thinking-to-look-for" in template.render([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "reasoning_content": "old-thinking-to-look-for"},
                                                          {"role": "user", "content": "c"}], **settings)


class Templates:
    """`ident` of a renderer made here: the template's, "" for a draft. `strict`: a fault is the client's to know, nothing else is rendered."""

    def __init__(self, svc):
        self.svc, self.lock = svc, threading.RLock()
        self.replies, self.studio = template_box.Box(), template_box.Box()       # a draft that hangs holds up no reply
        self.kept: dict[tuple, dict] = {}                       # (original, sha) -> what the checks said
        self.renderers: dict[tuple, object] = {}                # the same key -> the renderer of a template in use
        self.faults: dict[str, tuple[str, str, float]] = {}     # id -> (sha, what went wrong at a request, until when it rests)
        self.said: set[tuple] = set()
        self.looking: set[tuple] = set()                        # what `look_over` has in work

    # ---- the model ----

    @property
    def family(self) -> str:
        return self.svc.dialect.name

    def supported(self) -> bool:
        """Whether this model's prompts are made by a Jinja template; some have an encoder in Python."""
        return isinstance(self.svc.template, frontend.ChatTemplate) and not hasattr(self.svc.template, "render_spans")

    def original_sha(self) -> str:
        return sha_of(self.svc.template.source)

    def made(self, source: str, box=None, trace: bool = False, ident: str = "", strict: bool = True):
        """The model's own renderer around another source."""
        out = copy.copy(self.svc.template)
        sha = sha_of(source)
        out.source, out.template = source, template_box.Remote(sha, source, box or self.studio, trace)
        out.ident, out.sha, out.strict, out.own_before, out.keeps = ident, sha, strict, None, None
        return out

    def own_before(self, template) -> str:
        """Dialect.own_part_before as `template` writes it."""
        if template is self.svc.template:
            return self.svc.dialect.own_part_before
        if template.own_before is None:
            try:
                template.own_before = tools_place(self.svc.dialect, template)
            except ValueError:                              # what is wrong with it shows where it renders the prompt
                template.own_before = ""
        return template.own_before

    def keeps_thinking(self, template) -> bool:
        """Whether it writes the thinking of older replies, in which the server's own calls stand (serve/private_calls.py)."""
        if template is self.svc.template:
            return True
        if template.keeps is None:
            try:
                template.keeps = keeps_thinking(template)
            except ValueError:
                template.keeps = True
        return template.keeps

    # ---- the checks ----

    def look(self, source: str) -> dict:
        """What the checks say of a source (template_check.check), once for each."""
        from serve import template_check
        key = (self.original_sha(), sha_of(source))
        if (got := self.kept.get(key)) is None:
            got = template_check.check(self, source)
            if not any(c["id"] == "limits" and c["level"] == "stop" for c in got["checks"]):      # what a busy machine may have caused is asked again
                with self.lock:
                    self.kept[key] = got
                    while len(self.kept) > 64:
                        self.kept.pop(next(iter(self.kept)))
        return got

    def status(self, t: Template) -> str:
        got = self.kept.get((self.original_sha(), t.sha)) if self.fits(t) else None
        return "unchecked" if got is None else max(("ok", *(c["level"] for c in got["checks"])), key=("ok", "warn", "stop").index)

    def look_over(self, idents=None) -> threading.Thread | None:
        """Checks beside the requests what was not checked since the start: all templates or those named."""
        original = self.original_sha() if self.supported() else ""
        with self.lock:
            todo = [t for t in (LIBRARY.all()[0] if LIBRARY is not None and original else ()) if (idents is None or t.id in idents) and self.fits(t) and self.status(t) == "unchecked"
                    and (original, t.sha) not in self.looking]
            self.looking |= {(original, t.sha) for t in todo}

        def work():
            for t in todo:
                try:
                    self.look(t.source)
                except Exception as exc:                    # noqa: BLE001 - it stays unchecked
                    print(f"[server] warning: chat template {t.id} is not checked: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
                finally:
                    self.looking.discard((original, t.sha))
        if not todo:
            return None
        thread = threading.Thread(target=work, name="chat-templates", daemon=True)
        thread.start()
        return thread

    def fits(self, t: Template) -> bool:
        return self.supported() and t.family == self.family

    # ---- its use ----

    def _why_not(self, ident: str) -> str | None:
        t = LIBRARY.get(ident) if LIBRARY is not None else None
        if t is None:
            return f"there is no template {ident!r}" + (f", its file cannot be read: {why}" if LIBRARY is not None and (why := LIBRARY.broken.get(ident)) else "")
        if not self.fits(t):
            return f"{t.name} was made for another family of models ({t.family}), this one is {self.family}"
        got = self.kept.get((self.original_sha(), t.sha))
        if got is not None and (stops := [c["title"] for c in got["checks"] if c["level"] == "stop"]):
            return f"{t.name} does not pass the checks: {'; '.join(stops)}"
        return None

    def refusal(self, ident: str) -> str | None:
        """Why an alias or a request cannot have this template, checked now when it was not; None: it can."""
        t = LIBRARY.get(ident) if LIBRARY is not None else None
        if t is not None and self.fits(t) and self.status(t) == "unchecked":
            self.look(t.source)
        return self._why_not(ident)

    def problem(self, ident: str | None) -> str | None:
        """What an alias's row says: why the original is rendered in the place of this one."""
        if not ident or ident == ORIGINAL:
            return None
        if why := self._why_not(ident):
            return why
        fault = self.faults.get(ident)
        return fault[1] if fault and (t := LIBRARY.get(ident)) and t.sha == fault[0] else None

    def of(self, ident: str):
        """The renderer of a template, None where the original stands in; the log says once why."""
        why = self._why_not(ident)
        if why is None:
            t = LIBRARY.get(ident)
            if self.status(t) == "unchecked":               # as after a start: until it is known the owner's choice counts
                self.look_over((ident,))
            fault = self.faults.get(ident)
            if fault and fault[0] == t.sha and time.monotonic() < fault[2]:
                return None
            key = (self.original_sha(), t.sha)
            with self.lock:
                if (got := self.renderers.get(key)) is None or got.ident != ident:
                    got = self.renderers[key] = self.made(t.source, self.replies, ident=ident, strict=False)
                    while len(self.renderers) > 32:
                        self.renderers.pop(next(iter(self.renderers)))
            return got
        self._say(ident, why)
        return None

    def _say(self, ident: str, why: str) -> None:
        if (ident, why) not in self.said:
            if len(self.said) > 500:
                self.said.clear()
            self.said.add((ident, why))
            print(f"[server] warning: chat template {ident}: the original is used instead: {why}", flush=True)

    def failed(self, template, exc: Exception) -> None:
        """A prompt could not be made with it, and the original stood in."""
        kind, line = getattr(exc, "kind", "error"), getattr(exc, "line", None)
        rests = kind in ("slow", "gone")
        why = f"at a request it failed{f' in line {line}' if line else ''}: {str(exc)[:200]}"
        self.faults[template.ident] = (template.sha, why, time.monotonic() + REST_S if rests else 0.0)
        self._say(template.ident, why)


def used_by(svc) -> dict[str, list[str]]:
    """{template: the aliases that have it}."""
    library = getattr(svc, "lora_library", None)
    said = {n: a.get("defaults") or {} for n, a in library.registry()["aliases"].items()} if library is not None \
        else {n: dict(v.defaults) for n, v in svc.variants().items() if not n.endswith(":looped")}
    out: dict[str, list[str]] = {}
    for alias, defaults in said.items():
        if ident := defaults.get("chat_template"):
            out.setdefault(ident, []).append(alias)
    return out

"""The working folder of a conversation as the model uses it (`internal_bash`, `internal_read`, `internal_write`, `internal_edit`, `internal_send_file`): a small harness
around the /tmp that serve/scratch.py keeps. Commands run in the jail (serve/skill_run.py); files are read and written by the server itself, which walks from the folder
down and follows no link, because what lies in it was made by whatever ran in the jail.

A file for the user goes into the answer itself (`send`), and comes back with the conversation; the model then reads one line in its place (`seen`)."""
from __future__ import annotations

import base64
import codecs
import contextlib
import difflib
import hashlib
import io
import os
import re
import secrets
import stat

from serve.uploads import AFTER

BASH, READ, WRITE, EDIT, SEND = NAMES = ("internal_bash", "internal_read", "internal_write", "internal_edit", "internal_send_file")
SWITCH, SWITCH_NET = "workspace", "workspace_net"
CALL_TOKENS = 16384                         # of one call: a file is written in it
BASH_S, BASH_MOST_S = 120, 600
ELSEWHERE = "The user's own files are on another machine: only the client's tools reach them, no internal_ tool does"
_USERS = re.compile(r"(?:/home|/Users|/root|/mnt|/workspaces?)/|\b[A-Za-z]:\\")
READ_BYTES, EDIT_BYTES, PICTURE_BYTES, LISTED = 32 << 10, 2 << 20, 40 << 20, 200
SIDE, PIXELS = 1536, 100_000_000            # a picture is shown with at most this many pixels on its longer side; a larger one than PIXELS is not opened
FIELDS = {BASH: ({"command"}, {"timeout_s"}), READ: ({"path"}, {"offset"}), WRITE: ({"path", "text"}, set()), EDIT: ({"path", "old", "new"}, set()), SEND: ({"path"}, set())}
NEAR_LINES, NEAR_CHARS = 20_000, 1500        # of a file that is searched for the place an edit meant, and shown of it
SHOWN_BYTES, SHOWN_PICTURE = 256 << 10, 20 << 20        # of a text and of a picture in an answer; both go out as they are
SEND_S = 600                                 # for a large file on its way to the storage
_SHELLS = frozenset(("bash", "shell", "shell_command", "exec_command", "local_shell", "unified_exec"))
_THERE = "it is in your working folder"
_LANGUAGES = {"htm": "html", "md": "markdown", "js": "javascript", "mjs": "javascript", "ts": "typescript", "py": "python", "sh": "bash", "yml": "yaml", "txt": "text", "rs": "rust", "kt": "kotlin", "cs": "csharp", "h": "c", "hpp": "cpp", "cc": "cpp", "mmd": "mermaid"}
_AS_NAMED = frozenset("html svg css scss json jsonl yaml toml xml sql csv jsx tsx vue svelte php go java c cpp cuda lua r swift dart ini diff patch tex mermaid chart".split())
_NO_LINK = os.O_NOFOLLOW | os.O_CLOEXEC
_MAGIC = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"), (b"GIF8", "image/gif"))


def checked(tool: str, args: dict) -> dict:
    """The call's fields; ValueError says what is wrong with them."""
    if set(args) == {"args"} and isinstance(args["args"], dict):
        args = args["args"]
    need, may = FIELDS[tool]
    if set(args) - need - may or need - set(args):
        raise ValueError(f"{tool} takes {', '.join(sorted(need))}" + (f" and, if you like, {', '.join(may)}" if may else ""))
    for k in need:
        if not isinstance(args[k], str) or not args[k].strip() and k not in ("text", "new"):
            raise ValueError(f"{k} must be a text")
    for k, least, most in (("timeout_s", 1, BASH_MOST_S), ("offset", 0, 1 << 50)):
        if k in args and (type(args[k]) is not int or not least <= args[k] <= most):
            raise ValueError(f"{k}: a whole number from {least} to {most}")
    return args


def kind_of(head: bytes) -> str | None:
    """The type of a picture that a browser and the model take, by its first bytes."""
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return next((kind for magic, kind in _MAGIC if head.startswith(magic)), None)


def _parts(path: str) -> list[str]:
    if "\x00" in path:
        raise ValueError("path: not a path")
    path = path.strip()
    if path.startswith("/"):
        if path != "/tmp" and not path.startswith("/tmp/"):
            raise ValueError("path: only what lies in /tmp on the server. " + ELSEWHERE)
        path = path[4:]
    parts = [p for p in path.split("/") if p not in ("", ".")]
    if ".." in parts:
        raise ValueError("path: without ..")
    return parts


@contextlib.contextmanager
def _folder(root: str, parts: list[str], make: bool = False):
    """The folder under `root` as a descriptor. `make`: what is missing on the way is made, with the owner of `root`."""
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | _NO_LINK)
    try:
        owner = os.fstat(fd)
        for name in parts:
            made = False
            if make:
                try:
                    os.mkdir(name, 0o700, dir_fd=fd)
                    made = True
                except FileExistsError:
                    pass
            below = os.open(name, os.O_RDONLY | os.O_DIRECTORY | _NO_LINK, dir_fd=fd)
            os.close(fd)
            fd = below
            if made and os.geteuid() == 0:
                os.fchown(fd, owner.st_uid, owner.st_gid)
        yield fd
    finally:
        os.close(fd)


@contextlib.contextmanager
def _said(path: str):
    """What the system says of a path, in words for the model."""
    try:
        yield
    except FileNotFoundError:
        raise ValueError(f"there is no {path}") from None
    except NotADirectoryError:
        raise ValueError(f"{path}: a folder on the way is a file or a link") from None
    except IsADirectoryError:
        raise ValueError(f"{path} is a folder") from None
    except OSError as exc:
        raise ValueError(f"{path}: " + ("it is a link; name the file itself" if exc.errno == 40 else exc.strerror or "it cannot be opened")) from None


@contextlib.contextmanager
def opened(root: str, path: str):
    """A regular file of the folder, for reading."""
    with _said(path):
        parts = _parts(path)
        if not parts:
            raise IsADirectoryError
        with _folder(root, parts[:-1]) as folder:
            file = os.fdopen(os.open(parts[-1], os.O_RDONLY | os.O_NONBLOCK | _NO_LINK, dir_fd=folder), "rb")
    with file:
        mode = os.fstat(file.fileno()).st_mode
        if not stat.S_ISREG(mode):
            raise ValueError(f"{path} is " + ("a folder" if stat.S_ISDIR(mode) else "no regular file"))
        yield file


def _listed(root: str, path: str) -> dict | None:
    """The entries of a folder; None: it is none."""
    parts = _parts(path)
    try:
        with _said(path), _folder(root, parts[:-1]) as above:
            if parts and not stat.S_ISDIR(os.stat(parts[-1], dir_fd=above, follow_symlinks=False).st_mode):
                return None
        with _said(path), _folder(root, parts) as fd, os.scandir(fd) as found:
            rows = sorted((e for e in found), key=lambda e: e.name)
            shown = [e for e in rows if not e.name.startswith(".")]
            entries = [f"{e.name}/" if e.is_dir(follow_symlinks=False) else f"{e.name} -> a link" if e.is_symlink() else f"{e.name} ({e.stat(follow_symlinks=False).st_size:,} bytes)" for e in shown[:LISTED]]
    except FileNotFoundError:
        raise ValueError(f"there is no {path}") from None
    return {"folder": "/".join(["/tmp", *parts]), "entries": entries, **({"not_shown": len(rows) - len(entries)} if len(rows) > len(entries) else {}),
            "summary": f"{path}: {len(rows)} entries"}


def _picture(file, path: str) -> dict:
    from PIL import Image
    data = file.read(PICTURE_BYTES + 1)
    if len(data) > PICTURE_BYTES:
        raise ValueError(f"{path} is larger than {PICTURE_BYTES >> 20} MiB: make it smaller first")
    try:
        with Image.open(io.BytesIO(data)) as im:
            size = im.size
            if size[0] * size[1] > PIXELS:
                raise ValueError
            whole = im.convert("RGB")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        raise ValueError(f"{path} could not be read as a picture") from None
    whole.thumbnail((SIDE, SIDE), Image.Resampling.LANCZOS)
    if min(whole.size) < 32:
        whole = whole.resize((max(32, whole.width), max(32, whole.height)))
    out = io.BytesIO()
    whole.save(out, format="PNG", compress_level=1)
    return {"path": path, "size": list(size), "bytes": len(data), "note": "the picture follows", "images": [out.getvalue()], "summary": f"{path}: a picture, {size[0]} x {size[1]}"}


def read(root: str, path: str, offset: int = 0, sees: bool = True) -> dict:
    if (folder := _listed(root, path)) is not None:
        return folder
    with opened(root, path) as f:
        if kind_of(f.read(16)):
            if not sees:
                raise ValueError(f"{path} is a picture, and you cannot see pictures")
            f.seek(0)
            return _picture(f, path)
        total = os.fstat(f.fileno()).st_size
        f.seek(min(offset, total))
        data = f.read(READ_BYTES)
    if b"\x00" in data:
        raise ValueError(f"{path} is no text ({total:,} bytes): look into it with {BASH}")
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    text = decoder.decode(data)
    end = min(offset, total) + len(data) - len(decoder.getstate()[0])
    if end + 4 > total and len(data) < READ_BYTES:
        text, end = text + decoder.decode(b"", True), total
    return {"path": path, "bytes": total, "text": text, **({"next_offset": end} if end < total else {}), "summary": f"{path}: {total:,} bytes" + (f", read to {end:,}" if end < total or offset else "")}


def write(root: str, path: str, text: str | bytes, mode: int | None = None) -> dict:
    try:
        data = text if isinstance(text, bytes) else text.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("text: not a text that can be saved") from None
    parts = _parts(path)
    if not parts:
        raise ValueError("path: name a file")
    with _said(path), _folder(root, parts[:-1], make=True) as folder:
        new = f".{secrets.token_hex(8)}.new"
        fd = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL | _NO_LINK, 0o600, dir_fd=folder)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
                if os.geteuid() == 0:
                    owner = os.stat(root)
                    os.fchown(f.fileno(), owner.st_uid, owner.st_gid)
                os.fchmod(f.fileno(), mode if mode is not None else 0o700 if data.startswith(b"#!") else 0o600)
            os.rename(new, parts[-1], src_dir_fd=folder, dst_dir_fd=folder)
        except OSError:
            os.unlink(new, dir_fd=folder)
            raise
    return {"path": path, "bytes": len(data), "summary": f"{path}: {len(data):,} bytes written"}


def _places(text: str, old: str) -> dict:
    """The lines that `old` begins on."""
    lines, at = [], -1
    while len(lines) < 10 and (at := text.find(old, at + 1)) >= 0:
        lines.append(text.count("\n", 0, at) + 1)
    return {"lines": lines, "note": "take in more of the text around the one you mean"}


def _near(text: str, old: str) -> dict:
    """The place in the file that is most like `old`, found by the longest line of it; empty: none is."""
    want, have = old.strip("\n").split("\n"), text.split("\n")
    if len(have) > NEAR_LINES:
        return {}
    k = max(range(len(want)), key=lambda i: len(want[i].strip()))
    found = difflib.get_close_matches(want[k].strip(), dict.fromkeys(x.strip() for x in have), 1)
    if not found:
        return {}
    rows = [max(0, i - k) for i, x in enumerate(have) if x.strip() == found[0]]
    alike = lambda at: sum(a.strip() == b.strip() for a, b in zip(want, have[at:]))
    at = max(rows, key=alike)
    there = "\n".join(have[at:at + len(want)])
    return {"line": at + 1, "there": there[:NEAR_CHARS], "note": "this is the nearest place, as the file has it" + (", its beginning" if len(there) > NEAR_CHARS else "")}


def edit(root: str, path: str, old: str, new: str) -> dict:
    with opened(root, path) as f:
        data, mode = f.read(EDIT_BYTES + 1), stat.S_IMODE(os.fstat(f.fileno()).st_mode) & 0o777
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = None
    if text is None or len(data) > EDIT_BYTES:
        raise ValueError(f"{path} is no text of at most {EDIT_BYTES >> 20} MiB: change it with {BASH}")
    if (n := text.count(old)) != 1:
        return {"error": f"old stands {n} times in {path}: it must be there exactly once", **(_places(text, old) if n else _near(text, old))}
    return {**write(root, path, text.replace(old, new), mode), "summary": f"{path}: changed"}


def _language(name: str) -> str:
    end = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    return _LANGUAGES.get(end, end if end in _AS_NAMED else "text")


class Given:
    """Which texts of files `send` put into answers: kept on the disk (magic_call.Runs), so that `seen` knows them after a restart too."""

    def __init__(self, runs):
        self.runs = runs

    def __contains__(self, key: bytes) -> bool:
        return self.runs.get(f"given-{key.hex()}") is not None

    def __setitem__(self, key: bytes, _) -> None:
        self.runs.put({"id": f"given-{key.hex()}"})


def _text_key(path: str, body: str) -> bytes:
    return hashlib.sha256(f"{path}\0{''.join(body.split())}".encode("utf-8", "replace")).digest()


def astray(command: str, said: str) -> bool:
    """Whether a command looked in vain for a path that is likely one of the user's machine."""
    return "No such file or directory" in said and bool(_USERS.search(command))


def in_terminal(tools) -> bool:
    """Whether the client is an agent that works on its user's machine in a terminal (pi, Claude Code, Codex, opencode), by the tools it brings. A guess: a program that is not known by it still gets nothing it cannot take, see `send`."""
    return any(str(t.get("name")).lower() in _SHELLS for t in tools or [] if isinstance(t, dict))


def send(root: str, path: str, given: dict, hide=str, store=None, terminal: bool = False, agent: bool = False, page: bool = False) -> tuple[dict, str]:
    """(what the model is told, what the client gets at the end of the answer): a picture as such, a text whole in a block of code, which chat programs show and
    preview. The server writes it, so the user has the file as it is, nobody needs to reach this server for it, and the model does not write it a second time. Anything else, and
    everything for an agent in a `terminal`, is a link to it in `store` (serve/file_store.py), when there is one.
    `agent`: the client brings tools of its own, whatever their names. Nothing tells a chat program with tools from an agent that prints its answers, so with a store its picture is
    a Markdown picture by a link: the one shows it, the other prints a line and no megabytes of base64.
    `page`: the client is the console's chat, which shows a picture of `store` by its link; it stands in the answer that way when the link never ends, and as itself when it cannot be stored. A link to another file has its whole path there, for `seen` and for "Ask for a fix".
    `given`: notes what went out, for `seen`; `hide`: takes the owner's keys out of a text (serve/tool_env.py)."""
    full = "/tmp/" + "/".join(_parts(path))
    name = full.rsplit("/", 1)[-1]
    with opened(root, path) as f:
        size = os.fstat(f.fileno()).st_size
        data = f.read(SHOWN_PICTURE + 1)
        kind, body = kind_of(data), ""
        if not kind and size <= SHOWN_BYTES and b"\0" not in data:
            with contextlib.suppress(UnicodeDecodeError):
                body = hide(data.decode("utf-8").replace("\r\n", "\n").rstrip("\n"))
        fits = size <= SHOWN_PICTURE and not terminal and (page or not (agent and store is not None)) if kind else bool(body.strip()) and not {"`", "\n"} & set(full)
        if store is not None and size and (terminal or not fits):
            f.seek(0)
            raw = (body + "\n").encode("utf-8", "replace") if body else None
            link, days = store.put(name, io.BytesIO(raw) if raw else f, len(raw) if raw else size)
            row = {"given": full, "shown": "a link to it", "summary": f"{full} for the user, as a link"}
            note = "the server puts the link at the end of your answer: do not write it out again"
            if terminal or agent:
                row["link"], note = link, f"{note}. To put the file on the user's machine, when you have tools that work there, load the link with them, in quotes, as it is"
            label = full if page and not terminal and not re.search(r"[^\w./ -]", full) else re.sub(r"[^\w. -]", "_", name)
            return {**row, "note": note}, f"{'!' if kind and not terminal else '📎 '}[{label}]({link}) ({_size(size)}, {f'the link works for {days} day' + 's' * (days > 1) if days else 'the link does not end'})"
    if kind and terminal:
        raise ValueError(f"{path}: the user works in a terminal, which shows no picture, and no file storage is set up (Engine, Settings): tell the user what it shows")
    if not fits:
        what = f"a picture of at most {SHOWN_PICTURE >> 20} MiB" if kind else f"only a picture or a text of at most {SHOWN_BYTES >> 10} KiB"
        raise ValueError(f"{path}: {what} can be given, as no file storage is set up (Engine, Settings)" + ("" if body else "; tell the user what is in it, or make a text or a picture of it"))
    if kind:
        at = f"data:{kind};base64,"
        if page and store is not None and store.lasting():
            try:
                at = store.put(name, io.BytesIO(data), size)[0] + _sides(data)
            except ValueError as exc:
                print(f"[server] warning: a picture stays in the answer itself: {exc}", flush=True)
        shown, text = "the picture", f"![{re.sub(r'[^\w./ -]', '_', full)}]({at if at[0] == 'h' else at + base64.b64encode(data).decode()})"
    else:
        ticks = "`" * max(3, 1 + max(map(len, re.findall("`+", body)), default=0))
        shown, text = "its text", f"📄 `{full}`\n\n{ticks}{_language(name)}\n{body}\n{ticks}"
        given[_text_key(full, body)] = None
    note = "the server puts it at the end of your answer: do not write it out again"
    return {"given": full, "shown": shown, "note": note + (". To have it in the user's own folder, write it there with your own tools" if terminal else ""), "summary": f"{full} for the user"}, text


def _sides(data: bytes) -> str:
    """Width and height behind a link, so that the page keeps the room: "#800x600"."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as im:
            return f"#{im.width}x{im.height}"
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return ""


def _size(n: int) -> str:
    return f"{n / (1 << 20):.1f} MB" if n >= 1 << 20 else f"{max(1, round(n / 1024))} KB"


_BLOCK = re.compile(r"^📄 `(/tmp/[^`\n]+)`[ \t]*\n\s*^(`{3,})[^`\n]*\n(.*?)\n\2[ \t]*$", re.M | re.S)
_LINK = re.compile(r"(?:📎 |!)\[([^\]\n]+)\]\((https?://[^)\s#]+(?:[?&]X-Amz-Signature=[0-9a-f]{64}|/\d{8}/[0-9a-f]{32}/[A-Za-z0-9._-]+))(?:#\d+x\d+)?\)(?: \([^)\n]*\))?")
_DATA_PICTURE = re.compile(r"!\[([^\]\n]*)\]\(data:image/[a-z+]+;base64,([A-Za-z0-9+/=]{64,})\)")


_GONE = "\0"
# what stood in the place of a file in the prompts until 2026-12-29, and what the model then wrote into its answers itself
_COPIED = re.compile(rf"\[(?:the picture [^\]\n]+ was shown to the user here; {_THERE}|the whole file [^\]\n]+ was shown to the user here; {_THERE}|the file [^\]\n]+ was given to the user here, as a link)\]")


def seen(messages: list, given: dict, store=None) -> tuple[list, dict]:
    """(the messages as the model reads them, the files that stood in them): a file that `send` put into an answer is taken out of it, so that the answer has the model's own
    words alone, and the server says behind it what the user was shown (uploads.AFTER). A text that is not the one that was given, because the user changed it, stays. A
    picture written into a text says nothing to a model: in a user's message one line stands for it. A file is its bytes, or what reads them from `store` (serve/file_store.py)."""
    files: dict = {}

    def text(value, role, shown):
        mine = role == "assistant"

        def picture(m):
            path = m[1] if m[1].startswith("/tmp/") else ""
            if path:
                try:
                    files[path] = base64.b64decode(m[2])
                except ValueError:
                    path = ""
            if mine:
                shown.append(path or f"a picture{': ' + m[1] if m[1] else ''}")
                return _GONE
            return f"[a picture was shown here{': ' + m[1] if m[1] else ''}]"

        def block(m):
            if _text_key(m[1], m[3]) not in given:
                return m[0]
            files[m[1]] = (m[3] + "\n").encode("utf-8", "replace")
            shown.append(m[1])
            return _GONE

        def link(m):
            read = store.reader(m[2], SHOWN_PICTURE) if store is not None and m[1].startswith("/tmp/") else None
            if read is not None:
                files[m[1]] = read
            shown.append(m[1] if read is not None else f"{m[1]} (as a link)")
            return _GONE

        was = value
        if "](data:image/" in value:
            value = _DATA_PICTURE.sub(picture, value)
        if not mine:
            return value
        if "](http" in value:
            value = _LINK.sub(link, value)
        if "📄" in value:
            value = _BLOCK.sub(block, value)
        if " to the user here" in value:
            value = _COPIED.sub(_GONE, value)
        if value == was:
            return was
        return re.sub(rf"\s*{_GONE}\s*", "\n\n", re.sub(rf"\A(?:\s*{_GONE})+\s*|(?:\s*{_GONE})+\s*\Z", "", re.sub(rf"{_GONE}(?:\s*{_GONE})+", _GONE, value)))

    def message(m):
        if not isinstance(m, dict):
            return m
        content, shown = m.get("content"), []
        if isinstance(content, str):
            new = text(content, m.get("role"), shown)
        elif isinstance(content, list):
            new = [{**p, "text": text(p["text"], m.get("role"), shown)} if isinstance(p, dict) and isinstance(p.get("text"), str) else p for p in content]
        else:
            return m
        said = f"[The user was shown, below your last answer: {', '.join(dict.fromkeys(shown))}." + (" What is in /tmp is still there.]" if any(s.startswith("/tmp/") for s in shown) else "]") if shown else ""
        return m if new == content else {**m, "content": new, **({AFTER: [*m.get(AFTER, ()), said]} if said else {})}
    return [message(m) for m in messages], files


def bring_back(root: str, files: dict) -> None:
    """Puts files that an earlier answer showed or the user attached into the folder where they are missing: new, or it was cleared since."""
    for path, data in files.items():
        try:
            with opened(root, path):
                continue
        except ValueError:
            pass
        try:
            write(root, path, data() if callable(data) else data)
        except ValueError as exc:
            print(f"[server] working folder: a file was not put back: {exc}", flush=True)

"""The files a user attached to a message, for the working folder of the conversation: /tmp/upload. A picture or document goes into the prompt as pixels or text; a command that
needs the file itself finds it there. `keep` holds on to the parts where a request's messages are read (they are text afterwards), `named` gives each its path, the same in
every request of the conversation, and tells it behind the message. A file that says `"in_prompt": false` and has a path in /tmp for its name is for the folder alone (`aside`): its text
stands in the conversation already, and the message itself says what the file is. The bytes are written when something runs there (serve/scratch.py, workspace.bring_back)."""
from __future__ import annotations

import base64
import binascii
import mimetypes
import re
import unicodedata
import urllib.parse

KEY = "_uploads"
AFTER = "_after"                             # of a message: what the server says behind it (serve/service_prompt.py, `_server_turns`)
FOLDER = "/tmp/upload"
NAME_MAX = 100
_EXT = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp", "image/gif": ".gif", "application/pdf": ".pdf", "text/plain": ".txt", "text/markdown": ".md"}
_DATA = re.compile(r"data:([^;,]*)((?:;[^,;]*)*),", re.I)


def aside(part) -> bool:
    """Whether this part is a file for the working folder alone, and no document to read. ValueError without a path there."""
    kind = part.get("type") if isinstance(part, dict) else None
    spec = part.get("file") if kind == "file" else part if kind == "input_file" else None
    if not isinstance(spec, dict) or spec.get("in_prompt") is not False:
        return False
    if not str(spec.get("filename")).startswith("/tmp/"):
        raise ValueError(f"{kind}: a file with in_prompt false needs a path in /tmp as its filename")
    return True


def _source(part: dict) -> tuple[str, str, str, bool | None] | None:
    """(name or "", media type, its data, base64: True, percent-encoded: False, plain text: None) of a part that brings a file along; None for a link and for what is no file."""
    kind = part.get("type")
    spec = part.get("file") if kind == "file" else part
    if not isinstance(spec, dict):
        return None
    src = part.get("source") if isinstance(part.get("source"), dict) else None
    if kind in ("image", "document") and src is not None:                                 # Anthropic
        if src.get("type") not in ("base64", "text") or not isinstance(src.get("data"), str):
            return None
        return part.get("title") or "", src.get("media_type") or ("image/png" if kind == "image" else ""), src["data"], src["type"] == "base64" or None
    if kind in ("image_url", "input_image", "image"):
        url = part.get("image_url")
        name, value = part.get("filename") or "", url.get("url") if isinstance(url, dict) else url
        if not isinstance(value, str) or not _DATA.match(value):
            return None
    elif kind in ("file", "input_file"):
        name, value = spec.get("filename") or "", spec.get("file_data")
    else:
        return None
    if not isinstance(value, str) or not value:
        return None
    if m := _DATA.match(value):
        return name, m[1], value[m.end():], ";base64" in m[2].lower()
    return name, "", value, True


def keep(message: dict, content) -> dict:
    """`message` with the files that a user's `content` brings along, which its text does not have any more."""
    if message.get("role") == "user" and isinstance(content, (list, dict)):
        found = [(*got, aside(p)) for p in ([content] if isinstance(content, dict) else content) if isinstance(p, dict) and (got := _source(p)) is not None]
        found = [(name, media, "".join(data.split()) if coded else data, coded, alone) for name, media, data, coded, alone in found]      # some clients wrap base64
        if found:
            message[KEY] = found
    return message


def _file_name(name, media: str, n: int) -> str:
    """A name without a folder and without anything a shell reads."""
    said = unicodedata.normalize("NFC", re.split(r"[\\/]", name)[-1]) if isinstance(name, str) else ""
    said = re.sub(r"[^\w.\-]+", "_", said).strip("._-")
    media = media.split(";")[0].strip().lower()
    ext = _EXT.get(media) or mimetypes.guess_extension(media) or ""
    stem, dot, end = said.rpartition(".")
    if not said:
        stem, end = f"{'image' if media.startswith('image/') else 'file'}-{n}", ext[1:]
    elif media.startswith("image/") and ext and mimetypes.guess_type("x." + end)[0] != media:       # a client may send a picture in another format than its name says
        stem, end = stem or said, ext[1:]
    elif not dot:
        stem, end = said, ext[1:]
    end = end[:12]
    room = NAME_MAX - len(end) - 1
    while len(stem.encode()) > 2 * room:            # a file name has 255 bytes
        stem = stem[:-1]
    return f"{stem[:room]}.{end}" if end else stem[:room]


def _bytes(data: str, coded: bool | None):
    def read() -> bytes:
        if coded:
            try:
                return base64.b64decode(data)
            except (binascii.Error, ValueError):
                raise ValueError("not valid base64") from None
        return data.encode("utf-8", "replace") if coded is None else urllib.parse.unquote_to_bytes(data)
    return read


def named(messages: list, told) -> tuple[list, dict]:
    """(the messages without the kept parts; if `told()` each is followed by where its files are, {path: what reads its bytes})."""
    if not any(isinstance(m, dict) and KEY in m for m in messages):
        return messages, {}
    tell = told()
    out, files, held, n = [], {}, {}, 0
    for m in messages:
        if not isinstance(m, dict) or KEY not in m:
            out.append(m)
            continue
        found, m, paths = m[KEY], {k: v for k, v in m.items() if k != KEY}, []
        for name, media, data, coded, alone in found:
            if alone:
                files[name] = _bytes(data, coded)        # a later one of the same path is newer
                continue
            n += 1
            base = _file_name(name, media, n)
            stem, dot, end = base.rpartition(".")
            stem, end, path, k = stem if dot else end, dot + end if dot else "", f"{FOLDER}/{base}", 1
            while path in held and held[path] != data:              # another file of the same name
                k += 1
                path = f"{FOLDER}/{stem}-{k}{end}"
            held[path] = data
            files[path] = _bytes(data, coded)
            if path not in paths:
                paths.append(path)
        if tell and paths:
            m[AFTER] = [*m.get(AFTER, ()), f"[Attached here, and saved for your internal_ tools as: {', '.join(paths)}]"]
        out.append(m)
    return out, files if tell else {}

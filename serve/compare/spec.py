"""What a comparison is asked for: the checks of a start body (/v1/comparisons), and its files. Stdlib only."""
from __future__ import annotations

import base64
import binascii
import re
import unicodedata
import urllib.parse

from serve.config import SAMPLING_KEYS
from serve.engine.lora import ALIAS_EFFORT
from serve.train.store import Invalid

KINDS, ORDERS, WAYS = ("text", "html", "svg"), ("all", "one", "measured"), ("share", "pause")
LIMITS = {"percent": 50, "tokens": 1000}       # the most of each; of the engine's time, or written in a second
SETTING = {"when_busy": "share", "limit": None}
ALIASES, REPEATS, RETRIES, RETRIES_DEFAULT = (2, 6), 3, 5, 2
PROMPT_MAX, INSTRUCTION_MAX, TITLE_MAX, FILES_MAX = 200_000, 8_000, 120, 8
BODY_MAX = 32 << 20
GONE = "when_busy"               # each comparison had its own: taken from older pages, without effect
FIELDS = {"prompt", "kind", "instruction", "title", "aliases", "repeats", "order", GONE, "temperature", "seed", "retries", "files", "by"}
_DATA = re.compile(r"data:([^;,]*)((?:;[^,;]*)*),", re.I)


def folded(text: str) -> str:
    """For the search: small letters without marks."""
    return "".join(c for c in unicodedata.normalize("NFD", text.lower()) if not unicodedata.combining(c)).replace("đ", "d")


def title_of(prompt: str) -> str:
    line = next((x.strip() for x in prompt.splitlines() if x.strip()), "")
    return line if len(line) <= 80 else line[:79].rstrip() + "…"


def alias_fault(alias, served) -> str | None:
    """Why this cannot be one of the aliases; None when it can. `served`: as of `checked`."""
    if not isinstance(alias, dict) or set(alias) - {"model", "effort"} or not isinstance(alias.get("model"), str):
        return 'each as {"model": NAME, "effort"?: LEVEL}'
    if alias.get("effort") is not None and alias["effort"] not in ALIAS_EFFORT:
        return f"{alias['model']}: effort is one of " + ", ".join(ALIAS_EFFORT)
    why = served(alias["model"])
    return f"{alias['model']}: {why}" if why else None


def checked(spec, served) -> dict:
    """`spec` with every default filled in, its files as they came. `served(name)`: why an alias cannot be asked, None when it can. Invalid names the fields."""
    if not isinstance(spec, dict):
        raise Invalid({"body": "an object"})
    wrong = {k: "unknown field" for k in set(spec) - FIELDS}
    text = lambda k, most, need=False: not isinstance(spec.get(k, ""), str) or len(spec.get(k, "")) > most or need and not spec.get(k, "").strip()      # noqa: E731
    whole = lambda k, low, high, default: type(spec.get(k, default)) is not int or not low <= spec.get(k, default) <= high      # noqa: E731
    for k, most, need in (("prompt", PROMPT_MAX, True), ("instruction", INSTRUCTION_MAX, False), ("title", TITLE_MAX, False)):
        if text(k, most, need):
            wrong[k] = f"a text of at most {most:,} characters" + (", not empty" if need else "")
    for k, choices in (("kind", KINDS), ("order", ORDERS)):
        if k in spec and spec[k] not in choices:
            wrong[k] = "one of " + ", ".join(choices)
    kind = spec.get("kind", "text")
    if whole("repeats", 1, REPEATS, 1):
        wrong["repeats"] = f"a whole number from 1 to {REPEATS}"
    if whole("retries", 0, RETRIES, 0):
        wrong["retries"] = f"a whole number from 0 to {RETRIES}"
    for k in ("temperature", "seed"):
        _, ok, expected = SAMPLING_KEYS[k]
        if spec.get(k) is not None and not ok(spec[k]):
            wrong[k] = expected
    aliases = spec.get("aliases")
    if not isinstance(aliases, list) or not ALIASES[0] <= len(aliases) <= ALIASES[1]:
        wrong["aliases"] = f"{ALIASES[0]} to {ALIASES[1]} aliases"
    else:
        for a in aliases:
            if why := alias_fault(a, served):
                wrong["aliases"] = why
    by = spec.get("by") or {"who": "hand"}
    if not isinstance(by, dict) or set(by) - {"who", "chat"} or by.get("who") not in ("hand", "agent") or not (by.get("chat") is None or isinstance(by["chat"], str) and len(by["chat"]) <= 80):
        wrong["by"] = '{"who": "hand" or "agent", "chat"?: the id of the chat}'
    files = spec.get("files") or []
    if not isinstance(files, list) or len(files) > FILES_MAX:
        wrong["files"] = f"a list of at most {FILES_MAX}"
    if wrong:
        raise Invalid(wrong)
    prompt = spec["prompt"].strip()
    return {"prompt": prompt, "kind": kind, "instruction": spec.get("instruction", "").strip(), "title": spec.get("title", "").strip() or title_of(prompt),
            "aliases": [{"model": a["model"], "effort": a.get("effort")} for a in aliases], "repeats": spec.get("repeats", 1), "order": spec.get("order", "all"),
            "temperature": spec.get("temperature"), "seed": spec.get("seed"),
            "retries": 0 if kind == "text" else spec.get("retries", RETRIES_DEFAULT), "files": files, "by": {"who": by["who"], "chat": by.get("chat")}}


def setting_of(change, now: dict) -> dict:
    """`now`, the setting for all comparisons, with `change` in it. Invalid names the fields."""
    if not isinstance(change, dict):
        raise Invalid({"body": "an object"})
    wrong, limit = {k: "unknown field" for k in set(change) - set(SETTING)}, change.get("limit")
    if "when_busy" in change and change["when_busy"] not in WAYS:
        wrong["when_busy"] = "one of " + ", ".join(WAYS)
    if limit is not None:
        if not isinstance(limit, dict) or set(limit) != {"unit", "value"} or not isinstance(limit["unit"], str) or limit["unit"] not in LIMITS:
            wrong["limit"] = 'null, or {"unit": "percent" or "tokens", "value": a whole number}'
        elif type(limit["value"]) is not int or not 1 <= limit["value"] <= LIMITS[limit["unit"]]:
            wrong["limit"] = f"a whole number from 1 to {LIMITS[limit['unit']]}" + (" percent" if limit["unit"] == "percent" else " tokens a second")
    if wrong:
        raise Invalid(wrong)
    return {**now, **change}


def file_of(part, stored) -> tuple[str, str, bytes]:
    """(name, type, bytes) of a part as the chat sends it. `stored(link)`: the bytes behind a link of the server's own file storage. ValueError else."""
    kind = part.get("type") if isinstance(part, dict) else None
    if kind == "image_url":
        url = part.get("image_url")
        name, url = part.get("filename") or "image", url.get("url") if isinstance(url, dict) else url
    elif kind == "file" and isinstance(part.get("file"), dict) and part["file"].get("in_prompt") is not False:
        name, url = part["file"].get("filename") or "file", part["file"].get("file_data")
    else:
        raise ValueError("a part is a picture (image_url), a file (file) or a kept one (kept)")
    if not isinstance(url, str) or not isinstance(name, str):
        raise ValueError("a file needs its data: address")
    name = re.split(r"[\\/]", name)[-1][:200] or "file"
    if not (m := _DATA.match(url)):
        try:
            data = stored(url)
        except (KeyError, RuntimeError) as exc:
            raise ValueError(f"{name}: {exc.args[0] if exc.args else 'cannot be read'}") from None
        import mimetypes
        return name, mimetypes.guess_type(name)[0] or ("image/png" if kind == "image_url" else "application/octet-stream"), data
    try:
        data = base64.b64decode(url[m.end():]) if ";base64" in m[2].lower() else urllib.parse.unquote_to_bytes(url[m.end():])
    except (binascii.Error, ValueError):
        raise ValueError(f"{name}: not valid base64") from None
    if not data:
        raise ValueError(f"{name}: it is empty")
    return name, m[1].lower() or "application/octet-stream", data


def part_of(name: str, media: str, data: bytes) -> dict:
    """The part of a request again."""
    url = f"data:{media};base64,{base64.b64encode(data).decode()}"
    return {"type": "image_url", "image_url": {"url": url}, "filename": name} if media.startswith("image/") and media != "image/svg+xml" else {"type": "file", "file": {"filename": name, "file_data": url}}

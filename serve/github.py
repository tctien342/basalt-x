"""What this server asks GitHub, for the skills library (serve/skills.py) and the knowledge sources (serve/knowledge/listing.py): the head commit, the file list and raw files, over
serve/knowledge/web.py. The owner's token (serve/tokens.py), when there is one, goes to https://api.github.com only. Without one GitHub answers 60 requests an hour, with one
5,000, and then an unchanged commit costs nothing. When the limit is reached nothing is asked until it is over. Stdlib only."""
from __future__ import annotations

import json
import re
import time
from urllib.parse import quote, urlsplit

from serve.knowledge.web import PAGE_MAX, Reply, Web, WebError

HOST = "api.github.com"
API_MAX = 16 << 20
HOUR_S = 3700.0                     # no limit lasts longer
_source = lambda: None              # the server sets it; no token without it
_over: dict[str | None, float] = {}     # token: when its limit is over


def set_token_source(fn) -> None:
    global _source
    _source = fn


class Limited(WebError):
    """GitHub's limit is reached. `limit`: {"until": epoch seconds, "named": whether a token was used}, for whoever has to wait (`again`) and for the page."""

    def __init__(self, until: float, named: bool):
        super().__init__(f"GitHub's limit is reached, again at {time.strftime('%H:%M', time.gmtime(until + 59))} UTC" + ("" if named else "; a token raises it (Engine page, Access)"), 403)
        self.limit = {"until": until, "named": named}


def again(limit: dict) -> float:
    """When what met this limit may be asked for again: at once when a token was set since."""
    return 0.0 if _source() and not limit["named"] else limit["until"]


def _until(headers: dict) -> float | None:
    """When a refused request may be made again, None when no limit refused it."""
    now = time.time()
    for name, base in (("x-ratelimit-reset", 0.0), ("retry-after", now)) if headers.get("x-ratelimit-remaining") == "0" else (("retry-after", now),):
        if re.fullmatch(r"\d{1,12}", headers.get(name, "")):
            return min(max(base + int(headers[name]), now) + 1, now + HOUR_S)
    return None


def api(web: Web, path: str, accept: str = "application/vnd.github+json", known: str | None = None, *, limit: int = API_MAX, token: str | None = None) -> Reply:
    """GET https://api.github.com/`path`. `known`: the ETag it may still have (then 304). `token`: instead of the saved one (its check)."""
    token = token or _source() or None
    if time.time() < _over.get(token, 0):
        raise Limited(_over[token], bool(token))
    reply = web.get(f"https://{HOST}/{path}", {"Accept": accept, **({"Authorization": f"Bearer {token}"} if token else {}), **({"If-None-Match": f'"{known}"'} if known else {})}, limit=limit, robots=False)
    if reply.status in (403, 429) and (until := _until(reply.headers)):
        _over[token] = until
        raise Limited(until, bool(token))
    if reply.status == 401:
        raise WebError("GitHub refused the token: set a new one (Engine page, Access)", 401)
    return reply


def _good(reply: Reply, what: str) -> Reply:
    if reply.status in (200, 304):
        return reply
    raise WebError(f"GitHub has no {what}" + ("" if _source() else ", or it is private and needs a token") if reply.status in (404, 409, 422) else f"GitHub answered {reply.status} for {what}", reply.status)


def head(web: Web, repo: str, ref: str = "HEAD", known: str | None = None) -> str:
    """The commit that `ref` of "owner/name" stands at. `known`: the one it stood at."""
    reply = _good(api(web, f"repos/{repo}/commits/{quote(ref, safe='')}", "application/vnd.github.sha", known), f"{repo} at {ref}")
    commit = known if reply.status == 304 else reply.body.decode("ascii", "replace").strip()
    if not re.fullmatch(r"[0-9a-f]{40}", commit or ""):
        raise WebError(f"GitHub named no commit for {repo} at {ref}")
    return commit


def read(web: Web, path: str, what: str) -> dict:
    got = json.loads(_good(api(web, path), what).body)
    if not isinstance(got, dict):
        raise WebError(f"GitHub gave no {what}")
    return got


def tree(web: Web, repo: str, commit: str, folder: str = "") -> dict:
    """{"tree": every file below `folder`, "truncated"} in one request."""
    got = read(web, f"repos/{repo}/git/trees/{commit}{':' + quote(folder) if folder else ''}?recursive=1", f"folder {folder} in {repo}" if folder else f"file list of {repo}")
    if not isinstance(got.get("tree"), list):
        raise WebError(f"GitHub gave no file list of {repo}")
    return got


def raw_url(repo: str, commit: str, path: str) -> str:
    return f"https://raw.githubusercontent.com/{repo}/{commit}/{quote(path)}"


def raw(web: Web, url: str, headers: dict | None = None, *, limit: int = PAGE_MAX, robots: bool = True) -> Reply:
    """A file by its `raw_url`, which counts for no limit. A private repository's is not there: with a token the API gives it."""
    reply = web.get(url, headers, limit=limit, robots=robots)
    if reply.status == 404 and _source():
        owner, name, commit, path = urlsplit(url).path[1:].split("/", 3)
        reply = api(web, f"repos/{owner}/{name}/contents/{path}?ref={commit}", "application/vnd.github.raw+json", limit=limit)
        reply.url = url
    return reply


def check(token: str) -> tuple[bool, dict]:
    """(whether GitHub takes the token, {"left", "limit", "reset"}); the question counts for no limit."""
    reply = Web().get(f"https://{HOST}/rate_limit", {"Authorization": f"Bearer {token}"}, robots=False)
    if reply.status == 401:
        return False, {}
    rate = json.loads(_good(reply, "answer about its limit").body)["resources"]["core"]
    if rate["remaining"]:
        _over.pop(token, None)
    return True, {"left": int(rate["remaining"]), "limit": int(rate["limit"]), "reset": int(rate["reset"])}

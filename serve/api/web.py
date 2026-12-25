"""The web tools of the console's agent (serve/web_tools.py), guarded like /v1/train. `get` and `post` take the shown Service and
return (status, JSON).

    GET  /v1/web            {search: null or {url, token: {set, hint}, sources: [names, the default first], tested}}: the token is never
                            answered. Without a search address only pages are read
    POST /v1/web            {url, token?} -> the same and {tried: [{source, seconds, results, why}]}: every source is asked once, kept are those that
                            answered, even with nothing; a token that is left out is the one kept for this address; {url: null} removes both
    POST /v1/web/test       {}: the same test again for the address that is kept
    POST /v1/web/search     {query, max_results?, source?} -> {results: [{title, url, excerpt}], source, before?, note}; before: why another source stepped in
    POST /v1/web/fetch      {url, find?, part?} -> {url, title, parts, part, text, links?, note}; with `find` {passages, given, words_in_each} for `part`
    POST /v1/web/check      {text} -> {seen: clean | unsure | held, or null when nobody does the job `web-guard`, checked}: whether a text gives orders to the
                            assistant that reads it (serve/web_guard.py)

400: bad input, or a page without text; 502: the search or the site does not answer or refuses, or it is an address that is not read here."""
from __future__ import annotations

from serve.api.train import _call, _error
from serve.web_guard import HELD

PREFIX = "/v1/web"
TEXT_MAX = 100_000
OWN_WHAT = "the web tools can be used"


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def get(svc, path: str) -> tuple[int, dict]:
    return _call(lambda: (200, svc.web_tools.state())) if path == PREFIX else _error(404, "not found")


def _check(guard, req: dict) -> dict:
    text = req.get("text")
    if not isinstance(text, str) or len(text) > TEXT_MAX:
        raise ValueError(f"text: at most {TEXT_MAX} characters")
    got = guard.check(text) if guard is not None else {"checked": False}
    return {"checked": got["checked"], "seen": None if not got["checked"] else "held" if got["top"] >= HELD else "unsure" if got["held"] else "clean"}


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    tools = svc.web_tools
    if path == PREFIX + "/check":
        return _call(lambda: (200, _check(svc.system_tools.guard, req)))
    act = {PREFIX: tools.save, PREFIX + "/test": tools.test, PREFIX + "/search": tools.search, PREFIX + "/fetch": tools.fetch}.get(path)
    return _call(lambda: (200, act(req))) if act else _error(404, "not found")

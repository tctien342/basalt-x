"""From a library's name to its own documentation, with Context7 (context7.com) as the directory: its search names the library, the library's page names the repository or site it
was made from, and that is what becomes a source. The excerpts Context7 serves are never read: a language model writes them. Stdlib only."""
from __future__ import annotations

import json
import re
from urllib.parse import quote, urlencode, urlsplit

from serve import github
from serve.knowledge import listing as ls
from serve.knowledge.web import Web, WebError, clean_url, host_of

HOST = "context7.com"
FOUND_MAX = 10
FOLDERS_MAX = 12
FILES_MIN = 3                       # a folder with fewer documents is not offered by itself
ID = re.compile(r"/?([\w.-]{1,100})/([\w.-]{1,200})")
PASTE = "paste the link of its documentation or of its GitHub repository instead"


def id_of(text: str) -> str | None:
    """`owner/name` of a link to a library's page on Context7, None for anything else."""
    try:
        url = clean_url(text)
    except WebError:
        return None
    m = ID.match(urlsplit(url).path) if host_of(url) in (HOST, f"www.{HOST}") else None
    return f"{m[1]}/{m[2]}" if m else None


def search(web: Web, name: str) -> list[dict]:
    """[{id, name, about, stars, site}], the best first."""
    reply = web.get(f"https://{HOST}/api/v2/libs/search?{urlencode({'libraryName': name, 'query': name})}", {"Accept": "application/json"}, robots=False)
    if reply.status == 429:
        raise WebError(f"Context7's limit for today is reached: {PASTE}", 429)
    try:
        rows = json.loads(reply.body)["results"] if reply.status == 200 else None
        if not isinstance(rows, list):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        raise WebError(f"Context7 could not be searched (HTTP {reply.status}): {PASTE}", reply.status) from None
    out = []
    for row in rows:
        ident = str(row.get("id") if isinstance(row, dict) else "").strip("/")
        if not ID.fullmatch(ident):
            continue
        stars = row.get("stars")
        out.append({"id": ident, "name": str(row.get("title") or ident)[:80], "about": " ".join(str(row.get("description") or "").split())[:200],
                    "stars": stars if type(stars) is int and stars >= 0 else None, "site": ident.startswith("websites/")})
    return out[:FOUND_MAX]


def _settings(html: str) -> dict:
    """What the library's page says it was made from: JSON inside a string of a script."""
    at = html.find('initialLibraryData\\":')
    try:
        text = json.decoder.scanstring(html, at)[0] if at >= 0 else ""
        got = json.JSONDecoder().raw_decode(text, text.index('"settings":') + len('"settings":'))[0]
    except ValueError:
        got = None
    if not isinstance(got, dict):
        raise WebError(f"Context7's page no longer says where the library comes from: {PASTE}")
    return got


def origin(web: Web, ident: str) -> dict:
    """{"name", "links": [{"link", "label", "files"}]}: the documentation itself, in its folders when there is a choice."""
    if not ID.fullmatch(ident):
        raise WebError("a library as the search names it, such as vercel/next.js")
    reply = web.get(f"https://{HOST}/{ident.strip('/')}", {"Accept": "text/html"})
    if reply.status != 200:
        raise WebError(f"Context7 has no library {ident}" if reply.status == 404 else f"Context7 answered {reply.status}: {PASTE}", reply.status)
    of = _settings(reply.text())
    name = str(of.get("title") or ident)[:80]
    try:
        link = clean_url(str(of.get("docsRepoUrl") or of.get("docsSiteUrl") or ""))
        at = ls.github_of(link)
    except WebError:
        raise WebError(f"what {name} was made from is not a link that can be read: {PASTE}") from None
    if at is None:
        return {"name": name, "links": [{"link": link, "label": link.removeprefix("https://"), "files": None}]}
    repo, ref = at[0], str(of.get("branch") or "HEAD")
    folders = [f.strip("/") for f in of.get("folders") or [] if isinstance(f, str) and re.fullmatch(r"/?[\w@. /-]{1,200}", f) and ".." not in f and f.strip("/. ")]
    rows = [{"folder": f, "files": None} for f in folders[:FOLDERS_MAX]] or _folders(web, repo, ref)
    return {"name": name, "links": [{"link": f"https://github.com/{repo}" + (f"/tree/{quote(ref, safe='')}" + (f"/{quote(r['folder'])}" if r["folder"] else "")),
                                     "label": f"{repo}/{r['folder']}".rstrip("/"), "files": r["files"]} for r in rows]}


def _folders(web: Web, repo: str, ref: str) -> list[dict]:
    """The folders of a repository that hold its documents, the fullest first, and what holds them all: a library's own documentation is one of them,
    and which is not guessed. Only the root when the repository is too large to list."""
    got = github.tree(web, repo, github.head(web, repo, ref))
    if got.get("truncated"):
        return [{"folder": "", "files": None}]
    names = [n.split("/") for i in got["tree"] if ls.is_document(i, n := str(i.get("path")))]
    if not names:
        raise WebError(f"there are no Markdown or text files in {repo}: {PASTE}")
    base: list[str] = []
    while True:
        below: dict[str, int] = {}
        for n in names:
            if len(n) > len(base) + 1:
                below[n[len(base)]] = below.get(n[len(base)], 0) + 1
        top = max(below, key=below.get, default=None)
        if top is None or below[top] < 0.8 * len(names):
            break
        base.append(top)
        names = [n for n in names if n[:len(base)] == base]
    rows = sorted(({"folder": "/".join([*base, f]), "files": n} for f, n in below.items() if n >= FILES_MIN), key=lambda r: -r["files"])[:FOLDERS_MAX]
    return [*rows, {"folder": "/".join(base), "files": len(names)}] if len(rows) > 1 or not rows else [{"folder": "/".join(base), "files": len(names)}]

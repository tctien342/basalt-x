"""From a link to the pages behind it. A site's own machine form comes first: a GitHub folder (its file list and commit), then
`llms.txt`, then the sitemap; only without them are the links followed. Pages outside the link's own folder are not taken."""
from __future__ import annotations

import json
import posixpath
import re
from dataclasses import dataclass, field
from urllib.parse import quote, unquote, urljoin, urlsplit

from serve.knowledge import pages
from serve.knowledge.web import Reply, Web, WebError, clean_url, host_of

PAGES_MAX = 2000                    # pages of one source
CRAWL_MAX = 300                     # pages found by following links
SITEMAPS_MAX = 20
PAGE_TYPES = "text/markdown, text/html;q=0.8, text/plain;q=0.7, application/pdf;q=0.5"
_API = {"Accept": "application/vnd.github+json"}
_ASSET = re.compile(r"\.(png|jpe?g|gif|webp|avif|svg|ico|css|js|mjs|json|xml|zip|gz|tgz|tar|mp4|webm|mp3|woff2?|ttf|exe|dmg|whl)$", re.I)
_REPO = re.compile(r"[A-Za-z0-9][\w.-]*")


@dataclass
class Entry:
    key: str                        # stays the same for the same page: its address, or its path in the repository
    url: str                        # what is fetched
    title: str = ""
    tag: str | None = None          # says that the content is the same without a request: a git blob id, a sitemap date
    show: str | None = None         # the address for a person


@dataclass
class Listing:
    kind: str                       # github, llms, sitemap, crawl, file
    how: str                        # the same in words
    title: str = ""
    licence: str | None = None
    commit: str | None = None
    entries: list[Entry] = field(default_factory=list)
    found: int = 0                  # before the limit
    crawl: str | None = None        # the folder whose links are followed


_GENERIC = re.compile(r"\b(official|developers?|documentation|docs?|reference|guides?|overview|home ?page|home|welcome to|introduction|getting started|manual|handbook|tutorials?|the|api)\b", re.I)


def subject_of(title: str, address: str) -> str:
    """What people call the product a title is about: "Next.js" of "Docs | Next.js" and of "Next.js Documentation". Else the site's own
    name out of its address. Never a path."""
    for part in reversed(re.split(r"\s+[|·–—:-]\s+|:\s+", " ".join(title.split()))):      # a site puts its own name last
        name = " ".join(_GENERIC.sub(" ", part).split()).strip(" -–—:|,.")
        if re.search(r"\w", name) and len(name) <= 40 and "/" not in name:
            return name
    labels = address.split("/")[0].split(".")
    return labels[-2] if len(labels) > 1 else address


def folder_of(url: str) -> str:
    """The folder a link stands for: `/docs` and `/docs/` for everything below them, `/docs/index.html` for `/docs/`."""
    path = urlsplit(url).path
    if "." in posixpath.basename(path):
        path = posixpath.dirname(path)
    return path.rstrip("/") + "/"


def inside(url: str, host: str, folder: str) -> bool:
    parts = urlsplit(url)
    return parts.hostname == host and (parts.path.rstrip("/") + "/").startswith(folder) and not _ASSET.search(parts.path)


def _page_url(url: str) -> str | None:
    """One spelling for a page: no query, no fragment; None for what is not read."""
    try:
        return clean_url(url).split("?")[0]
    except WebError:
        return None


def page_key(url: str) -> str | None:
    """The same for `/a`, `/a/`, `/a.md`, `/a.html` and `/a/index.html`; None for what is not read."""
    url = _page_url(url)
    return url and re.sub(r"(/index)?\.(mdx?|html?)$|/$", "", url)


def _collect(found, host: str, folder: str) -> list[Entry]:
    out: dict[str, Entry] = {}
    for url, title, tag in found:
        url = _page_url(url)
        if url and inside(url, host, folder):
            key = page_key(url)
            out.setdefault(key, Entry(key, url, title, tag))
    return list(out.values())


# -- GitHub --
def github_of(url: str) -> tuple[str, str, str, bool] | None:
    """(owner/repo, ref, path, is one file) of a github.com link, None for another site."""
    parts = urlsplit(url)
    if parts.hostname not in ("github.com", "www.github.com"):
        return None
    bits = [unquote(b) for b in parts.path.split("/") if b]
    if len(bits) < 2 or not all(_REPO.fullmatch(b) for b in bits[:2]):
        raise WebError("a GitHub link names a repository: https://github.com/owner/name")
    repo = f"{bits[0]}/{bits[1].removesuffix('.git')}"
    if len(bits) == 2:
        return repo, "HEAD", "", False
    if bits[2] not in ("tree", "blob") or len(bits) < 4 or ".." in bits:
        raise WebError("this GitHub page is not a repository, a folder or a file")
    return repo, bits[3], "/".join(bits[4:]), bits[2] == "blob"


def _github_json(web: Web, path: str, what: str):
    reply = web.get(f"https://api.github.com/repos/{path}", _API, limit=16 << 20)
    if reply.status in (403, 429):
        raise WebError("GitHub's hourly limit for unnamed readers is reached; it is asked again later", reply.status)
    if reply.status != 200:
        raise WebError(f"GitHub has no {what}" if reply.status in (404, 422) else f"GitHub answered {reply.status}", reply.status)
    return json.loads(reply.body)


def _github(web: Web, repo: str, ref: str, path: str, one: bool, known_commit: str | None) -> Listing:
    reply = web.get(f"https://api.github.com/repos/{repo}/commits/{quote(ref, safe='')}", {"Accept": "application/vnd.github.sha"})
    if reply.status in (403, 429):
        raise WebError("GitHub's hourly limit for unnamed readers is reached; it is asked again later", reply.status)
    commit = reply.body.decode("ascii", "replace").strip()
    if reply.status != 200 or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise WebError(f"GitHub has no {repo} at {ref}", reply.status)
    out = Listing("github", f"the files of {repo}{'/' + path if path else ''} on GitHub", f"{repo.split('/')[1]}{': ' + path if path else ''}", commit=commit)
    if commit == known_commit:
        return out
    base = posixpath.dirname(path) if one else path
    got = _github_json(web, f"{repo}/git/trees/{commit}{':' + quote(base) if base else ''}?recursive=1", f"folder {base} in {repo}")
    if got.get("truncated"):
        raise WebError("the repository is too large to list: link to its documentation folder")
    for item in got.get("tree", []):
        name = posixpath.join(base, str(item.get("path")))
        if item.get("type") != "blob" or not name.lower().endswith((*pages.MARKDOWN, *pages.PLAIN)) or (item.get("size") or 0) > pages.TEXT_MAX * 4 \
                or (one and name != path) or any(p.startswith(".") or p == "node_modules" for p in name.split("/")):
            continue
        out.entries.append(Entry(name, f"https://raw.githubusercontent.com/{repo}/{commit}/{quote(name)}", tag=item.get("sha"),
                                 show=f"https://github.com/{repo}/blob/{quote(ref, safe='')}/{quote(name)}"))
    try:
        licence = (_github_json(web, f"{repo}/license", "licence").get("license") or {}).get("spdx_id")
        out.licence = licence if licence != "NOASSERTION" else None
    except WebError:
        pass
    return out


def readme_title(web: Web, link: str, commit: str) -> str:
    """The first heading of a repository's README, else the repository's name."""
    repo = "/".join(urlsplit(link).path.strip("/").split("/")[:2])
    name = repo.split("/")[1].removesuffix(".git")
    try:
        reply = web.get(f"https://api.github.com/repos/{repo}/readme?ref={commit}", {"Accept": "application/vnd.github.raw+json"})
        text = reply.text() if reply.status == 200 else ""
        if re.fullmatch(r"[\w./-]{1,200}\.md\s*", text):          # a symbolic link is served as the path it points to
            reply = web.get(f"https://raw.githubusercontent.com/{repo}/{commit}/{quote(posixpath.normpath(text.strip()))}")
            text = reply.text() if reply.status == 200 else ""
    except WebError:
        text = ""
    text = re.sub(r"<!--.{0,5000}?-->", "", text[:20_000], flags=re.S)
    for m in re.finditer(r"^#\s+(.{1,300})$|<h1[^>]{0,300}>(.{1,2000}?)</h1>", text, re.M | re.S | re.I):
        found = re.sub(r"!\[[^\]]{0,300}\]\([^)]{0,1000}\)|<[^>]{0,1000}>|\]\([^)]{0,1000}\)|[\[\]`*]", "", m.group(1) or m.group(2)).strip()
        if re.search(r"\w", found):
            return found
    return name


# -- a site --
def _llms(web: Web, url: str, host: str, folder: str) -> Listing | None:
    reply = web.get(url)
    if reply.status != 200 or reply.type == "text/html":
        return None
    text = reply.text()
    links = [(urljoin(reply.url, m.group(2)), m.group(1), None) for m in re.finditer(r"\[([^\]\n]{1,300})\]\(([^)\s]{1,1000})\)", text)]
    entries = _collect(links, host, folder)
    if not entries and links:                       # a site that has moved: its own list names the new address
        hosts = [host_of(u) for u, _, _ in links]
        entries = _collect(links, max(set(hosts), key=hosts.count), folder)
    title = re.search(r"^#\s+(.+)$", text, re.M)
    return Listing("llms", f"the page list the site keeps for programs ({urlsplit(reply.url).path})", title.group(1).strip()[:200] if title else "", entries=entries)


def _sitemap(web: Web, host: str, folder: str) -> Listing | None:
    todo, seen, found = [*web.robots(f"https://{host}/").sitemaps, f"https://{host}/sitemap.xml"], set(), []
    while todo and len(seen) < SITEMAPS_MAX:
        url = _page_url(todo.pop(0))
        if not url or url in seen or host_of(url) != host:
            continue
        seen.add(url)
        try:
            reply = web.get(url, limit=16 << 20)
        except WebError:
            continue
        text = reply.text() if reply.status == 200 else ""
        for block in re.finditer(r"<(url|sitemap)>(.{0,5000}?)</\1>", text, re.S):
            loc = re.search(r"<loc>\s*(?:<!\[CDATA\[)?\s*([^<\]\s]{1,2000})", block.group(2))
            if not loc:
                continue
            at = loc.group(1).replace("&amp;", "&")
            if block.group(1) == "sitemap":
                todo.append(at)
            else:
                date = re.search(r"<lastmod>\s*([^<\s]{4,40})", block.group(2))
                found.append((at, "", date and date.group(1)))
    entries = _collect(found, host, folder)
    return Listing("sitemap", "the site's own list of pages (sitemap)", entries=entries) if entries else None


def look(web: Web, link: str, known_commit: str | None = None) -> tuple[Listing, Reply | None]:
    """The pages behind `link`, and the linked page itself when it had to be fetched. With `known_commit` still current, a GitHub
    listing comes without entries: nothing has changed."""
    link = clean_url(link)
    if at := github_of(link):
        listing, first = _github(web, *at, known_commit), None
        if not listing.entries and listing.commit != known_commit:
            raise WebError("there are no Markdown or text files in it")
    else:
        listing, first = _site(web, link)
    listing.found = len(listing.entries)
    listing.entries = listing.entries[:PAGES_MAX]
    return listing, first


def _site(web: Web, link: str) -> tuple[Listing, Reply | None]:
    first = web.get(link, {"Accept": PAGE_TYPES})
    if first.status != 200:
        raise WebError(f"the site answered {first.status}" + (": there is no such page" if first.status in (404, 410) else ""), first.status)
    host, name = host_of(first.url), posixpath.basename(urlsplit(first.url).path).lower()         # after a redirect: the site itself
    if name == "llms.txt":
        listing = _llms(web, first.url, host, "/")
        if listing and listing.entries:
            return listing, None
    kind = pages.kind_of(first.url, first.type, first.body)
    if kind is None:
        raise WebError(f"it is of the type {first.type or 'unknown'}: web pages, Markdown, text and PDF are read")
    only = Entry(page_key(first.url), first.url)
    if kind in ("text", "pdf") or name.endswith(pages.MARKDOWN):
        return Listing("file", "one file", entries=[only]), first
    folder = folder_of(first.url)
    here = folder
    for _ in range(4):
        try:
            listing = _llms(web, f"https://{host}{here}llms.txt", host, folder)
        except WebError:
            listing = None
        if listing and len(listing.entries) > 1:
            return listing, first
        if here == "/":
            break
        here = posixpath.dirname(here.rstrip("/")).rstrip("/") + "/"
    listing = _sitemap(web, host, folder)
    if listing and len(listing.entries) > 1:
        return listing, first
    return Listing("crawl", "the links on its pages, as the site has no page list of its own", entries=[only], crawl=folder), first

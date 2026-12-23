"""A fetched page or an uploaded file as plain Markdown text: HTML without its menus, Markdown without front matter and
components, text as it is, PDF through the installed `pdftotext`. The text is a stranger's: data, never an instruction.
`extract` runs this file as a program of its own (`python -I`), bounded in time and memory: a page made to be slow to read
must not hold up the server's other threads. Stdlib only, no import from the repository."""
from __future__ import annotations

import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from html.parser import HTMLParser
from urllib.parse import urljoin

TEXT_MAX = 400_000                  # characters kept of one page
PDF_PAGES, READ_S = 500, 60
MARKDOWN, PLAIN = (".md", ".mdx", ".markdown"), (".txt", ".rst", ".text")
KINDS = (*MARKDOWN, *PLAIN, ".html", ".htm", ".pdf")
_SKIP = frozenset("script style nav footer aside noscript svg form button template iframe select dialog header".split())
_BLOCK = frozenset("p div section article main ul ol table tr dl dt dd blockquote figure figcaption details summary hr".split())
_VOID = frozenset("area base br col embed hr img input link meta source track wbr".split())


class Unreadable(ValueError):
    """The page has no text this server can use, with why."""


class _Html(HTMLParser):
    def __init__(self, url: str):
        super().__init__(convert_charrefs=True)
        self.url, self.out, self.links = url, [], []
        self.title, self.licence = "", None
        self.skip, self.depth, self.pre, self.in_title = "", 0, 0, False
        self.spans: dict[str, list] = {"main": [], "article": []}
        self.open_span: dict[str, int] = {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "base" or (tag == "link" and a.get("rel") != "license"):
            return
        href = a.get("href")
        if tag in ("a", "link") and href and len(self.links) < 20_000:
            try:
                target = urljoin(self.url, href.strip())
            except ValueError:
                target = ""
            if a.get("rel") == "license":
                self.licence = self.licence or target[:200] or None
            elif target.startswith("https://"):
                self.links.append(target)
        if self.skip:
            self.depth += tag == self.skip
            return
        inside = bool(self.open_span)
        if tag in _SKIP and not (tag == "header" and inside):       # an article's own header holds its title
            self.skip, self.depth = tag, 1
            return
        if tag == "title" and not self.title:
            self.in_title = True
        elif tag in self.spans or a.get("role") == "main":
            self.open_span.setdefault(tag if tag in self.spans else "main", len(self.out))
        if re.fullmatch(r"h[1-6]", tag):
            self.out.append(f"\n\n{'#' * int(tag[1])} ")
        elif tag == "pre":
            self.pre += 1
            self.out.append("\n\n```\n")
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag == "li":
            self.out.append("\n- ")
        elif tag in ("td", "th"):
            self.out.append(" | ")
        elif tag == "br":
            self.out.append("\n")
        elif tag in _BLOCK:
            self.out.append("\n\n" if tag != "tr" else "\n")

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in _VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if self.skip:
            self.depth -= tag == self.skip
            if self.depth <= 0:
                self.skip = ""
            return
        if tag == "title":
            self.in_title = False
        elif re.fullmatch(r"h[1-6]", tag):
            self.out.append("\n\n")
        elif tag == "pre" and self.pre:
            self.pre -= 1
            self.out.append("\n```\n\n")
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag in _BLOCK:
            self.out.append("\n\n" if tag != "tr" else "\n")
        if tag in self.open_span:
            self.spans[tag].append((self.open_span.pop(tag), len(self.out)))

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif not self.skip:
            self.out.append(data if self.pre else re.sub(r"\s+", " ", data))

    def text(self) -> str:
        """The main part when the page marks one, else everything outside its menus."""
        for tag in ("main", "article"):
            part = "".join("".join(self.out[a:b]) for a, b in self.spans[tag])
            if len(part.strip()) >= 200:
                return part
        return "".join(self.out)


def tidy(text: str) -> str:
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = "\n".join(line.rstrip() for line in re.sub(r"[\x00-\x08\x0b-\x1f\x7f\u200b\ufeff]", "", text).split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()[:TEXT_MAX]


def _markdown(text: str) -> tuple[str, str]:
    """(title, text) without front matter, comments, and the import and component lines of MDX (code blocks stay whole)."""
    title, text = "", text.replace("\r\n", "\n").lstrip("\ufeff")
    if m := re.match(r"---\n(.*?)\n---(?:\n|\Z)", text, re.S):
        if t := re.search(r"^title:[ \t]*(.+)$", m.group(1), re.M):
            title = t.group(1).strip().strip("\"'")
        text = text[m.end():]
    text = re.sub(r"\{/\*.{0,2000}?\*/\}", "", text)
    out, fence, tag = [], "", 0
    for line in text.split("\n"):
        if tag:                                     # inside a component that is written over several lines
            tag = 0 if line.rstrip().endswith(">") else tag - 1
            continue
        if not fence and re.fullmatch(r"\s*<[A-Z][\w.]*(\s[^<>]{0,300})?", line):
            tag = 40
            continue
        if m := re.match(r"\s*(`{3,}|~{3,})", line):
            fence = "" if fence and m.group(1).startswith(fence) else fence or m.group(1)
        elif not fence and (re.match(r"(import|export)\s.*(from\s|=|['\"];?$)", line) or re.fullmatch(r"\s*</?[A-Z][^<>]{0,300}>\s*|\s*<!--.{0,2000}-->\s*", line)):
            continue
        out.append(line if fence else re.sub(r"^(#{1,6}\s+)\[([^\]]{1,300})\]\([^)]{0,500}\)", r"\1\2", line))      # a heading that links to itself
    text = "\n".join(out)
    if not title and (m := re.search(r"^#\s+(.+)$", text, re.M)):
        title = m.group(1)
    return title, text


def reads_pdf() -> bool:
    return shutil.which("pdftotext") is not None


def _pdf(body: bytes) -> str:
    if not reads_pdf():
        raise Unreadable("this server has no program that reads PDF files (pdftotext)")
    with tempfile.TemporaryDirectory(prefix="knowledge-") as folder:
        file, out = os.path.join(folder, "in.pdf"), os.path.join(folder, "out.txt")
        with open(file, "wb") as f:
            f.write(body)
        done = subprocess.run(["pdftotext", "-enc", "UTF-8", "-nopgbrk", "-l", str(PDF_PAGES), file, out], capture_output=True)
        if done.returncode or not os.path.exists(out):
            raise Unreadable("the PDF could not be read")
        with open(out, encoding="utf-8", errors="replace") as f:
            return f.read(TEXT_MAX * 2)


def kind_of(name: str, mime: str = "", head: bytes = b"") -> str | None:
    """"html", "markdown", "text" or "pdf" by the stated type, else by the name's ending. `head`: how it begins, as some sites
    call their Markdown plain text."""
    end = os.path.splitext(name.split("?")[0])[1].lower()
    if mime == "text/plain" and end not in PLAIN and re.match(rb"\s*(---\r?\n|#{1,3} )", head[:200]):
        return "markdown"
    if mime in ("text/markdown", "text/x-markdown", "text/mdx") or (end in MARKDOWN and mime in ("", "text/plain", "application/octet-stream")):
        return "markdown"
    if mime in ("text/html", "application/xhtml+xml") or (not mime and end in (".html", ".htm")):
        return "html"
    if mime == "application/pdf" or (not mime and end == ".pdf"):
        return "pdf"
    return "text" if mime == "text/plain" or (not mime and end in PLAIN) else None


def read_page(kind: str, body: bytes, url: str = "") -> dict:
    """{"title", "text", "links", "licence"}; Unreadable when nothing is left. `body`: UTF-8 but for a PDF."""
    title, links, licence, text = "", [], None, "" if kind == "pdf" else body.decode("utf-8", "replace")
    if kind == "html":
        page = _Html(url)
        page.feed(text)
        page.close()
        title, links, licence, text = page.title, page.links, page.licence, page.text()
    elif kind == "markdown":
        title, text = _markdown(text)
        for m in re.finditer(r"\]\(([^)\s]{1,1000})\)", text) if url else ():
            try:
                links.append(urljoin(url, m.group(1)))
            except ValueError:
                pass
        links = [u for u in links if u.startswith("https://")][:20_000]
    elif kind == "pdf":
        text = _pdf(body)
    text = tidy(text)
    if len(text) < 40:
        raise Unreadable("no text was found in it (a page built by a script in the browser cannot be read)" if kind == "html" else "there is no text in it")
    if not title and (m := re.search(r"^#{1,2}\s+(.+)$", text, re.M)):
        title = m.group(1)
    return {"title": re.sub(r"\s+", " ", title).strip()[:200], "text": text, "links": links, "licence": licence}


def extract(kind: str | None, body: bytes, url: str = "") -> dict:
    """`read_page` in its own process."""
    if kind is None:
        raise Unreadable("not a page of text")
    try:
        done = subprocess.run([sys.executable, "-I", __file__, kind, url], input=body, capture_output=True, timeout=READ_S,
                              env={"PATH": os.environ.get("PATH", "")})
    except subprocess.TimeoutExpired:
        raise Unreadable("it took too long to read") from None
    if done.returncode:
        raise Unreadable("it could not be read")
    got = json.loads(done.stdout)
    if "error" in got:
        raise Unreadable(got["error"])
    return got


def _main(kind: str, url: str) -> None:
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_CPU, (READ_S, READ_S))
    resource.setrlimit(resource.RLIMIT_FSIZE, (64 << 20, 64 << 20))
    try:
        got = read_page(kind, sys.stdin.buffer.read(), url)
    except Unreadable as exc:
        got = {"error": str(exc)}
    sys.stdout.write(json.dumps(got))


if __name__ == "__main__":
    _main(*sys.argv[1:3])

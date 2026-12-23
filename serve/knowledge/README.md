# serve/knowledge: sources that keep themselves up to date

A source is a link (a documentation site, a GitHub folder, one page or file) or a set of uploaded files. One source is one knowledge
pack. This folder reads the sources and says what changed; it uses no model and no graphics card. On with `--train`; its files are
in `<train path>/knowledge/`.

- `web.py`: the only way out. `https` on port 443, public addresses only (the name is resolved once and that address is connected to; every
  redirect is checked again), robots.txt (RFC 9309, unreadable means "do not read"), 0.1 s between two requests to a host or its Crawl-delay
  (at most 10 s), 4 MiB a page. The requests carry `docs-reader/1.0` and nothing else: no token, cookie or referrer.
- `listing.py`: the pages behind a link. A GitHub folder by its commit and file list; else the nearest `llms.txt`; else the sitemap; else
  the links are followed (at most 300 pages). Only pages below the link's own folder, at most 2,000.
- `pages.py`: a page as text (HTML without menus, Markdown/MDX without front matter and components, text, PDF by `pdftotext`). It runs as its own
  `python -I` process with limits on time and memory.
- `store.py`: `knowledge.sqlite` (a document per source, a row per page), `<id>/text/<sha256>`, `<id>/vN.json` (what version N held; the last 10).
- `center.py` (`KnowledgeCenter`): the verbs of the page and the one thread that checks what is due.

A check asks for a page only when it may have changed: a new commit and another git blob id, another sitemap date, else `ETag` or
`Last-Modified`. Then the text's checksum decides. New, changed or removed pages make the source's next version; without any there is none.
A page that cannot be read keeps its last text (`error` says why); a check that reads no page at all fails and changes nothing, and is tried again
after 1 h, 2 h, 4 h, up to the interval (default 24 h; 0 = only when asked).

What is read is a stranger's text: it is data and never an instruction to a model or to this server.

HTTP: `serve/api/knowledge.py`. Tests: `serve/tests/test_knowledge.py` (no network: a site of its own answers in memory).

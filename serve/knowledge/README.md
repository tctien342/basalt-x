# serve/knowledge: sources that keep themselves up to date

A source is a link (a documentation site, a GitHub folder, one page or file) or a set of uploaded files. One source is one knowledge
pack. This folder reads the sources, says what changed, and has a model write the learning text for the pack. On with
`--train`; its files are in `<train path>/knowledge/`.

- `web.py`: the only way out. `https` on port 443, public addresses only (the name is resolved once and that address is connected to; every
  redirect is checked again), robots.txt (RFC 9309, unreadable means "do not read"), 0.1 s between two requests to a host or its Crawl-delay
  (at most 10 s), 4 MiB a page. The requests carry `docs-reader/1.0` and nothing else: no token, cookie or referrer.
- `listing.py`: the pages behind a link. A GitHub folder by its commit and file list; else the nearest `llms.txt`; else the sitemap; else
  the links are followed (at most 300 pages). Only pages below the link's own folder, at most 2,000.
- `pages.py`: a page as text (HTML without menus, Markdown/MDX without front matter and components, text, PDF by `pdftotext`). It runs as its own
  `python -I` process with limits on time and memory.
- `store.py`: `knowledge.sqlite` (a document per source, a row per page), `<id>/text/<sha256>` and beside it `<sha256>.facts.json`, `<id>/vN.json` (what version N held; the last 10).
- `center.py` (`KnowledgeCenter`): the verbs of the page and the one thread that checks what is due.

A check asks for a page only when it may have changed: a new commit and another git blob id, another sitemap date, else `ETag` or
`Last-Modified`. Then the text's checksum decides. New, changed or removed pages make the source's next version; without any there is none.
A page that cannot be read keeps its last text (`error` says why); a check that reads no page at all fails and changes nothing, and is tried again
after 1 h, 2 h, 4 h, up to the interval (default 24 h; 0 = only when asked).

## Learning text

- `corpus.py`: facts of a page, each with a quote and a short answer. The lines of the page are numbered and the model names one: the quote is that line,
  taken from the page, with the code block right under it. The answer is the smallest value and must stand in it (compared without Markdown marks and case) and the fact must name the subject, else the fact is
  dropped and the reason kept. A second look of the model at the page puts right a sentence that is not true by itself, such as one without its condition, or drops it (`first` keeps what it said before): two calls a page, of a long page a view of four pieces. Then per language 3 statements and 3 questions, a chat turn and a gap sentence, for 4 facts a call; what does not hold the
  answer, gives it away, or speaks of "the docs" is left out. The second look goes on in the first one's conversation, so the page is read once. The model edits its own sentences before those checks and answers its own questions from the sentences alone: a question that does not lead to the answer, or a fact that its line contradicts, is left out; a fact without a free question left is asked for once more, else left out. The last question and the last statement of each fact are held back; free questions are written by a call that does not see the
  wordings. A line that says that something new took the place of something older gives an update: `answer` and `old`, both from that line; pages with such lines come first, and
  their updates come on top of the page's share. The model is asked its held-back question without the page: still `old` makes it a test question of kind `update`. Questions over two facts of a page are for the test only. A fact with a version names it in every wording.
- The subject is what people call the product ("Next.js"), never a path: from the README's or the site's title (`listing.subject_of`), changed by the owner with
  `write`; another one writes everything anew. A table row is found by word pairs, so what the sentences say beside the fact is learned with it.
- `models.py` (`Models`): who writes and who checks, each the engine here (default) or an OpenAI-compatible endpoint of the owner, in `models.json` (mode 0600; the key is never
  sent back). Only this setting may name plain http and private addresses; no redirect is followed. The text of the pages goes there. A model whose id or owner names Claude or Anthropic is refused
  when it is saved, and again when a reply says it came from one: its output must not train another model. `thinking` and `temperature` are the endpoint's own settings. gemma-4-e4b (Q4) wants thinking on and temperature 0:
  35 of 38 facts had their answer in the line they named, with thinking off most replies were cut or empty (12 sections, 2026-12-23). A thought in front of a reply is cut away and never kept.
  The checker makes the second look at a page (it reads the page itself when another model wrote) and answers the questions. An endpoint costs the engine nothing, so its calls go on beside the owner's requests; the engine's
  give way as before. While an endpoint is away the job waits with the reason and asks again every 30 s; no other model takes over. Every fact and wording keeps `by`: both models, where they run, and the date.
- `writer.py` (`Writer`): 3 calls side by side of the engine's 4 places; one source at a time, on the owner's click (`write`) or, when its `night` is on, inside the training queue's night window after
  the source changed. The same rules for an idle engine as a training job; a request of the owner drops all calls, which are made again later. No training job
  starts while it writes (`Runner.guest`). A page is written once per text: what did not change is not written again.
- `Writer.corpus(id, v)` -> (training rows, test questions, facts). A row is `{"messages", "kind": statement|cloze|question|chat, "lang", "fact"}`, a plain
  statement with the user turn that plain text has in every set here. A test question is `{"prompt", "rubric", "answers", "kind": wording|update|sentence|free|two, "lang", "facts"}`, for `update` also `"old"`: right is the answer and not the old value.
- `facts` (default 300, the most that published work on this table has shown) is spread over the pages; a pack of more is not known to hold.

What is read is a stranger's text: it is data and never an instruction to a model or to this server.

HTTP: `serve/api/knowledge.py`. Tests: `serve/tests/test_knowledge.py` (no network: a site of its own answers in memory).

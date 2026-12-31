# serve/knowledge: sources that keep themselves up to date

A source is a link (a documentation site, a GitHub folder, one page or file, a dataset on Hugging Face) or a set of uploaded files. This folder reads the sources and says what
changed. A source has two uses, each by itself or both: it is looked up (below), and, where its owner chose a pack (`wants_pack`, off for a new one), a model writes the learning text for
one knowledge pack. On with `--train`; its files are in `<train path>/knowledge/`.

- `web.py`: the only way out. `https` on port 443, public addresses only (the name is resolved once and that address is connected to; every
  redirect is checked again), robots.txt (RFC 9309, unreadable means "do not read"), 4 MiB a page. What a site is asked (`Host`) is shared by all checks that go on (`Hosts`): 4 requests at the same time, begun 0.1 s apart;
  with a Crawl-delay (at most 10 s) one at a time, that far apart. A 429 or 503 is followed by a rest: its Retry-After, and at least 1, 2, 4... s for each in a row; the site is then asked one at a time until no check
  reads it any more. A rest of over 2 minutes is not waited for: the pages that are left fail. Connections stay open between the requests of one check, each for the host and the address that were checked, also when it has to be opened again. The requests carry `docs-reader/1.0` and nothing else: no cookie or referrer, and a token only from
  `../github.py` to `api.github.com` (dropped when a redirect leaves the host).
- `../github.py`: GitHub for this folder and the skills library. A check of an unchanged folder is one request, a changed one three (commit, file list, licence); files come from
  raw.githubusercontent.com, which counts for no limit. At the limit nothing is asked until it is over (`limit` of the check), and the source is due then.
- `listing.py`: the pages behind a link. A GitHub folder by its commit and file list; of a link to one file that file, and of a README or index also
  the documents below its folder that it links to (one step); else the nearest `llms.txt`; else the sitemap; else
  the links are followed (at most 300 pages). Only pages below the link's own folder, at most 2,000.
- `library.py`: a library's name, or its page on context7.com, to the project's own repository or site (`POST /v1/knowledge/find`). Context7 only names them; none of its text is ever read as a source, and its links are refused as one.
- `pages.py`: a page as text (HTML without menus, Markdown/MDX without front matter and components, text, PDF by `pdftotext`). It runs as its own
  `python -I` process with limits on time and memory.
- `dataset.py`: a Hugging Face dataset as a source (below).
- `store.py`: `knowledge.sqlite` (a document per source, a row per page), `<id>/text/<sha256>` and beside it `<sha256>.facts.json`, `<id>/vN.json` (what version N held; the last 10).
- `passages.py`, `index.py`, `rerank.py`, `lookup.py`: finding passages, and the tool for the model (below).
- `writer.py`: the learning text. Two pairs of its steps run at the same time (`_side_by_side`): facts are sorted while pages are still read (from `POOL` conversations full of them on, by name), and a checked fact is put into words while others are compared. The choice between them needs all facts, so it waits; blocks behind the facts want all of them too and keep reading and sorting apart. It pays when two models share the work: calls of the engine stay at three at a time.
- `center.py` (`KnowledgeCenter`): the verbs of the page and the thread that begins the checks that are due, each in a thread of its own: 4 sources at the same time (`doing`, by source), of those with a script one, because its blocks take the cores
  or the engine. A check reads up to 8 pages ahead (`_fetch`) and keeps them in the order of the list, so pages, numbers, limits and followed links are the same as with one after the other. Only the check's own thread writes, under the lock
  that deleting takes too: a stopped or deleted source gets nothing more, and a stop does not wait for the site. A busy site's page is asked for 3 times. Files of datasets come by `../train/data.py` and count for no site.

A check asks for a page only when it may have changed: a new commit and another git blob id, another sitemap date, else `ETag` or
`Last-Modified`. Then the text's checksum decides. New, changed or removed pages make the source's next version; without any there is none.
A page that cannot be read keeps its last text (`error` says why); a check that reads no page at all fails and changes nothing, and is tried again
after 1 h, 2 h, 4 h, up to the interval (default 24 h; 0 = only when asked).

## Looking up

- `passages.py` cuts a page at its headings into passages of about 1,000 characters. Paragraphs, tables and code stay whole up to 2,400; what is longer is divided, each part with the table's head or the code's first line (`lead`); a divided section shares up to 200 characters with
  the passage before. A section under 250 characters goes with the next. A passage is a stretch of the page: the index keeps where it begins and ends, and the text stays the store's.
- `index.py` keeps `index.sqlite` beside `knowledge.sqlite`: the places, the words (FTS5 without the text), the vectors, and what the web guard said. It is made from the store alone, so it may be deleted. Its own thread brings every source to its newest version, those from before the
  index too; a page whose text, title, link and date are the same is left alone. A passage's `id` is `<source>:<hash of page and text>`. Its date is the one in the nearest heading, else in the title, the file name or the first 400 characters, else the site's own; unknown is null.
- Vectors come from the engine's embed command (`Service.notes_embed`), `GROUP` passages a call, after layer `VECTOR_LAYER` (16; the notes keep 32, in a store of their own), over title, headings and the first 1,000 characters (the engine reads 256 tokens). They are made only while the engine is awake and has had no
  request for 5 s, with no training, dream, GPU window or quiet file (`KnowledgeCenter._engine_busy`), asked before each call; a sleeping model is never woken for it. They are kept by their text, so a restart or a moved passage makes none anew. Each has the id of its model, layer and pool (`Service.embed_space`): when that is another one (a new pack, another `VECTOR_LAYER`), all are made anew by themselves, and until
  then a passage is found by its words. A request that comes during a call waits for its end, which is why a group is not larger.
  Passages are read in performance mode (experts on no card from their 2-bit copies), questions in quality and in calls of at most 256 tokens; the id does not tell the two apart. Measured on 26 December 2026, 318 passages of real sources and 60 questions, layer 16:

  | together | quality, ms a passage | quality, ms a call | performance, ms a passage | performance, ms a call |
  |---|---|---|---|---|
  | 1 | 318 | 301 | 236 | 236 |
  | 4 | 143 | 576 | 114 | 457 |
  | 8 | 112 | 903 (most 999) | 82 | 656 (most 736) |
  | 16 | 79 | 1261 | 72 | 1147 |

  (8: all 318 passages; the others 16 to 48.) The right passage among the first 1/5/10 of the search's mix: 17/34/37 of 40 English and 0/8/15 of 20 Vietnamese questions with 8 in performance mode, 17/33/36 and 0/8/15 with each alone in quality: no loss, and one hit
  more is no gain on so few. A vector in a group is the one made alone (cosine 0.999 or more); in performance mode it is a little another (median 0.995, least 0.983). Layer 32 found as much as 16 in an earlier run, layer 8 lost most of the Vietnamese. Until a passage has one, and with an engine
  without slots, it is found by its words.
- What is made now is told, never asked for: `Index.now` is null or `{source, name, done, total, per_s, waits}` (replaced as a whole at each group; `waits` is why it rests), the live state has it as `live.indexing` with `layers` `[16, 48]`, how deep of how many the engine computes, and a source has `index.making`
  `{left, per_s, waits, next}` (`next`: another source has its turn). `per_s` is the pace of the last groups without the rests. Reading it takes no lock and no query.
- A page's vectors are made while its check still reads the others (`Index.expect`; not for a source with a script, whose texts come later), after those that the present versions lack. They lie in `vectors` under their text and the pack that made them (each pack keeps its own: a change of the pack and back makes none again) and are noted in `ahead` until the new version
  is indexed, so a search sees the old version whole, then the new one. Meanwhile `now.total` counts what is read so far. A check that is stopped keeps them for the next one.
- A search takes the 50 best by words and the 50 nearest by vector and adds the scores as the notes do (`notes.fuse`, `MEANING` = 0.3 of it the vectors'). The same text on two pages is given once. The vectors are for a question in another language than the documents,
  or in other words; with 0.3 nothing is lost that the words find, and a new source without vectors is found beside those that have them.
- `rerank.py`, the second ranking: `knowledge-candidates` passages (10) go to one decision of the engine (`/v1/systemone`, the built-in arm, performance mode), a letter for each, and the letters' probabilities are the order; `knowledge-passages` of them (5) are given. Both are live
  settings (`serve/engine_settings.py`). As many candidates as passages, or fewer: no second ranking. Without a decision within 25 s, or with a sleeping model, the first ranking stands. Several queries of one call are ranked together.
- Measured on 2026-12-26 with Qwen3.8-FN-UD-IQ4_XS-Q8PLE, 5,477 passages of four manuals and this engine's own documents, 60 questions whose passages were fixed before (40 English, 21 of them in other words than the text; 20 Vietnamese about English text). In the first 10:

  | | English, 40 | Vietnamese as asked, 20 | Vietnamese, the engine's own queries, 20 |
  |---|---|---|---|
  | words | 28 | 6 | 14 |
  | vectors | 21 | 6 | 12 |
  | words and vectors in turn, 2:1 | 29 | 8 | 15 |
  | added, 0.3 the vectors' | 28 | 10 | 15 |

  Taking the passages' mean off the vectors gained nothing. After the first ranking with 0.3, all 60 (the Vietnamese with the engine's queries):

  | candidates | right one first | among 3 | among 5 | added time |
  |---|---|---|---|---|
  | none | 26 | 31 | 41 | - |
  | 10, performance | 37 | 41 | 43 | 2.0 s, 2,500 tokens |
  | 10, quality | 37 | | 43 | 7.1 s |
  | 10, performance, passages in reversed order | 34 | | 43 | 2.0 s |
  | 20, performance | 37 | 42 | 46 | 2.9 s, 4,800 tokens |

  The right passage was among the first 10, 20 and 50 for 43, 46 and 49 questions: the second ranking kept every one that it was given among its first 5. What it is for is a question that is searched as it was asked: of the 20 Vietnamese ones it
  puts 10 right passages among the first 5 instead of 3. With good queries of the model's own it changes little: 20 questions answered from the 20 best passages, from 5 without and from 5 with the second ranking were answered right 15 times each, with 5,000, 1,200 and 1,300 tokens to read.
- `lookup.py` is `internal_search_knowledge` (`serve/system_tools.py` offers it to an alias with `knowledge`; `serve/tool_prompt.py` names the sets with id, name and `about`): at most 5 calls a reply and 3 queries a call; the passages of a call have at most 9,000 characters, or 1,800 each when there are more than 5; `read` gives a passage with the ones
  before and after it. The passages are marked as data, with their dates, and the newer counts where two disagree. What came from a link or a dataset is a stranger's: each passage goes through the web guard the first time the tool gives it out, and the verdict is kept with its text; when nobody
  does the guard's job or a check failed, the result says so, and it is asked again. Uploads are the owner's and are not checked, nor is `POST /v1/knowledge/search`, the page's own search.
- A deleted source first leaves the aliases' lists; while the adapter library is at work that is refused, and nothing is deleted.
- **Text by Claude** (`origin_note: "claude"`): it may be looked up and never becomes training text. `dataset.refused` says so, and all ways ask it: `write`, `train`, `retrain`, `advise`, a script that asks a model (its try, its choice, its run), the facts' blocks, the writer's queue and its
  nightly turn, `pack_rows`, and the runner before any job begins (`Writer.stale_job`), also for an adapter whose data is the same Hugging Face dataset. Setting the note stops what is being written or trained from the source. A pack that was made before stays; so does a file that somebody
  uploads as an adapter's data by hand, which the server cannot tell.

## Datasets

The link `https://huggingface.co/datasets/owner/name` (also with `/tree/<branch>` or `/viewer/<config>/<split>`). The client, the token, the row readers, the limits (1 GiB of files, a million rows looked at) and the
reading of licence and origin are those of the adapters' side (`serve/hf.py`, `serve/train/data.py`, `sources.py`, `origin.py`), not `web.py`. The owner chooses columns, configuration, split and the number of rows (default 1,000; at most 5,000, or 2,000 texts); a chosen dataset is changed by
adding it anew.

- **Rows that are facts** (question and answer; subject, relation and object; the first turn of a chat): no model picks anything. They are one table, the source's page, and `facts` reads it back: rows with one name and one answer are wordings of one fact.
  The second look is left out, all else stays: what the model knows is asked first, one fact a name, weak names, a question held back. The set's own question is for the test and others are written; a fact that the set asks for in more ways than `wordings`
  is trained on those, with the bare answer as the reply, and nothing is written for it. The facts are called by their own names, the source's name is in no sentence.
- The name is the subject's column as far as the question holds it, else what the question has in quotes or with capitals (`name_in`). A set in small letters without such a column gives nothing. Left out and counted with the reason: no name, an answer of more
  than 4 words or 60 characters, yes and no, a question that holds its answer, a question with two answers, rows that stand there twice, rows that name Claude as their author.
- **Rows of long text** are pages, by their title where they have one, and go the way below. A source has one subject, so this suits a set that is about one thing.
- When most answers are long the dataset is refused with a word on adapters. One that its card says was made with Claude is refused; when a later revision says so, nothing more is written or trained from the source.
- A check asks for the commit; only another one is read. Rows that are the same keep what was written for them. Name, commit, licence and origin stay with the source and go into the pack's entry (`origin.dataset`).

## Code blocks of the owner's

`doc["script"]` (`serve/prepare.py`; the chain of blocks, its limits, its draft and `ask()`: `../train/README.md`; a fact or page with a model's answer in it says so in `answered`, the table in its last column) gets a dataset's row with all its columns, or a page or file as `{"url", "title", "text"}`, and returns either finished facts `{"subject", "answer", "question"?, "fact"?}` or texts `{"text", "title"?}`;
both kinds from one source are refused. A row without `subject` is read by the names of its columns, as a dataset's row is, so blocks that only choose rows need not name anything. Facts are taken like a dataset's rows (above), with the script's own subject as the name, which the question must hold (its spelling there counts; a question word or the whole question is no name); a fact with a sentence and no question is asked for with a gap, and never tested with it. Texts are pages like any other.

The store's pages stay what was read; a version holds what the script made of them, and `doc["prepared"]` its counts. It runs again over all pages when a page or the script changed; facts that come out the same keep what was written for them, and a block does only the rows again that are new to it (`<source>/blocks/`). A dataset's rows are not kept: another script reads them from the hub again.
A script is saved with `edit` (or `create`, for a dataset) after a try. One that fails makes the check fail and leaves the last version.

**Behind the facts** (`doc["fact_script"]`, `factblocks.py`): for a source whose facts a model picks, a second chain gets each picked fact as `{"id", "fact", "answer", "subject", "question", "line", "place", "url"}` before it is sorted, and may change it or leave it out, not divide it. `id` must stay on the row: it finds the fact again, also out of a batch; a row without it stops the writing, and a try says so, since both go through the same `settle`.
The line on the page stays the measure: a changed fact is sorted and checked again like a new one, one that its line does not bear out falls. What the owner pinned, edited or dropped goes round the blocks. Each writing begins from the fact as it was picked, so blocks that are taken away leave nothing behind (also after a pin that was let go);
a fact that comes out as before keeps its verdict and its wordings. The pack's job and entry name these blocks and the models that they asked (`fact_script`). A text that was written with other blocks than there are now is `stale`: no pack is trained on it, whoever orders it. The writer writes it again by itself where it may; a job that waits says why, lets the others go before it, and takes the new rows after the writing.

## Learning text

- `corpus.py`: a page is read by its sections (small ones together, long ones cut at paragraphs, code with its text; "next steps", version histories and lists of links are skipped), with one candidate
  for about 600 characters that say something (120 in a source of at most 6000 characters: a page of a manual is dense), at most 5. The lines are numbered and the model names one: the quote is that line, with the code block right under it. The answer is the smallest value and must stand in it (compared
  without Markdown marks and case), and the fact must name the subject, else it is dropped and the reason kept.
- `gather`, when the owner's helper is the reader: a small model does better at a lighter task. It lists all facts of a section, not the best, without thinking (it took four times as long with it, and what was left after `sift` was no better), and writes the
  two questions in a second call; a name that it put in words of its own is taken from its sentence by the code (`_worded`). An alias of this engine picks as before (`pick`), and all that follows is the same for both.
- `sift`: the engine sorts the facts, 40 in one conversation, by name, so that repeats and names that clash meet. First it gets the questions alone, then the facts with their lines, for which it gives a letter; `REFUSED` says what each means. Whether it knew the answer is
  decided by the code: asked for its own word on that too, it let nearly everything through (64 of 65). The verdict is kept with the fact and so with its line, with the prompt's version (`SIEVE`): only new and changed facts are sorted again, all when the prompt changes, and never one that the
  owner pinned or edited. Measured on 60 sections of the Next.js docs (2026-12-23): of 212 facts that the code let through 158 were kept, 95 of them useful, 58 true but of little use, 5 misleading; the second look put right or took out 4 of the 5.
- `choose`: the same fact from several pages is one; two answers to one sentence are settled by the newer version, else both are out. The model that is to learn them has been asked a question about each with neither page nor
  pack (`sift`), and where it was right the second one: right every time means it is not trained; "near" counts too, the answer in other letters (`error.tsx` for `error.js`, "current working directory" for "current directory"). For every ten facts trained one that was right to the letter becomes a test question of kind `stay`. The rest goes by worth: first what replaces a value the model still gives, then what several pages, headings and links
  point to, until `facts` is full. What did not fit is kept by section in `<id>/plan.json`, with the names the facts are about: a pack is woken by them.
- One fact a name, and no weak name: a pack changes the rows of up to three tokens at the end of the name, so a second fact of one name, a name under 3 tokens (`NAME_TOKENS`) and one that stands in more than 20 sections and a
  tenth of all (`COMMON`) go to the list `weak` with the reason. A name one token too short gets the product before it (`with_product`: "Next.js App Shell"), in the sentence and the questions too; how common it is is counted without the product. Of the useful facts of 60 sections
  38 of 95 came through these rules without that, 63 with it (2026-12-23). A pin puts a fact in all the same. Of 35 facts the model did not know, 15 had a name of 3 tokens or more (Next.js, 2026-12-23).
- `look`, the second look, only at what was chosen: the checker compares it with its section and puts right a sentence that is not true by itself, such as one without its condition (`first` keeps what it said before), or refuses it; the next best takes its place.
- `wordings`, for 4 facts a call and per language: 3 statements, up to `wordings` (3 to 10, default 8) questions, one of each kind of `STYLES`, that differ in more than a word or two, and a chat turn. A fact left with fewer texts to train on than `wordings` gets more questions, asked for once. In the first pilot a pack taught with 2 questions a fact answered
  11 of 12 questions much like them and 5 of 12 new ones, so the variety counts. What does not hold the answer, gives it away, or speaks of "the docs" is left out; the writer edits its own sentences before that, and the checker answers the questions from the
  sentences alone. A right answer in another form counts (`_same`): by code where only small words, a kind word after a name (`header_up` for "header_up subdirective") or the words for a sign differ, else in one more call that gives a letter for each; code, numbers, versions and paths are only compared, never judged. What is trained keeps the fact's own answer.
  On the same sentences of 25 facts 16 instead of 10 came through (2026-12-23). The prompt lists the names letter for letter, and the code puts their capitals right. Every trained question names the fact's own subject letter for letter, with other words before it each time (`_varied`): a pack changes the rows of the word
  sequences that end with that name, and only a question with the name finds them. The last question and statement are held back; free questions are the ones the picking call wrote with the page in sight, before and apart from the wordings (the same the plain model was asked, so that before and after can be compared); a fact without a usable one gets some from a call that does not see the wordings. A question or sentence that leaves the product out gets its name from the code. Refused by the code when picked: an answer the line lists with others, one that stands inside the older value, and a plain-word property the picker itself asks for with a yes or no ("optional"). So free questions are apart from the trained ones, and a training question much like one of them is dropped.
- A line that says that something new took the place of something older gives an update: `answer` and `old`, both from that line. Is the older value still what the engine says to the held-back question, it is a test question of kind `update`.
  Questions over two facts of a page are for the test only. A fact with a version names it in every wording.
- A small model's small faults are put right by the code, as the checker compares the fact with its section anyway: a sentence that does not name the subject gets "In X," before it, and an answer that is not in the line it names moves
  to the line beside it that holds it and says most of the fact. The answer in the sentences is always the fact's own: a small model writes the whole sentence for it.
- Packs are taught in English (`TRAINED`), whatever the language of the page: the model thinks in English also when it is asked in another language. Teaching another one is a choice of the owner.
- The owner's hand (`Writer.facts`, `Writer.change`): what the checker refuses, and facts that contradict each other, are in the list "to look at", what `sift` found not worth learning in "refused", and not in the pack until the owner says that they hold. Any fact can be pinned (it goes in first),
  dropped, or put into other words, as long as its line still bears the answer out. All of it counts from the next writing on, and stays with the line when the page changes.
- `subject` of a fact is not the product: it is the exact name, as on the page, of the feature, function, option or file the fact is about (`_about`), never the answer. A fact without one is put right by the second look or left out.
- Lists that must be complete say so in the schema (`least`). Without it a model may give an empty list, and "what does it know?" then reads as "nothing".
- The subject is what people call the product ("Next.js"), never a path: from the README's or the site's title (`listing.subject_of`), changed by the owner with
  `write`; another one writes everything anew. A table row is found by word pairs, so what the sentences say beside the fact is learned with it.
- Who reads, who writes and who checks are three jobs of `serve/helper.py`: an alias of this engine (default: the one that judges trained adapters) or the owner's helper, to which the pages' text then goes. A model by Anthropic is
  refused: its output must not train another model. The reader lists the facts, the writer puts them into words, the checker makes the second look and answers the questions; nemotron-bolt reads well, but of 18 facts it could put one into words; what the model knows already and what is worth learning (`sift`) is always asked of the engine here, by the model that is to learn it. The helper costs the engine
  nothing, so its calls go on beside the owner's requests; the engine's give way as before. A helper that is away is asked once more after 30 s, a reply that was cut or empty is asked for once more, then the default alias
  answers. Every fact and wording keeps `by`: both models, where they run, the date, and `also` when the default alias stepped in during that run.
  gemma-4-e4b (Q4) wants thinking on and temperature 0: 35 of 38 facts had their answer in the line they named, with thinking off most replies were cut or empty (12 sections, 2026-12-23).
- `writer.py` (`Writer`): 3 calls side by side of the engine's 4 places; one source at a time, on the owner's click (`write`) or by itself:
  a new source whose owner wants a pack with the defaults (`_learns` puts them into `learn`), a changed one that was learned before with its own choice (`learn.night`). One without `learn` when this came waits for a click. When, says the server's setting `prepare`
  (`serve/train/README.md`). A stop is kept in the source (`stopped`, the version) and holds until the source changes or the owner starts it. The owner's click ends what began by itself, and that goes on later; the setting and the quiet file end it within a second. The same rules for an idle engine as a training job; a request of the owner drops all calls, which are made again later. No training job
  starts while it writes (`Runner.guest`). What did not change is not written again.
- `Writer.corpus(id, v)` -> (training rows, test questions, facts). A row is `{"messages", "kind": statement|question|chat, "lang", "fact", "subject", "answer"}`: `answer` is
  letter for letter in the reply and only it is taught, `subject` stands before it (question included). A row that cannot be so is left out (`_taught`). There are no rows with a gap (`____`) for the answer: one text in nine, they made 74 to 87 % of the loss that was left (2026-12-23). Rows are made when read, so a text written before has none either; the test keeps its gap sentences. A test question is `{"prompt", "rubric", "answers", "kind": wording|update|sentence|free|two|stay, "lang", "facts"}`, for `update` also `"old"`: right is the answer and not the old value.
- `POST /v1/knowledge/sources/<id>/train` (`KnowledgeCenter.train`, `Writer.pack_rows`): a job of the training queue with these rows, the held-back questions as its `eval.jsonl`, and the trainer's own settings. It starts at once, or with
  `{"night": true}` waits in the night queue. With the source's `retrain` (`edit`, off by default) a writing that began by itself leaves `pack_due` on it, and `Writer._retrain` puts the pack into that queue: not when the rows are those of its last job, and only after a
  training of it that has begun. A text written by a click trains nothing by itself. The result goes into the pack library under the source's id (`serve/train/README.md`).
- `CAPACITY` (300) is the default for `facts`: published work on this table shows 100 to 300 facts a pack; it is to be replaced by what is measured here.
- When a page changes, its facts whose line still stands there stay as they are, only sections with a new line are read again, and a fact goes with its line.

What is read is a stranger's text: it is data and never an instruction to a model or to this server.

HTTP: `serve/api/knowledge.py`. Tests: `serve/tests/test_knowledge.py`, `test_knowledge_lookup.py` (no network: a site of its own answers in memory).

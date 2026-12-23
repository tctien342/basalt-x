"""Ready-made code blocks (serve/blocks.py): the usual steps between a source and the training, as text that the owner opens and changes. A line NAME = value at the top of a block
is a setting: the page shows it as a field. COLUMN is filled in with a column of the rows at hand. Each works on any row and leaves the columns it does not name as they are; those with
a "for" make what a pack or an adapter takes. serve/tests/test_ready.py runs every one of them."""
from __future__ import annotations

# "group": what it is for on the page. "for": only there. "batch": rows at a time, 0 all; without it a row at a time.
READY = [
    {"id": "facts", "name": "Make facts", "group": "Shape", "for": "pack", "what": "Three columns become a fact: the name that wakes it, a question with that name in it, a short answer", "text": '''SUBJECT = "title"
QUESTION = "Who wrote {title}?"  # with columns in braces
ANSWER = "author"

def prepare(row):
    if not row.get(SUBJECT) or not row.get(ANSWER):
        return None
    return {"subject": str(row[SUBJECT]), "question": QUESTION.format_map(row), "answer": str(row[ANSWER])}
'''},
    {"id": "texts", "name": "Make texts", "group": "Shape", "for": "pack", "what": "Longer texts that a model picks the facts from", "text": '''COLUMN = "text"
TITLE = "title"  # its column, may be missing

def prepare(row):
    return {"title": str(row.get(TITLE) or ""), "text": str(row[COLUMN])}
'''},
    {"id": "chats", "name": "Make chats", "group": "Shape", "for": "lora", "what": "Columns become a chat: a prompt, an answer and, if wanted, a system text", "text": '''PROMPT = "question"
ANSWER = "answer"
SYSTEM = ""  # its column, or empty

def prepare(row):
    turns = [("user", row[PROMPT]), ("assistant", row[ANSWER])]
    if SYSTEM and row.get(SYSTEM):
        turns.insert(0, ("system", row[SYSTEM]))
    return {**row, "messages": [{"role": r, "content": str(t)} for r, t in turns]}
'''},
    {"id": "rename", "name": "Rename columns", "group": "Shape", "what": "Gives columns other names and drops those you do not want", "text": '''NAMES = "old_name: new_name, other: text"  # old: new, with commas
KEEP_OTHERS = True

def prepare(row):
    names = dict(p.split(":", 1) for p in NAMES.split(",") if ":" in p)
    names = {a.strip(): b.strip() for a, b in names.items()}
    out = {b: row[a] for a, b in names.items() if a in row}
    if KEEP_OTHERS:
        out = {**{k: v for k, v in row.items() if k not in names}, **out}
    return out
'''},
    {"id": "clean", "name": "Clean text", "group": "Shape", "what": "Takes out HTML tags, links and doubled spaces", "text": '''import html, re

COLUMN = "text"
LINKS = True  # take links out too

def prepare(row):
    text = html.unescape(re.sub(r"<[^<>]{1,300}>", " ", str(row.get(COLUMN) or "")))
    if LINKS:
        text = re.sub(r"https?://\\S+", "", text)
    text = re.sub(r"[^\\S\\n]+", " ", text)
    text = re.sub(r" ?\\n ?", "\\n", text)
    return {**row, COLUMN: re.sub(r"\\n{3,}", "\\n\\n", text).strip()}
'''},
    {"id": "cut", "name": "Cut into pieces", "group": "Shape", "what": "A long text becomes several rows, cut between paragraphs", "text": '''COLUMN = "text"
MOST = 4000  # characters of a piece

def prepare(row):
    parts, piece = [], ""
    for para in str(row.get(COLUMN) or "").split("\\n\\n"):
        while len(para) > MOST:                     # one paragraph alone is too long: at a space
            at = para.rfind(" ", MOST // 2, MOST)
            at = at if at > 0 else MOST
            parts, piece, para = parts + ([piece] if piece else []) + [para[:at]], "", para[at:].lstrip()
        if piece and len(piece) + len(para) + 2 > MOST:
            parts, piece = parts + [piece], ""
        piece = f"{piece}\\n\\n{para}" if piece else para
    return [{**row, COLUMN: p.strip()} for p in parts + [piece] if p.strip()]
'''},
    {"id": "length", "name": "Filter by length", "group": "Choose", "what": "Leaves out texts that are too short or too long", "text": '''COLUMN = "text"
LEAST = 50  # characters
MOST = 8000

def prepare(row):
    return row if LEAST <= len(str(row.get(COLUMN) or "").strip()) <= MOST else None
'''},
    {"id": "pattern", "name": "Filter by pattern", "group": "Choose", "what": "Keeps or leaves out rows whose text matches a regular expression", "text": '''import re

COLUMN = "text"
PATTERN = "(?i)as an ai language model"  # a regular expression
KEEP = False  # on: only those that match

def prepare(row):
    found = re.search(PATTERN, str(row.get(COLUMN) or "")) is not None
    return row if found == KEEP else None
'''},
    {"id": "language", "name": "Filter by language", "group": "Choose", "what": "Keeps one language, told by its script or its commonest words", "text": '''import re, unicodedata

COLUMN = "text"
LANGUAGE = "en"  # en vi fr de es pt it id, or ja ko zh ru ar hi th

WORDS = {
    "en": "the and of to is in that for with are you this", "vi": "và là của có không được cho các một những người để với trong",
    "fr": "le la les des est une dans que pour et vous qui", "de": "der die das und ist nicht ein eine mit für zu den",
    "es": "el los las que una es para por con del como y", "pt": "o os que uma não para com do da em como é",
    "it": "il che di una per non sono con della è gli del", "id": "yang dan di untuk dengan ini itu dari adalah tidak dalam pada",
}
SCRIPTS = {"ja": "[\\u3040-\\u30ff]", "ko": "[\\uac00-\\ud7af]", "zh": "[\\u4e00-\\u9fff]", "ru": "[\\u0400-\\u04ff]",
           "ar": "[\\u0600-\\u06ff]", "hi": "[\\u0900-\\u097f]", "th": "[\\u0e00-\\u0e7f]"}

def language(text):
    letters = sum(c.isalpha() for c in text)
    for name, script in SCRIPTS.items():
        if letters and len(re.findall(script, text)) > (0.1 if name == "ja" else 0.3) * letters:
            return name
    words = re.findall(r"[^\\W\\d_]+", text.lower())
    score = sorted((sum(w in set(common.split()) for w in words), name) for name, common in WORDS.items())
    return score[-1][1] if score[-1][0] >= max(1, 0.04 * len(words)) and score[-1][0] > score[-2][0] else None

def prepare(row):
    text = unicodedata.normalize("NFC", str(row.get(COLUMN) or "")[:4000])
    return row if language(text) == LANGUAGE else None
'''},
    {"id": "doubles", "name": "Remove doubles", "group": "Choose", "batch": 0, "what": "Of rows with the same text, whatever its spaces and capitals, the first stays", "text": '''COLUMN = "text"  # empty: the whole row

def prepare_rows(rows):
    seen, out = set(), []
    for row in rows:
        text = str(row.get(COLUMN) if COLUMN else sorted(row.items()))
        key = " ".join(text.lower().split())
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out
'''},
    {"id": "near", "name": "Remove near doubles", "group": "Choose", "batch": 0, "what": "Leaves out a text that shares most of its word groups with an earlier one", "text": '''import re

COLUMN = "text"
SAME = 0.7  # share of groups of four words, from 0 to 1

def prepare_rows(rows):
    where, sizes, out = {}, [], []
    for row in rows:
        words = re.findall(r"\\w+", str(row.get(COLUMN) or "").lower())
        groups = {tuple(words[i:i + 4]) for i in range(max(1, len(words) - 3))}
        shared = {}
        for g in groups:
            for n in where.get(g, ()):
                shared[n] = shared.get(n, 0) + 1
        if any(k / (len(groups) + sizes[n] - k) >= SAME for n, k in shared.items()):
            continue
        for g in groups:
            at = where.setdefault(g, [])
            if len(at) < 50:                        # a phrase that is everywhere says nothing
                at.append(len(sizes))
        sizes.append(len(groups))
        out.append(row)
    return out
'''},
    {"id": "sample", "name": "Take a sample", "group": "Choose", "batch": 0, "what": "So many rows from all over, always the same ones", "text": '''import random

ROWS = 1000
SEED = 1

def prepare_rows(rows):
    some = random.Random(SEED).sample(range(len(rows)), min(ROWS, len(rows)))
    return [rows[n] for n in sorted(some)]
'''},
    {"id": "balance", "name": "Balance", "group": "Choose", "batch": 0, "what": "The same number of rows at most for each value of a column", "text": '''import random

COLUMN = "category"
MOST = 0  # rows of each value; 0: as many as the rarest has
SEED = 1

def prepare_rows(rows):
    of = {}
    for n, row in enumerate(rows):
        of.setdefault(str(row.get(COLUMN)), []).append(n)
    most = MOST or min(map(len, of.values()))
    pick = random.Random(SEED)
    some = [n for part in of.values() for n in pick.sample(part, min(most, len(part)))]
    return [rows[n] for n in sorted(some)]
'''},
    {"id": "join", "name": "Join rows", "group": "Shape", "batch": 0, "what": "Rows with the same key become one row with the columns of all", "text": '''KEY = "id"
BETWEEN = "\\n"  # between two texts of one column

def prepare_rows(rows):
    out = {}
    for row in rows:
        one = out.setdefault(str(row.get(KEY)), {})
        for k, v in row.items():
            if k not in one or one[k] in (None, ""):
                one[k] = v
            elif isinstance(v, str) and v and v not in str(one[k]).split(BETWEEN):
                one[k] = f"{one[k]}{BETWEEN}{v}"
    return list(out.values())
'''},
    {"id": "translate", "name": "Translate", "group": "Ask a model", "what": "A model puts a column into another language", "text": '''COLUMN = "text"
LANGUAGE = "Vietnamese"

def prepare(row):
    text = str(row.get(COLUMN) or "")[:8000]
    if not text.strip():
        return None
    said = ask(
        f"Translate the text into {LANGUAGE}. Keep names, numbers, code and line breaks. Only the translation, nothing else.\\n\\n{text}",
        max_tokens=4000,
    )
    return {**row, COLUMN: said}
'''},
    {"id": "rewrite", "name": "Rewrite", "group": "Ask a model", "what": "A model writes a column anew, the way you say", "text": '''COLUMN = "text"
HOW = "in plain, short sentences, with nothing added"

def prepare(row):
    text = str(row.get(COLUMN) or "")[:8000]
    if not text.strip():
        return None
    return {**row, COLUMN: ask(f"Write this text anew {HOW}. Only the new text, nothing else.\\n\\n{text}", max_tokens=4000)}
'''},
    {"id": "judge", "name": "Keep what a model approves", "group": "Ask a model", "what": "A model reads each row and says yes or no to your question", "text": '''COLUMN = "text"
QUESTION = "Is this text complete, correct and useful to learn from?"

SAYS = {"type": "object", "properties": {"why": {"type": "string"}, "yes": {"type": "boolean"}}, "required": ["why", "yes"], "additionalProperties": False}

def prepare(row):
    said = ask(f"{QUESTION} Say why in one short sentence, then yes or no.\\n\\n{str(row.get(COLUMN) or '')[:8000]}", schema=SAYS, max_tokens=300)
    return row if said["yes"] else None
'''},
    {"id": "ask-facts", "name": "Ask for a fact", "group": "Ask a model", "for": "pack", "what": "A model puts one question about a text, with a short answer", "text": '''COLUMN = "text"
SUBJECT = "title"  # the name that must stand in the question

FACT = {"type": "object", "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
        "required": ["question", "answer"], "additionalProperties": False}

def prepare(row):
    name = str(row[SUBJECT])
    got = ask(f"Ask one question about this text that has the name {name} in it, with an answer of a few words from the text.\\n\\n{str(row[COLUMN])[:6000]}", schema=FACT)
    return {"subject": name, **got}
'''},
    {"id": "ask-chats", "name": "Ask for a chat", "group": "Ask a model", "for": "lora", "what": "A model makes a question and its answer from a text", "text": '''COLUMN = "text"
KIND = "a question that a reader would have, and a full answer from the text alone"

CHAT = {"type": "object", "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
        "required": ["question", "answer"], "additionalProperties": False}

def prepare(row):
    got = ask(f"Write {KIND}.\\n\\n{str(row[COLUMN])[:6000]}", schema=CHAT, max_tokens=2000)
    return {"messages": [{"role": "user", "content": got["question"]}, {"role": "assistant", "content": got["answer"]}]}
'''},
    {"id": "held", "name": "Hold rows back", "group": "Split", "for": "lora", "batch": 0, "what": "Chooses which rows are never learned from and only tell how it goes; else they are drawn for you", "text": '''import random

PERCENT = 10
BY = ""  # a column: rows with the same value stay together
SEED = 1

def prepare_rows(rows):
    names = sorted({str(row.get(BY)) if BY else str(n) for n, row in enumerate(rows)})
    held = set(random.Random(SEED).sample(names, round(len(names) * PERCENT / 100)))
    return [{**row, "held_out": (str(row.get(BY)) if BY else str(n)) in held} for n, row in enumerate(rows)]
'''},
    {"id": "own", "name": "Your own code", "group": "Your own", "what": "An empty block, a row at a time", "text": '''def prepare(row):
    # return None to leave the row out, a dict, or a list of dicts
    return row
'''},
    {"id": "own-rows", "name": "Your own code, many rows", "group": "Your own", "batch": 0, "what": "An empty block that sees all rows, or so many at a time", "text": '''def prepare_rows(rows):
    # rows is a list of dicts; return those that go on
    return rows
'''},
]


def of(kind: str) -> list[dict]:
    """The blocks for a pack or an adapter ("lora")."""
    return [{k: v for k, v in b.items() if k != "for"} for b in READY if b.get("for", kind) == kind]

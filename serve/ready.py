"""Ready-made code blocks (serve/blocks.py): the usual steps between a source and the training, as text that the owner opens and changes. A line NAME = value at the top of a block
is a setting: the page shows it as a field. COLUMN is filled in with a column of the rows at hand. A column may hold the turns of a chat. Each works on any row and leaves the columns it does not name as they are; those with
a "for" make what a pack or an adapter takes. serve/tests/test_ready.py runs every one of them."""
from __future__ import annotations

import json
import re

# pieces that several blocks share: each block is a text of its own that the owner can read and change
BLANK = r'''
def blank(value):                                   # an empty cell, however the file writes it
    return value is None or value != value or not str(value).strip()
'''
TEXT_OF = r'''
def text_of(value):                                 # a text, or the turns of a chat
    if isinstance(value, list):
        return "\n".join(str(m.get("content", m.get("value")) or "") if isinstance(m, dict) else str(m) for m in value)
    return "" if value is None or value != value else str(value)
'''
SPOKEN = r'''
def text_of(value):                                 # a text, or the turns of a chat without its system text, which many share
    if isinstance(value, list):
        return "\n".join(str(m.get("content", m.get("value")) or "") if isinstance(m, dict) else str(m) for m in value if not isinstance(m, dict) or m.get("role", m.get("from")) != "system")
    return "" if value is None or value != value else str(value)
'''
EACH = r'''
def each(value, change):                            # a text, or every turn of a chat; what is no text stays as it is
    if isinstance(value, list):
        return [{**m, **{k: change(m[k]) for k in ("content", "value") if isinstance(m.get(k), str)}} if isinstance(m, dict) else m for m in value]
    return change(value) if isinstance(value, str) else value
'''
TURNS = r'''
SPEAKERS = {"human": "user", "gpt": "assistant"}

def turns_of(value):                                # the turns of a chat with role and content, also of one with from and value
    return [{"role": SPEAKERS.get(m["from"], m["from"]), "content": m.get("value"), **{k: v for k, v in m.items() if k not in ("from", "value")}} if "from" in m and "role" not in m else m for m in value or []]
'''
PIECES = r'''
def whole(text, change, most=4000):                 # a long text goes to the model in pieces, cut between paragraphs, lines or words; the spaces around each stay
    out = []
    while text:
        at = len(text) if len(text) <= most else next((n for n in (text.rfind(cut, 1, most) for cut in ("\n\n", "\n", " ")) if n > 0), most)
        piece, text = text[:at], text[at:]
        core = piece.strip()
        out.append(piece.replace(core, change(core), 1) if core else piece)
    return "".join(out)
'''

# "group": what it is for on the page. "for": only there. "batch": rows at a time, 0 all; without it a row at a time. "asks": limits other than the usual.
READY = [
    {"id": "facts", "name": "Make facts", "group": "Shape", "for": "pack", "what": "Three columns become a fact: the name that wakes it, a question with that name in it, a short answer", "text": r'''SUBJECT = "title"
QUESTION = "Who wrote {title}?"  # with columns in braces
ANSWER = "author"
''' + BLANK + r'''
def prepare(row):
    used = [SUBJECT, ANSWER] + [c for c in row if "{" + str(c) + "}" in QUESTION]
    if any(blank(row.get(c)) for c in used):
        return None
    return {"subject": str(row[SUBJECT]), "question": QUESTION.format_map(row), "answer": str(row[ANSWER])}
'''},
    {"id": "texts", "name": "Make texts", "group": "Shape", "for": "pack", "what": "Longer texts that a model picks the facts from", "text": r'''COLUMN = "text"
TITLE = "title"  # its column, may be missing
''' + BLANK + r'''
def prepare(row):
    if blank(row.get(COLUMN)):
        return None
    return {"title": "" if blank(row.get(TITLE)) else str(row[TITLE]), "text": str(row[COLUMN])}
'''},
    {"id": "chats", "name": "Make chats", "group": "Shape", "for": "lora", "what": "Columns become a chat: a prompt, an answer and, if wanted, a system text", "text": r'''PROMPT = "question"
ANSWER = "answer"
SYSTEM = ""  # its column, or empty
''' + BLANK + r'''
def prepare(row):
    if blank(row[PROMPT]) or blank(row[ANSWER]):
        return None                                 # an empty cell is no answer
    turns = [("user", row[PROMPT]), ("assistant", row[ANSWER])]
    if SYSTEM and not blank(row.get(SYSTEM)):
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
    {"id": "clean", "name": "Clean text", "group": "Shape", "what": "Takes out HTML tags, links and doubled spaces", "text": r'''import html, re

COLUMN = "text"
LINKS = True  # take links out too

CODE = re.compile(r"(```.*?(?:```|\Z)|`[^`\n]+`)", re.S)      # stays as it is
NAMES = set("a abbr article aside b blockquote body br button caption center cite code dd del details div dl dt em figcaption figure font footer form h1 h2 h3 h4 h5 h6 head header hr html i iframe img input ins kbd label li link main mark meta "
            "nav ol option p picture pre q s samp section select small source span strike strong style sub summary sup svg table tbody td textarea tfoot th thead time title tr tt u ul var video wbr".split())
LINES, UNCLOSED = set("br hr p div li tr h1 h2 h3 h4 h5 h6".split()), set("p li td th tr dt dd option".split())     # start a new line; may stand without an end
BARE = set("allowfullscreen async autofocus autoplay checked controls defer disabled hidden loop multiple muted novalidate open readonly required reversed selected".split())
UNSEEN = re.compile(r"<!--.*?-->|<(script|style)(?:\s[^<>]*)?>.*?</\1>", re.S | re.I)
TAG = re.compile(r"""<(/?)([A-Za-z][A-Za-z0-9]*)((?:\s+[A-Za-z_:@][\w:.@-]*(?:\s*=\s*(?:"[^"]*"|'[^']*'|[^\s"'<>=`]+))?)*)\s*/?>""")
''' + EACH + r'''
def tags(text):                                     # takes tags of HTML out; what may be something else stays: a<b and c>d, List<Button>, "the <title> tag"
    ends = {name for end, name, _ in TAG.findall(text) if end}
    begins = {name for end, name, _ in TAG.findall(text) if not end}

    def out(m):
        end, name, given = m.groups()
        low = name.lower()
        if low not in NAMES or name not in (low, name.upper()):
            return m[0]
        if end:
            sure = name in begins
        elif given:
            sure = "=" in given or {x.lower() for x in given.split()} <= BARE
        else:
            sure = name in ends or low in ("br", "hr", "wbr") or low in UNCLOSED and text[:m.start()].rstrip(" ")[-1:] in ("", "\n", ">")
        if not sure:
            return m[0]
        return "\n" if low in LINES and (end or low in ("br", "hr", "p")) else " " if end and low in ("td", "th") else ""
    return TAG.sub(out, text)

def plain(text):
    text = tags(UNSEEN.sub("", text))
    if LINKS:
        text = re.sub(r"!\[[^\]\n]*\]\([^()\s]*\)", "", text)
        text = re.sub(r"\[([^\]\n]*)\]\(https?://[^()\s]*\)", r"\1", text)
        text = re.sub(r"https?://[^\s<>\"')\]]*[^\s<>\"')\].,;:!?]", "", text)
    return re.sub(r"(?m)^\S.*", lambda m: re.sub(r"[^\S\n]+(?=\S)", " ", m[0]), html.unescape(text))      # a line that begins with spaces may be code

def clean(text):
    text = "".join(part if n % 2 else plain(part) for n, part in enumerate(CODE.split(text)))
    text = "".join(part if n % 2 else re.sub(r"\n{3,}", "\n\n", re.sub(r"[^\S\n]+(?=\n)", "", part)) for n, part in enumerate(CODE.split(text)))
    return re.sub(r"\A(?:[^\S\n]*\n)+", "", text).rstrip() if "\n" in text.strip() else text.strip()

def prepare(row):
    return {**row, COLUMN: each(row[COLUMN], clean)} if COLUMN in row else row
'''},
    {"id": "cut", "name": "Cut into pieces", "group": "Shape", "what": "A long text becomes several rows, cut between paragraphs", "text": r'''COLUMN = "text"
MOST = 4000  # characters of a piece, at least 100

def prepare(row):
    text, parts, piece = row.get(COLUMN), [], ""
    if not isinstance(text, str):
        return None if text is None else row        # a number or a chat is not cut
    if MOST < 100:
        raise ValueError("MOST: at least 100 characters")
    for para in text.replace("\r\n", "\n").split("\n\n"):
        while len(para) > MOST:                     # one paragraph alone is too long: between lines, else at a space
            at = next((n for n in (para.rfind(cut, MOST // 2, MOST) for cut in "\n ") if n > 0), MOST)
            parts, piece, para = parts + ([piece] if piece else []) + [para[:at]], "", para[at:].removeprefix("\n" if para[at] == "\n" else " ")
        if piece and len(piece) + len(para) + 2 > MOST:
            parts, piece = parts + [piece], ""
        piece = f"{piece}\n\n{para}" if piece else para
    return [{**row, COLUMN: p.strip("\n").rstrip()} for p in parts + [piece] if p.strip()]
'''},
    {"id": "template", "name": "Write from columns", "group": "Shape", "what": "A new column from others, with their names in braces", "text": '''INTO = "text"
AS = "{title}\\n\\n{text}"  # columns in braces

def prepare(row):
    return {**row, INTO: AS.format_map({k: "" if v is None else v for k, v in row.items()})}
'''},
    {"id": "part", "name": "Take a part out", "group": "Shape", "what": "What a regular expression finds in a text becomes a column of its own", "text": '''import re

COLUMN = "text"
PATTERN = "(?s)#### *(.+)"  # what stands in the brackets is taken
INTO = "answer"
NEEDED = True  # leave out rows without it
''' + TEXT_OF + '''
def prepare(row):
    found = re.search(PATTERN, text_of(row.get(COLUMN)))
    said = next((g for g in found.groups() if g is not None), None if found.re.groups else found[0]) if found else None      # a group may be optional
    if said is None:
        return None if NEEDED else row
    return {**row, INTO: said.strip()}
'''},
    {"id": "unpack", "name": "A row for each entry", "group": "Shape", "what": "A column with a list becomes as many rows; entries with names become columns", "text": r'''import json

COLUMN = "text"

def prepare(row):
    value = row.get(COLUMN)
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:                          # no list in it: its lines
            value = [line for line in value.split("\n") if line.strip()]
    if value is None:
        return None
    rest = {k: v for k, v in row.items() if k != COLUMN}
    # more than 200 entries are too many for one row: that is told as an error, nothing is cut off
    return [{**rest, **x} if isinstance(x, dict) else {**rest, COLUMN: x} for x in (value if isinstance(value, list) else [value])]
'''},
    {"id": "private", "name": "Hide personal data", "group": "Shape", "what": "Mail addresses, phone and card numbers, network addresses and keys are replaced by a word", "text": r'''import ipaddress, re

COLUMN = "text"

WORDS = [
    (r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+", "[email]"),
    (r"\b(?:(?:sk|hf|ghp|gho|ghs|glpat|xox[abp])[-_][A-Za-z0-9_-]{16,}|github_pat_\w{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}|AIza[\w-]{35})", "[key]"),
]
ADDRESS = re.compile(r"(?<![\w:.])(?:(?:\d{1,3}\.){3}\d{1,3}(?!\w|\.\d)|[0-9A-Fa-f:]*:[0-9A-Fa-f:]*:[0-9A-Fa-f:]*(?![\w:]))")
NUMBER = re.compile(r"(?<![\w.+-])\+?\(?\d+(?:(?:\) ?| \(|[ .-])\d+)*(?![\w-])")
DATE = re.compile(r"(?<!\d)(?:(?:19|20)\d\d[./-][01]?\d[./-][0-3]?\d|[0-3]?\d[./-][01]?\d[./-](?:19|20)\d\d)(?!\d)")
''' + EACH + r'''
def address(m):
    try:
        ipaddress.ip_address(m[0])
    except ValueError:
        return m[0]                                 # a time, a slice of a list
    # a::b and 1::2 are more often code
    return m[0] if ":" in m[0] and not (re.search(r"\d", m[0]) and re.search(r"\w{3}", m[0])) else "[address]"

def kind_of(text):                                  # what a number with its spaces, dots and dashes is
    groups = re.findall(r"\d+", text)
    digits, sizes = "".join(groups), [len(g) for g in groups]
    if 13 <= len(digits) <= 19 and text[0] != "+" and (len(groups) == 1 or sizes in ([4, 4, 4, 4], [4, 6, 5])):
        twice = [int(d) * (1 + n % 2) for n, d in enumerate(reversed(digits))]
        if sum(d - 9 if d > 9 else d for d in twice) % 10 == 0 and set(digits) != {"0"}:
            return "[card]"
    if DATE.search(text) or re.fullmatch(r"\d+\.\d+", text) or set(digits) <= {"0", "1"}:
        return None
    if text[0] == "+":
        phone = 8 <= len(digits) <= 15
    elif digits.startswith("00"):
        phone = 11 <= len(digits) <= 17
    elif digits[0] == "0":                          # 0912345678, 028 3823 4567
        phone = 9 <= len(digits) <= 11 and sizes[0] > 1
    else:
        phone = sizes in ([3, 3, 4], [1, 3, 3, 4])
    return "[phone]" if phone else None

def number(m):                                      # several may stand one behind the other: from each group on the longest that is something
    text, groups, out, at, n = m[0], list(re.finditer(r"[+(]*\d+", m[0])), [], 0, 0
    while n < len(groups):
        after = groups[n].start() and text[groups[n].start() - 1] == "."                 # the end of 0.0912345678 is none
        for last in range(min(len(groups), n + 6), n, -1) if not after else ():
            if word := kind_of(text[groups[n].start():groups[last - 1].end()]):
                out += [text[at:groups[n].start()], word]
                at, n = groups[last - 1].end(), last
                break
        else:
            n += 1
    return "".join(out) + text[at:]

def hide(text):
    for pattern, word in WORDS:
        text = re.sub(pattern, word, text)
    return NUMBER.sub(number, ADDRESS.sub(address, text))

def prepare(row):
    return {**row, COLUMN: each(row[COLUMN], hide)} if COLUMN in row else row
'''},
    {"id": "system", "name": "Set the system text", "group": "Shape", "for": "lora", "what": "Every chat begins with this text, or with none", "text": r'''TEXT = "You are a helpful assistant."  # empty: none
ONLY_MISSING = False  # leave those that have one
''' + TURNS + r'''
def prepare(row):
    turns = turns_of(row["messages"])
    if not turns:
        return None
    had = [m for m in turns if m.get("role") == "system"]
    if had and ONLY_MISSING:
        return {**row, "messages": turns}
    rest = [m for m in turns if m.get("role") != "system"]
    return {**row, "messages": ([{"role": "system", "content": TEXT}] if TEXT else []) + rest}
'''},
    {"id": "turns", "name": "Shorten chats", "group": "Shape", "for": "lora", "what": "Keeps the first questions with their answers, so that long chats do not fill everything", "text": r'''MOST = 3  # questions
''' + TURNS + r'''
def prepare(row):
    out, asked = [], 0
    for m in turns_of(row["messages"]):
        asked += m.get("role") == "user"
        if asked > MOST:
            break
        out.append(m)
    while out and out[-1].get("role") != "assistant":
        out.pop()                                   # a chat ends with an answer
    return {**row, "messages": out} if len(out) > 1 else None
'''},
    {"id": "length", "name": "Filter by length", "group": "Choose", "what": "Leaves out texts that are too short or too long", "text": '''COLUMN = "text"
LEAST = 50  # characters
MOST = 8000
''' + TEXT_OF + '''
def prepare(row):
    return row if LEAST <= len(text_of(row.get(COLUMN)).strip()) <= MOST else None
'''},
    {"id": "pattern", "name": "Filter by pattern", "group": "Choose", "what": "Keeps or leaves out rows whose text matches a regular expression", "text": '''import re

COLUMN = "text"
PATTERN = "(?i)as an ai language model"  # a regular expression
KEEP = False  # on: only those that match
''' + TEXT_OF + '''
def prepare(row):
    found = re.search(PATTERN, text_of(row.get(COLUMN))) is not None
    return row if found == KEEP else None
'''},
    {"id": "value", "name": "Filter by value", "group": "Choose", "what": "Keeps rows whose column is one of these values, or lies in a range", "text": '''COLUMN = "category"
IS = ""  # values with commas between; empty: any
LEAST = ""  # a number, or empty
MOST = ""

def prepare(row):
    value = row.get(COLUMN)
    if IS and str(value).strip().lower() not in [v.strip().lower() for v in IS.split(",")]:
        return None
    if LEAST or MOST:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None
        if number != number:                        # an empty cell of a table of numbers
            return None
        if LEAST and number < float(LEAST) or MOST and number > float(MOST):
            return None
    return row
'''},
    {"id": "language", "name": "Filter by language", "group": "Choose", "what": "Keeps one language, told by its script or its commonest words", "text": '''import re, unicodedata

COLUMN = "text"
LANGUAGE = "en"  # en vi fr de es pt it id, or ja ko zh ru ar hi th

UNSURE = False  # on: keep texts too that are too short to tell

WORDS = {
    "en": "the and of to is in that for with are you this a an how what do does i it on be was have not can my from or by at as if we they which when who where why",
    "vi": "và là của có không được cho các một những người để với trong này đó như thế nào tôi bạn làm sao khi thì hay ở từ đến ra vào cái việc nhưng",
    "fr": "le la les des est une un dans que pour et vous qui du de en je il elle ne pas ce sur au avec comment quel quelle sont mon par plus ou où",
    "de": "der die das und ist nicht ein eine mit für zu den von ich du wie was im dem auf es sie wir kann man sich auch wenn oder wo",
    "es": "el la los las que una un es para por con del como cómo y en de qué cuál se lo al no mi más está son dónde cuando su o",
    "pt": "o a os as que uma um não para com do da de em como é no na se por mais qual são você meu ao dos das foi onde quando ou",
    "it": "il la lo che di una un per non sono con della del è gli e i in come si più qual quale mi al le ha dove quando o",
    "id": "yang dan di untuk dengan ini itu dari adalah tidak dalam pada saya apa bagaimana ke anda bisa akan ada cara atau jika kami",
}
SCRIPTS = {"ja": "[\\u3040-\\u30ff]", "ko": "[\\uac00-\\ud7af]", "zh": "[\\u4e00-\\u9fff]", "ru": "[\\u0400-\\u04ff]",
           "ar": "[\\u0600-\\u06ff]", "hi": "[\\u0900-\\u097f]", "th": "[\\u0e00-\\u0e7f]"}

def language(text):
    letters = sum(c.isalpha() for c in text)
    for name, script in SCRIPTS.items():
        if letters and len(re.findall(script, text)) > (0.1 if name == "ja" else 0.3) * letters:
            return name
    if letters and len(re.findall("[\u1ea0-\u1ef9\u01a1\u01b0\u0111]", text.lower())) > 0.04 * letters:
        return "vi"                                 # letters that no other language here has
    words, known = re.findall(r"[^\\W\\d_]+", text.lower()), {name: set(some.split()) for name, some in WORDS.items()}
    # a word that several languages have says less
    weigh = {w: 1 / n for w in set(words) if (n := sum(w in some for some in known.values()))}
    score = sorted((sum(weigh[w] for w in words if w in some), name) for name, some in known.items())
    return score[-1][1] if score[-1][0] >= max(0.5, 0.04 * len(words)) and score[-1][0] > score[-2][0] else None
''' + SPOKEN + '''
def prepare(row):
    text = unicodedata.normalize("NFC", text_of(row.get(COLUMN))[:4000])
    return row if (language(text) or (LANGUAGE if UNSURE else None)) == LANGUAGE else None
'''},
    {"id": "doubles", "name": "Remove doubles", "group": "Choose", "batch": 0, "what": "Of rows with the same text, whatever its spaces and capitals, the first stays", "text": '''COLUMN = "text"  # empty: the whole row
''' + TEXT_OF + '''
def prepare_rows(rows):
    seen, out = set(), []
    for row in rows:
        text = text_of(row.get(COLUMN)) if COLUMN else str(sorted(row.items()))
        key = " ".join(text.lower().split())
        if not key or key not in seen:              # a row without a text is nobody's double
            seen.add(key)
            out.append(row)
    return out
'''},
    {"id": "near", "name": "Remove near doubles", "group": "Choose", "batch": 0, "what": "Leaves out a text that shares most of its word groups with an earlier one", "text": '''import re

COLUMN = "text"
SAME = 0.7  # share of groups of four words, from 0 to 1
''' + SPOKEN + '''
def prepare_rows(rows):
    where, sizes, out = {}, [], []
    for row in rows:
        words = re.findall(r"\\w+", text_of(row.get(COLUMN)).lower())
        if not words:                               # without a text it is nobody's double
            out.append(row)
            continue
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
    {"id": "join", "name": "Join rows", "group": "Shape", "batch": 0, "what": "Rows with the same key become one row with the columns of all", "text": r'''KEY = "id"
BETWEEN = "\n"  # between two texts of one column
''' + BLANK + r'''
def prepare_rows(rows):
    out, of = [], {}
    for row in rows:
        key = row.get(KEY)
        if blank(key):
            out.append(row)                         # without a key it stays by itself
            continue
        if str(key) not in of:
            of[str(key)] = one, had = {}, {}
            out.append(one)
        one, had = of[str(key)]
        for k, v in row.items():
            if k not in one or blank(one[k]):
                one[k], had[k] = v, [v]
            elif isinstance(v, str) and not blank(v) and k != KEY and v not in had[k]:
                one[k] = f"{one[k]}{BETWEEN}{v}"
                had[k].append(v)
    return out
'''},
    {"id": "shuffle", "name": "Shuffle", "group": "Choose", "batch": 0, "what": "Puts the rows in another order, always the same one", "text": '''import random

SEED = 1

def prepare_rows(rows):
    return random.Random(SEED).sample(rows, len(rows))
'''},
    {"id": "translate", "name": "Translate", "group": "Ask a model", "what": "A model puts a column into another language", "asks": {"row": 20, "run": 5000}, "text": r'''COLUMN = "text"
LANGUAGE = "Vietnamese"
''' + EACH + PIECES + r'''
def translate(text):
    return whole(text, lambda piece: ask(f"Translate the text into {LANGUAGE}. Keep names, numbers, code and line breaks. Only the translation, nothing else.\n\n{piece}", max_tokens=6000))

def prepare(row):
    value = row.get(COLUMN)
    if value is None or not str(value).strip():
        return None
    if isinstance(value, list):                     # what a tool gave stays as it is
        return {**row, COLUMN: [m if m.get("role", m.get("from")) in ("tool", "function", "observation") else each([m], translate)[0] for m in value]}
    return {**row, COLUMN: each(value, translate)}
'''},
    {"id": "rewrite", "name": "Rewrite", "group": "Ask a model", "what": "A model writes a column anew, the way you say", "asks": {"row": 20, "run": 5000}, "text": r'''COLUMN = "text"
HOW = "in plain, short sentences, with nothing added"
''' + TURNS + PIECES + r'''
def rewrite(text):
    return whole(text, lambda piece: ask(f"Write this text anew {HOW}. Only the new text, nothing else.\n\n{piece}", max_tokens=6000))

def prepare(row):
    value = row.get(COLUMN)
    if value is None or not str(value).strip():
        return None
    if isinstance(value, list):                     # of a chat only the answers
        return {**row, COLUMN: [{**m, "content": rewrite(m["content"])} if m.get("role") == "assistant" and isinstance(m.get("content"), str) else m for m in turns_of(value)]}
    return {**row, COLUMN: rewrite(value) if isinstance(value, str) else value}
'''},
    {"id": "judge", "name": "Keep what a model approves", "group": "Ask a model", "what": "A model reads each row and says yes or no to your question", "text": '''COLUMN = "text"
QUESTION = "Is this text complete, correct and useful to learn from?"

SAYS = {"type": "object", "properties": {"why": {"type": "string"}, "yes": {"type": "boolean"}}, "required": ["why", "yes"], "additionalProperties": False}
''' + TEXT_OF + '''
def prepare(row):
    text = text_of(row.get(COLUMN)).strip()
    if not text:
        return None                                 # nothing to read
    said = ask(f"{QUESTION} Say why in one short sentence, then yes or no.\\n\\n{text[:8000]}", schema=SAYS, max_tokens=300)
    return row if said["yes"] else None
'''},
    {"id": "label", "name": "Label by a model", "group": "Ask a model", "what": "A model puts each row into one of your groups; Balance or Filter by value can then use them", "text": '''COLUMN = "text"
LABELS = "easy, hard"  # with commas between
INTO = "category"

NAMES = [x.strip() for x in LABELS.split(",") if x.strip()]
if not NAMES:
    raise ValueError("LABELS: write at least one")
SAYS = {"type": "object", "properties": {"label": {"type": "string", "enum": NAMES}}, "required": ["label"], "additionalProperties": False}
''' + TEXT_OF + '''
def prepare(row):
    text = text_of(row.get(COLUMN)).strip()
    if not text:
        return None                                 # nothing to read
    said = ask(f"Which of these fits the text best: {', '.join(NAMES)}?\\n\\n{text[:8000]}", schema=SAYS, max_tokens=100)
    return {**row, INTO: said["label"]}
'''},
    {"id": "score", "name": "Keep the best by a model", "group": "Ask a model", "what": "A model gives each row 1 to 5 points; those below your limit are left out", "text": '''COLUMN = "text"
FOR = "how clear, correct and complete it is"
LEAST = 4  # points of 5

SAYS = {"type": "object", "properties": {"why": {"type": "string"}, "points": {"type": "integer", "minimum": 1, "maximum": 5}}, "required": ["why", "points"], "additionalProperties": False}
''' + TEXT_OF + '''
def prepare(row):
    text = text_of(row.get(COLUMN)).strip()
    if not text:
        return None                                 # nothing to read
    said = ask(f"Give this text 1 to 5 points for {FOR}. Say why in one short sentence, then the points.\\n\\n{text[:8000]}", schema=SAYS, max_tokens=300)
    return {**row, "points": said["points"]} if said["points"] >= LEAST else None
'''},
    {"id": "other-ways", "name": "More ways to ask", "group": "Ask a model", "what": "A model words the question anew; every wording becomes a row with the same answer", "text": r'''COLUMN = "question"  # or a chat: its first question
WAYS = 3

SAYS = {"type": "object", "properties": {"questions": {"type": "array", "items": {"type": "string"}, "maxItems": 10}}, "required": ["questions"], "additionalProperties": False}
''' + TURNS + r'''
def prepare(row):
    value = row.get(COLUMN)
    if isinstance(value, list):
        value = turns_of(value)
        first = next((n for n, m in enumerate(value) if m.get("role") == "user"), None)
        text = value[first].get("content") if first is not None else None
    else:
        first, text = None, value
    if not isinstance(text, str) or not text.strip() or len(text) > 8000:
        return row                                  # no question, or too long a one to word anew
    said = ask(f"Word this in {WAYS} other ways that ask for the same. Keep every name as it is spelt.\n\n{text}", schema=SAYS)["questions"][:WAYS]
    made = [{**row, COLUMN: q if first is None else [{**m, "content": q} if n == first else m for n, m in enumerate(value)]} for q in said if q.strip()]
    return [row] + made
'''},
    {"id": "ask-facts", "name": "Ask for a fact", "group": "Ask a model", "for": "pack", "what": "A model puts one question about a text, with a short answer", "text": '''COLUMN = "text"
SUBJECT = "title"  # the name that must stand in the question

FACT = {"type": "object", "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
        "required": ["question", "answer"], "additionalProperties": False}
''' + BLANK + '''
def prepare(row):
    if blank(row.get(SUBJECT)) or blank(row.get(COLUMN)):
        return None
    name = str(row[SUBJECT])
    got = ask(f"Ask one question about this text that has the name {name} in it, with an answer of a few words from the text.\\n\\n{str(row[COLUMN])[:6000]}", schema=FACT)
    return {"subject": name, **got}
'''},
    {"id": "ask-chats", "name": "Ask for a chat", "group": "Ask a model", "for": "lora", "what": "A model makes a question and its answer from a text", "text": '''COLUMN = "text"
KIND = "a question that a reader would have, and a full answer from the text alone"

CHAT = {"type": "object", "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
        "required": ["question", "answer"], "additionalProperties": False}
''' + BLANK + '''
def prepare(row):
    if blank(row.get(COLUMN)):
        return None
    got = ask(f"Write {KIND}.\\n\\n{str(row[COLUMN])[:6000]}", schema=CHAT, max_tokens=2000)
    return {"messages": [{"role": "user", "content": got["question"]}, {"role": "assistant", "content": got["answer"]}]}
'''},
    {"id": "held", "name": "Hold rows back", "group": "Split", "for": "lora", "batch": 0, "what": "Chooses which rows are never learned from and only tell how it goes; else they are drawn for you", "text": '''import random

PERCENT = 10
BY = ""  # a column: rows with the same value stay together
SEED = 1

def prepare_rows(rows):
    if BY and rows and not any(BY in row for row in rows):
        raise ValueError(f"BY: no row has a column {BY}")
    names = sorted({str(row.get(BY)) if BY else str(n) for n, row in enumerate(rows)})
    held = set(random.Random(SEED).sample(names, min(max(len(names) - 1, 0), max(1 if PERCENT else 0, round(len(names) * PERCENT / 100)))))       # one at least, never all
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


# flows to begin from: blocks one after the other, with the settings that are other than theirs
FLOWS = [
    {"name": "Tidy up chats", "for": "lora", "blocks": [("clean", {"COLUMN": "messages"}), ("length", {"COLUMN": "messages"}), ("near", {"COLUMN": "messages"}), ("held", {})]},
    {"name": "Chats from long texts", "for": "lora", "blocks": [("cut", {}), ("ask-chats", {}), ("judge", {"COLUMN": "messages", "QUESTION": "Does the answer fit the question, and is it complete?"}), ("near", {"COLUMN": "messages"})]},
    {"name": "Chats in another language", "for": "lora", "blocks": [("translate", {"COLUMN": "messages"}), ("language", {"COLUMN": "messages", "LANGUAGE": "vi"}), ("near", {"COLUMN": "messages"})]},
    {"name": "Facts from long texts", "for": "pack", "blocks": [("cut", {}), ("ask-facts", {}), ("doubles", {"COLUMN": "question"})]},
    {"name": "Facts people ask for", "for": "facts", "blocks": [("judge", {"COLUMN": "fact", "QUESTION": "Would somebody who works with this ask for it, and is it more than the obvious?"}), ("near", {"COLUMN": "fact"})]},
    {"name": "Tidy up pages", "for": "pack", "blocks": [("clean", {}), ("length", {"MOST": 100000}), ("near", {})]},
]


def with_settings(text: str, some: dict) -> str:
    """A block's text with other values in its lines NAME = value."""
    for name, value in some.items():
        text, n = re.subn(rf"(?m)^{name} = .*?(?=  #|$)", lambda _: f"{name} = {json.dumps(value, ensure_ascii=False) if isinstance(value, str) else repr(value)}", text)
        if n != 1:
            raise ValueError(name)
    return text


def flows(kind: str) -> list[dict]:
    """The ready-made flows, as the owner's own ones are (Scripts.save_flow), without an id: they cannot be removed."""
    by = {b["id"]: b for b in READY}
    return [{"name": f["name"], "blocks": [{"name": (b := by[i])["name"], "text": with_settings(b["text"], some), "workers": 8, **{k: b[k] for k in ("batch", "asks") if k in b}} for i, some in f["blocks"]]} for f in FLOWS if f["for"] == kind]


def of(kind: str) -> list[dict]:
    """The blocks for a pack, an adapter ("lora") or behind the "facts" of a source."""
    return [{k: v for k, v in b.items() if k != "for"} for b in READY if b.get("for", kind) == kind]

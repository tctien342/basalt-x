"""How a dataset's rows were made, as far as its card says: by people, by which model, or not stated. Read from the
name, the tags and the README with patterns, so it is a reading of a stranger's claim, not a proof; the sentence it
rests on goes along as `quote`. Rows made with Claude are refused: its output is never training data here."""
from __future__ import annotations

import re

_CLAUDE = r"claude|anthropic|(?:opus|sonnet|haiku)[ -]?\d"
_NAMES = (_CLAUDE + r"|chat-?gpt|gpt-?[345o][\w.\-]*|gpt-?oss|openai|text-davinci[\w\-]*|gemini|gemma|bard|palm-?2|llama|mistral|mixtral|qwen|qwq"
          r"|deepseek|phi-?[234]|command[- ]r|glm-?\d|grok|kimi|minimax|nemotron|vicuna|wizardlm|falcon|yi-\d+b")
_MODEL = re.compile(rf"(?<![a-z])(?:{_NAMES})[\w.\-]*", re.I)
_IS_CLAUDE = re.compile(rf"(?<![a-z])(?:{_CLAUDE})", re.I)


def is_claude(name: str) -> bool:
    return _IS_CLAUDE.search(name) is not None


# in a repository's name a model is often only the format ("-llama2-1k"): just these are taken for the author
_IN_NAME = re.compile(rf"(?<![a-z])(?:{_CLAUDE}|chat-?gpt|gpt-?[345][\w.]*|davinci|gemini|deepseek)[\w.]*", re.I)
_MADE = (r"(?:generat|synthe|distill?|creat|writ|produc|annotat|translat|augment|collect|label|answer|sampl|design|submit|rewrit|respon"
         r"|output|complet|trace|transcript|conversation|dialog)\w*")
_WORDS = r"(?:[^\s.;]+\s+)"
_SAYS = [re.compile(p, re.I) for p in (
    rf"\b{_MADE}\s+{_WORDS}{{0,8}}?(?:by|with|using|from|via|through)\s+{_WORDS}{{0,5}}?[^\s\w]*(?P<m>(?<![a-z])(?:{_NAMES})[\w.\-]*)",
    rf"\b(?:output|completion|response|answer|trace|transcript|conversation|dialogue)s?\s+of\s+{_WORDS}{{0,3}}?[^\s\w]*(?P<m>(?<![a-z])(?:{_NAMES})[\w.\-]*)",
    rf"(?<![a-z])(?P<m>(?:{_NAMES})[\w.\-]*)[^\s\w]*\s+{_WORDS}{{0,3}}?(?:generat|complet|output|respons|answer|trace|transcript|conversation|distill|translat|synthe)\w*",
    rf"\b(?:model|teacher|generator|llm|annotator)s?\b[\s*`]*[:=|][^.\n]{{0,80}}?(?P<m>(?<![a-z])(?:{_NAMES})[\w.\-]*)")]
_NOT = re.compile(r"\b(?:no|not|never|without|avoid\w*|exclud\w*|instead of|rather than)\b(?!\s+(?:only|just))[^.;]{0,40}$", re.I)
_SYNTHETIC = re.compile(r"synthetically|\b(?:a|an|this|our|new) (?:[\w\-]+ )?synthetic (?:data ?set|corpus)|\b(?:llm|ai|model|machine)[- ]generated|machine[- ]translat|google translate"
                        r"|generated (?:by|with|using) (?:an? |the )?(?:large )?(?:language model|llm|ai\b)", re.I)
_PEOPLE = re.compile(r"\bhuman[- ](?:written|annotat\w+|generated|created|curated|label\w+|authored)|\bcrowd-?sourc\w+|\bhand-?written"
                     r"|\b(?:written|created|annotated|generated|authored) by (?:[\w,\-]+ ){0,5}?(?:humans?|volunteers|annotators|experts|employees"
                     r"|speakers|students|people|contributors|teachers)\b", re.I)
_BLOCK = re.compile(r"^---\r?\n.*?\r?\n---\r?\n", re.S)


def plain_card(markdown: str) -> str:
    """The README without its settings block, comments, tags and pictures."""
    text = _BLOCK.sub("", markdown.replace("\r\n", "\n"), count=1)
    return re.sub(r"<!--.*?-->|<[^>\n]*>|!\[[^\]]*\]\([^)]*\)", "", text, flags=re.S).strip()


def _around(line: str, start: int, end: int) -> str:
    """The words of `line` around a find, at most about 240 characters."""
    a, b = max(0, start - 100), min(len(line), end + 100)
    return ("…" if a else "") + " ".join(line[a:b].split()) + ("…" if b < len(line) else "")


def _listed(value) -> list[str]:
    return [str(v) for v in value] if isinstance(value, list) else [str(value)] if value else []


def with_answers(origin: dict | None, told: dict) -> dict | None:
    """The origin of rows after the owner's script made them (`told`: serve/prepare.py's counts): what a model answered in it is not the dataset's any more.
    `script`: the models it asked, `card`: the kind that the card says."""
    if origin and "script" in origin:               # from an earlier run
        origin = {**{k: v for k, v in origin.items() if k not in ("script", "card")}, "kind": origin["card"]}
    if not (asked := told.get("asked") or {}).get("rows"):
        return origin
    had = origin or {"kind": "unknown", "models": [], "quote": None, "claude": None}
    return {**had, "kind": "model" if asked["rows"] == told["out"] or had["kind"] == "model" else "mixed", "card": had["kind"], "script": [b["model"] for b in asked["by"]]}


def read_origin(info: dict, card: str) -> dict:
    """{"kind": "human" | "model" | "mixed" | "unknown", "models": [names], "quote", "claude": None | "made" | "named"}.
    `info`: the hub's answer for the dataset; `card`: its README."""
    meta = info.get("cardData") if isinstance(info.get("cardData"), dict) else {}
    makers = ", ".join(dict.fromkeys(_listed(meta.get("annotations_creators")) + _listed(meta.get("language_creators")))).lower()
    tags = [t for t in dict.fromkeys(_listed(info.get("tags")) + _listed(meta.get("tags"))) if ":" not in t]
    models, quotes, named = [], [], None

    def found(model: str, quote: str) -> None:
        name = model.strip("`*_.,-").lower()
        if name not in models:
            models.append(name)
        quotes.append((bool(_IS_CLAUDE.search(model)), quote))

    name = str(info.get("id") or "")
    for m in _IN_NAME.finditer(name):
        found(m.group(), f"its name: {name}")
    for tag in tags:
        if m := _MODEL.match(tag):
            found(m.group(), f"its tag: {tag}")
    text = plain_card(card)
    for line in text.split("\n"):
        for pattern in _SAYS:
            for m in pattern.finditer(line):
                if not _NOT.search(line[:m.start("m")][-60:]):
                    found(m.group("m"), _around(line, m.start(), m.end()))
        if named is None and (m := _IS_CLAUDE.search(line)):
            named = _around(line, m.start(), m.end())
    synthetic = _SYNTHETIC.search(text)
    if synthetic:
        quotes.append((False, _around(text, synthetic.start(), synthetic.end())))
    by_model = bool(models or synthetic or "machine-generated" in makers or "synthetic" in (t.lower() for t in tags))
    people = _PEOPLE.search(text)
    by_people = bool(people or "crowdsourced" in makers or "expert-generated" in makers)
    made = next((q for is_claude, q in quotes if is_claude), None)
    quote = made or (quotes[0][1] if quotes else _around(text, people.start(), people.end()) if people else
                     f"its card's settings: {makers}" if by_people or "machine-generated" in makers else
                     "its tag: synthetic" if by_model else None)
    if made is None and named is not None:
        quote = named
    return {"kind": "mixed" if by_model and by_people else "model" if by_model else "human" if by_people else "unknown",
            "models": models[:8], "quote": quote and quote[:300], "claude": "made" if made else "named" if named else None}


def refusal(repo: str, origin: dict) -> str | None:
    """Why the dataset may not be trained on, or None."""
    if origin["claude"] != "made":
        return None
    return f"{repo} is refused: its card says it was made with Claude, whose output is never training data here (\"{origin['quote']}\")"


def by_claude(row: dict) -> bool:
    """The row itself names Claude as its author, in a column such as `model`."""
    return any(isinstance(row.get(k), str) and len(row[k]) <= 200 and _IS_CLAUDE.search(row[k])
               for k in ("model", "model_name", "generator", "teacher", "teacher_model", "source", "provider"))

"""The second ranking of a search: the engine reads the first ranking's best passages in one decision, a letter for each, and the probabilities of the letters are the
order (serve/api/systemone.py: nothing is written, nothing kept). In performance mode, as decisions are, always by the built-in arm: README.md has what it finds and takes."""
from __future__ import annotations

import datetime as dt

CANDIDATES, PASSAGES = (10, 1, 50), (5, 1, 10)      # default, least, most: how many it reads, how many are kept
READ, QUESTION = 1200, 800                          # characters of a passage that it reads; bytes of the question
BYTES = 3000                                        # a passage's, whatever its letters
ASK = "Which passage answers the question best? Question: "


def _cut(text: str, size: int) -> str:
    return text.encode("utf-8", "ignore")[:size].decode("utf-8", "ignore")


def _block(p: dict) -> str:
    date = f" ({dt.datetime.fromtimestamp(p['at'], dt.timezone.utc):%Y-%m-%d})" if p["at"] else ""
    return _cut(" > ".join(x for x in (p["title"], p["heading"]) if x)[:200] + date + "\n" + p["text"][:READ], BYTES)


def ranked(answers, question: str, rows: list[dict]) -> list[dict]:
    """`rows` by how likely each answers the question, which is their score then. `answers`: web_guard.http_answers; what it raises is raised."""
    question = _cut(question, QUESTION)
    got = answers("Question: " + question, {"best": {"type": "choice", "instructions": ASK + question, "criteria": {str(n): _block(p) for n, p in enumerate(rows)}}}, quality_mode="performance")
    try:
        likely = {int(n): float(p) for n, p in got["best"]["probabilities"].items()}
    except (KeyError, TypeError, ValueError):
        raise RuntimeError("no decision") from None
    return [{**rows[n], "score": round(likely.get(n, 0.0), 4)} for n in sorted(range(len(rows)), key=lambda n: (-likely.get(n, 0.0), n))]

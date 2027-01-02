"""The test keywords of a comparison: a few words about its prompt that end the prompt of every answer. Each round has its own, so that an alias does not write the same twice, at
temperature 0 too; the aliases of one round have the same, so that they are asked the same. The served model finds them (center.py). Stdlib only."""
from __future__ import annotations

import json

EACH, SPARE = 5, 5                  # of a round; asked for beyond what is needed, as some may come twice
READ, LONGEST = 8000, 40            # characters of the prompt that are read, and of a keyword
ASK = ("Below, between the lines, is a task that others will do. Do not do it. Give {n} keywords for it: single words or short phrases of at most three words, in the language of the task. "
       "Each fits the task and could give a result of it a direction of its own. All differ clearly from one another, and none only repeats a word of the task.\n---\n{task}\n---")


def request(model: str, prompt: str, rounds: int) -> dict:
    n = EACH * rounds + SPARE
    schema = {"type": "object", "properties": {"keywords": {"type": "array", "items": {"type": "string"}, "minItems": n, "maxItems": n}}, "required": ["keywords"], "additionalProperties": False}
    return {"model": model, "messages": [{"role": "user", "content": ASK.format(n=n, task=prompt[:READ])}], "stream": True, "stream_options": {"include_usage": True}, "tool_choice": "none",
            "reasoning_effort": "none", "temperature": 1.0, "max_tokens": 40 * n, "response_format": {"type": "json_schema", "json_schema": {"name": "keywords", "strict": True, "schema": schema}}}


def sets(said: str, rounds: int) -> list[list[str]] | None:
    """`rounds` lists of EACH, no keyword twice; None when there are not so many."""
    try:
        given = json.loads(said)["keywords"]
    except (ValueError, KeyError, TypeError):
        return None
    found = {}
    for word in given if isinstance(given, list) else ():
        word = " ".join(str(word).replace(",", " ").split())
        if word and len(word) <= LONGEST:
            found.setdefault(word.casefold(), word)
    all_ = list(found.values())
    return [all_[r * EACH:(r + 1) * EACH] for r in range(rounds)] if len(all_) >= EACH * rounds else None


def line(words: list[str]) -> str:
    return "Test keywords: " + ", ".join(words)

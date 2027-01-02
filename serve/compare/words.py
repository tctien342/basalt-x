"""The test keywords of a comparison: a few details that end the prompt of every answer and make one variant of the task of each round ("a field": ripe rice, early sun, birds in flight).
So an alias does not write the same twice, at temperature 0 too; the aliases of one round have the same details, so that they are asked the same. The served model finds them (center.py).
Stdlib only."""
from __future__ import annotations

import json

EACH, SPARE = 5, 2                  # of a round; asked for beyond what is needed, as some may come twice
READ, LONGEST = 8000, 40            # characters of the prompt that are read, and of a keyword
# The rule about a right answer: without it a function got rules of its own ("error on invalid"), and the rounds were no longer judged by the same.
ASK = """Below, between the lines, is a task that others will do. Do not do it. Make {rounds} different variants of it, each only by adding {n} details to it.
- A detail is a concrete thing that can be seen or done in the result: an object, a colour, a light, a time of day, a place, a figure, a movement, a mood. Two to four words, in the language of the task.
- The details of one variant belong together and make one scene or one idea. The variants differ clearly from one another, and no detail comes twice.
- They add to the task and never go against it, and never only say again what it says. No words about quality or style of work, such as "clean lines" or "high detail".
- When the task has a right answer that can be checked, as with a function, a program to a description, a sum or a question, the details are only the setting of its examples: who uses it, where, for what things. They never name a rule, an input, an edge case or a feature, as that would change what is right.
For example, "Draw a cat" could become: sleeping on books, rainy window, warm lamp light, red wool scarf, steaming teacup. "Write a function that sorts a list of numbers" could become: village school, exam marks, strict teacher, summer term, wooden desks.
---
{task}
---"""


def request(model: str, prompt: str, rounds: int) -> dict:
    n = EACH + SPARE
    variant = {"type": "array", "items": {"type": "string"}, "minItems": n, "maxItems": n}
    schema = {"type": "object", "properties": {"variants": {"type": "array", "items": variant, "minItems": rounds, "maxItems": rounds}}, "required": ["variants"], "additionalProperties": False}
    return {"model": model, "messages": [{"role": "user", "content": ASK.format(rounds=rounds, n=n, task=prompt[:READ])}], "stream": True, "stream_options": {"include_usage": True}, "tool_choice": "none",
            "reasoning_effort": "none", "temperature": 1.0, "max_tokens": 40 * n * rounds, "response_format": {"type": "json_schema", "json_schema": {"name": "variants", "strict": True, "schema": schema}}}


def sets(said: str, rounds: int) -> list[list[str]] | None:
    """`rounds` lists of EACH, each from one variant, no keyword twice; None when there are not so many."""
    try:
        given = json.loads(said)["variants"]
    except (ValueError, KeyError, TypeError):
        return None
    seen, out = set(), []
    for variant in given if isinstance(given, list) else ():
        one = []
        for word in variant if isinstance(variant, list) else ():
            word = " ".join(str(word).replace(",", " ").split())
            if word and len(word) <= LONGEST and word.casefold() not in seen and len(one) < EACH:
                seen.add(word.casefold())
                one.append(word)
        if len(one) == EACH:
            out.append(one)
    return out[:rounds] if len(out) >= rounds else None


def line(words: list[str]) -> str:
    return "Details to work into it: " + ", ".join(words)

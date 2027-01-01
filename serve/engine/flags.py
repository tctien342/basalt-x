"""Reading engine flags from a list of command-line words."""
from __future__ import annotations

from .. import expert_modes


def flag_index(words: list[str], flag: str) -> int | None:
    """The index of the last `flag` in `words` (the engine's parser lets a later one win), or None."""
    return next((i for i in range(len(words) - 1, -1, -1) if words[i] == flag), None)


def flag_value(words: list[str], flag: str) -> str | None:
    """The word after the last `flag`; None when absent or when no word follows."""
    i = flag_index(words, flag)
    return words[i + 1] if i is not None and i + 1 < len(words) else None


def flag_int(words: list[str], flag: str) -> int | None:
    """The whole number after the last `flag`; None when absent or when the word is not one (`8k`): the engine
    refuses that value by name, so the server must not stop on it first."""
    value = flag_value(words, flag)
    try:
        return int(value) if value is not None else None
    except ValueError:
        return None


# the quality modes offered (a request's or an alias's `quality_mode`) as the engine's `qmode=` numbers them, best first; the
# engine's 1 lies between the two and is not offered
QUALITY_MODES = {"quality": 0, "performance": 2}
# a request's or an alias's `expert_prior` as the engine's `prior=` numbers it: how far an expert on a card is preferred to one of nearly the same weight that the
# CPU would compute (kernels/route_swap.hpp; 0.25, 0.5 or 1 on the router's logit)
EXPERT_PRIOR = {"off": 0, "light": 1, "medium": 2, "strong": 3}
# a request's or an alias's `layer_runs`: how often the layers run that stand several times in the model's file (the engine's `runs=`; INFO
# `runs=M` says how many times they stand there, Agnes-3.1-Pro: 3). M, like none, is the whole model
MOST_RUNS = 4


def layer_runs(value) -> int | None:
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MOST_RUNS):
        raise ValueError(f"layer_runs: a whole number from 1 to {MOST_RUNS}, not {value!r}")
    return value


# a request's or an alias's `missed_q2` as the engine's `q2miss=` numbers it: which tokens may use the 2-bit copy of a light expert
# that no card holds
MISSED_Q2 = {"off": 0, "drafts": 1, "all": 2}
# the server's own mark, never a request's or an alias's (the engine's `q2alone=1`): the copies serve this reply although it runs alone, where
# the engine leaves them out. The closeness test (serve/alias_check.py) sends it: it asks what the copies change, one text after the other
Q2_ALONE_KEY = "_q2_alone"
# a request's or an alias's `prompt_mode`: `performance` (the engine's `pmode=1`) reads new prompt parts under about 6,000 tokens with the 2-bit
# copy of every expert that no card holds
PROMPT_MODES = ("quality", "performance")


def quality_key(sampling) -> str:
    """The engine request's ` qmode=N` key; empty for a request that names no mode (the engine's own setting then). With
    `_quality_call` also ` qcall=`: the tokens around a tool call, which is written in quality whatever the mode."""
    mode, call = (sampling or {}).get("quality_mode"), (sampling or {}).get("_quality_call")
    return (f" qmode={QUALITY_MODES[mode]}" if mode in QUALITY_MODES else "") + (f" qcall={call[0]},{call[1]}" if call else "") + experts_key(sampling)


def reads_all(sampling) -> bool:
    """Whether a request with a list reads its prompt with all experts (`expert_reads: full`): only its reply is held to the list."""
    digest = (sampling or {}).get("_experts")
    return bool(digest) and not digest.startswith("keep") and sampling.get("expert_reads") == "full"


def experts_key(sampling) -> str:
    """` experts=<digest>`: the list the router picks among (serve/expert_modes.py), with ` expreads=0` for the reply only; empty for the whole model."""
    digest = (sampling or {}).get("_experts")
    k = (sampling or {}).get("adaptive_k")
    adapt = f" adaptk={expert_modes.adapt_word(k)}" if k else ""         # as many experts a token as it needs, at most this many in the last layers
    if prior := EXPERT_PRIOR.get((sampling or {}).get("expert_prior") or "off"):
        adapt += f" prior={prior}"
    if q2 := MISSED_Q2.get((sampling or {}).get("missed_q2") or "off"):
        adapt += f" q2miss={q2}" + (" q2alone=1" if sampling.get(Q2_ALONE_KEY) else "")
    if (sampling or {}).get("prompt_mode") == "performance":
        adapt += " pmode=1"
    if runs := (sampling or {}).get("layer_runs"):
        adapt += f" runs={runs}"
    if digest and digest.startswith("keep"):
        return f" expkeep={digest[4:]}{adapt}"
    return (f" experts={digest}" if digest else "") + (" expreads=0" if reads_all(sampling) else "") + adapt

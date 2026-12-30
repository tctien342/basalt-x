"""The context size of an alias (`defaults.context`): its values, their check, and which of them the running engine has room for."""
from __future__ import annotations

SIZES = (65536, 131072, 262144, 524288, 1048576)
DEFAULT = 524288                    # an alias without the setting
INFINITY = "infinity"               # a conversation of any length: its old part is folded, so that each request fits `base`
BASES = (262144, 524288)
INFINITY_LENGTH = 10_000_000        # what /v1/models says of it
STRETCH = {524288: 2, 1048576: 4}   # the YaRN factor (over 262144) that may be ticked for a window
PROFILES = {0: 0, 2: 1, 4: 2}       # the factor -> the engine's `rope_profile` (INFO rope_context_profiles=2)


def check(spec) -> None:
    """ValueError for a setting that no engine could follow."""
    if not isinstance(spec, dict) or set(spec) - {"size", "base", "rope"}:
        raise ValueError("context: an object of size, base and rope")
    size, base, rope = spec.get("size"), spec.get("base"), spec.get("rope", 0)
    if size != INFINITY and (type(size) is not int or size not in SIZES):
        raise ValueError(f'context.size: {", ".join(map(str, SIZES))} or "{INFINITY}"')
    if size == INFINITY and (type(base) is not int or base not in BASES):
        raise ValueError(f'context.base: {" or ".join(map(str, BASES))}, needed with size "{INFINITY}"')
    if size != INFINITY and "base" in spec:
        raise ValueError(f'context.base: only with size "{INFINITY}"')
    stretch = STRETCH.get(window(spec))
    if type(rope) is not int or rope not in (0, stretch):
        raise ValueError(f"context.rope: {f'0 or {stretch}' if stretch else 'only 0'} with {window(spec)} tokens")


def window(spec: dict | None) -> int:
    """The tokens one request may hold, prompt and answer."""
    return DEFAULT if spec is None else spec["base"] if spec["size"] == INFINITY else spec["size"]


def length(spec: dict | None, limit: int) -> int:
    """What a client is told, for a request limit of `limit` tokens."""
    return INFINITY_LENGTH if spec is not None and spec["size"] == INFINITY else limit


def profile(spec: dict | None) -> int:
    return PROFILES[(spec or {}).get("rope", 0)]


def cells(engine) -> tuple[int, ...]:
    """The tokens a request of each of the engine's RoPE profiles may hold, the model's own RoPE first: what a running engine reported
    (INFO `rope_context_profiles`, `rope_ctx`), before that what it is started with. 0: not known yet."""
    now = getattr(engine, "max_context", 0)
    most = now or getattr(engine, "known_ctx", 0) or getattr(engine, "configured_ctx", 0)
    info = (getattr(engine, "info", None) or {}) if now else {}
    more = info.get("rope_context_profiles") if info else getattr(engine, "rope_given", 0)
    if type(more) is not int or more not in (1, 2):
        return (most,)
    said = str(info.get("rope_ctx") or "").split(",")
    if len(said) != more + 1:
        return (most,) * (more + 1)
    return tuple(min(most, int(c)) if c.isdecimal() and int(c) else most for c in said)


def refusal(spec: dict | None, has: tuple[int, ...]) -> str | None:
    """Why an engine with these cells() cannot follow the setting; None when it can, and while its context is not known."""
    if spec is None or not any(has):
        return None
    if spec.get("rope") and len(has) != len(PROFILES):
        return f"context.rope: the engine runs without the stretched RoPE x{spec['rope']} (start it with --exp rope_context_profiles=2)"
    room = has[profile(spec)]
    if window(spec) > room:
        return f"context: {window(spec)} tokens do not fit the engine's context of {room} (its max-context{', with this RoPE' if spec.get('rope') else ''})"
    return None


def choices(has: tuple[int, ...], folds: bool) -> dict:
    """What an alias can be set to now, for the page. `folds`: this server folds conversations (serve/folds.py)."""
    return {"max": has[0], "rope": [0, *(rope for size, rope in STRETCH.items() if any(has) and refusal({"size": size, "rope": rope}, has) is None)],
            "infinity": folds and has[0] >= BASES[0]}

"""The closeness test of an alias over HTTP (serve/alias_check.py), guarded like /v1/benchmarks. `get` and `post` take the shown Service and return (status, JSON).

    GET  /v1/alias-check           {available, running: {alias, asked, pass, done, of, since, held, quick, examples (of the path that runs)} | null, failed: {alias, message, at} | null,
                                    results: {alias: the last result: `paths` {reading, writing, alias; a path as the original does it is left out}, each with its `examples`: places where
                                    the next token would be another,
                                    `asked` (the settings it was measured for), `quick` (`alias` alone, against the original of
                                    `original_at`) and `outdated`}}
    POST /v1/alias-check           {alias, settings: {quality_mode, expert_mode, expert_reads, adaptive_k, expert_prior, missed_q2, prompt_mode, layer_runs; absent = not set}, quick: true for the quick test} -> the same;
                                    409 while one runs, 503 without an engine
    POST /v1/alias-check/cancel    {} -> the same"""
from __future__ import annotations

from serve.alias_check import PATH as PREFIX
from serve.api.train import _call, _error

OWN_WHAT = "an alias's closeness test can be run"
OFF = "this server has no closeness test (it needs --train, for its texts)"


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def get(svc, path: str) -> tuple[int, dict]:
    if path != PREFIX:
        return _error(404, "not found")
    check = getattr(svc, "alias_check", None)
    return (200, {"available": False, "running": None, "failed": None, "results": {}}) if check is None else _call(lambda: (200, check.state()))


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    check = getattr(svc, "alias_check", None)
    if check is None or path not in (PREFIX, PREFIX + "/cancel"):
        return _error(404, OFF if check is None else "not found")
    return _call(lambda: (200, check.cancel() if path != PREFIX else check.start(req.get("alias"), req.get("settings"), req.get("quick", False))))

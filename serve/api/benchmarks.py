"""The benchmark's past runs over HTTP (serve/benchmarks.py), guarded like /v1/chats. `get` and `post` take the shown Service and return (status, JSON).

    GET  /v1/benchmarks                {available, runs: [{id, at, model, gpu, cpu, build, setup, speedups?, rows, shared, base?, pack?, size?}]} of the model in use, the newest first
    POST /v1/benchmarks                {model, gpu, cpu, build, setup, speedups?, rows, shared?, parallel?} -> the kept run
    POST /v1/benchmarks/<id>/delete"""
from __future__ import annotations

import re

from serve.api.train import _call, _error

PREFIX = "/v1/benchmarks"
OWN_WHAT = "the console's benchmark results can be read and changed"
ONE = re.compile(r"/v1/benchmarks/(\d{1,15})/delete")
OFF = "this server keeps no benchmark results"
__all__ = ["OWN_WHAT", "PREFIX", "get", "owns", "post"]


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def get(svc, path: str) -> tuple[int, dict]:
    if path != PREFIX:
        return _error(404, "not found")
    kept = getattr(svc, "benchmarks", None)
    return (200, {"available": False, "runs": []}) if kept is None else _call(lambda: (200, kept.list()))


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    kept, m = getattr(svc, "benchmarks", None), ONE.fullmatch(path)
    if kept is None or not m and path != PREFIX:
        return _error(404, OFF if kept is None else "not found")
    return _call(lambda: (200, kept.delete(int(m[1])) if m else kept.save(req)))

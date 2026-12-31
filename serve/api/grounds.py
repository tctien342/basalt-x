"""The owner's backgrounds for the shared picture over HTTP (serve/grounds), guarded like /v1/comparisons. `get` and `post` take the shown Service and return (status, JSON). The whole
contract: serve/grounds/README.md.

    GET  /v1/grounds                         {grounds: [row], setting, seq}, the newest first; cheap, to be asked again and again
    GET  /v1/grounds/<id>[/versions/<n>]     one with its current code and its versions; the code of a version
    POST /v1/grounds                         {prompt, alias?, name?, tries?}: the model writes one
    POST /v1/grounds/setting                 {alias?, tries?} -> {alias, writer, gone, tries}
    POST /v1/grounds/<id>/change | save | mend | back | seen | stop | delete

400 with `error.fields` for bad input, 404 for what is not there, 409 for what cannot be done now."""
from __future__ import annotations

import re

from serve.api.comparisons import _done
from serve.api.train import _error

PREFIX = "/v1/grounds"
OWN_WHAT = "backgrounds can be read and changed"
OFF = "this server keeps no backgrounds"
BODY_MAX = 1 << 20
ONE = re.compile(r"/v1/grounds/([0-9a-f]{12})(?:/versions/(\d{1,6}))?")
DO = re.compile(r"/v1/grounds/([0-9a-f]{12})/(change|save|mend|back|seen|stop|delete)")


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def _grounds(svc):
    if getattr(svc, "grounds", None) is None:
        raise KeyError(OFF)
    return svc.grounds


def get(svc, path: str) -> tuple[int, dict]:
    def answer():
        grounds = _grounds(svc)
        if path == PREFIX:
            return 200, grounds.list()
        if not (m := ONE.fullmatch(path)):
            return _error(404, "not found")
        return 200, grounds.version(m[1], int(m[2])) if m[2] else grounds.get(m[1])
    return _done(answer)


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    def answer():
        grounds = _grounds(svc)
        if path == PREFIX:
            return 200, grounds.add(req)
        if path == PREFIX + "/setting":
            return 200, grounds.set(req)
        if not (m := DO.fullmatch(path)):
            return _error(404, "not found")
        do = getattr(grounds, m[2])
        return 200, do(m[1]) if m[2] in ("stop", "delete") else do(m[1], req)
    return _done(answer)

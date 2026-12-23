"""The HTTP API of the scripts that prepare rows (serve/prepare.py), guarded like /v1/train. A place is a query or a body with
{for: "pack", source | repo, config?, split?} or {for: "lora", job | repo, config?, split?}.

    GET  /v1/scripts?for=pack&source=ID     {version, text, sha, by, at, last, kept, problem, workers, asks, before}: the draft, `last`: its last try, `before`: the text that a change of the agent's replaced, until the owner writes, `kept`: what the place has now
                                            &rows=1-5: with that many of the place's first rows, cut to be shown
    POST /v1/scripts                        {place.., text, version, by?}: a new draft from version `version`; 409 with the present one ({"draft"}) when that is not it any more
    POST /v1/scripts/try                    {place.., workers?, asks?}: the draft over some rows: last {sha, error, in, out, left_out, failed, errors, seconds, check, asked?, rows: [{before, after, error}]}

Nothing is prepared, written or trained by these; a script goes to work through /v1/knowledge and /v1/train, once its text was tried here."""
from __future__ import annotations

from serve.api.train import OFF, _call, _error
from serve.prepare import Changed

PREFIX = "/v1/scripts"
OWN_WHAT = "scripts can be written"


def owns(path: str) -> bool:
    return path == PREFIX or path == PREFIX + "/try"


def _scripts(svc):
    train = getattr(svc, "train", None)
    return train and train.scripts


def get(svc, path: str, query: dict) -> tuple[int, dict]:
    if (scripts := _scripts(svc)) is None or path != PREFIX:
        return _error(404, OFF if scripts is None else "not found")
    return _call(lambda: (200, scripts.read({k: v[0] for k, v in query.items()})))


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    if (scripts := _scripts(svc)) is None:
        return _error(404, OFF)
    try:
        return _call(lambda: (200, scripts.write(req) if path == PREFIX else scripts.attempt(req)))
    except Changed as exc:
        return 409, {"error": {"message": str(exc)}, "draft": exc.now}

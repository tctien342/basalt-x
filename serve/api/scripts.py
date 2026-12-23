"""The HTTP API of the scripts that prepare rows (serve/prepare.py), guarded like /v1/train. A place is a query or a body with
{for: "pack", source | repo, config?, split?} or {for: "lora", job | repo, config?, split?}. With a source `at: "facts"` is the blocks behind the facts that a model picked from it.
The place of a job with a set of several datasets is all their rows, as chats with the dataset's name in `source`.

    GET  /v1/scripts?for=pack&source=ID     {version, text, sha, by, at, last, kept, problem, workers, asks, before}: the draft, `last`: its last try, `before`: the text that a change of the agent's replaced, until the owner writes, `kept`: what the place has now
                                            &rows=1-5: with that many of the place's first rows, cut to be shown
    POST /v1/scripts                        {place.., blocks: [{id?, name, text, workers?, batch?, asks?, off?}], read? | text: of the only block, version, by?}: a new draft from version `version`; 409 with the present one ({"draft"}) when that is not it any more
    POST /v1/scripts/try                    {place..}: the draft over some rows: last {sha, error, block: the one that broke, in, out, left_out, failed, errors, seconds, check, asked?, rows: [{before, after, error}],
                                            blocks: [{id, in, out, left_out, failed, errors, asked?, rows: [{before, of, after, made, error}]}]}
    GET  /v1/scripts/ready?for=pack&at=       {blocks: [{id, name, group, what, text, batch?}] ready-made ones, flows: [{id, name, blocks, at}] of the owner}
    POST /v1/scripts/flows                  {for, name, blocks}: keeps a flow under a name; POST /v1/scripts/flows/delete {for, id}. Both answer as /ready does
    POST /v1/scripts/again                  {place.., block}: a block of the script in use runs again, and what comes after it where its rows are other now

Nothing is prepared, written or trained by these; a script goes to work through /v1/knowledge and /v1/train, once its text was tried here."""
from __future__ import annotations

from serve.api.train import OFF, _call, _error
from serve.prepare import Changed

PREFIX = "/v1/scripts"
VERBS = {PREFIX: "write", PREFIX + "/try": "attempt", PREFIX + "/again": "forget", PREFIX + "/flows": "save_flow", PREFIX + "/flows/delete": "drop_flow"}
READY = PREFIX + "/ready"
OWN_WHAT = "scripts can be written"


def owns(path: str) -> bool:
    return path in VERBS or path == READY


def _scripts(svc):
    train = getattr(svc, "train", None)
    return train and train.scripts


def get(svc, path: str, query: dict) -> tuple[int, dict]:
    if (scripts := _scripts(svc)) is None or path not in (PREFIX, READY):
        return _error(404, OFF if scripts is None else "not found")
    return _call(lambda: (200, (scripts.ready if path == READY else scripts.read)({k: v[0] for k, v in query.items()})))


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    if (scripts := _scripts(svc)) is None or path not in VERBS:
        return _error(404, OFF if scripts is None else "not found")
    try:
        return _call(lambda: (200, getattr(scripts, VERBS[path])(req)))
    except Changed as exc:
        return 409, {"error": {"message": str(exc)}, "draft": exc.now}

"""The helper's HTTP API (serve/helper.py), guarded like /v1/train. `get` and `post` take the shown Service and return (status, JSON).

    GET  /v1/helper         {helper, advisor, away, jobs: [{key, label, does, outside, own, quick, plain, choice, default, now, trouble}], aliases, deciders}
                            helper, advisor: null or {url, model, calls, key, thinking, temperature, top_p, top_k, max_tokens, seconds, public, away},
                            `key` only as true or false; choice: null (as before), "@helper", "@advisor" (train-advisor only) or an alias; now: who does it at present;
                            outside: false: only an alias of this server can; own: what the job says itself also to an alias that was chosen, of effort, temperature and
                            max_tokens (all else, and all of the rest, is the alias's); quick: one token is read, only aliases of `deciders` can;
                            plain: who does it when `now` is null, "": nobody;
                            trouble: null or {at, why}, why the helper did not do the job's last call
    POST /v1/helper         {helper?, advisor?: null or the fields above but `public` and `away`, jobs?: {key: choice}} -> the same; at once and kept
    POST /v1/helper/look    {url, key?} -> {url, models: [{id, owner, refused}], slots, calls, public, switch}
    POST /v1/helper/try     {url, model, ...} -> {seconds, tok_s, thought, problem}: one small task

400: bad input ({"errors": {field or job: reason}}); 502: the endpoint does not answer or does not speak the OpenAI API."""
from __future__ import annotations

from serve.api.train import _call, _error

PREFIX = "/v1/helper"
OWN_WHAT = "the helper can be changed"


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/")


def get(svc, path: str) -> tuple[int, dict]:
    return _call(lambda: (200, svc.helper.shown())) if path == PREFIX else _error(404, "not found")


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    act = {PREFIX: svc.helper.save, PREFIX + "/look": svc.helper.look, PREFIX + "/try": svc.helper.try_it}.get(path)
    return _call(lambda: (200, act(req))) if act else _error(404, "not found")

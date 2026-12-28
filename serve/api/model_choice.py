"""The model in use and the change to another one (serve/model_choice.py), for the console's Engine page, guarded like /v1/benchmarks.

    GET  /v1/model-choice              {available, model, trial, failed: {model, why, at} | null, switching: {model, since, phase, requests} | null,
                                        fetch: {model, phase: reading | fetching | waiting | stopping | failed, have, bytes, per_s, why} | null,
                                        models: [{name, alias, file, bytes: null when it is not on the disk, lacks: [text], source: {repo, bytes, missing, free} | null}]};
                                       {available: false} without `model-choice`
    POST /v1/model-choice {model}      the same, once the change is under way; the model in use takes a waiting change back
    POST /v1/model-choice {model, fetch: true}     fetches the model's file first when it is not on the disk, then changes
    POST /v1/model-choice {discard: true}          ends the fetch and deletes what there is of the file"""
from __future__ import annotations

PREFIX = "/v1/model-choice"
OWN_WHAT = "the model can be changed"
__all__ = ["OWN_WHAT", "PREFIX", "get", "owns", "post"]


def owns(path: str) -> bool:
    return path == PREFIX


def get(router) -> tuple[int, dict]:
    return 200, router.choice.get() if router.choice is not None else {"available": False}


def post(router, req: dict) -> tuple[int, dict]:
    if router.choice is None:
        return 404, {"error": {"type": "invalid_request_error", "message": "this server has no choice of models (server.model-choice)"}}
    return router.choice.discard() if req.get("discard") is True else router.choice.begin(req.get("model"), req.get("fetch"))

"""The model in use and the change to another one (serve/model_choice.py), for the console's Engine page, guarded like /v1/benchmarks.

    GET  /v1/model-choice              {available, model, trial, failed: {model, why, at} | null, switching: {model, since, phase, requests} | null,
                                        models: [{name, file, bytes, lacks: [text]}]}; {available: false} without `model-choice`
    POST /v1/model-choice {model}      the same, once the change is under way; the model in use takes a waiting change back"""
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
    return router.choice.begin(req.get("model"))

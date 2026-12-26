"""The training pages' HTTP API (serve/train/manager.py), guarded like /v1/lora. `get`, `post` and `upload` take the
shown Service and return (status, JSON).

    GET  /v1/train                                    {available, reason, runner, window, jobs, queue}; runner: {.., card: engine|lent|returning|null, waits: chat|night|null}
    GET  /v1/train/defaults                           {config, settings: [{key, label, help, type, min, max, default, group}], server_settings, limits, estimates}
    GET  /v1/train/jobs/<id>                          the job: summary, config, data, prompts, metrics, trainer, versions, log
    GET  /v1/train/jobs/<id>/report?v=N               {v, eval_loss, judge, regression, samples, recommendation, notes}
    POST /v1/train/jobs                               {name, about, data: {source, repo?, config?, split?, revision?}, config, kind?: lora|experts}
    POST /v1/train/jobs/<id>/edit                     {name?, about?, config?, data?}
    POST /v1/train/jobs/<id>/check                    {config}: {config, plan} the job would have with it; nothing is kept
    POST /v1/train/jobs/<id>/advise                   {question?}: {verdict: go|change|stop, summary, points: [{severity, about, finding, advice, change, refused?}], questions, by, seconds}
    POST /v1/train/jobs/<id>/start|pause|resume|stop|queue|unqueue|duplicate|delete
    POST /v1/train/jobs/<id>/upload?name=F            the file as the raw body (application/octet-stream)
    POST /v1/train/jobs/<id>/data                     {mapping?, limit?, eval_share?, synthetic?}
    POST /v1/train/jobs/<id>/testset                  {count} | {prompts: [...]}
    POST /v1/train/jobs/<id>/versions/N/publish|rollback|delete; of an expert list's job publish {count?, confirm?}, withdraw, compare
    POST /v1/train/queue                              {order?: [ids], window?: {start, end, tz, enabled, idle_min, on_request, resume_after_s, prepare, night_cards}}
    POST /v1/train/data/inspect                       {repo, config?, split?, revision?}
    POST /v1/train/data/search                        {query?, language?, limit?}: datasets of the hub
    POST /v1/train/sets/plan                          the body of /sets, checked and explained; nothing is kept
    POST /v1/train/sets                               {job?, name, about, config?, sources: [{repo, revision?, config?, split?, mapping?, limit?, filters?}],
                                                       rows?: [{user, assistant, system?}], eval_share?}: a job from several datasets
    GET|POST /v1/engine/secrets, POST /v1/engine/secrets/check     the owner's tokens (serve/tokens.py; the check takes {"name"}, else the hf-token); a value is never answered

404: training is not configured (--train) or no such job; 400: bad input ({"errors": {field: reason}} for fields); 409:
the job is in no state for it, or the library refused; 502: Hugging Face; 503: the model cannot be used now."""
from __future__ import annotations

import re

from serve.engine.errors import EngineDied, EngineStarting, GpuBusy
from serve.engine.lora_library import Busy, Refused
from serve.train.data import DataError
from serve.train.manager import Conflict
from serve.train.store import Invalid

PREFIX = "/v1/train"
SECRETS = "/v1/engine/secrets"
OWN_WHAT = "training jobs and the Hugging Face token can be changed"
BODY_MAX = 4 << 20                  # a test set of 100 long prompts
JOB = re.compile(r"/v1/train/jobs/([A-Za-z0-9-]+)")
ACTION = re.compile(r"/v1/train/jobs/([A-Za-z0-9-]+)/(edit|check|advise|start|pause|resume|stop|queue|unqueue|duplicate|delete|data|testset|report|upload)")
VERSION = re.compile(r"/v1/train/jobs/([A-Za-z0-9-]+)/versions/([1-9][0-9]{0,5})/(publish|rollback|delete|withdraw|compare)")
OFF = "training is not configured on this server (--train)"


def owns(path: str) -> bool:
    return path == PREFIX or path.startswith(PREFIX + "/") or path == SECRETS or path.startswith(SECRETS + "/")


def is_upload(path: str) -> bool:
    m = ACTION.fullmatch(path)
    return m is not None and m.group(2) == "upload"


def _error(code: int, message: str, limit: dict | None = None) -> tuple[int, dict]:
    """`limit`: of github.Limited, for the page to say when it goes on."""
    return code, {"error": {"message": message, **({"limit": limit} if limit else {})}}


def _call(fn) -> tuple[int, dict]:
    try:
        return fn()
    except KeyError as exc:
        return _error(404, str(exc.args[0]) if exc.args else "not found")
    except Invalid as exc:
        return 400, {"errors": exc.errors, "error": {"message": str(exc)}}
    except (Conflict, Busy) as exc:
        return _error(409, str(exc))
    except (DataError, Refused) as exc:
        return _error(400, str(exc))
    except (GpuBusy, EngineDied, EngineStarting) as exc:
        return _error(503, str(exc))
    except ValueError as exc:
        return _error(400, str(exc))
    except RuntimeError as exc:
        return _error(502, str(exc), getattr(exc, "limit", None))
    except OSError as exc:
        return _error(503, f"the server could not read or write: {exc.strerror or exc}")


def get(svc, path: str, query: dict) -> tuple[int, dict]:
    center = getattr(svc, "train", None)
    if center is None:
        if path == PREFIX:
            return 200, {"available": False, "reason": OFF, "runner": {"state": "idle", "job": None, "why": None},
                         "window": None, "jobs": [], "queue": []}
        return _error(404, OFF)

    def read():
        if path == SECRETS:
            return 200, center.secrets.describe()
        if path == PREFIX:
            return 200, center.overview()
        if path == PREFIX + "/defaults":
            return 200, center.defaults()
        m = JOB.fullmatch(path)
        if m:
            return 200, center.detail(m.group(1))
        m = ACTION.fullmatch(path)
        if m and m.group(2) == "report":
            return 200, center.report(m.group(1), int((query.get("v") or ["0"])[0]))
        return _error(404, "not found")
    return _call(read)


def post(svc, path: str, req: dict) -> tuple[int, dict]:
    center = getattr(svc, "train", None)
    if center is None:
        return _error(404, OFF)

    def write():
        if path == SECRETS:
            return 200, center.secrets.set(req)
        if path == SECRETS + "/check":
            return 200, center.secrets.check(req.get("name", "hf-token"))
        if path == PREFIX + "/jobs":
            return 200, center.create(req)
        if path == PREFIX + "/queue":
            return 200, center.queue(req)
        if path == PREFIX + "/data/inspect":
            return 200, center.inspect(req)
        if path == PREFIX + "/data/search":
            return 200, center.search(req)
        if path == PREFIX + "/sets/plan":
            return 200, center.plan_set(req)
        if path == PREFIX + "/sets":
            return 202, center.make_set(req)
        m = VERSION.fullmatch(path)
        if m:
            return (200 if m.group(3) == "delete" else 202), center.version(m.group(1), int(m.group(2)), m.group(3), req)
        m = ACTION.fullmatch(path)
        if not m or m.group(2) in ("report", "upload"):
            return _error(404, "not found")
        ident, verb = m.groups()
        if verb == "edit":
            return 200, center.edit(ident, req)
        if verb == "check":
            return 200, center.try_config(ident, req)
        if verb == "advise":
            return 200, center.advise(ident, req)
        if verb == "data":
            return 202, center.prepare(ident, req)
        if verb == "testset":
            return (200 if "prompts" in req else 202), center.testset(ident, req)
        return 200, center.act(ident, verb)
    return _call(write)


def upload(svc, path: str, query: dict, read, length: int) -> tuple[int, dict]:
    center = getattr(svc, "train", None)
    if center is None:
        return _error(404, OFF)
    return _call(lambda: (200, center.upload(ACTION.fullmatch(path).group(1), (query.get("name") or [""])[0], read, length)))

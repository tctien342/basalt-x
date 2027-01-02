"""The training page's operations (serve/api/train.py is their HTTP face): jobs and their verbs, the data import, the
test set, the night queue, the evaluation a finished run gets, and its versions in the adapter library."""
from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
from contextlib import closing
from itertools import islice
from pathlib import Path

from serve import expert_modes
from serve import ROOT, aside, blocks, github, hf, prepare, tokens
from serve.background import PAUSED
from serve.engine.lora_library import MAX_ABOUT, alias_modules
from serve.engine.lora_writer import plain
from serve.helper import Helper
from serve.prepare_ask import Asker
from serve.train import advisor
from serve.train import answers as answers_mod
from serve.train import data as data_mod
from serve.train import evaluate as ev
from serve.train import origin as origin_mod
from serve.train import settings
from serve.train import sources as src
from serve.train import store as st
from serve.train.runner import ASAP_S, AT_ONCE, SESSION, STOP_S, Cancelled, Runner
from serve.train.store import is_list, is_lora, is_pack

NAME_MAX, ABOUT_MAX = 80, 4000
LIST_ROWS = 10              # an expert list from fewer rows says nothing
STEADY_ROWS = 100           # ... and under this many different ones its two halves disagree
EVAL_PROMPTS = 30           # held-out rows used when the job has no test set of its own
CALL_TRIES = 30             # a test set or synthetic rows dropped this often by requests gives up
OP_WAIT_S = 900.0           # one adapter library operation
ENDED = ("done", "stopped", "failed")


class Conflict(Exception):
    """The job is in no state for this (HTTP 409)."""


def slug(name: str) -> str:
    plain = unicodedata.normalize("NFKD", name.replace("đ", "d").replace("Đ", "D")).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")[:32] or "trained"


class TrainCenter:
    """`cfg`: --train ({"path", "python", "code", "module"}). `service`: the model the jobs train
    against. `engines()`: every loaded Service. `host`/`port`/`key`: the bridge's own API, for the model calls."""

    def __init__(self, cfg: dict, service, engines, *, host: str, port: int, key=lambda: None, clock=time.time, helper=None, sandbox=None, **runner):
        self.cfg, self.svc, self.clock = cfg, service, clock
        self.python = cfg.get("python") or sys.executable
        self.store = st.Store(cfg["path"], clock)
        self.secrets = tokens.Secrets(os.path.join(cfg["path"], "secrets.json"))
        hf.set_token_source(lambda: self.secrets.token("hf-token"))
        github.set_token_source(lambda: self.secrets.token("github-token"))
        self.runner = Runner(self.store, service, engines, command=self._command, describe=self._describe,
                             evaluate=self._evaluate, answer=self._answer, trainer=self._trainer, clock=clock, **runner)
        self.call = ev.Caller(self.runner, host, port, key)
        helper = helper or Helper()
        self.jobs = {key: helper.job(key, self.writer_alias) for key in ("train-rows", "train-prompts", "train-judge")}
        self.sent = set()                       # the cancel events of the writer's and the scripts' calls that are at the engine
        self.scripts = prepare.Scripts(os.path.join(cfg["path"], "scripts"), sandbox, clock)     # the owner's, for these rows and the knowledge sources'
        self.scripts.takers["lora"], self.scripts.asker = self, Asker(self, helper, os.path.join(cfg["path"], "scripts", "answers.sqlite"))
        self.advisor = advisor.Advisor(self, helper)
        self.imports = threading.Lock()         # one preparation at a time: rows are tokenized beside the serving

    def start(self) -> None:
        self.runner.start()

    def close(self) -> None:
        self.runner.close()

    # -- the trainer --
    def _command(self, folder: Path):
        code = self.cfg.get("code") or str(ROOT)
        env = {**os.environ, "PYTHONPATH": code, "PYTHONUNBUFFERED": "1"}
        module = "train.prune" if is_list(self._job(folder.name)) else "train.run"
        return [self.python, "-m", self.cfg.get("module") or module, "--job", str(folder)], code, env

    def _describe(self, job: dict) -> dict:
        """What job.json says over the job's settings (train/README.md): `base` is the served pack's folder for the
        trainer, `base_alias` the model name the adapter is for, the engine's expert profile, and `experts_ram` its RAM copy
        of the experts where the trainer can read it (None: it reads the pack)."""
        engine = self.svc.engine
        args = list((getattr(engine, "spawn", None) or (None, []))[1])
        fd, pid = (getattr(engine, "info", None) or {}).get("experts_fd"), getattr(getattr(engine, "proc", None), "pid", None)
        mode = job["config"].get("expert_mode") or expert_modes.FULL
        profile = args[args.index("--expert-profile") + 1] if "--expert-profile" in args[:-1] else None
        least = settings.LEAST[job["config"]["size"]] if is_list(job) else None
        return {**({"least": least, "counts": [n for n in settings.LEAST.values() if n >= least], "guards": str(self._guards())} if least else {}),
                "base": getattr(self.svc.engine, "model_path", None), "base_alias": job["config"].get("base") or self.svc.model,
                "expert_profile": profile, **({"expert_list": expert_modes.LIBRARY.path(mode)} if mode != expert_modes.FULL and not is_pack(job) else {}), **({"batch_tokens_two": settings.PACK_BATCH_TWO} if is_pack(job) else {}), "experts_ram": f"/proc/{pid}/fd/{fd}" if fd and pid and engine.alive() else None}

    def _guards(self) -> Path:
        """The general texts that every expert list is measured on beside the owner's data (tools/guards)."""
        return self.store.root / "guards"

    # -- reading --
    def _job(self, ident: str) -> dict:
        job = self.store.get(ident) if st.JOB_ID.fullmatch(ident) else None
        if job is None:
            raise KeyError(f"no training job {ident}")
        return job

    def _registry(self) -> dict:
        lib = getattr(self.svc, "lora_library", None)
        try:
            return lib.registry() if lib is not None else {"adapters": {}, "aliases": {}}
        except (OSError, ValueError):
            return {"adapters": {}, "aliases": {}}

    def adapter_of(self, ident: str, reg: dict | None = None) -> tuple[str | None, dict | None]:
        """(id, entry) of the library's adapter made from job `ident` (the evaluation's passing one is not it)."""
        for name, entry in (reg or self._registry())["adapters"].items():
            source = entry.get("source") or {}
            if source.get("type") == "trained" and source.get("job") == ident and name != self._eval_id(ident):
                return name, entry
        return None, None

    def summary(self, job: dict, reg: dict | None = None) -> dict:
        return {**{k: job[k] for k in ("id", "name", "about", "state", "mode", "progress", "created", "updated", "why")}, "pack": is_pack(job), "kind": "pack" if is_pack(job) else "experts" if is_list(job) else "lora",
                **({"list": self._list_of(job), "why": self._why_list(job)} if is_list(job) else {}),
                "data": {"source": job["data"].get("source"), "rows": job["data"].get("rows"), "blocks": len(blocks.on(job["data"].get("script"))), "tests": len(job["testset"] or [])},
                "versions": len(job["versions"]), "adapter": self.adapter_of(job["id"], reg)[0],
                **({"why": PAUSED} if job["state"] == "evaluating" and self.runner.background.held([self.runner.evaluation_cancel]) else {})}

    def overview(self) -> dict:
        jobs, reg = self.store.jobs(), self._registry()
        next_job = self.runner.next_job()
        if next_job and next_job["state"] in st.ACTIVE:
            runner = {"state": "training", "job": next_job["id"], "why": next_job["why"] or None}
        else:
            waiting = next_job or next(iter(self.store.line()), None)
            night = self.store.queue_settings()["enabled"]        # off: the page says so itself
            why = None if waiting is None else waiting["why"] or (None if next_job or not night else "waiting for the night window")
            runner = {"state": "waiting" if waiting else "idle", "job": waiting and waiting["id"], "why": why}
        runner.update(card=self.runner.card(), waits=self.runner.waits())
        return {"available": True, "reason": None, "runner": runner, "window": self.store.queue_settings(),
                "jobs": [self.summary(j, reg) for j in reversed(jobs)], "queue": self.store.queue()}

    def detail(self, ident: str) -> dict:
        job, reg = self._job(ident), self._registry()
        folder = self.store.folder(ident)
        metrics = {"train": [], "eval": []}
        for row in st.read_lines(folder / "metrics.jsonl"):
            if names := {k: row[k] for k in ("learnt", "names", "new") if k in row}:          # of a knowledge pack
                metrics.setdefault("names", []).append({"step": row.get("step"), **names})
            if "eval_loss" in row:
                metrics["eval"].append([row.get("step"), row["eval_loss"]])
            elif "loss" in row:
                metrics["train"].append([row.get("step"), row["loss"], row.get("lr"), row.get("grad_norm")])
        adapter = self.adapter_of(ident, reg)[1]
        state_of = {adapter["source"].get("version"): adapter["status"]} \
            if adapter and adapter["status"] in ("testing", "live") else {}
        if is_pack(job):
            entry = (reg.get("ple_packs") or {}).get(job["data"]["of"]) or {"versions": []}
            state_of = {v["origin"]["run"]: entry["status"] for v in entry["versions"] if (v.get("origin") or {}).get("job") == ident}
        versions = [{**v, "adapter_state": state_of.get(v["v"]), "trained": self._trained(folder / "versions" / f"v{v['v']}"),
                     "report": st.read_json(folder / "versions" / f"v{v['v']}" / "eval.json"),
                     **({"found": st.read_json(folder / "versions" / f"v{v['v']}" / "report.json")} if is_list(job) else {})} for v in job["versions"]]
        return {**self.summary(job, reg), "config": job["config"], "plan": self._plan(job["config"], job["data"]) if is_lora(job) else None,
                "data": job["data"], "prompts": job["testset"],
                "metrics": metrics, "trainer": st.read_json(folder / "state.json"), "versions": versions,
                "log_tail": self.runner.log_tail(ident)}

    def report(self, ident: str, v: int) -> dict:
        job = self._job(ident)
        if not any(x["v"] == v for x in job["versions"]):
            raise KeyError(f"no version v{v}")
        return st.read_json(self.store.folder(ident) / "versions" / f"v{v}" / "eval.json") or \
            {"notes": ["there is no test report for this version"]}

    def defaults(self) -> dict:
        cap = self._engine_limits(None)["rank_cap"]
        described = [{**s, "max": min(s["max"], cap)} if s["key"] == "rank" and cap else {**s, "choices": expert_modes.choices()} if s["type"] == "experts" else s for s in settings.SETTINGS]
        return {"config": {**settings.DEFAULT_CONFIG, "base": self.svc.model}, "settings": described, "server_settings": settings.SERVER_SETTINGS,
                "list_settings": settings.LIST_SETTINGS if expert_modes.LIBRARY is not None else [],
                "limits": {"rows": data_mod.ROWS_MAX, "upload_mib": data_mod.UPLOAD_MAX >> 20,
                           "test_prompts": ev.PROMPTS_MAX, "synthetic_rows": ev.ROWS_MAX},
                "estimates": {"tok_s": self._speed() or settings.USUAL_TOK_S}}

    # -- settings --
    def _speed(self) -> float | None:
        """The training speed that the present trainer measured last, in tokens a second; None when it has not run yet."""
        now = self._trainer()
        return next((j["progress"]["tok_s"] for j in reversed(self.store.jobs()) if is_lora(j) and j["progress"].get("tok_s") and j["progress"].get("trainer") == now), None)

    def _trainer(self) -> str:
        """Which trainer this is: a checksum of its code."""
        files = sorted((Path(self.cfg["code"]) / "train").glob("*.py"))
        return hashlib.sha256(b"\0".join(f.name.encode() + b"\0" + f.read_bytes() for f in files)).hexdigest()[:12]

    def _plan(self, config: dict, data: dict) -> dict:
        folders = (self.store.folder(j["id"]) / "versions" / f"v{v['v']}" for j in self.store.jobs() if is_lora(j) for v in j["versions"])
        ran = max((t["config"].get("batch_tokens", 0) for t in map(self._trained, folders) if t), default=0)
        return settings.plan(config, data, self._speed(), ran)

    def _engine_limits(self, base: str | None) -> dict:
        """What the engine can load of an adapter that is stacked on alias `base`'s, as `settings.check` takes it."""
        lib = getattr(self.svc, "lora_library", None)
        if lib is None:
            return {"rank_cap": None, "head": None}
        reg = self._registry()
        stack = {n: reg["adapters"].get(n) or {} for n in (reg["aliases"].get(base or self.svc.model) or {}).get("adapters", [])}
        ranks: dict[str, float] = {}
        for entry in stack.values():
            for module in alias_modules(entry):
                ranks[module] = ranks.get(module, 0) + (entry.get("rank") or 0)
        # two modules that read the same input share the cap (lora_seats.PARTNER): half of it for each
        return {"rank_cap": max(1, int(lib.r_cap() // 2 - max(ranks.values(), default=0))),
                "head": next((n for n, entry in stack.items() if "lm_head" in alias_modules(entry)), None)}

    def _checked(self, spec, job: dict | None = None, every: bool = False) -> dict:
        if job and is_list(job):
            return settings.check_list(spec, job["config"], every=every)
        current = job["config"] if job else {}
        base = (spec.get("base") if isinstance(spec, dict) else None) or current.get("base")
        versions = {f"v{n}": (self._trained(d) or {}).get("config") for n, d in self.store.version_dirs(job["id"]).items()} if job else {}
        return settings.check(spec, current, versions=versions, every=every, **self._engine_limits(base if isinstance(base, str) else None))

    def try_config(self, ident: str, spec: dict) -> dict:
        """The job's settings with those of `spec` over them, checked as before a start, and what the run then comes to; nothing is kept."""
        if set(spec) - {"config"}:
            raise st.Invalid({"body": "config"})
        job = self._adapter(self._job(ident))
        config = self._checked(spec.get("config"), job, every=True)
        return {"config": config, "plan": self._plan(config, job["data"]) if is_lora(job) else None}

    def advise(self, ident: str, spec: dict) -> dict:
        """{"question"?}: what the advisor says of the job as it is; nothing is changed."""
        job = self._job(ident)
        if is_list(job):
            raise Conflict("the advisor reviews adapters and knowledge packs; an expert list is measured")
        check = None if is_pack(job) else lambda change: self._checked(change, job)
        return self.advisor.advise(advisor.job_facts(job, self.detail(ident), [] if is_pack(job) else self.defaults()["settings"]), spec, check)

    @staticmethod
    def _trained(folder: Path) -> dict | None:
        """The settings version `folder` was trained with, from the trainer's report."""
        config = (st.read_json(folder / "report.json") or {}).get("config")
        return {"config": config, "parts": settings.parts(config)} if config else None

    # -- jobs --
    def _named(self, spec: dict, job: dict | None = None) -> tuple[str, str]:
        name = spec.get("name", job and job["name"])
        about = spec.get("about", job["about"] if job else "")
        errors = {}
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= NAME_MAX:
            errors["name"] = f"1-{NAME_MAX} characters"
        if not isinstance(about, str) or len(about) > ABOUT_MAX:
            errors["about"] = f"at most {ABOUT_MAX} characters"
        if errors:
            raise st.Invalid(errors)
        return name.strip(), about.strip()

    def _source(self, spec) -> dict:
        """A job's data source: {"source", and for "hf" the repo, config, split and revision}."""
        if spec is None:
            return {"source": "none"}
        if not isinstance(spec, dict) or spec.get("source", "none") not in ("hf", "upload", "none"):
            raise st.Invalid({"data": '{"source": "hf" | "upload" | "none"}'})
        out = {"source": spec.get("source", "none")}
        if out["source"] == "hf":
            for key in ("repo", "config", "split", "revision"):
                value = spec.get(key)
                if value is not None and not isinstance(value, str):
                    raise st.Invalid({key: "a string"})
                out[key] = value or None
            if not out["repo"] or not data_mod.REPO.fullmatch(out["repo"]):
                raise st.Invalid({"repo": '"owner/name" of a Hugging Face dataset'})
        return out

    def create(self, spec: dict) -> dict:
        name, about = self._named(spec)
        kind = spec.get("kind") or "lora"
        if kind not in ("lora", "experts") or kind == "experts" and expert_modes.LIBRARY is None:
            raise st.Invalid({"kind": "lora or experts" if expert_modes.LIBRARY is not None else "this model has no expert modes"})
        if kind == "experts":
            job = self.store.create(name, about, self._source(spec.get("data")), settings.check_list(spec.get("config")), kind)
        else:
            job = self.store.create(name, about, self._source(spec.get("data")), self._checked(spec.get("config")))
        return self.summary(job)

    @staticmethod
    def _adapter(job: dict) -> dict:
        if is_pack(job):
            raise Conflict("a knowledge pack's job takes its rows from its source and its settings from the trainer: train it again on the Knowledge page")
        return job

    def _packs(self):
        packs = getattr(getattr(self.svc, "lora_library", None), "packs", None)
        if packs is None:
            raise Conflict("this model takes no knowledge packs")
        return packs

    def _pack_job(self, source: str) -> dict | None:
        """The newest job that trains, or trained, the pack of `source`."""
        return next((j for j in reversed(self.store.jobs()) if is_pack(j) and j["data"]["of"] == source), None)

    def pack_plan(self, source: str, names: int) -> dict:
        """What the page says before a pack is trained: {"seconds": None when not measured, "job": its newest job, "why": it cannot be, "beside": the engine answers meanwhile}."""
        job = self._pack_job(source)
        try:
            self._packs()
            why = None
        except Conflict as exc:
            why = str(exc)
        return {"seconds": settings.pack_seconds(names), "job": job and self.summary(job), "why": why, "night": self.store.queue_settings(), "beside": self.runner.loan.offered()}

    def pack_waits(self, source: str) -> bool:
        """Whether a job for this pack could be made or renewed now: none is at work or half done, and the model takes packs."""
        job = self._pack_job(source)
        return getattr(getattr(self.svc, "lora_library", None), "packs", None) is not None and not (job and self._begun(job))

    def pack_queued(self, source: str) -> dict | None:
        """The job for this pack that waits in the queue and has not begun."""
        job = self._pack_job(source)
        return job if job and job["state"] == "queued" and not job["run"]["started"] else None

    @staticmethod
    def _begun(job: dict) -> bool:
        return job["state"] in (*st.ACTIVE, "paused") or job["state"] == "queued" and job["run"]["started"]

    def create_pack(self, source: str, name: str, got: dict, verb: str = "start", changed: bool = False) -> dict | None:
        """Train the pack of knowledge source `source` on `got` (`Writer.pack_rows`): at once, or "queue" for the night. The settings are the trainer's own.
        A job of it that still waits takes the new rows and keeps its place. `changed`: None, and no job, when its newest job has the same rows."""
        self._packs()
        with self.runner.lock:
            job = self._pack_job(source)
            if job and self._begun(job):
                raise Conflict(f"its pack is being trained already: the job is {job['state']}")
            data = {"source": "knowledge", "of": source, "of_version": got["v"], "train": len(got["train"]), "eval": len(got["eval"]), "names": len(got["names"]), "languages": got["languages"], **{k: got[k] for k in ("licence", "dataset", "script", "fact_script") if got.get(k)}}
            waits = bool(job) and job["state"] == "queued"
            if job and changed and not waits and {json.dumps(r, sort_keys=True) for r in st.read_lines(self.store.folder(job["id"]) / "data" / "train.jsonl")} == {json.dumps(r, sort_keys=True) for r in got["train"]}:
                return None
            name, about = name[:NAME_MAX], f"Knowledge pack: {len(got['names'])} facts"
            job = self.store.update(job["id"], name=name, about=about, data=data) if waits else self.store.create(name, about, data, {"targets": ["ple_rows"], "batch_tokens": settings.PACK_BATCH_TOKENS})
            for part in ("train", "eval"):
                st.write_lines(self.store.folder(job["id"]) / "data" / f"{part}.jsonl", got[part])
            if not waits:
                self.store.update(job["id"], state="ready")
        return self.summary(job) if waits and verb == "queue" else self.act(job["id"], verb)

    def _keep_pack(self, job: dict, v: int, folder: Path) -> dict:
        """Version `v` into the pack library as a new version of its source's pack: "testing", and on at no alias. One that an alias has on already keeps the version it reads."""
        packs, source = self._packs(), job["data"]["of"]
        reg, origin = self._registry(), {"type": "trained", "source": source, "version": job["data"]["of_version"], "job": job["id"], "run": v,
                                           **({"dataset": job["data"]["dataset"]} if job["data"].get("dataset") else {}),
                                           **{key: {k: s[k] for k in ("sha", "by")} for key in ("script", "fact_script") if (s := job["data"].get(key))}}
        have = (reg.get("ple_packs") or {}).get(source)
        if have and any(x.get("origin") == origin for x in have["versions"]):
            return have
        names = (st.read_json(folder / "report.json") or {}).get("names")
        on = any(p["id"] == source and p["on"] for a in reg["aliases"].values() for p in a.get("packs") or [])
        told = {"licence": job["data"]["licence"]} if job["data"].get("licence") else {}
        return packs.add_file(folder / "pack.plepatch", source, activate=not on, name=job["name"], about=job["about"], origin=origin, **told, languages=job["data"]["languages"],
                              facts=job["data"]["names"], tests=names if isinstance(names, dict) else None)

    def _editable(self, ident: str) -> dict:
        job = self._job(ident)
        if job["state"] in st.ACTIVE or job["state"] == "paused" or job["busy"]:
            raise Conflict("stop the job first" if not job["busy"] else "the job is being prepared")
        return job

    def edit(self, ident: str, spec: dict) -> dict:
        if set(spec) - {"name", "about", "config", "data"}:
            raise st.Invalid({"body": "name, about, config and data can be edited"})
        with self.runner.lock:
            job = self._editable(ident)
            if {"config", "data"} & set(spec):
                self._adapter(job)
            fields = dict(zip(("name", "about"), self._named(spec, job)))
            if "config" in spec:
                if job["state"] == "queued" and job["run"]["started"]:
                    raise Conflict("the run has begun with its settings: stop the job first")
                fields["config"] = self._checked(spec["config"], job)
                if is_list(job) and job["data"].get("answers"):         # how much is measured decides how much is asked
                    fields["data"] = {**job["data"], "answers": self._answers({**job, "config": fields["config"]}).told()}
            if "data" in spec:
                source = self._source(spec["data"])
                same = all(job["data"].get(k) == v for k, v in source.items() if v is not None)
                if not same:
                    if job["state"] == "queued":
                        raise Conflict("take the job out of the queue first")
                    shutil.rmtree(self.store.folder(ident) / "data", ignore_errors=True)
                    (self.store.folder(ident) / "data").mkdir(parents=True)
                    fields.update(data=source, state="draft", why="")
            job = self.store.update(ident, **fields)
        return self.summary(job)

    def act(self, ident: str, verb: str) -> dict:
        if verb == "duplicate":
            return self.summary(self._duplicate(self._adapter(self._job(ident))))
        if verb == "delete":
            return self._delete(ident)
        with self.runner.lock:
            job = self._job(ident)
            getattr(self, f"_{verb}")(job)
            job = self.store.get(ident)
        if verb == "stop" and job["state"] == "stopped":       # a stopped evaluation leaves no passing adapter behind
            threading.Thread(target=self._remove_eval, args=(ident,), name="train-unload", daemon=True).start()
        return self.summary(job)

    def _refuse(self, job: dict, verb: str):
        raise Conflict(f"the job is {job['state']}: it cannot {verb}" + (" while it is being prepared" if job["busy"] else ""))

    def _ready(self, job: dict) -> None:
        if job["busy"] or job["state"] == "draft" or not job["data"].get("train"):
            raise Conflict("the job has no prepared data yet")

    def _enqueue(self, job: dict, mode: str, first: bool) -> None:
        if is_list(job) and job["stage"] != "evaluate" and (job["state"] in ENDED or not job["run"]["started"]):
            mode, first = self._list_begins(job, mode, first)
            job = self.store.get(job["id"])
        fresh = {"run": {"started": False}, "stage": "train", "progress": {}} if job["state"] in ENDED else {}
        if fresh or not job["run"]["started"]:      # a new run; one that goes on from its checkpoint keeps what it has
            if not is_pack(job):
                self._checked({}, job, every=True)
                if is_list(job):
                    fresh.pop("stage", None)            # `_list_begins` chose it
            if why := self.runner.stale(job):
                raise Conflict(why)
        elif why := self.runner.barred(job):
            raise Conflict(why)
        if job["state"] == "paused" and job["hold"] != "user":          # the job in turn: only when it may go on changes
            self.store.update(job["id"], mode=mode, asap=mode == "now", why="")
            return
        line = [j for j in self.store.line() if j["id"] != job["id"]]
        # packs are short: by night one goes behind the last pack, before the adapters, and never before what starts at once
        at = 0 if first else len(line) if not is_pack(job) else max((n for n, j in enumerate(line, 1) if is_pack(j) or j["mode"] == "now"), default=0)
        self.store.update(job["id"], state="queued", mode=mode, asap=mode == "now", hold=None, why="", **fresh)
        line.insert(at, job)
        self.store.set_order([j["id"] for j in line])

    def _start(self, job: dict) -> None:
        self._ready(job)
        if job["state"] not in ("ready", "queued", "paused", *ENDED):
            self._refuse(job, "start")
        self._enqueue(job, "now", True)

    def _resume(self, job: dict) -> None:
        if job["state"] != "paused":
            self._refuse(job, "resume")
        self._enqueue(job, "now", True)

    def _queue(self, job: dict) -> None:
        self._ready(job)
        if job["state"] not in ("ready", "queued", "paused", *ENDED):
            self._refuse(job, "queue")
        self._enqueue(job, "night", False)

    def _unqueue(self, job: dict) -> None:
        if job["state"] != "queued":
            self._refuse(job, "leave the queue")
        started = job["run"]["started"]
        self.store.update(job["id"], state="paused" if started else "ready", hold="user" if started else None, why="", asap=False)

    def _pause(self, job: dict) -> None:
        if job["state"] in ("running", "pausing") and not job.get("stopping"):
            self.runner.interrupt(job, "user", "paused by you")
        elif job["state"] in ("evaluating", "answering", "paused"):
            self.store.update(job["id"], state="paused", hold="user", why="paused by you")
            self.runner.cancel_evaluation(job["id"])
        elif job["state"] == "queued":
            self._unqueue(job)
        else:
            self._refuse(job, "pause")

    def _stop(self, job: dict) -> None:
        if job["state"] not in ("running", "pausing", "paused", "answering", "evaluating", "queued"):
            self._refuse(job, "stop")
        runner = self.runner
        if runner.proc is not None and runner.proc_job == job["id"] and runner.proc.poll() is None:
            runner._control(job["id"], "stop")
            runner.deadline = time.monotonic() + STOP_S
            self.store.update(job["id"], state="pausing", stopping=True, hold="user", why="stopping")
            return
        self.store.update(job["id"], state="stopped", hold=None, stage="train", why="stopped", asap=False)
        runner.cancel_evaluation(job["id"])

    def _duplicate(self, job: dict) -> dict:
        if job["busy"]:
            raise Conflict("the job is being prepared")
        stem = re.sub(r" \(copy(?: \d+)?\)$", "", job["name"])
        with self.runner.lock:                                  # two copies at once must not get one name
            taken = {j["name"] for j in self.store.jobs()}
            for n in range(1, len(taken) + 2):
                tail = " (copy)" if n == 1 else f" (copy {n})"
                name = stem[:NAME_MAX - len(tail)] + tail
                if name not in taken:
                    break
            new = self.store.create(name, job["about"], job["data"], {**job["config"], **({"init_from": None} if is_lora(job) else {})}, job.get("kind"))
        shutil.copytree(self.store.folder(job["id"]) / "data", self.store.folder(new["id"]) / "data", dirs_exist_ok=True)
        return self.store.update(new["id"], testset=job["testset"], state="ready" if job["data"].get("train") else "draft")

    def _delete(self, ident: str) -> dict:
        with self.runner.lock:
            job = self._job(ident)
            if job["state"] in st.ACTIVE or job["busy"]:
                raise Conflict("stop the job first" if not job["busy"] else "the job is being prepared")
            if is_list(job) and (have := self._list_of(job)):
                raise Conflict(f"its list {have['id']} can still be used by aliases: remove the list first")
            if self.runner.proc_job == ident:
                self.runner._kill()
            self.store.delete(ident)
        self._remove_eval(ident)
        return {"id": ident, "deleted": True}

    def queue(self, spec: dict) -> dict:
        """{"order": [ids]} and/or {"window": {start, end, tz, enabled, idle_min, on_request, resume_after_s, prepare, night_cards}}."""
        if not spec or set(spec) - {"order", "window"}:
            raise st.Invalid({"body": "order and/or window"})
        with self.runner.lock:
            if "window" in spec:
                self.store.set_meta("queue", st.check_queue(spec["window"], self.store.queue_settings()))
            if "order" in spec:
                order = spec["order"]
                if not isinstance(order, list) or sorted(map(str, order)) != sorted(self.store.queue()):
                    raise Conflict("the queue has changed: send every queued job once")
                self.store.set_order(order)
        self.runner.kick.set()                  # a running job follows the new settings at once
        return self.overview()

    # -- data --
    def inspect(self, spec: dict) -> dict:
        return data_mod.inspect(spec, self.store.root / "staging", self.python)

    @staticmethod
    def search(spec: dict) -> dict:
        return src.search(spec)

    def _set(self, spec: dict) -> tuple[dict | None, tuple, dict, list, list | None, float]:
        """A set as asked for, checked against the hub: (the job it goes into or None, (name, about), config, sources, written rows,
        eval share)."""
        if set(spec) - {"job", "name", "about", "config", "sources", "rows", "eval_share"}:
            raise st.Invalid({"body": "job, name, about, config, sources, rows, eval_share"})
        job = None
        if spec.get("job") is not None:
            job = self._editable(str(spec["job"]))
            if job["state"] == "queued":
                raise Conflict("take the job out of the queue first")
        named, share = self._named(spec, job), spec.get("eval_share", 0.1)
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 <= share <= 0.5:
            raise st.Invalid({"eval_share": "0 to 0.5"})
        config = self._checked(spec.get("config"), job)
        written = None if spec.get("rows") is None else src.check_written(spec["rows"])
        sources, had = src.resolve_all(spec.get("sources")), {src.key(s): s.get("script") for s in (job or {"data": {}})["data"].get("sources") or []}
        for s in sources:
            self.scripts.allowed(prepare.hub_key("lora", s["repo"], s["config"], s["split"]), s.get("script"), had.get(src.key(s)))
        return job, named, config, sources, written, share

    def plan_set(self, spec: dict) -> dict:
        """What `make_set` would do with the same body; nothing is kept. The approval in the chat is written from it."""
        job, (name, about), config, sources, written, share = self._set(spec)
        return {"job": job and job["id"], "name": name, "about": about, "config": config, "plan": None if job and is_list(job) else self._plan(config, {}),
                "sources": sources, "eval_share": share,
                "written": len(written) if written is not None else (job["data"].get("synthetic") or 0) if job and job["data"]["source"] == "mix" else 0}

    def make_set(self, spec: dict) -> dict:
        """{"job"?, "name", "about", "config"?, "sources": [...], "rows"?, "eval_share"?}: a job with the rows of several datasets, and
        its preparation started. With "job": its data is replaced; sources that stay as they were are not fetched again, and
        without "rows" the rows written in the chat stay."""
        job, (name, about), config, sources, written, share = self._set(spec)
        data = {"source": "mix", "sources": sources, "written_by": self.svc.model}
        with self.runner.lock:
            if job is None:
                job = self.store.create(name, about, data, config)
            else:
                job = self._editable(job["id"])                 # the hub took its time: the job may have moved on
                if job["state"] == "queued":
                    raise Conflict("take the job out of the queue first")
                keep = {n for s in sources for n in src.files_of(s)} | ({"written.jsonl"} if job["data"]["source"] == "mix" else set())
                if job["data"]["source"] == "mix" and job["data"].get("script"):
                    data["script"] = job["data"]["script"]          # the blocks over the whole set work on its new rows too
                for old in (self.store.folder(job["id"]) / "data").glob("*"):
                    if old.name not in keep and old.is_file():
                        old.unlink()
                self.store.update(job["id"], name=name, about=about, data=data, state="draft", why="",
                                  config=self._checked(spec.get("config"), job))
            if written is not None:
                st.write_lines(self.store.folder(job["id"]) / "data" / "written.jsonl", written)
            return self.prepare(job["id"], {"eval_share": share, **({"script": data["script"]} if data.get("script") else {})})

    def upload(self, ident: str, name: str, read, length: int) -> dict:
        """`read(n)` gives the request body; `length` is its size."""
        job = self._adapter(self._job(ident))
        kind = data_mod.file_type(name)
        if not 0 < length <= data_mod.UPLOAD_MAX:
            raise data_mod.DataError(f"a file of at most {data_mod.UPLOAD_MAX >> 20} MiB")
        if shutil.disk_usage(self.store.root).free < 3 * length + (2 << 30):
            raise data_mod.DataError("not enough free disk for this file")
        self._claim(ident, job, "uploading", allowed=("draft", "ready", *ENDED))
        folder = self.store.folder(ident) / "data"
        part = folder / f"upload.{kind}"
        state, why = job["state"], job["why"]
        try:
            folder.mkdir(parents=True, exist_ok=True)
            left = length
            with open(part, "wb") as f:
                while left:
                    chunk = read(min(left, 1 << 20))
                    if not chunk:
                        raise data_mod.DataError("the upload stopped early")
                    f.write(chunk)
                    left -= len(chunk)
            got = data_mod.store_raw(folder, [[str(part), kind]], self.python)
            if not got["raw_rows"]:
                raise data_mod.DataError("the file holds no rows")
            (folder / "train.jsonl").unlink(missing_ok=True)
            self.store.update(ident, data={"source": "upload", "file": os.path.basename(name)[:120], **got}, state="draft",
                              busy=None, why="")
        except BaseException:
            self.store.update(ident, state=state, why=why, busy=None)
            raise
        finally:
            part.unlink(missing_ok=True)
        return {"rows": got["raw_rows"], **{k: got[k] for k in ("columns", "preview", "mapping_guess")}}

    def _claim(self, ident: str, job: dict, what: str, allowed: tuple) -> None:
        with self.runner.lock:
            job = self._job(ident)
            if job["busy"] or job["state"] not in allowed:
                raise Conflict("the job is being prepared" if job["busy"] else f"the job is {job['state']}")
            self.store.update(ident, busy=what, state="preparing", why=what)

    def _background(self, name: str, ident: str, work, back: str) -> None:
        def run():
            try:
                fields = work()
            except Exception as exc:
                print(f"[server] train: {ident}: {name} failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
                fields = {"state": back, "why": f"{name} failed: {exc}"[:300]}
            self.store.update(ident, busy=None, **fields)
        threading.Thread(target=run, name=f"train-{name}", daemon=True).start()

    def prepare(self, ident: str, spec: dict) -> dict:
        """{"mapping"?, "script"?, "limit"?, "eval_share"?, "synthetic"?}: import, check and split, in the background. `script`: the owner's, tried
        before, makes the rows instead of the mapping. `synthetic`: the judge model writes that many training rows first (only when the owner asks)."""
        job = self._adapter(self._job(ident))
        if set(spec) - {"mapping", "script", "limit", "eval_share", "synthetic"}:
            raise st.Invalid({"body": "mapping, script, limit, eval_share, synthetic"})
        source = job["data"]["source"]
        limit = spec.get("limit") or data_mod.ROWS_MAX
        share = spec.get("eval_share", 0.1)
        synthetic = spec.get("synthetic") or 0
        errors = {}
        if type(limit) is not int or not 1 <= limit <= data_mod.ROWS_MAX:
            errors["limit"] = f"1-{data_mod.ROWS_MAX}"
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 <= share <= 0.5:
            errors["eval_share"] = "0 to 0.5"
        if type(synthetic) is not int or not 0 <= synthetic <= ev.ROWS_MAX:
            errors["synthetic"] = f"0-{ev.ROWS_MAX}"
        elif source == "none" and not synthetic:
            errors["synthetic"] = "how many rows to write (the job has no data source)"
        if synthetic and not job["about"]:
            errors["about"] = "say what the adapter should do: the rows are written from it"
        if source == "mix" and synthetic:
            errors["synthetic"] = "a set of several sources takes only the rows written in the chat"
        script = None
        if spec.get("script") is not None:
            try:
                script = prepare.checked(spec["script"])
                if source not in ("hf", "upload", "mix") or synthetic:
                    raise data_mod.DataError("only for the rows of datasets or a file")
                self.scripts.allowed(self.script_place({"job": ident})[0], script, job["data"].get("script"))
            except data_mod.DataError as exc:
                errors["script"] = str(exc)
        if source not in ("none", "mix") and not script and not isinstance(spec.get("mapping"), dict):
            errors["mapping"] = "which column holds what"
        if source == "upload" and not job["data"].get("raw_rows"):
            errors["file"] = "upload a file first"
        if errors:
            raise st.Invalid(errors)
        self._claim(ident, job, "preparing the data", allowed=("draft", "ready", *ENDED))

        def work() -> dict:
            with self.imports:
                folder, data = self.store.folder(ident) / "data", dict(job["data"])
                if source == "hf" and not (folder / "raw.jsonl").is_file():
                    data.update(data_mod.fetch_dataset(data, folder, self.python))
                    self.store.update(ident, data=data)
                if source == "mix":
                    return self._prepare_set(ident, job["config"], data, folder, limit, share, script)
                if not synthetic:
                    (folder / "synthetic.jsonl").unlink(missing_ok=True)
                else:
                    samples = self._samples(folder / "raw.jsonl", spec.get("mapping"), data.get("columns") or [])
                    rows, data["written_by"] = self._written("rows", job, samples, synthetic)
                    st.write_lines(folder / "synthetic.jsonl", rows)
                mapping = None if source == "none" else {"messages": "messages"} if script else data_mod.check_mapping(spec["mapping"], data.get("columns") or [])
                for key in ("script", "prepared"):
                    data.pop(key, None)
                if script:
                    self.store.update(ident, why="the script is running")
                    data.update(script=script, prepared=self._through(folder, script, limit, folder / "raw.jsonl"))
                if (now := origin_mod.with_answers(data.get("origin"), data.get("prepared") or {})) is not None:
                    data["origin"] = now
                got = self._split(folder, [folder / ("made.jsonl" if script else "raw.jsonl")], "synthetic.jsonl", job["config"], mapping=mapping, limit=limit, eval_share=share, made=bool(script))
                data.update(got, mapping=None if script else mapping, limit=limit, eval_share=share, max_len=job["config"]["max_len"], preview=got.pop("examples"))
                data.pop("examples", None)
                return self._prepared(data)
        self._background("preparing the data", ident, (lambda: self._for_list(job, work())) if is_list(job) else work, "draft")
        return self.summary(self.store.get(ident))

    def _through(self, folder: Path, script: dict, limit: int, raw: Path | list[Path], named: list[str] | None = None) -> dict:
        """The script over `raw` into made.jsonl, up to `limit` rows that hold; what it did. Not again for the same script, rows and limit. `raw` with `named`: the files of a set and their datasets' names."""
        of = [script["sha"], limit, *(x for p in (raw if named else [raw]) for x in (p.stat().st_size, p.stat().st_mtime_ns)), *(named or [])]
        if (done := st.read_json(folder / "made.json")) and done["of"] == of and (folder / "made.jsonl").is_file():
            return done["told"]
        tmp = folder / "made.jsonl.tmp"
        try:
            lent, served = self.scripts.lent(script, folder / "blocks")
            told = aside.call("serve.train.sources:made", {"raw": [str(p) for p in raw] if named else str(raw), "out": str(tmp), "limit": limit, "lent": lent, "named": named}, served)
            os.replace(tmp, folder / "made.jsonl")
        finally:
            tmp.unlink(missing_ok=True)
        st.write_text(folder / "made.json", json.dumps({"of": of, "told": told}))
        return told

    # -- the script of a job's data (serve/prepare.py) --
    def may_ask(self, place: dict) -> None:
        if why := self.runner.stale({"data": self._job(str(place["job"]))["data"] if "job" in place else place}):
            raise Conflict(why)

    def script_place(self, place: dict) -> tuple[str, dict | None]:
        """(the key of its draft, the script it has) of {"job"} or a dataset {"repo", "config", "split"}."""
        data = self._job(str(place["job"]))["data"] if "job" in place else None
        want = place if data is None else data if data.get("source") == "hf" else None
        if want is not None:
            if not data_mod.REPO.fullmatch(str(want.get("repo"))):
                raise st.Invalid({"repo": '"owner/name" of a Hugging Face dataset, or a job'})
            return prepare.hub_key("lora", want["repo"], want.get("config"), want.get("split")), data and data.get("script")
        return f"lora:job:{place['job']}", data.get("script")

    def script_folder(self, place: dict):
        """Where the blocks of a job's script keep what they made; None for a dataset."""
        return self.store.folder(str(place["job"])) / "data" / "blocks" if "job" in place else None

    def script_again(self, place: dict) -> None:
        """The job's data are prepared again as they were, though nothing changed."""
        job = self._adapter(self._job(str(place["job"])))
        data = job["data"]
        (self.store.folder(job["id"]) / "data" / "made.json").unlink(missing_ok=True)
        self.prepare(job["id"], {"script": data["script"], "limit": data["limit"], "eval_share": data["eval_share"]})

    def script_rows(self, place: dict) -> tuple[list[dict], object]:
        """(rows to try a script on, what our checks say of what it makes)."""
        data = self._job(str(place["job"]))["data"] if "job" in place else {**place, "source": "hf"}
        if data["source"] == "hf":
            return data_mod.sample(data, self.store.root / "staging", self.python), self._tried
        if data["source"] == "mix":
            return self._of_set(self.store.folder(place["job"]) / "data", data["sources"])
        raw = self.store.folder(place["job"]) / "data" / "raw.jsonl"
        if data["source"] != "upload" or not raw.is_file():
            raise Conflict("choose a dataset or upload a file first")
        with closing(st.iter_lines(raw)) as rows:
            return list(islice(rows, prepare.TRIED)), self._tried

    def _of_set(self, folder: Path, sources: list[dict]) -> tuple[list[dict], object]:
        """Some rows of each dataset of a set, and the check of what blocks over the whole set make."""
        files, named, some = [folder / src.files_of(s)[0] for s in sources], src.names(sources), []
        if not all(f.is_file() for f in files):
            raise Conflict("its datasets are not read yet: prepare the set first")
        each = -(-prepare.TRIED // len(files))
        for file, name in zip(files, named):
            with closing(src.merged([file], [name])) as rows:
                some += islice(rows, each)
        return some[:prepare.TRIED], lambda rows: self._tried(rows, lambda row: src.of_set(row, named))

    @staticmethod
    def _tried(rows: list[dict], check=data_mod.made_messages) -> dict:
        dropped = {}
        for row in rows:
            try:
                check(row)
            except data_mod.DataError as exc:
                dropped[str(exc)] = dropped.get(str(exc), 0) + 1
        kept = len(rows) - sum(dropped.values())
        return {"kept": kept, "dropped": dropped, "why": None if kept else "none of the rows it makes can be used" if rows else "the script leaves nothing"}

    @staticmethod
    def _prepared(data: dict) -> dict:
        usable = data["train"] > 0
        return {"data": data, "state": "ready" if usable else "draft", "why": "" if usable else "no usable rows",
                "run": {"started": False}, "stage": "train", "progress": {}}      # new data: no old checkpoint fits

    def _prepare_set(self, ident: str, config: dict, data: dict, folder: Path, limit: int, share: float, script: dict | None) -> dict:
        """The sources' rows, fetched one by one, then merged, through the blocks over the whole set, checked and split together."""
        sources, notes = [], []
        for n, source in enumerate(data["sources"], 1):
            self.store.update(ident, why=f"reading source {n} of {len(data['sources'])}: {source['repo']}")
            sources.append({**source, **src.fetch(source, folder, self.python, self.scripts)})
        files, told = [folder / src.files_of(s)[0] for s in sources], {}
        for key in ("script", "prepared"):
            data.pop(key, None)
        if script:
            self.store.update(ident, why="the script is running")
            told = self._through(folder, script, limit, files, src.names(sources))
            data.update(script=script, prepared={k: v for k, v in told.items() if k != "of"})
            files = [folder / "made.jsonl"]
        for source, name in zip(sources, src.names(sources)):
            its = told.get("of", {}).get(name) or {"out": 0, "asked": {}}
            asked, was = {"rows": sum(its["asked"].values()), "by": [{"model": m} for m in its["asked"]]}, source.get("origin") or {}
            own = was.get("script", []) if source.get("script") else []         # models that its own blocks asked
            if (now := origin_mod.with_answers(source.get("origin"), {"out": its["out"], "asked": asked})) is not None and (asked["rows"] or not own):
                source["origin"] = {**now, "script": [*own, *(m for m in now["script"] if m not in own)], **({"kind": "model"} if was["kind"] == "model" else {})} if own else now
        self.store.update(ident, why="preparing the data")
        got = self._split(folder, files, "written.jsonl", config, mapping={"messages": "messages"}, limit=limit, eval_share=share, tag="source", made=True)
        counts = got.pop("by_source")
        for i, source in enumerate(sources):
            source.update(counts.get(str(i)) or {"train": 0, "eval": 0})
            if not source["train"] + source["eval"]:
                notes.append({"level": "warn", "message": f"{source['repo']}: none of its rows is used", "count": 1})
        preview, issues = got.pop("examples"), notes + got.pop("issues")
        done = self._prepared({**data, **got, "sources": sources, "issues": issues, "preview": preview, "limit": limit, "eval_share": share,
                               "max_len": config["max_len"]})
        return {**done, "why": "the blocks over all rows left none that can be used"} if script and done["why"] and not told["out"] else done

    def _split(self, folder: Path, files: list[Path], synthetic: str, config: dict, **how) -> dict:
        """data.prepare over the rows of `files` and of `synthetic`, in a process of its own."""
        model = getattr(self.svc.engine, "model_path", None)
        return aside.call("serve.train.sources:split", {"folder": str(folder), "files": [str(f) for f in files], "synthetic": str(folder / synthetic), "model": model if isinstance(model, str) and model else None,
                                                        "max_len": config["max_len"], "seed": config["seed"], **how}, {"count": self._count})

    def _count(self, text: str) -> int:
        return len(self.svc.tok.encode(text, parse_special=True))

    def _samples(self, raw: Path, mapping, columns: list) -> list[dict]:
        """A few of the data's rows as chats, for the judge model."""
        out = []
        for row in st.iter_lines(raw):
            try:
                out.append({"messages": data_mod.to_messages(row, data_mod.check_mapping(mapping, columns))})
            except data_mod.DataError:
                pass
            if len(out) >= 8:
                break
        return out

    @contextlib.contextmanager
    def background(self, cancel: threading.Event, who: str, what: str):
        """Room for one call of the server's own work, asked for as by the owner's click: gives why it may not go now, or None. No training job starts while it runs."""
        with self.runner.lock:                      # the queue starts no job between this look and the call
            why = self.runner.training_first(True) or self.runner.why_waits({"asap": True, "stage": "train", "mode": "now"}, bool(self.sent))
            if why:
                self.runner.guests.pop(who, None)
            else:
                self.runner.guests[who] = what
                self.sent.add(cancel)
        try:
            yield why
        finally:
            with self.runner.lock:
                self.sent.discard(cancel)

    def writer_alias(self) -> str:
        """The alias that judges and writes the tests and rows, unless another was chosen (serve/helper.py): `<model>-uncen`, else the model itself."""
        name = f"{self.svc.model}-uncen"
        variant = self.svc.variants().get(name)
        return name if variant is not None and variant.refused is None else self.svc.model

    def _judge(self) -> dict:
        who = self.jobs["train-judge"]
        return {"judge": who.turn(), "judging": who.through(self.call)}

    def _written(self, kind: str, job: dict, samples: list[dict], count: int) -> tuple[list[dict], str]:
        """(training rows or test prompts, the model that wrote them): the helper or the alias that was chosen for it."""
        who = self.jobs[f"train-{kind}"]
        make = lambda call, model, cancel: (ev.make_list(call, model, cancel, kind, job["name"], job["about"], samples, count), model)
        return who.do(lambda e: make(e.call, e.model, threading.Event()), lambda: self._ask_patiently(lambda cancel: make(who.through(self.call), who.turn(), cancel)))

    def _ask_patiently(self, make):
        """`make(cancel)` once no request runs, again when one of the owner's drops it."""
        for _ in range(CALL_TRIES):
            while self.runner.in_flight() or self.clock() - self.runner.last_user < ASAP_S:
                if self.runner.halt.wait(1.0):
                    raise RuntimeError("the server is stopping")
            try:
                return make(threading.Event())
            except Cancelled:
                continue
        raise RuntimeError("requests kept arriving: try again when the server is quieter")

    def testset(self, ident: str, spec: dict) -> dict:
        """{"count": n}: the judge model writes the test prompts. {"prompts": [...]}: the owner's list."""
        job = self._adapter(self._job(ident))
        if set(spec) == {"prompts"}:
            rubrics = {p["prompt"]: p.get("rubric", "") for p in job["testset"]}
            items = spec["prompts"]
            if not isinstance(items, list) or len(items) > ev.PROMPTS_MAX:
                raise st.Invalid({"prompts": f"a list of at most {ev.PROMPTS_MAX}"})
            out = []
            for p in items:
                p = {"prompt": p} if isinstance(p, str) else p
                if not isinstance(p, dict) or not isinstance(p.get("prompt"), str) or not 0 < len(p["prompt"].strip()) <= 8000:
                    raise st.Invalid({"prompts": "each is a text of at most 8000 characters"})
                rubric = p.get("rubric", rubrics.get(p["prompt"], ""))
                out.append({"prompt": p["prompt"].strip(), "rubric": str(rubric)[:1000]})
            if job["busy"] or job["state"] in st.ACTIVE:
                raise Conflict("the job is busy")
            return self.summary(self.store.update(ident, testset=out))
        count = spec.get("count")
        if set(spec) != {"count"} or type(count) is not int or not 1 <= count <= ev.PROMPTS_MAX:
            raise st.Invalid({"count": f"1-{ev.PROMPTS_MAX}"})
        if not job["about"]:
            raise st.Invalid({"about": "say what the adapter should do: the prompts are written from it"})
        self._claim(ident, job, "writing the test prompts", allowed=("draft", "ready", "queued", *ENDED))
        back = job["state"]

        def work() -> dict:
            samples = st.read_lines(self.store.folder(ident) / "data" / "train.jsonl")[:8]
            return {"testset": self._written("prompts", job, samples, count)[0], "state": back, "why": ""}
        self._background("writing the test prompts", ident, work, back)
        return self.summary(self.store.get(ident))

    # -- versions in the adapter library --
    def _library(self):
        lib = getattr(self.svc, "lora_library", None)
        if lib is None:
            raise Conflict("this model has no LoRA library (its entry needs \"lora_registry\")")
        return lib

    def _wake(self) -> None:
        """The library talks to the engine: it must be awake (a running training pauses)."""
        self.svc.load()

    def _mode_of(self, job: dict, v: int) -> str:
        """The expert mode version `v` was trained on."""
        return ((self._trained(self.store.folder(job["id"]) / "versions" / f"v{v}") or {}).get("config") or job["config"]).get("expert_mode") or expert_modes.FULL

    def _publish(self, job: dict, v: int, ident: str) -> dict:
        lib = self._library()
        base = job["config"].get("base") or self.svc.model
        stack = (lib.registry()["aliases"].get(base) or {}).get("adapters", [])
        self._wake()
        return lib.add_trained(ident, self.store.folder(job["id"]) / "versions" / f"v{v}", job=job["id"], version=v,
                               adapters=stack, about=plain(job["about"], MAX_ABOUT - 1),
                               defaults={"expert_mode": mode} if (mode := self._mode_of(job, v)) != expert_modes.FULL else None)   # the library's limit; no model card to read

    def publish(self, ident: str, v: int) -> dict:
        """Version `v` as the job's adapter (testing, a hidden alias), or in the place of the version it holds."""
        job = self._job(ident)
        if v not in self.store.version_dirs(ident):
            raise KeyError(f"no version v{v}")
        reg = self._library().registry()
        name = self.adapter_of(ident, reg)[0]
        if name is None:
            name = slug(job["name"])
            if name in reg["adapters"]:
                name = f"{name}-{ident[-4:]}"
        return dict(self._publish(job, v, name))

    # -- expert lists --
    def _answers(self, job: dict) -> answers_mod.Rows:
        return answers_mod.Rows(self.store.folder(job["id"]) / "data", job["config"], self._count, job["config"].get("base") or self.svc.model, self.svc.variants(), job["data"].get("written_by"))

    def _for_list(self, job: dict, fields: dict) -> dict:
        """The prepared rows of an expert list's job wait for the model's answers under names of their own; how many it has to write."""
        folder, data = self.store.folder(job["id"]) / "data", fields["data"]
        for side, name in answers_mod.ROWS.items():
            os.replace(folder / f"{side}.jsonl", folder / name)
        usable = data["train"] + data["eval"]
        if usable < LIST_ROWS:
            return {**fields, "state": "draft", "why": f"{usable} usable rows: a list needs at least {LIST_ROWS}, better {STEADY_ROWS} and more"}
        if usable < STEADY_ROWS:
            data["issues"] = [*data["issues"], {"level": "warn", "message": f"Fewer than {STEADY_ROWS} different texts: another sample could give quite another list", "count": 1}]
        data["answers"] = self._answers({**job, "data": data}).told()
        return fields

    def _list_begins(self, job: dict, mode: str, first: bool) -> tuple[str, bool]:
        """Before a run of an expert list's job: which stage it begins with, and (mode, first) for the queue. The model writes answers by night only."""
        if not self._guards().is_dir():
            raise Conflict(f"the general texts that every list is checked on are not on this server ({self._guards()})")
        rows = self._answers(job)
        left = rows.left()
        if left and mode == "now" and job["state"] != "paused":
            raise Conflict(f"the model still has to answer up to {left} of your prompts, which it does at night only: queue the job for tonight")
        if not left:
            rows.save()
        self.store.update(job["id"], stage="answers" if left else "train", compare=False, data={**job["data"], "answers": rows.told()})
        return ("night", False) if left else (mode, first)

    def _answer(self, ident: str, cancel: threading.Event) -> None:
        """The stage before the trainer: this model's answers to the owner's prompts. Nothing of it leaves the machine: no helper and no judge has a part in it."""
        job = self._job(ident)
        rows = self._answers(job)
        whole = rows.answered + rows.left()

        def told() -> None:
            self.store.update(ident, lambda j: j.update(data={**j["data"], "answers": rows.told()}, progress={"answers": {"done": rows.answered, "all": whole}}))
        told()
        places = max(1, min(answers_mod.AT_ONCE, int(getattr(self.svc.engine, "batch", 0) or 0) - 1))
        answers_mod.write(rows, self.call, cancel, places, told)
        got = rows.save()
        told()
        if not got["train"] or not got["eval"]:
            raise RuntimeError("the model gave no usable answers to these prompts")

    def _why_list(self, job: dict) -> str:
        if job["state"] == "answering" and self.runner.background.busy():
            return PAUSED
        waits = job["state"] == "queued" or job["state"] == "paused" and job["hold"] != "user"
        return "waiting for the night window" if waits and job["mode"] == "night" and not self.runner.window_open() else job["why"]

    @staticmethod
    def _list_of(job: dict) -> dict | None:
        """The expert mode that this job has published: {"id", "v", "count"}; None when it has none, or it is gone."""
        have = job.get("list")
        try:
            return have if have and expert_modes.LIBRARY is not None and expert_modes.LIBRARY.job_of(have["id"]) == job["id"] else None
        except KeyError:
            return None

    def _list_users(self, name: str) -> list[str]:
        """The aliases that use the expert mode `name`, and the LoRA jobs that train or trained on it."""
        aliases = [f"the alias {n}" for n, a in self._registry()["aliases"].items() if (a.get("defaults") or {}).get("expert_mode") == name]
        return aliases + [f"the training job {j['name']}" for j in self.store.jobs()
                          if is_lora(j) and name in {j["config"].get("expert_mode"), *(self._mode_of(j, v["v"]) for v in j["versions"])}]

    def _list_version(self, job: dict, v: int, verb: str, spec: dict) -> dict:
        """publish {"count"?, "confirm"?}: version `v`'s list of that size as an expert mode. withdraw: take it away again. compare: test it beside the full model."""
        lists, folder, have = expert_modes.LIBRARY, self.store.version_dirs(job["id"]).get(v), self._list_of(job)
        if lists is None:
            raise Conflict("this model has no expert modes")
        if folder is None:
            raise KeyError(f"no version v{v}")
        if job.get("compare") and job["state"] not in ENDED:
            raise Conflict("its list is being compared with the full model: stop that first")
        if verb == "publish":
            if set(spec) - {"count", "confirm"}:
                raise st.Invalid({"body": "count, confirm"})
            report = st.read_json(folder / "report.json", {})
            count = spec.get("count", report.get("proposed"))
            if type(count) is not int or str(count) not in report["counts"]:
                raise st.Invalid({"count": "one of " + ", ".join(report["counts"])})
            if not report["fits"].get(str(count)) and spec.get("confirm") is not True:
                limits = report["limits"]
                bad = [f"{name} ({r['top1']:.0%} of the words are the same)" for name, r in report["counts"][str(count)].items() if r["kl"] > limits["kl"] or r["top1"] < limits["top1"]]
                raise Conflict(f"the list of {count} did not pass the check, these would suffer: {', '.join(bad)}. Confirm it to use it all the same")
            found = st.read_json(folder / f"experts-{count}.json")
            if found is None:
                raise KeyError(f"no list of {count} in version v{v}")
            name = have["id"] if have else self._list_name(job)
            lists.save(name, {"name": job["name"], "about": job["about"], "source": f"own data: {job['name']}, {job['data'].get('rows')} rows", "job": job["id"],
                              "n_expert": found["n_expert"], "layers": found["layers"], "measured": report["counts"][str(count)]})
            for old in ("eval.json", "eval.partial.json"):            # a comparison, a half one too, is of the list as it was
                (folder / old).unlink(missing_ok=True)
            return self.summary(self.store.update(job["id"], list={"id": name, "v": v, "count": count}))
        if have is None or have["v"] != v:
            raise Conflict("this version is not in use")
        if verb == "withdraw":
            if users := self._list_users(have["id"]):
                raise Conflict(f"the list is in use: {', '.join(users)}")
            lists.remove(have["id"], users)
            return self.summary(self.store.update(job["id"], list=None))
        if job["state"] not in ENDED:
            self._refuse(job, "compare its list")
        self.store.update(job["id"], state="queued", stage="evaluate", mode="now", asap=True, hold=None, why="", compare=True)
        self.store.set_order([job["id"], *(j["id"] for j in self.store.line() if j["id"] != job["id"])])
        return self.summary(self.store.get(job["id"]))

    @staticmethod
    def _list_name(job: dict) -> str:
        name = slug(job["name"])
        name = f"{name[:27]}-list" if name == expert_modes.FULL or name.startswith("auto-") else name
        try:
            expert_modes.LIBRARY.job_of(name)
        except KeyError:
            return name
        return f"{name[:32]}-{job['id'][-4:]}"

    def _compare_list(self, job: dict, prompts: list, folder: Path, cancel: threading.Event) -> dict:
        """The published list beside the whole model, by the test that an adapter gets."""
        alias, name = job["config"].get("base") or self.svc.model, job["list"]["id"]

        def call(model: str, *args, **kw) -> dict:
            if model in ("all experts", "the list"):
                return self.call(alias, *args, **kw, extra={**answers_mod.WHOLE, **({"expert_mode": name} if model == "the list" else {})})
            return self.call(model, *args, **kw)
        return ev.run(call, cancel, folder / "eval.partial.json", about=job["about"], prompts=prompts, base="all experts", adapter="the list", **self._judge(), what=ev.LIST)

    def version(self, ident: str, v: int, verb: str, spec: dict | None = None) -> dict:
        job = self._job(ident)
        if is_list(job) and verb != "delete":
            with self.runner.lock:
                return self._list_version(self._job(ident), v, verb, spec or {})
        if verb in ("withdraw", "compare"):
            raise Conflict("only for expert lists")
        if is_pack(job) and verb in ("publish", "rollback"):
            folder = self.store.version_dirs(ident).get(v)
            if folder is None:
                raise KeyError(f"no version v{v}")
            self._keep_pack(job, v, folder)
            return self.summary(self.store.update(ident, why=""))          # it may have said why it was not there
        if verb in ("publish", "rollback"):
            if verb == "rollback" and self.adapter_of(ident)[0] is None:
                raise Conflict("the job has no adapter in the library yet")
            op = self.publish(ident, v)
            return {**self.summary(self._job(ident)), "operation": op}
        with self.runner.lock:
            job = self._job(ident)
            entry = self.adapter_of(ident)[1]
            if job["state"] in st.ACTIVE or job["state"] == "paused":
                raise Conflict("stop the job first")
            if entry and entry["source"].get("version") == v:
                raise Conflict("this version is the one in the library")
            if job["state"] == "queued" and job["config"].get("init_from") == f"v{v}":
                raise Conflict("the queued run starts from this version: take the job out of the queue first")
            if is_list(job) and (self._list_of(job) or {}).get("v") == v:
                raise Conflict("this version's list is in use: remove the list first")
            folder = self.store.version_dirs(ident).get(v)
            if folder is None:
                raise KeyError(f"no version v{v}")
            shutil.rmtree(folder)
            job = self.store.update(ident, versions=[x for x in job["versions"] if x["v"] != v])
        return self.summary(job)

    # -- the evaluation of a finished run --
    @staticmethod
    def _eval_id(ident: str) -> str:
        return f"eval-{ident}"

    def _wait_op(self, lib, op: dict) -> None:
        until = time.monotonic() + OP_WAIT_S
        while op["state"] == "running" and time.monotonic() < until and not self.runner.halt.is_set():
            time.sleep(0.2)
        if op["state"] != "done":
            raise RuntimeError(f"the adapter library: {op.get('error') or op['state']}")

    def _remove_eval(self, ident: str) -> None:
        """Take the evaluation's passing adapter out of the library again."""
        lib, name = getattr(self.svc, "lora_library", None), self._eval_id(ident)
        try:
            reg = self._registry()
            if lib is None or name not in reg["adapters"]:
                return
            self.svc.request_ctx.session = SESSION
            self._wake()
            self._wait_op(lib, lib.remove(name, [n for n, a in reg["aliases"].items() if name in a.get("adapters", []) and "home" not in a] or None))
        except Exception as exc:
            print(f"[server] train: the evaluation adapter {name} stays in the library: {str(exc)[:200]}", flush=True)

    def _evaluate(self, ident: str, cancel: threading.Event) -> None:
        """Test the newest version: the report goes to `versions/vN/eval.json`. Raises Cancelled for a request of the
        owner (the answers so far are kept)."""
        job = self._job(ident)
        found = self.store.version_dirs(ident)
        if not found:
            return
        v, folder = max(found.items())
        if is_pack(job):                            # it is not tested by itself: the owner tries it on an alias
            self._keep_pack(job, v, folder)
            return
        if is_list(job):                            # the trainer has checked it; what is asked for here is the comparison (`_list_version`)
            have = self._list_of(job)
            if have is None or not job.get("compare"):
                return
            v = have["v"]
            folder = found[v]
        trained = st.read_json(folder / "report.json", {}) or {}
        start = [r["eval_loss"] for r in st.read_lines(self.store.folder(ident) / "metrics.jsonl")
                 if "eval_loss" in r and r.get("step") == 0]
        report = {"v": v, "created": self.clock(), "data": src.provenance(job["data"]), "trained": self._trained(folder), "judge": None, "regression": [], "samples": [], "notes": [],
                  "eval_loss": {"base": trained.get("base_eval_loss", start[0] if start else None),
                                "adapter": trained.get("eval_loss")},
                  "recommendation": "No judgement: the version was not tested against the base."}
        prompts = job["testset"]
        if not prompts:
            rows = st.read_lines(self.store.folder(ident) / "data" / "eval.jsonl")[:EVAL_PROMPTS]
            prompts = [{"prompt": next(m["content"] for m in r["messages"] if m["role"] == "user"), "rubric": ""} for r in rows]
            report["notes"].append("no test set: the held-out rows' first questions were asked")
        if is_list(job):
            report.update(self._compare_list(job, prompts, folder, cancel))
        elif getattr(self.svc, "lora_library", None) is None:
            report["notes"].append("this model has no LoRA library: the adapter was not loaded")
        else:
            report.update(self._compare(job, v, prompts, folder, cancel))
        st.write_text(folder / "eval.json", _dumps(report))
        if is_list(job):
            self.store.update(ident, compare=False)
        (folder / "eval.partial.json").unlink(missing_ok=True)

    def _compare(self, job: dict, v: int, prompts: list, folder: Path, cancel: threading.Event) -> dict:
        lib, ident, name = self._library(), job["id"], self._eval_id(job["id"])
        base = job["config"].get("base") or self.svc.model
        self.svc.request_ctx.session = SESSION              # this thread's wake is not the owner's traffic
        have = lib.registry()["adapters"].get(name)
        if not (have and have["source"].get("version") == v):
            self._wait_op(lib, self._publish(job, v, name))
        alias = next(n for n, a in lib.registry()["aliases"].items() if name in a.get("adapters", []))
        try:
            got = ev.run(self.call, cancel, folder / "eval.partial.json", about=job["about"], prompts=prompts,
                         base=base, adapter=alias, **self._judge())
        except Cancelled:
            raise
        except Exception:
            self._remove_eval(ident)
            raise
        self._remove_eval(ident)
        return got


def _dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1, default=lambda x: None if isinstance(x, float) and math.isnan(x) else str(x))

"""Which job runs, and who has the cards. The engine and the trainer never hold one at once. A knowledge pack's job trains on
the second card, which an awake engine lends (`loan.py`) while it answers from the main one; `on_request` and `resume_after_s`
of the queue's settings say what a chat does to it. For every other job the runner puts
the engine to sleep (ServiceLoad.sleep) and starts `python -m train.run --job DIR`; a request that needs the engine asks
for the cards back first (`vacate`, from ServiceLoad._ensure_loaded), so it is never refused: the trainer gets
`control=pause`, and is killed when it has not freed the cards in time (it goes on from its last checkpoint).

A job waits until the engine has been idle: no request running or queued, none for `idle_min` minutes, the notes dream
and curator and the LoRA library not at work. "Start now" waits only for the running requests. Queued jobs run in the
night window and pause at its end. One job at a time. Lock order: a request holds the service FIFO and then takes
`self.lock`, so nothing here waits for the FIFO while it holds the lock."""
from __future__ import annotations

import contextlib
import datetime as dt
import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from zoneinfo import ZoneInfo

from serve.background import AT_ONCE, Background
from serve.engine import lifeline
from serve.engine.errors import EngineDied
from serve.train import store as st
from serve.train.loan import Loan
from serve.util import vram
from serve.util.ram import available_ram_mib

SESSION = "basalt-train"        # x-session-id of the training's own requests
OWN_SESSIONS = (SESSION, "basalt-canary")      # ... and the adapter library's checks: not the owner's traffic
TICK_S = 1.0
KILL_S = 10.0                   # a trainer that has not freed the cards this long after `pause` is killed
CARDS_S = 2.0                   # ... or this long after it said it paused, when the cards are still short
STOP_S = 60.0                   # a stopped trainer may export its best version before it ends
ASAP_S = 5.0                    # "start now": this long without a request is enough
PREPARE_S = 20.0                # ... and this long before each new call for data the server prepares by itself: a request holds those that run
RAM_FLOOR_MIB = 12288           # RAM that stays available beside the sleeping engine, or is there when a lent card's job starts
MOVE_S = 0.1                    # a tick while the lent card is on its way back, or a job waits for the moment between two requests to borrow it
GAP = "waiting for a moment between two requests"
LONG_PROMPT = 8192              # tokens to read, not cached: such a prompt waits for both cards
WHOLE_S = 25.0                  # ... or a picture does, at most this long
GPU_LOCK = "/root/Strata/qwen4-gpu.lock"      # held by anyone: a GPU window is running
QUIET = "/root/Strata/fn-quiet"               # exists: the owner wants no background work
OOM = re.compile(r"out of memory|OutOfMemoryError", re.IGNORECASE)
OOM_TRIES = 3                   # times a run is started again after the trainer ran out of card memory
OOM_MORE_MIB = 1536             # working room added each time (the trainer then holds fewer experts on the cards)


def oom_note(run: dict) -> str:
    """What the page and the log say about a run that was started again for card memory."""
    room = f"working room {run['reserve_mib']} MiB" if run.get("reserve_mib") else "the same working room"
    return f"ran out of card memory: retry {run['oom']} of {OOM_TRIES} from the last checkpoint, {room}"


class Cancelled(Exception):
    """A request of the owner arrived, or the job was paused: the call in progress is dropped."""


class Runner:
    """`service`: the model the jobs train against (its dream, curator and LoRA library count as work). `engines()`: every
    loaded Service, all of which give up the cards. `command(job_dir)` -> (argv, cwd, env). `describe(job)` -> what
    job.json adds to the job's config. `evaluate(job id, cancel)` runs the evaluation of the newest version, `answer(job id, cancel)` writes
    the answers that an expert list's job still lacks (stage `answers`, before the trainer and only in the night window).
    `trainer()`: which trainer code runs, kept beside the speed it measured. `clock` is time.time (tests replace it)."""

    def __init__(self, store, service, engines, *, command, describe=lambda job: {}, evaluate=None, answer=None, trainer=lambda: None, clock=time.time,
                 gpu_lock: str = GPU_LOCK, quiet: str = QUIET, free_mib=vram.free_mib, kill_s: float = KILL_S):
        self.stale = lambda job: None               # why the rows of a pack's job are no longer the ones to train: the knowledge's writer says it
        self.store, self.svc, self.engines = store, service, engines
        self.command, self.describe, self.evaluate, self.answer, self.clock = command, describe, evaluate, answer, clock
        self.trainer, self.trainer_now = trainer, None      # of the process that runs
        self.gpu_lock, self.quiet_flag, self.free_mib, self.kill_s = gpu_lock, quiet, free_mib, kill_s
        self.lock = threading.RLock()           # the trainer process and the card's hand-over
        self.proc, self.proc_job, self.deadline, self.killed = None, None, None, False
        self.wanted = 0                         # requests that asked for the cards (under `flags`)
        self.flags = threading.Lock()
        self.last_user = clock()                # when the owner's last request arrived or was last seen running
        hub = getattr(service, "background", None)
        self.background = hub if isinstance(hub, Background) else Background()     # the server's own model calls
        self.background.tenant = lambda: self._alive() and self.state_of(self.proc_job).get("phase") != "paused"
        self.evaluating: threading.Thread | None = None         # ... or writing answers: a job's own calls to the engine
        self.evaluating_job: str | None = None
        self.evaluation_cancel = threading.Event()
        self.guests: dict[str, str] = {}        # other work of the server with the engine, {who: what}: no job starts meanwhile
        self.loan = Loan(lambda: service.engine)
        self.kick = threading.Event()           # a tick is due now
        self.asked = False                      # a request of the owner arrived since the last tick
        self.crowded = 0.0                      # when more than one request last ran, or one took the lent card back
        self.whole = False                      # a request waits for both cards
        self.wake_failed = False                # the last wake for a pack's job: it takes the cards the old way then
        self.halt = threading.Event()
        self.thread = None
        self._recover()

    def _recover(self) -> None:
        """After a server restart nothing runs: a job that did is paused and goes on by the same rules."""
        for job in self.store.jobs():
            if job["state"] in st.ACTIVE:
                stopping = job.pop("stopping", False)
                self.store.update(job["id"], state="stopped" if stopping else "paused", hold=None if stopping else
                                  "user" if job["hold"] == "user" else "restart", stopping=False, asap=False,
                                  why="" if stopping else "the server was restarted")
            elif job["state"] == "preparing" or job.get("busy"):
                rows = (job["data"] or {}).get("train")
                self.store.update(job["id"], busy=None, why="the server was restarted during the preparation",
                                  state=("ready" if rows else "draft") if job["state"] == "preparing" else job["state"])

    # -- the owner's traffic --
    def arrived(self, session: str | None) -> None:
        """Every generation request (ServiceLoad.load): the training's own are not counted."""
        if session and session.startswith(OWN_SESSIONS):
            return
        self.last_user = self.clock()
        self.asked = True
        self.background.give_way()
        if self.loan.out:
            self.kick.set()

    def call(self, cancel: threading.Event, what: str = "", places=None):
        """A request of the owner holds the call that runs in this block, or sets `cancel` (serve/background.py)."""
        return self.background.call(cancel, what, places)

    @property
    def guest(self) -> str | None:
        return next(iter(list(self.guests.values())), None)

    def in_flight(self) -> int:
        """The requests that run or wait."""
        n = 0
        for svc in self.engines():
            try:
                load = svc.scheduler()
                n += max(len(svc.waiting), load["queued"]) + load["running"] + load["preempted"]
            except Exception:       # an engine that is not up has nothing in flight
                pass
        return n

    def at_work(self) -> int:
        """`in_flight` without the server's own calls that stand still for a request of the owner. A background call counts as any request: one slot.
        An answer of a comparison may run beside the owner's (`Call.share`): it counts unless it stands still itself. `in_flight` has none that the owner paused."""
        still = sum(c.svc is not None and not c.by_hand and (c.share is None or c.since is not None) for c in list(self.background.calls.values())) if self.background.busy() else 0
        return max(0, self.in_flight() - still)

    # -- the lent card --
    def _shares(self, job: dict) -> bool:
        """Whether `job` runs beside the engine, on the card it lends. Not at night while neither the owner nor the server's own work needs the engine: then
        it has both cards and the engine sleeps."""
        return st.is_pack(job) and self.loan.offered() and len(list(self.engines())) == 1 \
            and not (self._night() and self.clock() - self.last_user >= self.settle_s() and not self._own_work())

    def _own_work(self) -> bool:
        """The server has work of its own for the engine: the notes dream or curator, or data to prepare."""
        dream, curator = getattr(self.svc, "dream", None), getattr(self.svc, "curator", None)
        return bool(self.guests) or self._dream_due() or dream is not None and bool(dream.active) or curator is not None and curator.lock.locked()

    def _night(self) -> bool:
        """Whether a pack's job may have both cards at this hour."""
        return self.store.queue_settings()["night_cards"] == "both" and self.window_open()

    def _wakes_first(self, job: dict) -> bool:
        """Whether the engine must wake for `job`: it lends its card only awake."""
        return self._shares(job) and job["stage"] != "evaluate" and self.svc.engine.asleep is True and not self.wake_failed

    def card(self) -> str | None:
        """Where the second card is, for the page: "engine", "lent", "returning"; None when it is not for lending now."""
        if self.loan.out:
            return self.loan.state
        engine = self.svc.engine
        return "engine" if self.loan.offered() and engine.alive() and getattr(engine, "asleep", False) is not True else None

    @property
    def trouble(self) -> str | None:
        """What `/health` says about the lent card."""
        return self.loan.trouble

    def waits(self) -> str | None:
        """Why the job in turn does not run, in one word: "chat" (a request paused it; it goes on by itself), "night" (its
        window is closed), None for anything else or when it runs."""
        job = self.next_job()
        if job is None:
            return "night" if self.store.queue_settings()["enabled"] and self.store.line() else None
        return "chat" if job["state"] in ("pausing", "paused") and job["hold"] == "chat" else None

    def whole_engine(self) -> None:
        """A request that needs both cards (a picture's encoder works on the second one): wait until a lent one is back."""
        if self.loan.out:
            self.whole = True
            self.kick.set()
            self.loan.back.wait(WHOLE_S)

    def before_read(self, tokens: int):
        """The engine is about to read `tokens` tokens of a prompt that it has not cached: None to go on, else a call that
        says when to. A long prompt read on one card would hold the other requests for long."""
        if tokens < LONG_PROMPT or not self.loan.out or self._keeps():
            return None
        self.whole = True
        self.kick.set()
        until = time.monotonic() + WHOLE_S
        return lambda: self.loan.back.is_set() or time.monotonic() >= until

    def _keeps(self) -> bool:
        """The owner lets the job on the lent card go on whatever is asked of the engine."""
        return self.store.queue_settings()["on_request"] == "keep"

    def _card_wanted(self) -> str | None:
        """Why the job on the lent card must end now, None when it goes on beside the requests."""
        asked, self.asked = self.asked, False
        n = self.at_work()
        if self.whole:
            return "a request needs both cards"
        if n > 1:
            return "more than one request runs"
        if self._keeps():
            return None
        if asked or self.background.owners or n and not self.background.calls:
            return "a request arrived"
        return None

    def _borrow(self) -> str | None:
        """The engine's second card for a trainer; why not, else None. Caller holds self.lock."""
        if self.loan.out:                       # also while the trainer that had it still ends: each start borrows anew
            return self.loan.trouble or "the second card is on its way back to the engine"
        free = available_ram_mib()
        if free is not None and free < RAM_FLOOR_MIB:
            return f"{free} MiB of RAM are available, {RAM_FLOOR_MIB} are needed"
        try:
            self.loan.lend()
        except (ValueError, TimeoutError, EngineDied) as exc:
            return f"the engine keeps its second card: {str(exc)[:160]}"
        return None

    def _bring_home(self) -> None:
        """Both cards for the engine before anything else is done with it (it sleeps, ends or starts anew). Caller holds self.lock."""
        if self._alive():
            job = self.store.get(self.proc_job)
            if job and not job.get("stopping"):
                self.interrupt(job, "engine", "the engine needs both cards")
            until = time.monotonic() + self.kill_s
            while self._alive() and time.monotonic() < until:
                time.sleep(0.05)
            self._kill()
        until = time.monotonic() + self.kill_s
        while self.loan.out and time.monotonic() < until:
            self.loan.step()
            time.sleep(0.05)

    def settle_s(self, asap: bool = False) -> float:
        """How long ago the owner's last request must have been."""
        return ASAP_S if asap else self.store.queue_settings()["idle_min"] * 60

    def why_busy(self, asap: bool = False, own: bool = False, settle: float | None = None) -> str | None:
        """Why the engine is not free for background work now, None when it is. `own`: the caller has calls of its own in flight,
        which stand still beside a request of the owner. `settle`: the idle seconds asked for, else `settle_s`."""
        for svc in self.engines():
            if svc.external_sleep:
                return "the model was put to sleep externally (POST /wake)"
            if svc.loading or svc.booting:
                return "the engine is loading"
        if self.background.owners or not own and self.in_flight():
            return "a request is running"
        if self.clock() - self.last_user < (self.settle_s(asap) if settle is None else settle):
            return "waiting for the engine to be idle" + (f" for {settle:g} s" if settle is not None else "" if asap else
                                                          f" for {self.store.queue_settings()['idle_min']:g} min")
        dream, curator = getattr(self.svc, "dream", None), getattr(self.svc, "curator", None)
        if dream is not None and dream.active:
            return "the notes dream is running"
        if curator is not None and curator.lock.locked():
            return "the notes curator is running"
        op = getattr(getattr(self.svc, "lora_library", None), "operation", None)
        if op and op.get("state") == "running":
            return "the LoRA library is at work"
        return None

    def _dream_due(self) -> bool:
        """Tonight's notes dream has not run and could now: the cards are its turn (it wakes the engine)."""
        dream = getattr(self.svc, "dream", None)
        if dream is None:
            return False
        night = dream.night(self.clock())
        return night is not None and dream.meta("dream_last") != night and self.clock() - dream.last >= dream.idle_min * 60

    def _gpu_locked(self) -> bool:
        try:
            with open(self.gpu_lock) as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    fcntl.flock(f, fcntl.LOCK_UN)
                except BlockingIOError:
                    return True
        except OSError:             # no lock file: nobody holds it
            pass
        return False

    def window_open(self) -> bool:
        q = self.store.queue_settings()
        if not q["enabled"]:
            return False
        now = dt.datetime.fromtimestamp(self.clock(), ZoneInfo(q["tz"])).strftime("%H:%M")
        start, end = q["start"], q["end"]
        return now >= start or now < end if start > end else start <= now < end

    def why_not_prepare(self) -> str | None:
        """Why the server may not prepare data by itself at this hour (the setting `prepare`), None when it may. What the owner started is not asked about."""
        when = self.store.queue_settings()["prepare"]
        if when == "ask":
            return "it begins when you start it"
        if when == "night" and not self.window_open():
            return "waiting for the night window"
        return f"{self.quiet_flag} exists" if os.path.exists(self.quiet_flag) else None

    def training_first(self, asap: bool) -> str | None:
        """The training job that the server's own calls wait for: the one at work, and unless `asap` also the one whose turn it is. Not one that the end of the window paused,
        and never a pack's: that one waits for them, or runs beside one of them."""
        job = self.next_job()
        if job is None or st.is_pack(job) or asap and job["state"] == "queued":
            return None
        return f"the training job {job['name']} {'goes first' if job['state'] == 'queued' else 'is at work'}"

    def why_waits(self, job: dict, own: bool = False, settle: float | None = None) -> str | None:
        """Why `job` may not start or go on now, None when it may. `own`, `settle`: as for `why_busy`."""
        shares = job.get("data") is not None and job["stage"] != "evaluate" and self._shares(job)
        why = self._why_not_beside(job) if shares else self.why_busy(job["asap"], own, settle)
        if why:
            return why
        if job["stage"] == "evaluate":
            return None
        if job["stage"] == "answers" and not self.window_open():       # whatever its mode: the owner wants these by night only
            return "waiting for the night window"
        if self._gpu_locked():
            return "the GPU lock is held"
        if job["mode"] == "night" and os.path.exists(self.quiet_flag):
            return f"{self.quiet_flag} exists"
        if not shares and self._dream_due():
            return "the notes dream is due"
        return None

    def _why_not_beside(self, job: dict) -> str | None:
        """`why_busy` for a job on the lent card: the dream and the curator are one slot, which it runs beside; the engine lends its card only between two requests.
        One that requests took off the card goes on soon, `resume_after_s` after the last of them, with `keep` after the last time that more than one ran."""
        if self.svc.external_sleep:
            return "the model was put to sleep externally (POST /wake)"
        if self.svc.loading or self.svc.booting:
            return "the engine is loading"
        soon, keeps = not job["asap"] and job.get("hold") == "chat", self._keeps()
        settle = self.store.queue_settings()["resume_after_s"] if soon else self.settle_s(job["asap"])
        since = self.crowded if soon and keeps else max(self.crowded, self.last_user) if soon else self.last_user
        if self.clock() - since < settle:
            return "waiting for the engine to be idle" + (f" for {settle:g} s" if soon else "" if job["asap"] else f" for {settle / 60:g} min")
        op = getattr(getattr(self.svc, "lora_library", None), "operation", None)
        if op and op.get("state") == "running":
            return "the LoRA library is at work"
        return GAP if self.in_flight() else None

    # -- the trainer's files --
    def _folder(self, ident: str):
        return self.store.folder(ident)

    def state_of(self, ident: str) -> dict:
        got = st.read_json(self._folder(ident) / "state.json", {})
        return got if isinstance(got, dict) else {}

    def _control(self, ident: str, word: str) -> None:
        st.write_text(self._folder(ident) / "control", word)

    def _alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _kill(self) -> None:
        if not self._alive():
            return
        self.killed = True
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (OSError, AttributeError):
            self.proc.kill()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            print(f"[server] train: the trainer (pid {self.proc.pid}) did not end", flush=True)

    # -- the hand-over --
    def _cards_free(self, parked) -> bool:
        """Whether the sleeping engine's state fits back: `parked` {gpu: MiB}, None for an engine that loads anew."""
        if not parked:
            return False
        return all(free is None or free >= need for free, need in ((self.free_mib(g), need) for g, need in parked.items()))

    def vacate(self, parked=None) -> None:
        """A request needs the engine: return with the trainer off the cards."""
        with self.flags:
            self.wanted += 1
        with self.lock:
            if self.loan.out:
                return self._bring_home()
            if not self._alive():
                return
            ident, state = self.proc_job, self.state_of(self.proc_job)
            if state.get("phase") == "paused" and self._cards_free(parked):
                return
            job = self.store.get(ident)
            if job and job["state"] == "running":
                self.store.update(ident, state="pausing", hold="chat", why="a request arrived")
            if not (job and job.get("stopping")):
                self._control(ident, "pause")
            began, paused_at = time.monotonic(), None
            if state.get("phase") in (None, "loading"):     # nothing trained since its checkpoint: no reason to wait
                self._kill()
            while self._alive():
                now = time.monotonic()
                if self.state_of(ident).get("phase") == "paused":
                    if self._cards_free(parked):
                        break
                    paused_at = paused_at or now
                    if now - paused_at >= CARDS_S:
                        self._kill()
                if now - began >= self.kill_s:
                    print(f"[server] train: the trainer did not pause in {self.kill_s:g} s, killed", flush=True)
                    self._kill()
                time.sleep(0.05)
            job = self.store.get(ident)
            finished = not self.killed and self.state_of(ident).get("phase") in ("done", "stopped")   # tick takes its result
            if job and job["state"] == "pausing" and not job.get("stopping") and not finished:
                self.store.update(ident, state="paused")
            print(f"[server] train: the cards are free for the engine after {time.monotonic() - began:.1f} s", flush=True)

    def _take_cards(self, arrived) -> str | None:
        """Every engine in a deep sleep or unloaded; why not, else None. `arrived()`: a request came meanwhile, so an engine
        on its way to sleep turns back before the driver has moved its GPU state. Caller holds self.lock."""
        for svc in self.engines():
            engine = svc.engine
            if not hasattr(engine, "sleep") or not engine.alive() or getattr(engine, "asleep", False) is True:
                continue
            # asked once the engine has given its RAM back: the RAM free then is what the trainer gets
            out = svc.sleep(fits=lambda s=svc: ValueError("a request arrived") if arrived() else s.park_refusal(RAM_FLOOR_MIB),
                            deep=True)
            if out not in ("asleep", "not loaded"):
                return f"the engine cannot sleep: {getattr(out, 'reason', None) or out}"
            sidecar = getattr(svc.vision, "proc", None)
            if sidecar is not None and vram.process_mib(sidecar.pid):
                svc.vision.unload()
        return None

    def wake(self) -> None:
        """Give the engine its cards back ahead of the next request (the end of a run or of the window)."""
        svc = self.svc
        if getattr(svc.engine, "asleep", False) is not True or svc.external_sleep or self.halt.is_set():
            return
        svc.request_ctx.session = SESSION
        self.wake_failed = True
        try:
            svc.load()
            self.wake_failed = False
        except Exception as exc:        # the next request tries again and says why
            print(f"[server] train: the engine did not wake: {str(exc)[:160]}", flush=True)
        finally:
            svc.request_ctx.__dict__.pop("session", None)

    def _launch(self, job: dict) -> bool:
        """Take the cards and start (or go on with) `job`'s trainer. Caller holds self.lock."""
        ident = job["id"]
        with self.flags:
            asked = self.wanted
        began = self.clock()
        shares = self._shares(job) and self.svc.engine.alive() and self.svc.engine.asleep is not True
        beside = shares and self._keeps()           # then one request is no reason to turn back
        arrived = lambda: self.wanted != asked or self.whole or (self.at_work() > 1 if beside else self.last_user > began)
        self.asked = False                          # from here on `arrived` sees them
        if self.loan.out and not shares:
            why = "the second card is on its way back to the engine"
        else:
            why = self._borrow() if shares else self._take_cards(arrived)
        if arrived():
            why = "a request arrived"
        if why:
            self.store.update(ident, why=why)
            return False
        folder = self._folder(ident)
        if self._alive() and self.proc_job == ident:
            self._control(ident, "run")
        else:
            self._kill()                                   # a paused trainer of another job
            if not job["run"]["started"]:
                shutil.rmtree(folder / "checkpoints", ignore_errors=True)
                for name in ("state.json", "metrics.jsonl", "sums.npz"):
                    (folder / name).unlink(missing_ok=True)
                job["run"] = {"started": True, "versions_before": list(self.store.version_dirs(ident))}
            else:
                (folder / "state.json").unlink(missing_ok=True)     # the old phase says nothing about the new process
            room = job["run"].get("reserve_mib")
            st.write_text(folder / "job.json", json.dumps({"id": ident, "name": job["name"], **job["config"],
                                                          **self.describe(job), **({"vram_reserve_mib": room} if room else {})},
                                                          indent=1))
            self._control(ident, "run")
            self.trainer_now = self.trainer()
            argv, cwd, env = self.command(folder)
            if shares:
                env = {**(os.environ if env is None else env), "CUDA_VISIBLE_DEVICES": self.loan.card}
            try:
                with open(folder / "log.txt", "ab") as log:
                    self.proc = lifeline.popen(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
            except OSError as exc:
                self.store.update(ident, state="failed", hold=None, why=f"the trainer did not start: {exc}"[:200])
                return False
            self.proc_job = ident
        self.deadline, self.killed = None, False
        self.store.update(ident, state="running", hold=None, why=oom_note(job["run"]) if job["run"].get("oom") else "",
                          asap=False, run=job["run"], progress={k: v for k, v in (job["progress"] or {}).items() if k not in ("tok_s", "eta_s", "cards")})
        print(f"[server] train: {ident} running", flush=True)
        return True

    def _record_versions(self, job: dict) -> list[int]:
        """The job's version folders into its document; the numbers this run added."""
        have = {v["v"]: v for v in job["versions"]}
        found = self.store.version_dirs(job["id"])
        rows = []
        for n, folder in found.items():
            report = st.read_json(folder / "report.json", {}) or {}
            rows.append(have.get(n) or {"v": n, "created": self.clock(), "step": report.get("step"),
                                        "eval_loss": report.get("eval_loss")})
        self.store.update(job["id"], versions=rows)
        return [n for n in found if n not in (job["run"].get("versions_before") or ())]

    def _progress(self, job: dict, state: dict) -> None:
        got = {"step": state.get("step"), "total": state.get("total_steps"),
               **{k: state.get(k) for k in ("epoch", "loss", "eval_loss", "tok_s", "eta_s")}, "trainer": self.trainer_now}
        if isinstance(read := state.get("progress"), dict):        # of an expert list: tokens of the whole job
            got.update(phase=state.get("phase"), tokens={k: read.get(k) for k in ("done", "all")})
        if isinstance(names := state.get("names"), dict):          # of a knowledge pack
            got["names"] = {k: names.get(k) for k in ("all", "learnt")}
        got.update({k: state[k] for k in ("round", "cards") if state.get(k)})      # ... how far its round is, and on how many cards it computes
        if state and got != job["progress"]:
            self.store.update(job["id"], progress=got)

    def _ended(self, job: dict, rc: int) -> bool:
        """The trainer process ended; True when the engine should get its cards back."""
        ident, state = job["id"], self.state_of(job["id"])
        phase = state.get("phase")
        self._progress(job, state)
        new = self._record_versions(job)
        if job.get("stopping"):
            self.store.update(ident, state="stopped", hold=None, stopping=False, why="stopped")
        elif rc == 0 and phase in ("done", "stopped") and not self.killed:
            if new and self.evaluate is not None:
                self.store.update(ident, state="evaluating", stage="evaluate", hold=None, why="")
                return True
            self.store.update(ident, state="done", hold=None, why=state.get("reason") or "")
        elif self.killed or job["state"] == "pausing" or (rc == 0 and phase == "paused"):
            self.store.update(ident, state="paused", hold=job["hold"] or "engine")
            return False
        else:
            tail = self.log_tail(ident, 1)
            why = state.get("reason") or (tail[0] if tail else "") or f"the trainer ended with code {rc}"
            if OOM.search(str(why)):
                tries = job["run"].get("oom", 0)
                if tries < OOM_TRIES:
                    self._again_with_more_room(job, state)
                    return False                # a wake now would pause the new trainer: the next request wakes the engine
                why = f"out of card memory {tries + 1} times: {why}"
            self.store.update(ident, state="failed", hold=None, why=str(why)[:300])
        print(f"[server] train: {ident} {self.store.get(ident)['state']}", flush=True)
        return True

    def _again_with_more_room(self, job: dict, state: dict) -> None:
        """A trainer that ran out of card memory goes on from its last checkpoint, keeping more room for its work."""
        ident, run = job["id"], {**job["run"], "oom": job["run"].get("oom", 0) + 1}
        used = state.get("reserve_mib") or run.get("reserve_mib")       # what the trainer kept (state.json)
        if used:
            run["reserve_mib"] = used + OOM_MORE_MIB
        note = oom_note(run)
        self.store.update(ident, state="paused", hold="engine", asap=job["mode"] == "now", run=run, why=note)
        with contextlib.suppress(OSError), open(self._folder(ident) / "log.txt", "a", encoding="utf-8") as f:
            f.write(f"server: {note}\n")
        print(f"[server] train: {ident}: {note}", flush=True)

    def log_tail(self, ident: str, lines: int = 40) -> list[str]:
        try:
            with open(self._folder(ident) / "log.txt", "rb") as f:
                f.seek(max(0, f.seek(0, os.SEEK_END) - 16384))
                return [x[:400] for x in f.read().decode("utf-8", "replace").splitlines() if x.strip()][-lines:]
        except OSError:
            return []

    # -- the schedule --
    def barred(self, job: dict) -> str | None:
        """Why `job` is passed over, whatever the hour: its rows are outdated before it begins, or it began on another pack than the engine runs now."""
        if not job["run"]["started"]:
            return self.stale(job)
        if job["stage"] != "train":
            return None
        had, now = ((d.get("base") or "").rpartition("/")[2] for d in (st.read_json(self._folder(job["id"]) / "job.json", {}) or {}, self.describe(job)))
        return f"it began on {had}: it goes on when the engine runs that model again" if had and now and had != now else None

    def next_job(self) -> dict | None:
        """The running job, else the one whose turn it is: "start now" ones first, the queue's inside the window."""
        pool = self.store.line()
        for job in pool:
            if job["state"] in st.ACTIVE:
                return job
        pool = [job for job in pool if not self.barred(job)]
        now = next((j for j in pool if j["mode"] == "now"), None)
        return now or (pool[0] if pool and self.window_open() else None)

    def interrupt(self, job: dict, hold: str, why: str) -> None:
        """Pause the running trainer without waiting for it (the next ticks see it through). Caller holds self.lock."""
        if self._alive() and self.proc_job == job["id"]:
            self._control(job["id"], "pause")
            self.deadline = time.monotonic() + self.kill_s
            if self.loan.out and self.state_of(job["id"]).get("phase") in (None, "loading"):    # nothing trained since its checkpoint
                self._kill()
            self.store.update(job["id"], state="pausing", hold=hold, why=why)
        else:
            self.store.update(job["id"], state="paused", hold=hold, why=why)

    def tick(self) -> float:
        """One round; the seconds until the next."""
        if self.background.owners or not self.background.calls and self.in_flight():
            self.last_user = self.clock()
        if self.loan.offered() and (self.whole or self.at_work() > 1):
            self.crowded = self.clock()
        give_back = gap = False
        with self.lock:
            if self.proc is not None:
                job = self.store.get(self.proc_job)
                if job is None:
                    self._kill()
                    self.proc = None
                else:
                    rc = self.proc.poll()
                    if rc is None:
                        give_back = self._supervise(job)
                    else:
                        self.proc = None
                        if job["state"] in ("running", "pausing") or job.get("stopping"):
                            give_back = self._ended(job, rc) or job["hold"] in ("user", "window")
            for job in self.store.line():               # one that may not begin says why, and the others go before it
                why = self.barred(job) if job["state"] in ("queued", "paused") else None
                if why != job.get("stale"):
                    self.store.update(job["id"], stale=why, why=why or "")
            job = self.next_job()
            if job is not None:
                give_back = self._advance(job) or give_back
                gap = (self.store.get(job["id"]) or {}).get("why") == GAP
            if self.loan.out and not self._alive():
                self.loan.step()
            if not self.loan.out:
                self.whole = False
            moving = self.loan.out and (not self._alive() or self.deadline is not None)
        if give_back:
            following = self.next_job()
            if following is None or following["stage"] in ("evaluate", "answers") or self.why_waits(following) or self._wakes_first(following):
                self.wake()
        if self.loan.trouble and not self.in_flight() and self.clock() - self.last_user >= ASAP_S:
            self._restart_engine()
        return MOVE_S if moving or gap else TICK_S

    def _restart_engine(self) -> None:
        """The last way back for a card the engine cannot take: a new engine has both."""
        if self.svc.unload() != "unloaded":
            return
        with self.lock:
            self.loan.step()
        self.svc.request_ctx.session = SESSION
        try:
            self.svc.load()
        except Exception as exc:        # the next request tries again and says why
            print(f"[server] train: the engine did not start again: {str(exc)[:160]}", flush=True)
        finally:
            self.svc.request_ctx.__dict__.pop("session", None)

    def _supervise(self, job: dict) -> bool:
        """The running trainer. True when a pause of the owner or of the window went through."""
        state = self.state_of(job["id"])
        self._progress(job, state)
        if self.deadline is not None and time.monotonic() >= self.deadline:
            if job.get("stopping") or state.get("phase") != "paused":
                self._kill()
            self.deadline = None
        if job["state"] == "pausing" and not job.get("stopping") and state.get("phase") == "paused":
            self.store.update(job["id"], state="paused")
            self.deadline = None
            return job["hold"] in ("user", "window")
        return False

    def _advance(self, job: dict) -> bool:
        """One step of the job whose turn it is. True when the engine should get its cards back."""
        ident = job["id"]
        if job["state"] == "running":
            if job["mode"] == "night" and not self.window_open():
                self.interrupt(job, "window", "the night window ended")
            elif self.loan.out and (why := self._card_wanted()):
                self.crowded = self.clock()
                self.interrupt(job, "chat", why)
            elif self.loan.out and not self._shares(job) and not self.why_busy():
                self.interrupt(job, "engine", "it goes on with both cards")
            elif not self.loan.out and self._wakes_first(job) and not self._night():
                self.interrupt(job, "engine", "it goes on beside the engine")
            elif not self.loan.out and self._dream_due():       # on the lent card it runs beside the dream
                self.interrupt(job, "engine", "the notes dream is due")
            return False
        if job["state"] == "pausing":
            return False
        if job["state"] == "answering" and not self.window_open():
            self.store.update(ident, state="paused", hold="window", why="the night window ended")
            self.cancel_evaluation(ident)
            return False
        if job["state"] in ("evaluating", "answering"):
            if self.evaluating is None or not self.evaluating.is_alive():
                self._start_evaluation(job)
            return False
        why = self.guest or self.why_waits(job)
        if why:
            if why != job["why"]:
                self.store.update(ident, why=why)
            return False
        if self._wakes_first(job):
            return True
        if job["stage"] in ("evaluate", "answers"):
            if self.evaluating is None or not self.evaluating.is_alive():
                self.store.update(ident, state="evaluating" if job["stage"] == "evaluate" else "answering", hold=None, why="", asap=False)
                self._start_evaluation(self.store.get(ident))
            return False
        self._launch(job)
        return False

    def _start_evaluation(self, job: dict) -> None:
        cancel, ident, state = threading.Event(), job["id"], job["state"]

        def run():
            try:
                if state == "answering":        # then the trainer, in the same night
                    self.answer(ident, cancel)
                    end = {"state": "queued", "stage": "train", "hold": None, "why": ""}
                else:
                    self.evaluate(ident, cancel)
                    end = {"state": "done", "stage": "train", "hold": None, "why": ""}
            except Cancelled:
                end = {"state": "paused", "hold": "chat", "why": "a request arrived"}
            except Exception as exc:
                print(f"[server] train: {ident}: {'writing the answers' if state == 'answering' else 'the evaluation'} failed: {type(exc).__name__}: {exc}", flush=True)
                end = {"state": "failed", "hold": None, "why": f"writing the answers failed: {exc}"[:300]} if state == "answering" else {"state": "done", "stage": "train", "hold": None, "why": f"{'the pack is not in the library' if self.store.get(ident)['data'].get('source') == 'knowledge' else 'the evaluation failed'}: {exc}"[:300]}
            with self.lock:
                now = self.store.get(ident)
                if now and now["state"] == state:               # not paused or stopped meanwhile
                    self.store.update(ident, **end)
        self.evaluating, self.evaluating_job, self.evaluation_cancel = threading.Thread(target=run, name="train-eval", daemon=True), ident, cancel
        self.evaluating.start()

    def cancel_evaluation(self, ident: str) -> None:
        if self.evaluating is not None and self.evaluating_job == ident:
            self.evaluation_cancel.set()

    # -- the server --
    def start(self) -> None:
        def loop():
            wait = TICK_S
            while not self.halt.is_set():
                self.kick.wait(wait)
                self.kick.clear()
                if self.halt.is_set():
                    return
                wait = TICK_S
                try:
                    wait = self.tick()
                except Exception as exc:        # the runner outlives any fault
                    print(f"[server] train: error: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
        self.thread = threading.Thread(target=loop, name="train-runner", daemon=True)
        self.thread.start()

    def close(self) -> None:
        """Server shutdown: the cards are freed before the engine takes them back to exit."""
        self.halt.set()
        self.kick.set()
        if self.thread is not None:
            self.thread.join(timeout=30)
        for ident in [self.evaluating_job] if self.evaluating_job else []:
            self.cancel_evaluation(ident)
        with self.lock:
            if self._alive():
                self._control(self.proc_job, "pause")
                until = time.monotonic() + 5
                while self._alive() and time.monotonic() < until and self.state_of(self.proc_job).get("phase") != "paused":
                    time.sleep(0.05)
                self._kill()

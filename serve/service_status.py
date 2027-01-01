"""What the service reports: rates, slots, /metrics, the Prometheus snapshot and /v1/status."""
from __future__ import annotations

import contextlib
import time

from serve import expert_modes
from serve.engine.console import engine_facts, hardware_view
from serve.service_core import (BEST_MAX_READ_TOK_S, BEST_MIN_OUT, BEST_MIN_READ, RATE_MIN_SPAN_S, RATE_WINDOW_S,
                                REQUESTS_SHOWN, spill_of)


def pool_kv(kvs: list[dict]) -> dict:
    """A pool's KV cells: its replicas' summed (each its own engine and cards); a capacity only when every replica
    states one."""
    caps = [k["capacity_tokens"] for k in kvs]
    return {"used_tokens": sum(k["used_tokens"] for k in kvs),
            "capacity_tokens": sum(caps) if caps and None not in caps else None}


class ServiceStatus:
    """Service's reports: token rates, the slot table, metrics, the best requests and the status body."""

    def telemetry_extra(self) -> dict:
        """This model's speeds, for the hardware sampler behind GET /metrics."""
        return {"tok_s": self._tok_s(), "prefill_tok_s_mean": self._prefill_tok_s_mean(),
                "slot_tok_s": [r["tok_s"] for r in self.slot_table()[0]]}

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S (summed over parallel requests); 0.0 when idle."""
        calls = self.background.threads()
        with self.status_lock:
            many = [(dict(st), list(rt)) for st, rt in self.live_reqs.values()]
        if many:
            return sum(self._rate_of(st, rt, stood=self._stood(st, calls)) for st, rt in many if not self._still(st, calls))
        with self.status_lock:
            s = dict(self.status)
            rate = list(self.rate)
        return self._rate_of(s, rate)

    @staticmethod
    def _stands(st, calls) -> str | None:
        """Why this request stands still (Call.stands): it writes and reads nothing now. `calls`: Background.threads."""
        call = calls.get(st.get("thread"))
        return call.stands if call is not None else None

    @staticmethod
    def _still(st, calls) -> bool:
        """Whether it writes nothing now: it stands still, or rests for the limit of the comparisons (Call.rests)."""
        call = calls.get(st.get("thread"))
        return call is not None and (call.stands is not None or call.rests)

    @staticmethod
    def _stood(st, calls) -> float:
        """Seconds it stood still since its first token."""
        call = calls.get(st.get("thread"))
        return max(0.0, call.stood_s() - st.get("stood", 0.0)) if call is not None else 0.0

    @staticmethod
    def _rate_of(s, rate, now=None, stood=0.0):
        if not s.get("busy") or not s.get("first_token"):
            return 0.0
        now = time.time() if now is None else now
        newest = rate[-1] if rate else None
        oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
        if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
        return s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"] - stood)

    def _tok_s_mean(self):
        """Mean tok/s since the first token."""
        calls = self.background.threads()
        with self.status_lock:
            many = [dict(st) for st, _ in self.live_reqs.values()] or [dict(self.status)]
        return sum(s["generated"] / max(1e-6, time.time() - s["first_token"] - self._stood(s, calls)) for s in many
                   if s.get("busy") and s.get("first_token") and not self._stands(s, calls))

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        calls = self.background.threads()
        with self.status_lock:
            many = [st for st, _ in self.live_reqs.values()] or [self.status]
            reading = any(s.get("busy") and s.get("first_token") is None and not self._stands(s, calls) for s in many)
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0

    def slot_stats(self) -> dict:
        """Request slots: how many exist, how many requests run in them, and how many wait for one. `aside`: the server's own calls that stand still
        without a slot. Of these the ones that a request holds are in the queue, for they go on by themselves; the `paused` ones, by hand, are not."""
        total = int(getattr(self.engine, "batch", 0) or 0)
        with self.status_lock:
            running = len(self.live_reqs) if total else int(bool(self.status.get("busy")))
            queued = int(self.status.get("queued") or 0)
        depth = getattr(self.engine, "queue_depth", None)
        waiting = (depth() if total and depth else 0) + (self.lora_room.depth() if total else 0)
        aside = min(self.background.aside(self), running)
        paused, waiting = min(self.background.aside(self, by_hand=True), aside), max(0, waiting - aside)      # one that stands still may or may not be in the engine's line
        return {"total": max(1, total), "system": int(self._system_slot() is not None), "aside": aside, "paused": paused,
                "active": max(0, min(max(1, total), running - aside - waiting)),
                "queue_depth": queued + waiting + aside - paused}

    def _system_slot(self) -> int | None:
        """The slot kept for the server's decisions (ProcessEngine.system_slot): no chat runs there."""
        own = getattr(self.engine, "system_slot", None)
        return own() if callable(own) else None

    def _engine_slots(self, total: int) -> list[dict] | None:
        """The engine's own slots (ProcessEngine.slot_view), when it has one per row; None otherwise."""
        view = getattr(self.engine, "slot_view", None)
        view = view() if callable(view) else None
        return view if isinstance(view, list) and len(view) == total else None

    @contextlib.contextmanager
    def at_tool(self, st: dict, calls: list[dict], live=None):
        """While a request's private calls run its slot writes nothing: the status says which tool, of how many calls."""
        name = str(calls[0].get("tool") or "tool").removeprefix("internal_")[:40] if calls else "tool"
        with self.status_lock:
            st["at_tool"] = {"name": name, "calls": max(len(calls), 1), "since": time.time()}
        if live is not None:
            live.tool = True
        try:
            yield
        finally:
            if live is not None:
                live.tool = False
            with self.status_lock:
                st["at_tool"] = None

    def slot_table(self) -> tuple[list[dict], list[dict]]:
        """Per-slot rows and the waiting requests. Row N is the engine's slot N when the engine says which request
        runs where (an idle row then shows what its slot holds for the next turn); otherwise the oldest running
        requests take the rows, each keeping its row until it ends. The rest of the live requests wait for
        admission."""
        base = self.slot_stats()
        total, active = base["total"], base["active"]
        now = time.time()
        view = self._engine_slots(total)
        owners = {v["owner"]: b for b, v in enumerate(view or []) if v["owner"] is not None}
        calls = self.background.threads()
        with self.status_lock:
            dispatch_cutoff = time.time()
            if self.live_reqs:
                live = [st for st, _ in self.live_reqs.values()]
                rates = {id(st): list(rt) for st, rt in self.live_reqs.values()}
            else:
                live = [self.status] if self.status.get("busy") else []
                rates = {id(self.status): list(self.rate)}
            live.sort(key=lambda st: st.get("started") or 0)
            if owners:                                  # a request in no slot waits for one
                running = [st for st in live if st.get("thread") in owners]
                waiting = [st for st in live if st.get("thread") not in owners]
                for st in running:
                    st["slot"] = owners[st["thread"]]
            else:
                running = [st for st in live if not self._stands(st, calls)][:active]
                there = {id(st) for st in running}
                waiting = [st for st in live if id(st) not in there]
            taken = {st["slot"] for st in running if st.get("slot") is not None and st["slot"] < total}
            for st in running:
                if st.get("slot") is None or st["slot"] >= total:
                    st["slot"] = next((i for i in range(total) if i not in taken), None)
                    taken.add(st["slot"])
            by_slot = {st["slot"]: (dict(st), rates.get(id(st), [])) for st in running}
            queue = [{"api": st.get("api"), "background": st.get("background"), "model": st.get("model"), "prompt_tokens": st.get("prompt_tokens"), "paused": self._stands(st, calls),
                      "waited_s": round(now - (st.get("started") or now), 1)}
                     for st in waiting + sorted(self.waiting.values(), key=lambda w: w["started"])]
            last = {k: dict(v) for k, v in self.slot_last.items()}
        reading = [i for i, (st, _) in by_slot.items() if st.get("first_token") is None]
        pre = str((getattr(self.engine, "info", {}) or {}).get("preempted_slots") or "")
        preempted = {int(x) for x in pre.split(",") if x.strip().isdigit()}
        moving = getattr(self.engine, "info", {}) or {}     # experts_slot<b>: what a slot with moving numbers uses now
        progress = getattr(self.engine, "progress", None)
        dispatch_of = getattr(self.engine, "dispatch_of", None)
        console = getattr(self.engine, "console", None)
        with self.status_lock:      # each slot's last request's start, for an idle slot's console figures
            last_start = {}
            for r in self.history:
                if r.get("slot") is not None and r.get("gpu") == self.pool_gpu:
                    last_start[r["slot"]] = r["time"]
        snap = getattr(self.engine, "get_slot_drafts", None)
        if callable(snap):
            drafts = snap()                     # one snapshot per call: every row reads a single dict generation
        else:
            raw = getattr(self.engine, "slot_drafts", None)
            try:
                drafts = dict(raw or {})
            except (TypeError, ValueError):     # a mock engine's slot_drafts need not be a mapping
                drafts = {}
        rows, own = [], self._system_slot()
        for i in range(total):
            held = dict(last.get(i, {}))
            bd = drafts.get(i)
            if bd and bd[2] >= held.get("at", 0):      # a batch slot's own counts, when newer than a solo request's
                held.update(accepted=bd[0], offered=bd[1])
            cons = console.slot(i, by_slot[i][0].get("started") if i in by_slot else last_start.get(i)) \
                if console is not None else {"accept_pos": None, "accept_hist": None, "hit": None}
            row = {"id": i, "n_ctx": self.engine.max_context, "is_processing": i in by_slot, "state": "idle",
                   "api": None, "model": None, "tok_s": 0.0, "generated": 0, "max_tokens": None, "prompt_tokens": 0,
                   "prefill_done": 0, "reused": None, "ttft_s": None, "draft_len": None,
                   "ctx_used": held.get("ctx", 0), "drafts_offered": held.get("offered"),
                   "drafts_accepted": held.get("accepted"),       # draft counts are the slot's last finished request's
                   "started": None, "path": None, "prompt_ms": None,
                   "tool": None,           # the private tool that runs now, {"name", "calls", "s"}: the slot waits for it
                   "background": None,     # the server's own work in it, by its job's name
                   "system": i == own,     # kept for the server's decisions: no chat runs there
                   "held": False,          # a background answer that stands still while the owner's request runs
                   # the engine's own figures of the slot's current or last request (STATS)
                   **cons}
            if view:
                row["ctx_used"], row["held"] = view[i]["held"], i in by_slot and view[i]["still"]
            if i in by_slot:
                st, rate = by_slot[i]
                thread = st.get("thread")
                dispatch = dispatch_of(thread) if thread is not None and dispatch_of is not None else None
                # A dispatch newer than the status snapshot might belong to a recycled request thread.
                if dispatch and st.get("started") and st["started"] <= dispatch["dispatch_at"] <= dispatch_cutoff \
                        and dispatch["native_slot"] in (None, i):
                    row.update(decode_mode=dispatch["decode_mode"], native_slot=dispatch["native_slot"])
                prompt, gen = int(st.get("prompt_tokens") or 0), int(st.get("generated") or 0)
                decoding = st.get("first_token") is not None
                done = prompt if decoding else (min(progress[0], prompt) if progress and reading == [i] else None)
                # the finished passes' windows (the engine's own) and the run in progress (counted from its BT lines)
                windows = (st.get("windows") or 0) + (st.get("run_windows") or 0)
                win_tokens = (st.get("window_tokens") or 0) + (st.get("run_tokens") or 0)
                row.update(state="decoding" if decoding else "prefill", n_ctx=st.get("n_ctx") or row["n_ctx"], background=st.get("background"), api=st.get("api"), model=st.get("model"),
                           reasoning_effort=st.get("reasoning_effort"), quality_mode=st.get("quality_mode"), expert_mode=st.get("expert_mode"), expert_prior=st.get("expert_prior"), missed_q2=st.get("missed_q2"), layer_runs=st.get("layer_runs"), loop=st.get("loop"), prompt_mode=st.get("prompt_mode"), experts=expert_modes.shown(st.get("expert_mode"), st.get("adaptive_k"), moving.get("experts_slot%d" % i)), left_out=expert_modes.left_out(moving.get("left_slot%d" % i)), loras=list(st.get("loras") or ()), thinking_template=st["steer"].now() if st.get("steer") else None, thinking_mode=st["ran"].row() if st.get("ran") else None, vision_route=st.get("vision_route"),
                           vision_encode_ms=st.get("vision_encode_ms"),
                           tok_s=0.0 if self._still(st, calls) else round(self._rate_of(st, rate, stood=self._stood(st, calls)), 1), generated=gen, max_tokens=st.get("max_tokens"),
                           prompt_tokens=prompt, prefill_done=done, ctx_used=prompt + gen, reused=st.get("reused"),
                           ttft_s=round(st["first_token"] - st["started"], 2) if decoding and st.get("started")
                           else None,
                           draft_len=round(win_tokens / windows, 2) if windows else None,
                           started=st.get("started"), path=st.get("path"), prompt_ms=st.get("prompt_ms"),
                           # a running request's own drafts (the engine's XSLOT counts), none before its first window
                           drafts_offered=row.get("drafts_offered") if console is None or "drafts_offered" in cons else None,
                           drafts_accepted=row.get("drafts_accepted") if console is None or "drafts_accepted" in cons else None)
                if at := st.get("at_tool"):
                    row["tool"] = {"name": at["name"], "calls": at["calls"], "s": round(max(0.0, time.time() - at["since"]), 1)}
            if i in preempted:                          # its cells wait in RAM for the KV pool's room
                row["state"] = "preempted"
            rows.append(row)
        return rows, queue

    def kv_cells(self, rows: list[dict] | None = None, info: dict | None = None) -> dict:
        """The KV cells in use: `used_tokens`, the context the running requests hold on the cards (prompt and answer
        so far; a preempted request's cells are in RAM, an idle slot's conversation is a cache that gives way), and
        `capacity_tokens`, the cells all sessions together can hold before a request is refused when the engine
        states it (an elastic KV's ceiling), else None."""
        if rows is None:
            rows = self.slot_table()[0] if self.loaded() else []
        if info is None:
            info = getattr(self.engine, "info", {}) or {}
        ceiling = info.get("elastic_kv_ceiling")
        return {"used_tokens": sum(int(r["ctx_used"] or 0) for r in rows
                                   if r["is_processing"] and r["state"] != "preempted"),
                "capacity_tokens": ceiling if isinstance(ceiling, int) and ceiling >= 0 else None}

    def prompt_progress(self, n_prompt: int | None) -> dict | None:
        """llama.cpp's `prompt_progress` for the request this thread runs: {total, cache, processed, time_ms}, where
        `processed` counts the cached prefix too; None before the engine has said anything of the read (or when it has
        no such figures). `n_prompt` stands in for the total when only the cache is known."""
        state = getattr(self.engine, "prompt_progress", None)
        s = state() if callable(state) else None
        if not isinstance(s, dict) or not s:
            return None
        total = s.get("total") if s.get("total") is not None else n_prompt
        if total is None:
            return None
        cache = min(int(s.get("cache") or 0), total)
        processed = min(max(int(s["read"]), cache), total) if s.get("read") is not None else cache
        return {"total": total, "cache": cache, "processed": processed, "time_ms": int(s.get("ms") or 0)}

    def run_state(self) -> dict:
        """What the model does now: its state and, while busy, the newest request's tokens and time and the model's rate."""
        calls = self.background.threads()
        with self.status_lock:
            s = dict(self.status)
            live = [st for st, _ in self.live_reqs.values() if not self._stands(st, calls)]
            if live:                                    # parallel: the newest request of those that do not stand still
                s = {**s, **dict(live[-1])}
            # parallel: generating while any slot decodes, though the newest request may still wait or read
            decoding = any(st.get("first_token") is not None for st in live)
            busy = bool(s.get("busy")) and (bool(live) or not self.live_reqs)
        if self.loading:
            state = "loading"
        elif busy and s.get("first_token") is None and not decoding:
            state = "reading"
        elif busy:
            state = "generating"
        elif not self.loaded():
            state = "unloaded"
        elif getattr(self.engine, "asleep", False) is True:
            state = "asleep"
        else:
            state = "idle"
        return {"state": state,
                "prompt_tokens": s.get("prompt_tokens") if busy else None,
                "generated": s.get("generated") if busy else None,
                "elapsed_s": round(time.time() - s["started"], 1) if busy and s.get("started") else None,
                "tok_s": round(self._tok_s(), 1) if state == "generating" else None,
                "phase": s.get("phase") if busy else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if busy else None}

    def indexing(self) -> dict | None:
        """The search vectors under way (serve/knowledge/index.py, `now`) with `layers`: up to which layer the engine computes for one, and how many it has. None: there are none to make.
        No request and no slot: the engine is as idle as before to all that asks."""
        now = self.knowledge.index.now if self.knowledge is not None else None
        if now is None:
            return None
        from serve.knowledge.center import VECTOR_LAYER
        info = getattr(self.engine, "embed_info", lambda: None)()
        return {**now, "layers": [VECTOR_LAYER, info["layers"]] if info else None}

    def metrics(self, include_slots: bool = False) -> dict:
        """GET /metrics: engine facts, live state, recent requests, hardware and speed history."""
        account = self.accounting
        with self.status_lock:
            hist = list(self.history)
            totals = {"since": int(account.totals_since), "requests": account.requests_done, **account.totals}
            from serve.totals import totals_with_cost
            totals_with_cost(totals, account.cost_input_per_million, account.cost_output_per_million,
                             account.cost_cache_write_per_million, account.cost_cache_hit_per_million)
        run = self.run_state()
        slots = self.slot_stats()
        rows, queue = self.slot_table()
        info = dict(getattr(self.engine, "info", {}) or {})
        live = {**run, "load": self.load_progress(), "queued": slots["queue_depth"] - slots["aside"] + slots["paused"], "slots": slots, "queue": queue,
                "kv": self.kv_cells(rows, info), "indexing": self.indexing(),
                # the batch scheduler's slots preempted now (its INFO running= line); None when it never said
                "preempted": int(info["preempted"]) if isinstance(info.get("preempted"), int) else None}
        experts_total = info.get("spill_total")          # every routed (layer, expert) pair, on the SSD or not
        spill = spill_of(info)
        cards, l3 = engine_facts(info)
        # a start under way reads 0; the last READY's context stands in until the new one arrives
        engine = {"model": self.model, "max_context": self.engine.max_context or getattr(self.engine, "known_ctx", 0), **info,
                  "spill": spill, "expert_total": experts_total if isinstance(experts_total, int) else None}
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else \
            {"now": {"gpus": []}, "history": {}, "static": {"gpus": []}}
        with self.status_lock:
            self._drop_stale_best()
            best = {k: dict(v) for k, v in self.best.items()}
        console = getattr(self.engine, "console", None)
        free, total = info.get("kv_pool_free_cells"), info.get("kv_pool_total_cells")
        extra = {}
        if run["state"] not in ("unloaded", "loading") and type(free) is int and type(total) is int and 0 <= free <= total and total > 0:
            extra["kv_pool"] = {"used_cells": total - free, "free_cells": free, "total_cells": total}
        if getattr(self.vision, "policy", None):
            extra["vision_policy"] = self.vision.policy
        return {**extra,
                **({"slots": rows if self.loaded() else []} if include_slots else {}),
                "engine": engine, "live": live, "requests": hist[::-1][:REQUESTS_SHOWN], "best": best,
                "experts_map": console.expert_map() if console is not None else None,
                "table_rows": console.table_rows() if console is not None else None,
                "expert_copies": console.expert_copies() if console is not None else None,
                "gaps": console.gaps() if console is not None else None,
                "sandboxes": self.monitor.benches(),
                "started": int(self.started_at), "totals": totals,
                # the configured tier sizes under the engine's reported figures: the panel shows a tier as off
                # from the start, and the engine's CONV lines overwrite the figures when they arrive
                "conversation": {**(getattr(self.engine, "conv_cfg", None) or {}),
                                 **(getattr(self.engine, "conversation", None) or {})},
                "hardware": hardware_view(tel["now"], tel["static"], info, cards, l3), "hardware_static": tel["static"],
                "history": tel["history"]}

    def prom_snapshot(self) -> dict:
        """Thread-safe snapshot of Prometheus counters and latency histograms."""
        with self.status_lock:
            snap = self.accounting.prom.snapshot()
        console = getattr(self.engine, "console", None)
        if console is not None and hasattr(console, "prom_totals"):
            snap.update(console.prom_totals())
        ct = getattr(self.engine, "conversation_totals", None)
        if isinstance(ct, dict):
            snap["conversation_totals"] = dict(ct)
        info = getattr(self.engine, "info", {}) or {}
        clock = getattr(self.engine, "preempts", None)
        if isinstance(info.get("preemptions"), int) and clock is not None:   # a batch scheduler that preempts
            snap["preemptions"] = {"count": info["preemptions"], "seconds": clock.seconds()}
        return snap

    def _drop_stale_best(self) -> None:
        """A best is a fact about the engine that produced it: a restarted engine (another model, other flags, a
        crash) starts its own.  Call with status_lock held."""
        gen = getattr(self.engine, "gen", self._best_gen)
        if gen != self._best_gen:
            self._best_gen, self.best = gen, {}

    def _note_best(self, r: dict) -> None:
        """Keep finished request `r` as the best decode or prefill when it is the fastest big enough one.
        Call with status_lock held."""
        self._drop_stale_best()
        if (r["output_tokens"] or 0) >= BEST_MIN_OUT and r["decode_tok_s"] and \
                r["decode_tok_s"] > self.best.get("decode", {}).get("tok_s", 0):
            self.best["decode"] = {"tok_s": r["decode_tok_s"], "id": r["id"], "time": r["time"],
                                   "output_tokens": r["output_tokens"]}
        read = (r["prompt_tokens"] or 0) - (r["reused"] or 0)
        if read >= BEST_MIN_READ and r["prompt_ms"]:
            rate = round(read / (r["prompt_ms"] / 1000), 1)
            # a multi-run request can carry the whole prompt's read count beside one run's read time; no card reads
            # this fast, so the pair is not a record
            if rate <= BEST_MAX_READ_TOK_S and rate > self.best.get("prefill", {}).get("tok_s", 0):
                self.best["prefill"] = {"tok_s": rate, "id": r["id"], "time": r["time"], "read_tokens": read}

    def scheduler(self) -> dict:
        """The requests that run, wait for admission and sit preempted (their cells in RAM until the KV pool has room)."""
        info = getattr(self.engine, "info", {}) or {}
        base = self.slot_stats()
        queued = int(base.get("queue_depth") or 0)
        preempted = int(info.get("preempted") or 0)
        return {"running": max(0, int(base.get("active") or 0) - preempted), "queued": queued, "preempted": preempted,
                "preemptions": int(info.get("preemptions") or 0)}

    def v1_status(self) -> dict:
        """GET /v1/status: model, context, APIs, activity and last timings, for clients that poll status."""
        with self.status_lock:
            s = dict(self.status)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
        now, static = self.telemetry.current() if getattr(self, "telemetry", None) else ({}, {})
        gpus, gpus_static = now.get("gpus") or [], static.get("gpus") or []
        hw, name = (gpus[0] if gpus else {}), (gpus_static[0].get("name") if gpus_static else None)

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.engine.max_context
        images = self.vision is not None
        info = getattr(self.engine, "info", {}) or {}
        serving = max(1, int(getattr(self.engine, "batch", 0) or 0))
        asked = int(info.get("batch_slots_asked") or 0)
        requested = asked if asked > 0 else serving
        return {
            "service": "basalt", "model": self.model,
            "loaded": self.loaded(), "loading": self.loading, "load": self.load_progress(), "asleep": getattr(self.engine, "asleep", False) is True,
            "auto_load": hasattr(self.engine, "restart") and not self.external_sleep,
            "external_sleep": self.external_sleep,
            "structured_output": {"formats": ["json_object", "json_schema"], "method": "grammar",
                                  "constrained_decoding": bool(self.grammar_engine), "stream_buffered": False},
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            # the cells of K/V all sessions together can hold before a request is refused (None: no elastic KV)
            "context": {"native": ctx, "max_positions": ctx,
                        "elastic_kv_ceiling": info.get("elastic_kv_ceiling")},
            "concurrency": {"serving": serving, "requested": requested, **self.scheduler()},
            "dialects": ["/v1/chat/completions", "/v1/messages", "/v1/responses"],
            "vision": {"enabled": images, "available": images, "error": None},
            "activity": {"requests": self.requests_done + int(busy), "in_flight": int(busy) + int(s.get("queued") or 0),
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "vram": dict(info.get("vram") or {},
                         elastic=bool(info.get("vram_elastic")),
                         **self.vram_state()),
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": name, "used_mib": scaled(hw.get("mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("mem_total"), 2 ** 20), "util_pct": hw.get("util"),
                        "temp_c": hw.get("temp"), "power_w": hw.get("power")} if name else None,
                "ram": {"used_gib": scaled(now.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(now.get("ram_total"), 2 ** 30, 1)} if now.get("ram_total") else None}}

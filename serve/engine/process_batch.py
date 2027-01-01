"""A batched run: several requests decoded together in the engine's slots."""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, field

from serve.api.logprobs import AFFINITY_KEY, DONE_KEY, LPIDS_KEY, parse_line as logprob_line, token as logprob_token
from serve.engine.errors import EngineDied
from serve.engine.flags import quality_key, reads_all
from serve.engine.lora import check_mask
from serve.engine.process_control import DeadlinePassed, ProgressDeadline, ProgressPump, _NO_LINE, _WAKE
from serve.prompt import ADAPTER_KEY, PromptText, room_error


def profile_words(ucen, lora, lweights, packs, loop, rope) -> str:
    """The key words of a request's conversation profile: what a slot must have in common with it to serve it."""
    from serve.engine.lora import lweights_word, packs_word
    return (" ucen=1" if ucen else "") + (f" lora={lora:x}" if lora else "") + lweights_word(lweights) + packs_word(packs) \
        + (f" loop={int(loop)}" if loop else "") + (f" rope_profile={int(rope)}" if rope else "")


def match_words(sampling, words: str) -> str:
    """`words` (profile_words) as PMATCH and LEFT take them: a slot that wrote in a lower quality mode covers nothing of this prompt."""
    name = (sampling or {}).get(ADAPTER_KEY)
    return words + quality_key(sampling) + (f" adapter={name}" if name else "")


def goes_on(sampling: dict, out: list[int]) -> dict:
    """The sampling of a pass that goes on in another slot after `out`: what holds for the thinking alone ended with the token that closed it."""
    s = dict(sampling)
    guard, hold = s.get("_loop_guard_wire"), s.get("_think_hold")
    if {guard and guard[2], hold and hold[1], s.get("_think_wide"), s.get("think_close")} & {int(t) for t in out}:
        for key in ("_think_hold", "_think_wide", "thinking_temperature"):
            s.pop(key, None)
        if guard:
            s["_loop_guard_wire"] = (guard[0], 0, *guard[2:])
    elif hold:
        s["_think_hold"] = (max(1, hold[0] - len(out)), *hold[1:])
    return s


SLOT_MARGIN = 8       # tokens the engine keeps free in a slot's context beyond prompt and answer


@dataclass
class BatchStats:
    """The request owns its DONE figures, even when another thread closes its stream."""
    last: dict = field(default_factory=dict)
    request_passes: list | None = None
    read_ms: float = 0.0
    read_tokens: int | None = None
    net_read: tuple[float, int] | None = None


@dataclass
class BatchRuns:
    """Request counters that survive a handover from solo to a slot or back."""
    last0: dict | None
    state: object
    carry: list[int] = field(default_factory=lambda: [0, 0, 0])  # accepted drafts, offered drafts, windows
    first: list[int] = field(default_factory=list)              # initial cached prefix, furthest prompt position
    totals: dict = field(default_factory=lambda: {
        "prompt_tokens": None, "generated": 0, "decode_ms": 0.0, "carried_last": None,
    })

    def has_result(self) -> bool:
        return isinstance(self.state.last, dict) and self.state.last is not self.last0


@dataclass(frozen=True)
class SlotDrain:
    """Only this child can finish the interrupted slot, including the whole last BT window."""
    slot: int
    owner: object
    generation: int
    prompt_size: int
    received: int


class EngineBatch:
    """ProcessEngine's batched generation."""

    @property
    def _batch_stats(self) -> BatchStats:
        tl = self._tl
        if not hasattr(tl, "stats"):
            tl.stats = BatchStats()
        return tl.stats

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None,
                         pin_session=False, stamps=None, *, ucen=False, lora=0, lweights=(), packs="", loop=False, rope=0, background=None):
        """--batch: run solo (GEN) while alone, move to a batch slot (BGEN) when others arrive, and return to solo
        when left alone. Prompt reads and admissions take the control lines one at a time; a long read may give way
        to a much shorter waiting one (BYIELD). An early-leaving consumer is STOPped/BSTOPped and drained. The prompt
        goes to the engine once, as a text it tokenizes or as ids, and every run of the request names it by handle.
        `background` (serve/background.py): a call of the server's own, which stands still while a request of the owner runs."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        if background is not None and background.share is not None:
            background.needed, background.leaving, background.in_slot = self._asked_for, False, False
        if background is not None and not (yield from self._stand_still(background, cancel)):
            return
        self._reset_read()
        self._reset_windows()
        words = profile_words(ucen, lora, lweights, packs, loop, rope)
        permit = yield from self._reserve_prompt(cancel)
        if permit is None:
            return
        held = None
        try:
            held, n = self._begin_prefix(ids, embeddings, {**(sampling or {}), ADAPTER_KEY: match_words(sampling, words)}, session, pin_session,
                                         expected_gen=self.prompt_permits[permit])
            held["permit"] = permit
            if isinstance(ids, PromptText):     # counted: an over-long prompt is refused here, before the stream starts
                max_new = ids.settle(n, int(max_new), self.context_for(rope))
                yield None
            extra = {**({"ucen": True} if ucen else {}), **({"lora": lora} if lora else {}),
                     **({"lweights": tuple(lweights)} if lweights else {}), **({"packs": packs} if packs else {}),
                     **({"loop": loop} if loop else {}), **({"rope": rope} if rope else {})}
            if background is not None:
                extra["background"] = background
                self.backgrounds.append(background)
                self._prefix_alone(held)        # it stands still for the owner, whose request must not wait for its read
            if self._pipelined(sampling, max_new, embeddings, session, loop or rope or packs or (sampling or {}).get("_experts")):
                self._prefix_alone(held)
                if (yield from self._generate_pipelined(held, n, sampling, cancel, ucen=ucen, lora=lora, lweights=lweights)):
                    return
            if not (yield from self._wait_prefix(held.get("flight"), cancel)):
                return
            yield from self._generate_batched(ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon,
                                              pin_session=pin_session, stamps=stamps, **extra)
        finally:
            if background in self.backgrounds:
                self.backgrounds.remove(background)
            try:
                if held is not None:
                    self._prefix_release(held)
                    self._free_prompt(held)
            finally:
                self._release_prompt(permit)
                self._forget_dispatch()     # done, failed or given up: this thread runs no native command

    def _stand_still(self, background, cancel):
        """Waits, with heartbeats, while a request of the owner runs; False when the call was dropped, its consumer left or it has to leave its slot."""
        beat = time.monotonic()
        while not cancel.is_set() and not background.cancel.is_set() and not (background.leaving and background.in_slot):
            if not background.waits():
                return True
            if background.alone and background.in_slot:
                background.give_up()
                continue
            time.sleep(0.05)
            if time.monotonic() - beat >= 10.0:
                beat = time.monotonic()
                yield None
        return False

    def _drop_background(self) -> None:
        """The owner needs a slot (slot_cv held): the newest call of the server's own gives its one up, one at a time."""
        there = [b for b in self.backgrounds if b.in_slot]
        if there and not any(b.cancel.is_set() or b.leaving for b in there):
            there[-1].give_up()

    def _pipelined(self, sampling, max_new, embeddings, session, loop) -> bool:
        """Whether a request goes through the pipeline: a decision (one token, `lpids`, no picture, no session) on an engine that
        answers decisions in one slotless pass (INFO `decision_batch`). `loop`: the loop, or another thing the pass does not do (long
        RoPE, knowledge packs, a list of experts): such a decision reads its prompt in a slot."""
        return bool(self.info.get("decision_batch")) and LPIDS_KEY in (sampling or {}) and int(max_new) == 1 \
            and not embeddings and session is None and not loop

    def _generate_pipelined(self, held, n, sampling, cancel, *, ucen=False, lora=0, lweights=()):
        """A decision on an engine with the slotless pass (INFO `decision_batch`): the engine forms the pass from BGEN lines that
        are in its input together, so this one is written without waiting for the block of the decision before it, and its block
        is read when theirs were (the engine answers in the order it was asked). The first decision of a pipeline takes the
        control lines and the last gives them back; a decision that comes while the pipeline has room joins it. Every line goes to a
        number past the engine's slots (the lowest of `--max-running` .. 63 not in the pipeline): only the pass answers those, and
        nobody waits for a slot. A real slot is never asked here: slot 0 is the engine's solo session and answers on its own, ahead of
        the pass (DB3b: of 8 lines one made a read of ~100 ms, then a pass of 7), and a real slot's line with `more=1` is never
        passed. A decision with no root yet (the first of an arm and system prompt) gets `ERR BGEN: no slotless answer` (or BWAIT):
        False then, and the caller sends the request the ordinary way, on a real slot by its affinity. True when the request is
        over: answered, or cancelled before its line was sent. Its block is always read to the end, whatever the consumer does,
        so the next decision's block starts at its own line."""
        slot_ctx = min(int(self.info.get("slot_context") or 0) or self.max_context, self.context_for())
        if slot_ctx - n - SLOT_MARGIN < 1:
            return False                                     # the ordinary path says why
        from serve.engine.lora import lweights_word
        keys = self.sampling_keys(sampling) + (" ucen=1" if ucen else "") + (f" lora={lora:x}" if lora else "") + lweights_word(lweights)
        ok = yield from self._take_control(cancel, n, pipe=True)
        if not ok:
            return True
        born, ticket, reading = self.gen, {}, False
        try:
            with self.slot_cv:
                if cancel.is_set():
                    return True
                if held["gen"] != self.gen:                  # the engine restarted while this waited: the ordinary path holds it again
                    return False
                taken = {t["slot"] for t in self.pipe}
                slot = next(b for b in range(self.batch, 64) if b not in taken)
                ticket["slot"] = slot
                self._send(f"BGEN {slot} 1{keys} #{held['handle']}")
                self.pipe.append(ticket)
                self._note_dispatch("BGEN", slot)
            with self.slot_cv:                               # the turn: every block written before this one was read
                while self.pipe[0] is not ticket:
                    if self.gen != born or not self.alive():
                        raise self._died()
                    self.slot_cv.wait(timeout=1.0)
            self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
            self._ctl_erred = False
            self.read_ms = 0.0
            last0, pending, reading = self.last, [], True
            for x in self._control(cancel, pending.append, prompt_len=n, pipe=True):
                while pending:
                    yield pending.pop(0)
                if x is None:
                    yield None
            reading = False
            result = self._ctl_result
            if result and result[0] in ("slotless", "wait"):
                return False
            if isinstance(self.last, dict) and self.last is not last0:
                sampling[DONE_KEY] = self.last
            return True
        finally:
            try:
                if reading and not self._ctl_erred and self.gen == born and self.alive():
                    self._drain_control(("BADM", "BWAIT"), born=born)     # the consumer left mid-block
            except EngineDied:
                pass
            with self.slot_cv:
                if ticket in self.pipe:
                    self.pipe.remove(ticket)
                self.slot_cv.notify_all()
            self._release_control(pipe=True)

    def _generate_batched(self, ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon,
                          pin_session=False, stamps=None, *, ucen=False, lora=0, lweights=(), packs="", loop=False, rope=0, background=None):
        adapter = profile_words(ucen, lora, lweights, packs, loop, rope)
        keys = self.sampling_keys(sampling or {}) + adapter
        adapter = match_words(sampling, adapter)
        # the conversation profile: ucen, the adapters that change the K/V (INFO lora_kv; head adapters leave it
        # base) and the loop. A client session does not own another profile's conversation.
        kv = lora & int(self.info.get("lora_kv") or 0)
        if session is not None and (self.ucen_artifact or kv or loop or lweights or packs or (sampling or {}).get("_experts")):
            session = (ucen, kv, loop, *([tuple(lweights)] if lweights else []), *([packs] if packs else []), *([sampling["_experts"]] if (sampling or {}).get("_experts") else []), *(["reads all"] if reads_all(sampling) else []), session)
        if session is not None and rope:
            session = ("rope", int(rope), session)          # a stretched profile's conversations are its own (the engine keys them the same way)
        if isinstance(ids, PromptText) and ids.clip:
            keys += " clip=1"
        out: list[int] = []
        pending: list[int] = []
        cap_limit = left = int(max_new)
        eff_prompt: int | None = None
        eff_cap_seen = False
        resume_synced = False
        extra: list[int] = []         # the tokens an earlier run of this request generated: the held prompt, then these
        meet, epoch = [], []          # per slot: the tokens of the prompt it covers, and the slot's epoch when it said so
        turns = set()                 # a match of the latest turn belongs to this prompt and epoch only
        handle = held["handle"]

        def attach(match: bool = True) -> None:       # the control lines are held: the prompt on this engine, and what its slots cover of it
            nonlocal handle, meet, epoch, turns
            if held["gen"] != self.gen or getattr(self, "starting", False):
                raise EngineDied("the engine restarted before this request reached its slot")
            if handle != held["handle"]:
                handle, meet, epoch, turns = held["handle"], [], [], set()
            check_mask(self, lora)             # every run of the request goes out after an attach
            if match and (not meet or epoch != self.slot_epoch):
                snap = list(self.slot_epoch)
                meet, turns = self._meet(handle, self.gen, adapter) if adapter else self._meet(handle, self.gen)
                epoch = snap

        def gen_keys() -> str:      # a run that continues after tokens were generated tells the grammar where the prompt ends
            return keys + (" aside=1" if limited else "") + (f" gprompt={n}" if out and " grammar=" in keys and " gprompt=" not in keys else "")

        def can_yield() -> bool:
            return not embeddings or self.info.get("prefill_yield_media") == 1

        def size() -> int:
            return n + len(extra)

        def ref() -> str:           # where a GEN line has its ids
            return f"#{handle}" + ("+" + ",".join(str(int(t)) for t in extra) if extra else "")

        def meets() -> list[int]:   # what each slot still covers of the prompt: nothing once the slot changed
            return [m if e == self.slot_epoch[b] else 0 for b, (m, e) in enumerate(zip(meet, epoch))]

        def note(slot: int) -> None:     # the slot now holds a start of the prompt: its own run's tokens
            meet[slot], epoch[slot] = self.slot_held[slot], self.slot_epoch[slot]

        def to_read() -> int:
            return max(1, size() - (max(meets(), default=0) or self._held_of(held)))

        def behind_read() -> bool:
            # LEFT can arrive or a slot can change while this request waits in the slot line.
            return held["gen"] != self.gen or self._behind_read(to_read())

        def pass_room() -> int | None:       # what may still pass this read (None: nothing has)
            return whole - passed if passed else None

        def token(t):
            self._prefix_ready(held)
            pending.append(t)

        def sync_resume(base_out: int) -> None:
            nonlocal cap_limit, eff_prompt, eff_cap_seen, resume_synced
            if resume_synced:
                return
            pp = self.prompt_progress()
            if not pp.get("cap") and not pp.get("prompt"):
                return
            resume_synced = True
            if pp.get("prompt"):
                eff_prompt = max(1, int(pp["prompt"]) - base_out)
                runs.totals["prompt_tokens"] = eff_prompt
            if pp.get("cap"):
                cap_limit = min(cap_limit, base_out + int(pp["cap"]))
                eff_cap_seen = True
            self._set_resume_effective(eff_prompt, cap_limit if eff_cap_seen else None)
            stamp_eff()

        def stamp_eff() -> None:
            if runs.has_result():
                last = runs.state.last
                if eff_cap_seen:
                    last["effective_cap"] = cap_limit
                if eff_prompt is not None:
                    last["effective_prompt"] = eff_prompt

        holding, born = False, self.gen
        # A failed start can replace the queues without advancing gen. Pin the child when we claim
        # the slot, including a solo reservation that can turn into a batch slot.
        run = None
        slot, slot_gen, reserved, reserved_gen = None, None, None, None
        solo_slot, run0, admit0, run_size, ctl_epoch = None, 0, 0, 0, 0
        phase = "none"            # solo -> admit -> slot; "none" once the engine is done with it
        ticket, place = None, None

        def owns(index, generation):    # caller holds slot_cv through the slot update
            return (index is not None and self._run is run and self.gen == generation
                    and not getattr(self, "starting", False))

        returns = background is not None and background.share is not None      # it gives its slot up with its text kept, and comes back
        limited = returns and not background.alone and self.info.get("aside") == 1       # the engine holds it to the limit of all that share (Background.limit)

        def hold_again():           # newer requests may have pushed the held prompt out while this one waited
            nonlocal handle
            old_held = dict(held)
            handle, _, generation = self._hold_prompt(ids, embeddings, **self._mark_arg(sampling), expected_gen=held["gen"])
            held.update(handle=handle, gen=generation)
            self._free_prompt(old_held)

        def seated() -> None:       # slot_cv held; from here on the owner's request may ask for the slot
            if returns:
                background.in_slot = True

        def gave_up() -> bool:
            """It had a slot, without decoding in it, and a request needs that one: it is free, and this answer asks for another."""
            nonlocal slot, slot_gen, yielded_read, rides, place
            if not returns or not background.leaving or slot is None or cancel.is_set() or background.cancel.is_set():
                return False
            with self.slot_cv:
                if owns(slot, slot_gen):
                    self.slot_busy[slot] = False
                slot, slot_gen, yielded_read, rides, self._yielded = None, None, None, None, None
                background.in_slot = background.leaving = False
                seats.room_leave(place)
                place = seats.arrive(own=True)
                self.slot_cv.notify_all()
            return True

        def restarted():
            nonlocal slot, slot_gen, reserved, reserved_gen, ticket, meet, epoch, turns, phase
            with self.slot_cv:
                for owned, generation in ((slot, slot_gen), (reserved, reserved_gen)):
                    if owns(owned, generation):
                        self.slot_busy[owned] = False
                slot, slot_gen, reserved, reserved_gen = None, None, None, None
                if ticket is not None:
                    seats.leave(ticket)
                    ticket = None
                if place is not None:
                    seats.room_leave(place)
                meet, epoch, turns, phase = [], [], set(), "none"
                self._yielded = None
                self.slot_cv.notify_all()

        affinity = (sampling or {}).get(AFFINITY_KEY)   # a decision's (adapter mask, system text), else None
        aff = {"affinity": affinity} if affinity is not None else {}   # pick_slot takes it by name, only a decision has one
        seats = self.own_line if affinity is not None and self.system_slot() is not None else self.admission     # a decision does not wait behind the chats
        who = {**(sampling or {}), ADAPTER_KEY: adapter}
        by = {"background": background} if background is not None else {}

        def take_control(after_epoch=None, **how):
            covered = max(meets(), default=0)       # what the slots said last, else the engine's answer to LEFT, when it comes
            ok = yield from self._take_prefix_control(cancel, max(1, size() - covered), covered == 0, held, ids, embeddings, who,
                                                      session, pin_session, after_epoch=after_epoch,
                                                      on_restart=restarted, **by, **how)
            if ok and returns and background.apart:
                hold_again()
            return ok

        ok = yield from take_control()
        if not ok:
            return
        holding, born = True, self.gen                  # born: engine generation holding the control lines
        stop_sent = False
        place = seats.arrive(own=background is not None)     # this request's place in the line for KV room
        solo_again = 0
        whole, passed, passing = 0, 0, 0   # tokens this request had to read, of the reads that passed it, of the one passing now
        # _start clears batch while loading. Keep the request's counters through a restart or a
        # close on another thread, without looking them up again on the thread doing the cleanup.
        last0 = self.last
        state = self
        if self.batch:
            state = self._tl.stats = BatchStats(last0, getattr(self._tl, "request_passes", None))
        runs = BatchRuns(last0, state)
        rode, rides = False, None      # its one turn as a rider (_may_ride) is used; `reads_done` when it began to wait as one
        self.read_ms = 0.0             # the prompt-read time of every run this request makes
        self.read_tokens = None        # ... and the prompt tokens read across every run
        self.net_read = None           # ... and the time and tokens of the runs that report a net read
        try:
            attach()
            ready = self.before_read(size() - max(meets(), default=0)) if self.before_read is not None else None
            if ready is not None:           # the card that is lent comes back first; other requests go on meanwhile
                self._release_control()
                holding = False
                while not cancel.is_set() and not ready():
                    yield None
                    time.sleep(0.05)
            while True:   # loops when a request alone in a slot returns to solo
                if not holding:
                    ok = yield from take_control()
                    if not ok:
                        return
                    holding, born = True, self.gen
                    attach()
                solo_slot = None
                with self.slot_cv:
                    # With slot 0 as the solo session, a solo run on another slot's state is only possible when the
                    # engine runs it there (solo_any_slot); else every conversation stays in its own slot (a solo run
                    # would copy its conversation into slot 0 over the one that slot holds) and a lone request is a
                    # batch of one.
                    any_slot = bool(self.info.get("solo_any_slot"))
                    # a continuous engine runs every request in a slot (a lone one's window is the solo window)
                    alone = not any(self.slot_busy) and self.waiting == 0 and getattr(self, "prefix_waiting", 0) == 0 \
                        and getattr(self, "prompt_waiting", 0) == 0 \
                        and (any_slot or not self.info.get("slot0_solo")) \
                        and not self.info.get("continuous")
                    if alone and left > 1 and any_slot:
                        solo_meets = meets()
                        solo_slot = self.pick_slot(solo_meets, size(), session, pin_session, turns,
                                                   self.slot_hint(stamps), **aff)
                        if solo_slot is None:
                            alone = False
                        else:
                            self.note_slot_choice(solo_slot, solo_meets, size(), session, turns)
                            self.slot_busy[solo_slot] = True
                            self.claim_slot(solo_slot, session, affinity)
                            reserved, reserved_gen, run = solo_slot, self.gen, self._run
                if alone and left > 1:
                    if solo_slot is not None:
                        head = f"SGENI {solo_slot} {left}{gen_keys()} {embeddings}" if embeddings else \
                            f"SGEN {solo_slot} {left}{gen_keys()}"
                    else:
                        head = f"GENI {left}{gen_keys()} {embeddings}" if embeddings else f"GEN {left}{gen_keys()}"
                    self._start_read()
                    resume_synced = False
                    self._send(f"{head} {ref()}")
                    self._note_dispatch("SGEN" if solo_slot is not None else "GEN", solo_slot)
                    if stamps is not None:                  # a solo run reads the prompt at once
                        stamps.setdefault("admitted", time.time())
                    run0, run_size, yield_sent, reading = len(out), size(), False, to_read()
                    whole = max(whole, reading)
                    if solo_slot is not None:
                        self._hold(solo_slot, 0)                # the run overwrites what the slot held
                    phase = "solo"
                    self._ctl_mode, self._ctl_result, self._yielded = "solo", None, None
                    self._ctl_erred = False
                    def others():       # a request waiting moves this one into a slot, if one can ever hold it
                        with self.slot_cv:
                            return (self.waiting > 0 or getattr(self, "prefix_waiting", 0) > 0
                                    or getattr(self, "prompt_waiting", 0) > 0)
                    for x in self._control(cancel, token, stop_when=others, stop_soon=stop_soon,
                                           prompt_len=size()):
                        if pending:
                            sync_resume(run0)
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if x is None:                       # heartbeat
                            if (not yield_sent and not out and can_yield() and
                                    (passing := self._shorter_waiting(self._unread(reading), pass_room(), 2 if solo_slot is None else 1))):
                                if solo_slot is None:
                                    with self.slot_cv:      # slot the partial read will wait in
                                        yield_meets = meets()
                                        reserved = self.pick_slot(yield_meets, size(), session, pin_session, turns, **aff)
                                        if reserved is not None:
                                            self.note_slot_choice(reserved, yield_meets, size(), session, turns)
                                            self.slot_busy[reserved] = True
                                            self.claim_slot(reserved, session, affinity)
                                            reserved_gen, run = self.gen, self._run
                                if reserved is not None:    # (a solo run in a slot parks its read in that slot)
                                    self._send(f"BYIELD {reserved}")
                                    yield_sent = True
                            yield None
                    phase = "none"                          # DONE was read
                    if self._yielded is None:
                        sync_resume(run0)
                    self._note_first_reused(runs.first, runs.last0, runs.totals, base=runs.state.last)
                    while pending:
                        t = pending.pop(0)
                        out.append(t)
                        yield t
                    if self._yielded is not None and reserved is not None and self._yielded[0] == reserved:
                        slot, slot_gen, reserved, reserved_gen = reserved, reserved_gen, None, None
                    elif reserved is not None:              # did not give way: release the slot
                        with self.slot_cv:
                            if owns(reserved, reserved_gen):
                                self._solo_kept(solo_slot, run_size, out[run0:], cancelled=cancel.is_set())
                                if solo_slot is not None:
                                    note(solo_slot)
                                    self.stamp_slot(stamps, solo_slot)
                                self.slot_busy[reserved] = False
                                self.slot_cv.notify_all()
                        reserved, reserved_gen = None, None
                    if slot is None:
                        finish = runs.state.last.get("finish") if runs.has_result() else None
                        left = cap_limit - len(out)
                        soft = stop_soon is not None and stop_soon.is_set()
                        if cancel.is_set() or soft or left <= 0 or finish in ("stop", "length", "error") or (out and out[-1] in self.eos_ids()):
                            return
                        self._carry_run(runs.carry, runs.first, runs.last0, False, totals=runs.totals, state=runs.state)
                        extra = list(out)                   # continues in a batch slot
                ticket = None
                yielded_read = None
                quiet = time.monotonic()
                try:
                    while True:
                        fresh, aside_yet = slot is None, False
                        if slot is None:
                            # prefer the slot holding this prompt's start, else the longest unused
                            refresh = False
                            with self.slot_cv:
                                while True:
                                    if cancel.is_set():
                                        return
                                    if held["gen"] != self.gen or getattr(self, "starting", False):
                                        if ticket is not None:
                                            seats.leave(ticket)
                                            ticket = None
                                        seats.room_leave(place)
                                        refresh = True
                                        self.slot_cv.notify_all()
                                        break
                                    if returns and (background.waits() or limited and background.rests or background.hub.lately()
                                                    and sum(not self.slot_busy[b] for b in self.slots_for(None)) < 2):
                                        # a request waits, or the next one of an agent is about to come for the only free slot, or the limit lets it read no prompt yet
                                        if ticket is not None:
                                            seats.leave(ticket)
                                            ticket = None
                                        seats.room_leave(place)
                                        if holding:
                                            self.admitting = max(0, getattr(self, "admitting", 0) - 1)
                                            self.ctl.release()
                                            holding = False
                                        self.slot_cv.notify_all()
                                        self.slot_cv.wait(timeout=0.25)
                                        if background.cancel.is_set():
                                            return
                                        if time.monotonic() - quiet >= 10.0:
                                            aside_yet = True
                                            break
                                        continue
                                    if any(not self.slot_busy[b] and self.slot_held[b] > 0
                                           and (b >= len(epoch) or epoch[b] != self.slot_epoch[b])
                                           for b in self.slot_order):
                                        refresh = True
                                        break
                                    # a request not yet entitled to ask for room holds no place in the slot line
                                    if seats.room_may_ask(place, self.slot_ends, not any(self.slot_busy)):
                                        if ticket is None:
                                            ticket = seats.join(session if pin_session else None, behind_read, own=background is not None)
                                    elif ticket is not None:
                                        seats.leave(ticket)
                                        ticket = None
                                    cur_meets = meets()
                                    slot = self.pick_slot(cur_meets, size(), session, pin_session, turns,
                                                          self.slot_hint(stamps), **aff)
                                    if ticket is not None and slot is not None:
                                        busy_sessions = {self.slot_owner[b] for b in self.slot_order
                                                         if self.slot_busy[b] and b in self.slot_owner}
                                        if seats.room or seats.may_go(ticket, busy_sessions):
                                            self.note_slot_choice(slot, cur_meets, size(), session, turns)
                                            self.slot_busy[slot] = True
                                            slot_gen, run = self.gen, self._run
                                            seated()
                                            seats.leave(ticket)
                                            ticket = None
                                            self.slot_cv.notify_all()
                                            break
                                    slot = None
                                    if background is None and all(self.slot_busy[b] for b in self.slots_for(affinity)):
                                        self._drop_background()
                                    if holding:
                                        # never wait for a slot holding the control lines: a read that gave way
                                        # waits in its slot for them, and only its end frees that slot
                                        self.admitting = max(0, getattr(self, "admitting", 0) - 1)
                                        self.ctl.release()
                                        holding = False
                                        self.slot_cv.notify_all()
                                    self.slot_cv.wait(timeout=0.25 if seats.room else 10.0)
                            if aside_yet:                       # a word for whoever reads along
                                quiet = time.monotonic()
                                yield None
                                continue
                            if refresh:
                                if holding and (held["gen"] != self.gen or getattr(self, "starting", False)):
                                    self._release_control()
                                    holding = False
                                if not holding:
                                    ok = yield from take_control()
                                    if not ok:
                                        return
                                    holding, born = True, self.gen
                                attach()
                                continue
                        if not holding:                         # waited for the slot: take the control lines again
                            ok = yield from take_control()
                            if not ok:
                                if gave_up():
                                    continue
                                return
                            holding, born = True, self.gen
                            attach(match=slot_gen != born)
                            if slot_gen != born:                # engine restarted while waiting: re-pick on new gen
                                slot, slot_gen = None, None
                                self._yielded = None
                                continue
                        if self._yielded is not None:           # gave way: waiting requests go first
                            aside = self._yielded[2]             # too long for company: those that wait for it are read first
                            with self.slot_cv:
                                yielded, self._yielded = self._yielded, None
                                if not owns(slot, slot_gen):
                                    raise EngineDied("the engine restarted during the request")
                                self._hold(slot, yielded[1])
                                note(slot)
                            # The next RESUME includes tokens this request already read before giving way.
                            pp = self.prompt_progress()
                            reached = max(yielded[1], pp.get("read", 0))
                            # PP/PL and DONE prompt_ms share a clock, rounded to different precisions.
                            elapsed = max(runs.state.read_ms, pp.get("ms", 0))
                            yielded_read = (runs.first[0] if runs.first else pp.get("cache", 0), reached, elapsed)
                            if rides is None and not aside:
                                passed += max(passing, self.PASS_MIN)
                            self._release_control()
                            holding = False
                            with self.slot_cv:
                                ctl_epoch = self.ctl_epoch
                                if aside:
                                    rides = self.reads_done
                            if background is not None and not (yield from self._stand_still(background, cancel)):
                                if gave_up():
                                    continue
                                return
                            ok = yield from take_control(**({"after_epoch": ctl_epoch} if rides is None else {"rider": rides, "aside": aside}))
                            rides = None
                            if not ok:
                                if gave_up():
                                    continue
                                return
                            holding, born = True, self.gen
                            attach(match=slot_gen != born)
                            if slot_gen != born:                # engine restarted while waiting: re-pick on new gen
                                slot, slot_gen = None, None
                                continue
                        slot_ctx = min(int((self.info or {}).get("slot_context") or 0) or self.max_context, self.context_for(rope))
                        room = slot_ctx - size() - SLOT_MARGIN
                        left = cap_limit - len(out)
                        if left < 1 or room < 1:
                            if out or left < 1:
                                return
                            raise room_error(size(), slot_ctx)
                        left = min(left, room)                  # the slot's room
                        while not self.slot_q[slot].empty():
                            self.slot_q[slot].get_nowait()
                        self._reset_read()
                        resume_synced = False
                        admit0 = len(out)
                        may_ride = not rode and not embeddings and not out and background is None and not loop
                        with self.slot_cv:
                            if may_ride:
                                self._await_company(slot, to_read())
                            if cancel.is_set():
                                return
                            ask_ends = self.slot_ends
                            # BDONE or head cancellation may have changed priority while we took control.
                            idle = not any(b != slot and busy for b, busy in enumerate(self.slot_busy))
                            # Or another of those that share has read its prompt meanwhile, which is to be paid for first.
                            if not seats.room_may_ask(place, ask_ends, idle) or limited and fresh and background.rests:
                                self.slot_busy[slot] = False
                                if returns:
                                    background.in_slot = background.leaving = False
                                slot, slot_gen = None, None
                                self.slot_cv.notify_all()
                                continue
                            backfill = " backfill=1" if seats.room_is_backfill(place) else ""
                            # A peer handing its prompt to the engine has not joined _take_control yet.
                            # Include it in the first admission without delaying a lone request.
                            incoming = (not out and self.info.get("continuous") and self.batch > 1
                                        and self.prompt_lock.locked() and sum(self.slot_busy) == 1)
                            more = " more=1" if self.waiting > 0 or incoming else ""
                            if may_ride and not backfill and self._may_ride(slot, to_read()):
                                rode, rides = True, self.reads_done
                            ride = " ride=1" if rides is not None else ""
                            head = (f"BGENI {slot} {left}{gen_keys()}{more}{backfill} {embeddings}" if embeddings
                                    else f"BGEN {slot} {left}{gen_keys()}{more}{backfill}{ride}")
                            self.slot_thread[slot] = threading.get_ident()
                            self._start_read(yielded_read if not out else None)
                            self._send(f"{head} {ref()}")
                            self._note_dispatch("BGEN", slot)
                        # admitted from here, unless the KV pool sends it back to wait (below)
                        stamped = stamps is not None and "admitted" not in stamps
                        if stamped:
                            stamps["admitted"] = time.time()
                        reading = to_read()
                        whole = max(whole, reading)
                        phase = "admit"
                        self._ctl_mode, self._ctl_result, self._yielded = "batch", None, None
                        self._ctl_erred = False
                        asked, stopped, waits_since = False, False, None

                        def ask_yield():    # a shorter request waits: the read gives way at its next chunk boundary
                            nonlocal asked, passing
                            # A resumed request can have displayed more than the current engine has read.
                            progress = self.progress
                            if progress:
                                self._prefix_read(held, progress[0])
                            if (not asked and can_yield() and (background is not None and background.waits() or not self._ends_soon(reading) and
                                    (passing := self._shorter_waiting(self._unread(reading), pass_room())))):
                                asked = True
                                self._send(f"BYIELD {slot}")

                        def look():         # on this thread only: a STOP after the read would be the next request's
                            """The engine gives way between two chunks, and a prompt of up to two is read in one go, for 10 s and more: then the read of a call of
                            the server's own is stopped, which takes one layer. The slot keeps the last checkpoint; the rest is read again."""
                            nonlocal stopped, waits_since
                            ask_yield()
                            if background is None or not background.waits():
                                waits_since = None
                                return
                            now = time.monotonic()
                            waits_since = waits_since or now
                            if not stopped and (background.cancel.is_set() or now - waits_since >= self.YIELD_WAIT_S):
                                stopped = True
                                self._send("STOP")
                        read_before = self.read_ms
                        if background is not None:
                            background.turn = ask_yield
                        for x in self._control(cancel, token, idle=look, prompt_len=size()):
                            if pending:
                                sync_resume(admit0)
                            while pending:
                                t = pending.pop(0)
                                out.append(t)
                                yield t
                            if x is None:
                                look()
                                yield None
                        if limited:
                            background.hub.read(self.read_ms - read_before)
                        if stopped and self._yielded is None and not cancel.is_set() and self._ctl_result and self._ctl_result[0] == "badm" and not self._ctl_result[1] \
                                and len(out) == admit0 and (getattr(self, "_last_done", None) or "").split()[5:6] == ["cancel"]:
                            # stopped for the owner: the slot is free, and the prompt is asked for again after it
                            self._reset_read()
                            phase = "none"
                            if stamped:
                                stamps.pop("admitted", None)
                            background.turn = lambda: None
                            background.in_slot = background.leaving = False
                            self._hold(slot, 0, cancelled=True)
                            with self.slot_cv:
                                self.slot_busy[slot] = False
                                self.slot_cv.notify_all()
                            slot, slot_gen = None, None
                            self._release_control()
                            holding = False
                            if not (yield from self._stand_still(background, cancel)):
                                return
                            ok = yield from take_control()
                            if not ok:
                                return
                            holding, born = True, self.gen
                            if held["gen"] == self.gen:
                                hold_again()
                            attach()
                            continue
                        if self._ctl_result and self._ctl_result[0] == "wait":
                            self._prefix_release(held)
                            # no KV room for it now: the slot goes back and the request asks again once a slot ends
                            self._reset_read()
                            phase = "none"
                            if stamped:                         # it waits again: not admitted yet
                                stamps.pop("admitted", None)
                            with self.slot_cv:
                                if not owns(slot, slot_gen):
                                    raise EngineDied("the engine restarted during the request")
                                if background is None:
                                    self._drop_background()     # what it holds may be the room
                                seats.room_refused(place, ask_ends)
                                self.slot_busy[slot] = False
                                if returns:
                                    background.in_slot = background.leaving = False
                                self.slot_cv.notify_all()
                            slot, slot_gen = None, None
                            self._release_control()
                            holding = False
                            beat = time.monotonic()
                            while not cancel.is_set():
                                with self.slot_cv:
                                    if seats.room_may_ask(place, self.slot_ends, not any(self.slot_busy)):
                                        break
                                    self.slot_cv.wait(timeout=0.25)
                                if time.monotonic() - beat >= 10.0:
                                    beat = time.monotonic()
                                    yield None
                            if cancel.is_set():
                                return
                            if held["gen"] == self.gen:
                                # the engine holds a bounded number of prompts and newer requests' may have pushed this
                                # one out while it waited: it is held again before the request asks again, and before
                                # the old handle goes, so a read of it that gave way waits for the new one
                                hold_again()
                            continue
                        if background is not None:
                            background.in_slot = True
                        with self.slot_cv:
                            self.claim_slot(slot, session, affinity)
                            self._hold(slot, 0)                 # accepted: the slot no longer holds the old conversation
                        cont = bool(self._ctl_result and self._ctl_result[1])
                        yielded_here = (not cont and self._yielded is not None and self._yielded[0] == slot
                                        and not cancel.is_set())
                        if not yielded_here:
                            sync_resume(admit0)
                            rides = None                    # (the engine read it at once)
                            with self.slot_cv:
                                self.reads_done += 1
                                self.slot_cv.notify_all()
                        self._note_first_reused(runs.first, runs.last0, runs.totals, base=runs.state.last)
                        phase = "slot" if cont else "none"
                        # Count this admission's T before another request takes the control channel.
                        received = len(out) - admit0 + len(pending)
                        while pending:
                            t = pending.pop(0)
                            out.append(t)
                            yield t
                        if yielded_here:
                            continue                            # gave way: retry after the shorter request
                        if not cont and self._yielded is not None and self._yielded[0] == slot:
                            self._yielded = None                # gave way, then cancelled: not the next admission's
                        break
                finally:
                    with self.slot_cv:
                        if ticket is not None:
                            seats.leave(ticket)
                        seats.room_leave(place)
                        self.slot_cv.notify_all()
                self._release_control()
                holding = False
                if not cont:
                    return
                going_solo = False
                slot_lp: list = []                       # BP lines waiting for their BT line
                # Slot numbers are reused after a restart. Keep the queue and every BSTOP on the same child.
                if not owns(slot, slot_gen):
                    raise EngineDied("the engine restarted during the request")
                target = run.proc, run.wlock
                clock = ProgressDeadline(self.silence_s)
                q = run.slot_q[slot]
                pump = ProgressPump(q, clock, lambda: run.batch_progress)
                beat = time.monotonic()
                still = False

                def turn():         # from the owner's thread, before its request goes to the engine, and from this one
                    nonlocal still, going_solo
                    with self.slot_cv:
                        if background.alone:            # not held: standing still would count as its time of writing
                            if background.turn is turn and background.leaving and not stop_sent and not going_solo:
                                going_solo = True
                                self._send(f"BSTOP {slot}", target=target)
                        elif background.turn is turn and not stop_sent and not background.cancel.is_set() and background.waits() != still:
                            still = not still
                            background.held = slot if still else None
                            self._send(f"{'BHOLD' if still else 'BGO'} {slot}", target=target)
                    q.put(_WAKE)
                if background is not None:
                    background.turn, background.held = turn, None
                    background.clean = background.alone and not background.leaving and not background.waits()
                if returns:         # its text comes: it now stands still by hand, or for every request when it does not share
                    background.needed, background.apart = (lambda: False), False
                while True:
                    if background is not None:
                        if background.cancel.is_set() and not stop_sent:
                            cancel.set()
                            self._send(f"BSTOP {slot}", target=target)     # at once: the owner may wait for the slot
                            stop_sent = True
                        elif background.alone:
                            if not background.leaving and background.waits():
                                background.give_up()
                        elif background.waits() != still:
                            turn()
                        if background.leaving and not stop_sent and not going_solo:
                            if background.alone:
                                turn()
                            else:
                                self._send(f"BSTOP {slot}", target=target)     # what it wrote stays; it goes on in another slot, as below
                                going_solo = True
                        if still:
                            clock.advance()                 # its silence is no fault of the engine
                    if not stop_sent and not going_solo and stop_soon is not None and stop_soon.is_set():
                        self._send(f"BSTOP {slot}", target=target)             # the windows under way still come, then BDONE
                        stop_sent = True
                    try:
                        line = pump.next()
                    except DeadlinePassed:
                        raise self._batch_timeout(target[0], f"the engine stopped answering batch slot {slot}")
                    if self._run is not run:
                        raise EngineDied("the engine restarted during the request")
                    if line is _NO_LINE or line is _WAKE:             # no line within the wait: heartbeat/cancel only
                        if cancel.is_set() and not stop_sent:
                            self._send(f"BSTOP {slot}", target=target)
                            stop_sent = True
                        if time.monotonic() - beat >= 10.0:
                            beat = time.monotonic()
                            yield None
                        continue
                    beat = time.monotonic()
                    pump.note_line()
                    if line is None:
                        raise self._died()
                    if line.startswith("BP "):                  # a kept pick's logprobs, ahead of its BT line
                        slot_lp.append(logprob_line(line.split()[2:]))
                        continue
                    if line.startswith("BT "):
                        self._prefix_ready(held)
                        f = line.split()
                        tokens = f[2:]
                        received += len(tokens)   # the consumer can close partway through this window
                        clock.window(len(tokens))           # a window with tokens: genuine progress
                        self._count_window(len(tokens))
                        lps, slot_lp[:] = list(slot_lp), []
                        tok_ids = [int(x) for x in tokens]
                        burst_state = self._burst_state()
                        n_tok = len(tok_ids)
                        try:
                            for k, t in enumerate(tok_ids):   # a window's tokens for this slot, in order
                                t = logprob_token(t, lps[k] if k < len(lps) else None)
                                out.append(t)
                                if cancel.is_set():
                                    if not stop_sent:
                                        self._send(f"BSTOP {slot}", target=target)
                                        stop_sent = True
                                    continue
                                burst_state.more = (k + 1 < n_tok)
                                yield t
                                if self._run is not run:      # a client may pause partway through a window
                                    raise EngineDied("the engine restarted during the request")
                        finally:
                            burst_state.more = False
                        if not going_solo and not stop_sent and not cancel.is_set() and \
                                self._may_go_solo(cap_limit - len(out), solo_again, embeddings):
                            self._send(f"BSTOP {slot}", target=target)         # alone now: continue solo
                            going_solo = True
                    elif line.startswith("BDONE "):
                        if background is not None:
                            with self.slot_cv:              # the slot may be another request's from here on
                                background.turn = lambda: None
                                if returns:
                                    background.in_slot = background.leaving = False
                        f = line.split()
                        with self.slot_cv:
                            if not owns(slot, slot_gen):
                                raise EngineDied("the engine restarted during the request")
                            phase = "none"
                            self._note_bdone(slot, f)
                            self._bdone_last(f)
                            if background is not None:
                                background.wrote(self.last)
                            self._check_bdone(slot, f, received, cancel.is_set(), stop_sent or going_solo)
                            # the slot holds the prompt and every token fed (all but the last)
                            self._hold(slot, size() + received - 1 if received else 0, cancelled=cancel.is_set())
                            note(slot)
                            self.stamp_slot(stamps, slot)       # this request's next pass looks for its conversation here
                        again = (going_solo and f[3] == "cancel" and not cancel.is_set() and len(out) < cap_limit
                                 and not (out and out[-1] in self.eos_ids())
                                 and not (stop_soon is not None and stop_soon.is_set()))
                        if again:
                            self._carry_run(runs.carry, runs.first, runs.last0, False, totals=runs.totals, state=runs.state)
                            # continue on the solo path
                            with self.slot_cv:
                                if owns(slot, slot_gen):
                                    self.slot_used[slot] = time.time()
                                    self.slot_busy[slot] = False
                                    self.slot_cv.notify_all()
                            slot, slot_gen = None, None
                            extra, left = list(out), cap_limit - len(out)
                            solo_again += 1
                            if returns:
                                background.held, background.needed, background.apart = None, self._asked_for, True
                                place = seats.arrive(own=True)
                                keys = self.sampling_keys(goes_on(sampling or {}, out)) + profile_words(ucen, lora, lweights, packs, loop, rope)
                            break
                        return
        except EngineDied:
            if phase == "slot":                   # the admission DONE predates every BT window
                phase = "none"
                if runs.has_result():
                    runs.state.last = self._slot_result(runs.state.last, received, "error")
            raise
        finally:
            drain = None
            delivered = len(out) - run0 if phase == "solo" else len(out) - admit0 if phase == "admit" else 0
            if background is not None:
                with self.slot_cv:
                    background.turn = lambda: None
            try:
                # A closed stream can leave _control suspended. Clear before giving up control,
                # never from a decoding slot while another request could be reading.
                if phase in ("solo", "admit"):
                    self._end_read()
                # consumer left early or errored: keep engine and server in step
                try:
                    if phase in ("solo", "admit") and (self.gen != born or not self.alive()):
                        phase = "none"                      # engine gone: nothing to drain
                    if phase in ("solo", "admit") and self._ctl_erred:
                        phase = "none"                      # it ended on the engine's ERR: no DONE to wait for
                    drained = phase in ("solo", "admit")    # this run's DONE is read below
                    admit_line = None
                    if phase == "solo":
                        self._send("STOP")
                        self._drain_control("DONE", born=born, state=runs.state)
                    elif phase == "admit":
                        self._send("STOP")
                        admit_line = self._drain_control(("BADM", "BWAIT"), born=born, state=runs.state)
                        if admit_line and admit_line.startswith("BADM ") and admit_line.split()[2:3] in (["1"], ["2"]):
                            sync_resume(admit0)
                            # The control drain can consume the admission token before BADM.
                            received = int(admit_line.split()[2] == "1")
                            phase = "slot"
                    if drained and phase != "slot":
                        waited = bool(admit_line and admit_line.startswith("BWAIT")) or bool(
                            self._ctl_result and self._ctl_result[0] == "wait"
                        )
                        if not waited and self._yielded is None:
                            sync_resume(run0 if phase == "solo" else admit0)
                except EngineDied:
                    pass
            finally:
                if holding:
                    self._release_control()
                    holding = False
                with self.slot_cv:
                    if owns(reserved, reserved_gen):
                        if reserved == solo_slot:
                            self._solo_kept(solo_slot, run_size, out[run0:], cancelled=cancel.is_set())
                        self.slot_busy[reserved] = False
                        self.slot_cv.notify_all()
                    if owns(slot, slot_gen):
                        self.slot_used[slot] = time.time()
                        if phase == "slot":
                            self._hold(slot, 0)
                            drain = SlotDrain(slot, run, slot_gen, size(), received)
                        else:
                            self.slot_busy[slot] = False
                            self.slot_cv.notify_all()
                    elif phase == "slot" and runs.has_result():
                        # A restart while suspended at yield leaves only the old child's admission and BT windows.
                        runs.state.last = self._slot_result(runs.state.last, received, "cancel")
            # A restarted child cannot send DONE for a continuation. Count the tokens
            # already delivered only if the last record still belongs to the previous pass.
            if delivered and runs.state.last is runs.totals["carried_last"]:
                runs.totals["generated"] += delivered
                runs.state.last["finish"] = "cancel" if cancel.is_set() else "error"
            # Wait outside slot_cv. The reader needs it to deliver BDONE.
            self._finish_batch(runs, drain, cancel, stamp_eff, background)

    def _finish_batch(self, runs: BatchRuns, drain: SlotDrain | None, cancel, stamp_eff, background=None) -> None:
        """Settle the request once. A late BDONE owns only the final log, never the caller's next request."""
        if drain is not None:
            self._note_first_reused(runs.first, runs.last0, runs.totals, base=runs.state.last)

            def incomplete(count, deferred):
                if not runs.has_result():
                    return None
                runs.state.last = self._slot_result(runs.state.last, count, "cancel")
                if deferred:
                    stamp_eff()
                    return self._defer_batch_log(runs)

            fields = self._release_slot_when_done(
                drain.slot, drain.prompt_size, wait_s=self.BDONE_WAIT_S, cancel=cancel,
                born=drain.generation, received=drain.received, owner=drain.owner, on_incomplete=incomplete,
            )
            if fields is not None:
                runs.state.last = self._bdone_last(fields, base=runs.state.last)
                if background is not None:
                    background.wrote(runs.state.last)
        if not runs.totals.get("echoed") and runs.has_result():
            self._carry_run(runs.carry, runs.first, runs.last0, True, totals=runs.totals, state=runs.state)
            stamp_eff()

    def _defer_batch_log(self, runs: BatchRuns):
        """Snapshot the admission before adding earlier runs to the caller's known counts."""
        admission = dict(runs.state.last)
        read_ms, net_read, read_tokens = runs.state.read_ms, runs.state.net_read, runs.state.read_tokens
        passes = getattr(runs.state, "request_passes", None)
        prior_passes = list(passes or ())
        if passes is not None:
            passes.clear()
        self._merge_final(runs.state.last, runs.first, runs.totals, read_ms, net_read)
        runs.totals["echoed"] = True

        def finish(fields, drained):
            last = self._bdone_last(fields, base=admission) if fields else dict(admission, generated=drained)
            self._merge_final(last, runs.first, runs.totals, read_ms, net_read)
            self._carry_drafts(runs.carry, True, base=last)
            self._echo_request(last, prompt_read=read_tokens, prior_passes=prior_passes)

        return finish

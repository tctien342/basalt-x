"""A knowledge pack's job on the card that the awake engine lends (serve/train/loan.py): what a chat does in both modes, the
way back, and its faults. The trainer is train/fake_run.py in its own process; the engine's `PEER` line is a stand-in. No GPU."""
import threading
import time
import unittest
from unittest import mock

from serve.engine.errors import EngineDied
from serve.tests.test_train import Base, until
from serve.train import loan, runner, settings, store


class Lends:
    """What an engine with a second card answers to `PEER`; the refill takes `refill_s`, `held` refuses the way back."""
    refill_s = 0.1
    held = None
    lent = False
    landing = None

    def peer(self, word="", timeout=60.0):
        self.said.append(word)
        if self.asleep or not self.alive():
            raise ValueError("the model is asleep: wake it first")
        if word == "LEND":
            self.lent, self.landing = True, None
        elif word == "HOME" and self.lent and self.landing is None:
            if self.held:
                raise ValueError(self.held)
            self.trainer_was_alive = self.trainer_on_card()
            self.landing = time.monotonic() + self.refill_s
        elif self.landing is not None and time.monotonic() >= self.landing:
            self.lent, self.landing = False, None
        return {"state": "home" if not self.lent else "lent" if self.landing is None else "returning", "card": "GPU-1234",
                "vram_free_mib": "15440"}


class Loan(Base):
    fake = {"step_s": 0.05, "pause_s": 0.3}

    def setUp(self):
        super().setUp()
        self.runner = self.center.runner
        self.envs = []
        real = runner.lifeline.popen

        def popen(*args, env=None, **more):
            self.envs.append(env)
            return real(*args, env=env, **more)
        for patch in (mock.patch.object(runner.lifeline, "popen", popen), mock.patch.object(runner, "MOVE_S", 0.02),
                      mock.patch.object(runner, "available_ram_mib", lambda: 60_000)):
            patch.start()
            self.addCleanup(patch.stop)
        engine, self.slow = self.engine, 0.0
        engine.__class__ = type("Lending", (Lends, engine.__class__), {})
        engine.said, engine.trainer_was_alive, engine.trainer_on_card = [], None, self.runner._alive
        engine.info = {"peer_lend": 1}
        reply = engine.reply.generate

        def generate(*args, **kwargs):
            end = time.monotonic() + self.slow
            while time.monotonic() < end:
                yield None
                time.sleep(0.02)
            yield from reply(*args, **kwargs)
        engine.reply.generate = generate
        self.window(resume_after_s=0.6, idle_min=5, night_cards="one")

    def window(self, **new):
        """The settings as the page changes them, without the page's limits."""
        self.center.store.set_meta("queue", {**self.center.store.queue_settings(), **new})
        self.runner.kick.set()

    def pack(self, start=True, **config):
        data = {"source": "knowledge", "of": "k", "of_version": 1, "train": 2, "eval": 0, "names": 2, "languages": ["vi"]}
        ident = self.center.store.create("Facts", "two facts", data, {"targets": ["ple_rows"], "batch_tokens": 2048, "max_steps": 50, **config})["id"]
        self.center.store.update(ident, state="ready")
        if start:
            self.center.act(ident, "start")
            self.wait_step(ident, 2)
        return ident

    def home(self, seconds=10.0):
        until(lambda: not self.runner.loan.out, "the card at home", seconds)

    def bg_chat(self):
        out = []
        thread = threading.Thread(target=lambda: out.append(self.chat()[0]))
        thread.start()
        self.addCleanup(thread.join, 20)
        return out

    def shown(self):
        return self.center.overview()["runner"]


class OnRequest(Loan):
    def test_pause_answers_at_once_takes_the_card_back_and_goes_on_by_itself(self):
        ident = self.pack()
        self.assertEqual((self.engine.sleeps, self.engine.said[0], self.envs[0]["CUDA_VISIBLE_DEVICES"]), (0, "LEND", "GPU-1234"))
        self.assertEqual((self.shown()["card"], self.shown()["waits"], self.shown()["job"]), ("lent", None, ident))
        began = time.monotonic()
        self.assertEqual(self.chat()[0], 200)
        self.assertLess(time.monotonic() - began, 0.3)              # not even the trainer's save is waited for
        self.home()
        self.assertFalse(self.engine.trainer_was_alive)
        job, shown = self.get(ident), self.shown()
        self.assertEqual((job["state"], job["hold"]), ("paused", "chat"))
        self.assertEqual((shown["card"], shown["waits"], shown["job"], shown["state"]), ("engine", "chat", ident, "waiting"))
        step = self.runner.state_of(ident)["step"]
        self.wait_state(ident, "running")
        self.assertGreater(time.monotonic() - began, 0.6)           # resume_after_s, not idle_min
        self.wait_step(ident, step + 1)
        self.assertEqual((self.engine.sleeps, self.shown()["card"]), (0, "lent"))

    def test_keep_answers_beside_the_running_job(self):
        self.window(on_request="keep")
        ident = self.pack()
        pid, self.slow = self.runner.proc.pid, 0.5
        step = self.runner.state_of(ident)["step"]
        self.assertEqual(self.chat()[0], 200)
        self.assertGreater(self.runner.state_of(ident)["step"], step + 2)
        self.assertEqual((self.get(ident)["state"], self.runner.proc.pid, "HOME" in self.engine.said), ("running", pid, False))

    def test_keep_goes_on_beside_a_long_prompt(self):
        self.window(on_request="keep")
        ident = self.pack()
        pid, step = self.runner.proc.pid, self.runner.state_of(ident)["step"]
        with mock.patch.object(self.runner, "in_flight", return_value=1):
            self.runner.arrived("a chat")
            self.assertIsNone(self.runner.before_read(10 * runner.LONG_PROMPT))
            self.wait_step(ident, step + 3)
        self.assertEqual((self.get(ident)["state"], self.runner.proc.pid, "HOME" in self.engine.said), ("running", pid, False))

    def test_a_second_request_takes_the_card_back_in_both_modes(self):
        for mode in ("pause", "keep"):
            with self.subTest(mode):
                self.window(on_request=mode, resume_after_s=0.6)
                self.runner.last_user = self.runner.crowded = 0
                ident = self.pack()
                with mock.patch.object(self.runner, "in_flight", return_value=2):
                    self.home()
                    self.assertEqual((self.get(ident)["hold"], self.runner._alive()), ("chat", False))
                    time.sleep(0.8)
                    self.assertFalse(self.runner.loan.out)                  # as long as two run it stays away
                self.wait_state(ident, "running")
                self.center.act(ident, "stop")
                self.wait_state(ident, "stopped")
                self.home()

    def test_at_night_it_has_both_cards_while_nobody_asks(self):
        open_ = mock.patch.object(self.runner, "window_open", return_value=False).start()
        self.addCleanup(mock.patch.stopall)
        self.window(on_request="keep", night_cards="both", idle_min=0.02)
        ident = self.pack()
        self.assertEqual((self.envs[-1].get("CUDA_VISIBLE_DEVICES"), self.engine.sleeps), ("GPU-1234", 0))
        step = self.runner.state_of(ident)["step"]
        open_.return_value = True                                           # the night begins
        until(lambda: self.engine.asleep and self.get(ident)["state"] == "running" and len(self.envs) == 2, "both cards")
        self.assertNotEqual((self.envs[-1] or {}).get("CUDA_VISIBLE_DEVICES"), "GPU-1234")
        self.assertEqual((self.shown()["card"], self.runner.loan.out), (None, False))
        self.wait_step(ident, step + 2)
        self.window(idle_min=5)
        self.assertEqual(self.chat()[0], 200)                               # a request: back to the lent card, and there for idle_min
        until(lambda: self.runner.loan.out and self.get(ident)["state"] == "running", "the lent card")
        self.assertEqual(self.envs[-1]["CUDA_VISIBLE_DEVICES"], "GPU-1234")
        self.window(idle_min=0.02)
        until(lambda: self.engine.asleep and self.get(ident)["state"] == "running", "both cards again")
        open_.return_value = False                                          # the morning: the engine wakes by itself
        until(lambda: self.runner.loan.out and self.get(ident)["state"] == "running", "the lent card in the morning")
        self.assertIsNot(self.engine.asleep, True)
        runs = len(self.envs)
        time.sleep(1.5)
        self.assertEqual(len(self.envs), runs)                              # and it stays there

    def test_keep_to_pause_during_an_answer_pauses_at_once(self):
        self.window(on_request="keep")
        ident = self.pack()
        self.slow = 3.0
        answer = self.bg_chat()
        until(self.runner.in_flight, "the request to run")
        time.sleep(0.2)
        self.assertEqual(self.get(ident)["state"], "running")
        self.center.queue({"window": {"on_request": "pause"}})
        self.home(2.0)
        self.assertEqual((answer, self.get(ident)["hold"]), ([], "chat"))    # the answer still runs

    def test_pause_to_keep_during_a_pause_still_waits(self):
        self.window(resume_after_s=1.2)
        ident = self.pack()
        began = time.monotonic()
        self.chat()
        self.home()
        self.center.queue({"window": {"on_request": "keep"}})
        self.wait_state(ident, "running")
        self.assertGreater(time.monotonic() - began, 1.2)

    def test_a_picture_waits_for_both_cards_with_keep_too(self):
        self.window(on_request="keep")
        self.pack()
        self.runner.whole_engine()
        self.assertFalse(self.runner.loan.out)

    def test_a_long_prompt_and_a_picture_wait_for_both_cards(self):
        self.window(resume_after_s=30)
        ident = self.pack()
        self.runner.arrived("a chat")                                       # as every request does first
        self.assertIsNone(self.runner.before_read(runner.LONG_PROMPT - 1))
        ready = self.runner.before_read(runner.LONG_PROMPT)
        self.assertFalse(ready())
        until(ready, "both cards")
        self.assertEqual((self.shown()["card"], self.get(ident)["hold"]), ("engine", "chat"))
        self.assertIsNone(self.runner.before_read(runner.LONG_PROMPT))       # at home: nothing to wait for
        self.runner.last_user = self.runner.crowded = 0
        self.wait_state(ident, "running")                                   # and the wish is forgotten
        self.wait_step(ident, self.runner.state_of(ident).get("step", 0) + 2)
        self.runner.whole_engine()
        self.assertFalse(self.runner.loan.out)

    def test_a_request_during_the_trainers_load_ends_it_at_once(self):
        self.fake = {"load_s": 30, "deaf": True}
        ident = self.pack(start=False)
        self.center.act(ident, "start")
        until(lambda: self.runner.state_of(ident).get("phase") == "loading", "the load")
        self.assertEqual(self.chat()[0], 200)
        self.home(3.0)
        self.assertEqual((self.get(ident)["state"], self.get(ident)["hold"]), ("paused", "chat"))


class Slots(Loan):
    """One slot at work: the job goes on beside it. More: it leaves the card. The server's own calls count as any, and go before it."""

    def own_call(self):
        """A background call that has a slot of the engine."""
        call = self.runner.call(threading.Event(), "Notes")
        call.__enter__().svc = self.svc
        self.addCleanup(call.__exit__, None, None, None)

    def test_keep_comes_back_between_the_requests_of_one_chat(self):
        self.window(on_request="keep")
        ident = self.pack()
        with mock.patch.object(self.runner, "in_flight", return_value=2):
            self.home()
        with mock.patch.object(self.runner, "in_flight", return_value=1):       # one of the two goes on, for longer than the hold
            until(lambda: self.get(ident)["why"] == runner.GAP, "the wait for a gap")
            self.assertEqual((self.shown()["waits"], self.engine.lent), ("chat", False))
            self.runner.arrived("a chat")
        until(lambda: self.runner.loan.out, "the lent card", 0.5)
        self.wait_state(ident, "running")
        self.assertLess(time.time() - self.runner.last_user, 1.0)               # not after a time without requests

    def test_one_background_call_runs_beside_the_job_and_two_do_not(self):
        ident = self.pack()
        self.own_call()
        with mock.patch.object(self.runner, "in_flight", return_value=1) as n:
            self.wait_step(ident, self.runner.state_of(ident)["step"] + 4)
            self.assertEqual((self.get(ident)["state"], self.engine.said.count("HOME")), ("running", 0))
            self.own_call()
            n.return_value = 2
            self.home()
        self.wait_state(ident, "running")

    def test_a_background_call_that_stands_still_is_no_second_slot(self):
        self.window(on_request="keep")
        ident = self.pack()
        self.own_call()
        self.runner.background.begin(self.svc)                                   # the owner's request: the call is held
        self.addCleanup(self.runner.background.end)
        with mock.patch.object(self.runner, "in_flight", return_value=2):
            self.assertEqual(self.runner.at_work(), 1)
            self.wait_step(ident, self.runner.state_of(ident)["step"] + 4)
        self.assertEqual((self.get(ident)["state"], self.engine.said.count("HOME")), ("running", 0))

    def test_the_servers_own_work_goes_before_a_pack_and_after_an_adapter(self):
        ident = self.pack()
        self.assertIsNone(self.runner.training_first(True))
        self.assertIsNone(self.runner.training_first(False))
        with self.center.background(threading.Event(), "script", "data are prepared") as why:
            self.assertIsNone(why)
        self.center.act(ident, "pause")
        self.home()
        self.center.act(ident, "resume")
        until(lambda: self.get(ident)["why"] == "data are prepared", "the wait for it")
        self.runner.guests.pop("script")
        self.wait_state(ident, "running")
        self.center.act(ident, "stop")
        self.wait_state(ident, "stopped")
        lora = self.job(max_steps=40)
        self.center.act(lora, "start")
        self.wait_step(lora)
        self.assertIn("goes first" if self.get(lora)["state"] == "queued" else "is at work", self.runner.training_first(True))

    def test_the_dream_has_the_engine_at_night_and_the_job_one_card_beside_it(self):
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(self.runner, "window_open", return_value=True).start()
        due = mock.patch.object(self.runner, "_dream_due", return_value=False).start()
        self.window(night_cards="both", idle_min=0)
        ident = self.pack()
        self.assertEqual((self.engine.asleep, self.runner.loan.out), (True, False))
        due.return_value = True
        until(lambda: self.runner.loan.out and self.get(ident)["state"] == "running", "the lent card beside the dream")
        self.assertIsNot(self.engine.asleep, True)
        due.return_value, runs = False, len(self.envs)
        self.svc.dream = mock.Mock(active=True)                                  # it began
        self.addCleanup(setattr, self.svc, "dream", None)
        time.sleep(0.5)
        self.assertEqual((len(self.envs), self.get(ident)["state"]), (runs, "running"))
        self.svc.dream.active = False
        until(lambda: self.engine.asleep and self.get(ident)["state"] == "running", "both cards again")

    def test_the_engine_keeps_its_ram_for_a_pack_when_there_is_enough(self):
        self.window(night_cards="both", idle_min=0)
        ram = mock.patch.object(runner, "available_ram_mib", return_value=runner.LIGHT_MIB).start()
        self.addCleanup(mock.patch.stopall)
        with mock.patch.object(self.runner, "window_open", return_value=True):
            for free, refused, deep in ((runner.LIGHT_MIB, None, [False]), (runner.LIGHT_MIB - 1, None, [True]), (runner.LIGHT_MIB, "no ram", [False, True])):
                ram.return_value, said, real = free, [], self.svc.sleep

                def sleep(fits=None, deep=False, **more):
                    said.append(deep)
                    return refused if refused and not deep else real(fits=fits, deep=deep, **more)
                with self.subTest(free=free, refused=refused), mock.patch.object(self.svc, "sleep", side_effect=sleep):
                    ident = self.pack()
                    self.assertEqual((said, self.engine.asleep), (deep, True))
                    self.center.act(ident, "stop")
                    self.wait_state(ident, "stopped", "failed", "done")
                    until(lambda: not self.engine.asleep, "the wake")


class Races(Loan):
    def slow_word(self, word, seconds, meanwhile):
        """The engine takes `seconds` for `word`, and `meanwhile` happens in it (once)."""
        real, left = self.engine.peer, [meanwhile]

        def peer(said="", timeout=60.0):
            if said == word and left:
                thread = threading.Thread(target=left.pop())
                thread.start()
                time.sleep(seconds)
                self.addCleanup(thread.join, 20)
            return real(said, timeout)
        self.engine.peer = peer

    def test_a_request_while_the_card_is_lent_out_turns_the_move_back(self):
        got = []
        self.slow_word("LEND", 0.3, lambda: got.append(self.chat()[0]))
        ident = self.pack(start=False)
        self.center.act(ident, "start")
        until(lambda: got, "the answer")
        self.home()
        self.assertEqual((got, self.envs), ([200], []))                          # no trainer was started for it
        self.wait_state(ident, "running")

    def test_with_keep_one_request_does_not_turn_it_back_but_a_picture_does(self):
        self.window(on_request="keep")
        self.slow_word("LEND", 0.3, lambda: self.runner.arrived("a chat"))
        ident = self.pack()
        self.assertEqual((len(self.envs), self.engine.said), (1, ["LEND"]))
        self.center.act(ident, "pause")
        self.home()
        waited = []

        def picture():
            until(lambda: self.runner.loan.out, "the card to be out")
            began = time.monotonic()
            self.runner.whole_engine()
            waited.append(time.monotonic() - began)
        real = self.runner._borrow

        def borrow():                                                            # between the engine's word and the trainer's start
            why = real()
            time.sleep(0.2)
            return why
        with mock.patch.object(self.runner, "_borrow", side_effect=borrow):
            thread = threading.Thread(target=picture)
            thread.start()
            self.center.act(ident, "resume")
            thread.join(20)
        self.assertLess(waited[0], 3.0)                                          # its wish was not forgotten
        self.wait_state(ident, "running")

    def test_a_second_request_during_the_way_back_and_a_job_that_waits_for_it(self):
        self.engine.refill_s = 0.8
        ident = self.pack()
        self.assertEqual(self.chat()[0], 200)
        until(lambda: self.shown()["card"] == "returning", "the way back")
        self.runner.last_user = self.runner.crowded = 0                          # its time is over before the card is home
        self.assertEqual(self.chat()[0], 200)
        self.home()
        self.assertEqual(self.engine.said.count("LEND"), 1)
        self.wait_state(ident, "running")
        self.assertEqual(self.engine.said.count("LEND"), 2)

    def test_stop_while_it_moves(self):
        self.engine.refill_s = 0.5
        ident = self.pack()
        self.runner.arrived("a chat")
        until(lambda: self.get(ident)["state"] == "pausing", "the pause")
        self.center.act(ident, "stop")
        self.wait_state(ident, "stopped", "done")
        self.home()
        time.sleep(1.0)
        self.assertEqual((self.get(ident)["state"] in ("stopped", "done"), self.runner._alive(), len(self.envs)), (True, False, 1))

    def test_an_engine_that_ends_during_the_way_back_and_one_asleep(self):
        self.engine.refill_s = 30
        ident = self.pack()
        self.chat()
        until(lambda: self.shown()["card"] == "returning", "the way back")
        with mock.patch.object(self.engine, "peer", side_effect=EngineDied("the engine ended")):
            self.home()
        self.engine.lent, self.engine.landing, self.engine.refill_s = False, None, 0.1       # its next start has both cards
        self.wait_state(ident, "running")
        self.addCleanup(mock.patch.stopall)
        mock.patch.object(self.runner, "window_open", return_value=True).start()
        self.window(night_cards="both", idle_min=0)
        until(lambda: self.engine.asleep and self.get(ident)["state"] == "running", "both cards")
        self.window(idle_min=5)
        up, starts = [False], []

        def restart(tries=3):
            starts.append((self.runner._alive(), self.runner.loan.out))
            up[0] = True
        self.engine.asleep = False                                               # its process ended in its sleep
        with mock.patch.object(self.engine, "alive", side_effect=lambda: up[0]), mock.patch.object(self.engine, "restart", side_effect=restart, create=True):
            self.assertEqual(self.chat()[0], 200)
        self.assertEqual((starts, self.get(ident)["hold"]), ([(False, False)], "chat"))


class WayBack(Loan):
    def test_a_hanging_trainer_is_killed_and_answers_go_on(self):
        self.fake, self.runner.kill_s = {"step_s": 0.3, "deaf": True}, 1.0
        ident = self.pack()
        began = time.monotonic()
        self.assertEqual(self.chat()[0], 200)
        self.assertLess(time.monotonic() - began, 0.5)
        self.home()
        self.assertGreater(time.monotonic() - began, 0.9)
        self.assertEqual((self.get(ident)["state"], self.engine.trainer_was_alive), ("paused", False))

    def test_a_card_that_is_not_free_yet_is_asked_for_again(self):
        self.pack()
        self.engine.held = "the driver has no VRAM for another expert-cache segment"
        self.chat()
        until(lambda: self.engine.said.count("HOME") > 2, "the tries")
        self.assertEqual((self.shown()["card"], self.chat()[0]), ("lent", 200))
        self.engine.held = None
        self.home()

    def test_a_card_that_never_comes_back_is_told_and_the_engine_starts_again_when_idle(self):
        self.window(resume_after_s=30)
        self.pack()
        self.engine.held = "the driver has no VRAM for another expert-cache segment"
        notes, loads = [], []

        def load():
            if self.runner.svc.request_ctx.__dict__.get("session") == runner.SESSION:
                loads.append(self.engine.unloaded)
        with mock.patch.object(loan, "HOME_S", 0.3), mock.patch.object(self.engine, "alive", side_effect=lambda: not self.engine.unloaded), \
                mock.patch.object(self.svc, "load", side_effect=load), mock.patch.object(self.runner, "kill_s", 0.3):
            self.runner.asked = True
            self.runner.last_user = time.time() + 1.0
            until(lambda: self.runner.trouble, "the trouble")
            notes.append(self.request("GET", "/health")[1].get("note"))
            until(lambda: loads, "the new start")
        self.assertIn("no VRAM", notes[0])
        self.assertEqual((loads, self.runner.loan.out, self.runner.trouble), ([True], False, None))

    def test_an_engine_that_ended_while_its_card_is_lent_gets_both_before_it_starts(self):
        self.pack()
        up, starts = [False], []

        def restart(tries=3):
            starts.append((self.runner._alive(), self.runner.loan.out))
            up[0] = True
        with mock.patch.object(self.engine, "alive", side_effect=lambda: up[0]), mock.patch.object(self.engine, "restart", side_effect=restart, create=True):
            self.assertEqual(self.chat()[0], 200)
        self.assertEqual(starts, [(False, False)])

    def test_sleep_and_unload_from_outside_take_the_card_back_first(self):
        self.window(resume_after_s=30)
        ident = self.pack()
        seen = []
        self.engine.on_sleep = lambda: seen.append((self.runner._alive(), self.engine.lent))
        self.assertEqual(self.svc.sleep(external=True), "asleep")
        self.assertEqual((seen, self.get(ident)["hold"]), ([(False, False)], "engine"))

    def test_the_owners_pause_and_the_end_of_the_night_give_the_card_back(self):
        ident = self.pack()
        self.center.act(ident, "pause")
        self.home()
        self.assertEqual((self.get(ident)["state"], self.get(ident)["hold"]), ("paused", "user"))
        with mock.patch.object(self.runner, "window_open", return_value=True):
            self.window(idle_min=0)
            self.center.act(ident, "queue")
            self.wait_state(ident, "running")
            self.wait_step(ident, 3)
            self.runner.window_open.return_value = False        # not the real clock: this test runs by night too
            self.home()
            self.assertEqual((self.get(ident)["hold"], self.shown()["waits"], self.shown()["job"]), ("window", "night", ident))

    def test_a_finished_job_gives_the_card_back(self):
        ident = self.pack(max_steps=3)
        self.home()
        self.wait_state(ident, "failed", "done")

    def test_out_of_card_memory_goes_on_with_more_room(self):
        self.fake = {"oom_below": 6000, "save_at": 1, "step_s": 0.05}
        ident = self.pack()
        until(lambda: self.get(ident)["run"].get("oom") == 1 and self.runner.state_of(ident).get("step", 0) >= 3, "the second try")
        self.assertEqual((self.engine.sleeps, self.shown()["card"]), (0, "lent"))


class Start(Loan):
    def test_a_sleeping_engine_wakes_first(self):
        self.svc.sleep(deep=True)
        self.assertIsNone(self.shown()["card"])
        self.pack()
        self.assertEqual((self.engine.wakes, self.engine.sleeps, self.engine.said[0]), (1, 1, "LEND"))

    def test_an_engine_that_refuses_or_too_little_ram_leaves_the_job_waiting(self):
        with mock.patch.object(runner, "available_ram_mib", lambda: 9000):
            ident = self.pack(start=False)
            self.center.act(ident, "start")
            until(lambda: "9000 MiB of RAM" in self.get(ident)["why"], "the reason")
        with mock.patch.object(self.engine, "peer", side_effect=ValueError("not while a request runs")):
            until(lambda: "not while a request runs" in self.get(ident)["why"], "the engine's reason")
            self.assertFalse(self.runner.loan.out)
        self.wait_state(ident, "running")

    def test_an_engine_that_lends_nothing_and_an_adapter_job_go_the_old_way(self):
        ident = self.job(max_steps=40)
        self.center.act(ident, "start")
        self.wait_step(ident)
        self.assertEqual((self.engine.sleeps, self.engine.said, self.shown()["card"]), (1, [], None))
        self.assertNotEqual(self.envs[0].get("CUDA_VISIBLE_DEVICES"), "GPU-1234")
        self.center.act(ident, "stop")
        self.wait_state(ident, "stopped", "done", "evaluating")
        until(lambda: not self.engine.asleep, "the wake")
        self.engine.info = {}
        self.runner.last_user = 0
        self.pack()
        self.assertEqual((self.engine.sleeps, self.engine.said), (2, []))

    def test_the_settings_are_described_checked_and_kept_beside_the_window(self):
        told = self.request("GET", "/v1/train/defaults")[1]["server_settings"]
        self.assertEqual([(s["key"], s["default"]) for s in told], [("on_request", "pause"), ("resume_after_s", 60), ("night_cards", "both"), ("prepare", "idle")])
        self.assertEqual({s["key"] for s in told}, set(store.DEFAULT_QUEUE) - {"start", "end", "tz", "enabled", "idle_min"})
        self.assertEqual(tuple(c["value"] for c in settings.SERVER_SETTINGS[0]["choices"]), store.ON_REQUEST)
        self.assertEqual(tuple(c["value"] for c in settings.SERVER_SETTINGS[3]["choices"]), store.PREPARE)
        for bad in ({"on_request": "stop"}, {"on_request": ["keep"]}, {"resume_after_s": 9}, {"resume_after_s": 3601}, {"resume_after_s": 12.5}, {"prepare": True}, {"night_cards": "two"}):
            status, body = self.request("POST", "/v1/train/queue", {"window": bad})
            self.assertEqual((status, list(body["errors"])), (400, list(bad)), body)
        status, body = self.request("POST", "/v1/train/queue", {"window": {"on_request": "keep", "resume_after_s": 120}})
        self.assertEqual((status, body["window"]["on_request"], body["window"]["resume_after_s"]), (200, "keep", 120))


del Base, Loan


if __name__ == "__main__":
    unittest.main()

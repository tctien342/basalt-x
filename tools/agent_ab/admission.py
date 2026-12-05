"""Bounded waves of chat turns; never refill a partially occupied wave."""
from concurrent.futures import Future, ThreadPoolExecutor
from queue import Empty, Queue
import sys
import threading
import time


class IdleWindowExpired(RuntimeError):
    pass


def idle(get):
    try:
        status = get("/v1/status")
        slots = get("/slots")
        return (status["loaded"] is True and status["activity"]["in_flight"] == 0
                and bool(slots) and all(s["is_processing"] is False for s in slots))
    except (KeyError, TypeError, ValueError, OSError):
        return False  # fail closed on unavailable telemetry


class Admission:
    """Model jobs queue turns here; one driver verifies idle before admitting a wave."""

    def __init__(self, width, send, get=None):
        self.width, self.send, self.get = width, send, get
        self.queue = Queue()
        self.thread = threading.Thread(target=self._run)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.queue.put(None)
        self.thread.join()

    def request(self, body):
        result = Future()
        self.queue.put((body, result))
        return result.result()

    def _wait_for_idle(self):
        if self.get is None or idle(self.get):
            return 0.0
        print("Foreign traffic or unavailable telemetry: pausing", file=sys.stderr, flush=True)
        start = time.monotonic()
        while time.monotonic() - start < 600:
            time.sleep(5)
            if idle(self.get):
                waited = time.monotonic() - start
                print(f"Idle again after {waited:.1f}s", file=sys.stderr, flush=True)
                return waited
        raise IdleWindowExpired("no verified idle window for 10 minutes")

    def _run(self):
        stop = None
        with ThreadPoolExecutor(self.width) as pool:
            while (first := self.queue.get()) is not None:
                wave = [first]
                deadline = time.monotonic() + 0.20
                while len(wave) < self.width:
                    try:
                        wave.append(self.queue.get(timeout=max(0, deadline - time.monotonic())))
                    except Empty:
                        break
                try:
                    if stop:
                        raise stop
                    paused = self._wait_for_idle()
                except IdleWindowExpired as exc:
                    stop = exc
                    for _, result in wave:
                        result.set_exception(exc)
                    continue
                launched = [(pool.submit(self.send, body), result) for body, result in wave]
                for sent, result in launched:
                    try:
                        result.set_result((sent.result(), paused))
                    except Exception as exc:
                        result.set_exception(exc)

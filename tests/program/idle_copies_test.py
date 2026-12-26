"""idle_copies_test.py ENGINE: what GET /metrics says of the experts' 2-bit copies while no request runs.

ENGINE (idle_copies_engine.cpp) is the serve loop around real copies of a synthetic model; the bridge's own ProcessEngine and Service read it. Its
idle loop waits 20 s to lend a slot, so figures that only move with the next command or after that wait miss the 6 s given here."""
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from serve.engine.process import ProcessEngine  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.service import Service  # noqa: E402
from serve.util.text import ByteTokenizer  # noqa: E402

COPY = 172800                       # bytes a copy of the synthetic model (q2_toy_model.hpp)


def main(binary: str) -> int:
    engine = ProcessEngine(binary, [])
    failed = 0
    try:
        service = Service(engine, ByteTokenizer(), ChatTemplate.from_file(ROOT / "serve/chat_template.jinja"))

        def settles(what: str, places: int, held: int, seen_least: int) -> None:
            """The frame comes to rest at `places`, all page-locked and nothing being read, and shows steps on the way."""
            nonlocal failed
            seen, end, c = [], time.time() + 6, None
            while time.time() < end:
                c = service.metrics()["expert_copies"]
                if c and c not in seen:
                    seen.append(c)
                if c and c["room"] == c["target"] == c["linked"] == places and c["held"] == held and c["loading"] == 0:
                    break
                time.sleep(0.02)
            else:
                failed += 1
                print(f"FAIL {what}: not told within 6 s, still {c}")
                return
            ok = len(seen) >= seen_least
            failed += not ok
            print(f"{'ok  ' if ok else 'FAIL'} {what}: {len(seen)} frames in {time.time() - end + 6:.1f} s, page-locked {[s['linked'] for s in seen]}, the last {c}")

        def size(places: int) -> None:
            answer = engine.set_command(f"SET q2-cache-gib {(places + 0.5) * COPY / 2**30:.9f}")
            assert answer.startswith("OK"), answer

        assert list(engine.generate([1, 2, 3], 1, {}, threading.Event())) == [65]
        settles("after a request: the reads that were out, then page-locking", 512, 512, 3)
        size(128)
        settles("less RAM on the idle engine", 128, 128, 1)
        size(1024)
        settles("more RAM on the idle engine", 1024, 128, 3)
        size(0)
        settles("none", 0, 0, 1)
    finally:
        engine.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))

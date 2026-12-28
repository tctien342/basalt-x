import json
import math
import tempfile
import unittest
from pathlib import Path

from serve.device_guard import DeviceGuard, guard_path_of


class Engine:
    def __init__(self):
        self.rest, self.lines, self.old = {}, [], False

    def set_command(self, line):
        if self.old:
            raise ValueError("no such setting")
        _, key, value = line.split()
        self.rest[key] = int(value)
        self.lines.append(line)


def readings(ram=60, share=0.0, gpu=60, cpu=50, ssd=45):
    return {"gpus": [{"index": 0, "temp": gpu, "throttle": ""}], "thermals": {
        "ram": [{"cpu": 0, "channel": 0, "temp": 50, "throttled": 0.0, "low": 75, "limit": 80},
                {"cpu": 1, "channel": 1, "temp": ram, "throttled": share, "low": 75, "limit": 80}],
        "cpu": [{"cpu": 0, "temp": cpu, "limit": 92, "throttled": 0.0}], "ssd": [{"temp": ssd, "limit": 85}]}}


STATIC = {"gpus": [{"index": 0, "temp_limit": 87}]}


class Guard(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = str(Path(self.dir.name) / "a.guard.json")
        self.engine, self.at = Engine(), 0.0
        self.guard = DeviceGuard(self.path, lambda: [self.engine])

    def go(self, seconds, **kw):
        for _ in range(seconds):
            self.at += 1
            self.guard.note(readings(**kw), STATIC, self.at)
            if self.guard.sender:
                self.guard.sender.join()

    def row(self, key):
        return next(d for d in self.guard.view() if d["id"] == key)

    def test_auto_takes_the_limit_of_each_device(self):
        self.go(1)
        self.assertEqual({d["id"]: d["hold"] for d in self.guard.view()}, {"gpu0": 83, "cpu0": 88, "ram0": 79, "ram1": 79, "ssd0": 79})
        self.assertEqual(self.engine.lines, [])                 # cool: the engine is left alone

    def test_ram_learns_where_it_throttles_and_keeps_it(self):
        self.go(3, ram=76)
        self.go(3, ram=77, share=0.05)
        self.assertEqual((self.row("ram1")["learnt"], self.row("ram1")["hold"]), (77, 76))
        self.go(40, ram=74, share=0.04)                         # still throttling as it cools: not a new beginning
        self.assertEqual(self.row("ram1")["learnt"], 77)
        self.assertEqual(DeviceGuard(self.path).learnt, {"ram1": 77})
        self.go(1, ram=74), self.go(2, ram=70, share=0.05)      # never below the controller's lower mark
        self.assertEqual(self.row("ram1")["learnt"], 76)

    def test_a_learnt_heat_that_was_too_high_comes_down(self):
        self.go(3, ram=76), self.go(1, ram=78, share=0.2)
        self.assertEqual(self.row("ram1")["learnt"], 78)
        self.go(19, ram=77, share=0.2)                          # held where it was told to be, and still standing still
        self.assertEqual(self.row("ram1")["learnt"], 78)
        self.go(1, ram=77, share=0.2)
        self.assertEqual((self.row("ram1")["learnt"], self.row("ram1")["hold"]), (77, 76))

    def test_a_start_in_the_middle_of_throttling_learns_nothing(self):
        self.go(5, ram=79, share=0.2)
        self.assertEqual(self.guard.learnt, {})

    def test_it_settles_just_below_the_alarm(self):
        """A module that goes to 45 + 36 degrees at full work, with two minutes to follow, in whole degrees like the sensor."""
        self.guard.learnt["ram1"] = 77
        temp, seen, rests = 60.0, [], []
        for _ in range(3600):
            busy = 1 / (1 + self.engine.rest.get("cpu-rest", 0) / 100)
            temp += (45 + 36 * busy - temp) / 120
            self.go(1, ram=math.floor(temp + 0.5))
            seen.append(temp), rests.append(self.engine.rest.get("cpu-rest", 0))
        self.assertLess(max(seen), 78.0)
        self.assertLess(max(seen[1200:]), 77.0)
        self.assertGreater(min(seen[1200:]), 74.5)              # as close as it may, not colder than needed
        self.assertLess(max(rests[1800:]) - min(rests[1800:]), 14)
        self.go(400, ram=60)
        self.assertEqual(self.engine.rest["cpu-rest"], 0)       # free again

    def test_each_device_has_its_own_lever(self):
        self.go(10, gpu=88)
        self.assertGreater(self.engine.rest["card-rest"], 0)
        self.assertNotIn("cpu-rest", self.engine.rest)
        self.go(10, gpu=60, ssd=84)
        self.assertGreater(self.engine.rest["ssd-rest"], 0)

    def test_own_off_and_wrong_choices(self):
        self.go(1)
        self.assertEqual(self.guard.post({"ram1": {"mode": "own", "hold": 65}})[0], 200)
        self.go(10, ram=70)
        self.assertGreater(self.engine.rest["cpu-rest"], 0)
        self.guard.post({"ram1": {"mode": "off"}})
        self.go(6, ram=90)
        self.assertEqual((self.engine.rest["cpu-rest"], self.row("ram1")["hold"]), (0, None))
        for bad in ({"ram9": {"mode": "off"}}, {"ram1": {"mode": "own"}}, {"ram1": {"mode": "own", "hold": 20}}, {"ram1": {"mode": "x"}}, {"ram1": 3}):
            self.assertEqual(self.guard.post(bad)[0], 400, bad)
        self.assertEqual(json.loads(Path(self.path).read_text())["devices"], {"ram1": {"mode": "off"}})
        self.guard.post({"ram1": {"mode": "auto"}})
        self.assertEqual(self.row("ram1")["hold"], 79)

    def test_a_lost_reading_sets_the_engine_free(self):
        self.go(10, ram=85)
        self.assertGreater(self.engine.rest["cpu-rest"], 0)
        self.at += 1
        self.guard.note({"gpus": [], "thermals": None}, STATIC, self.at)
        self.guard.sender.join()
        self.assertEqual(self.engine.rest["cpu-rest"], 0)

    def test_a_new_engine_is_told_again_and_an_old_one_not_each_second(self):
        self.guard.post({}), self.go(1)
        self.guard.post({"ram1": {"mode": "own", "hold": 60}})
        self.go(120, ram=60)
        self.engine.rest.clear(), self.engine.lines.clear()
        self.guard.slow["ram1"] = 20.0
        self.go(130, ram=60)
        self.assertEqual(self.engine.rest["cpu-rest"], 20)
        self.assertLessEqual(len(self.engine.lines), 4)
        self.engine.old = True
        self.go(5, ram=61)
        self.assertIn("no such setting", self.guard.get()[1]["refused"])

    def test_path(self):
        self.assertEqual(guard_path_of("/a/serve.settings.json"), "/a/serve.guard.json")
        self.assertIsNone(guard_path_of(None))


if __name__ == "__main__":
    unittest.main()

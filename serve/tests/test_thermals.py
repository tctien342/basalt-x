"""Temperatures and throttling read from a made-up /sys."""
import tempfile
import unittest
from pathlib import Path

from serve.util.thermals import WINDOW, Thermals, _Share


def tree(root, files):
    for name, value in files.items():
        p = Path(root, name)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(value) if isinstance(value, bytes) else p.write_text(value + "\n")


def channel(device, temp):
    return {"device": device, "vendor": "0x8086", "config": bytes(0x114) + bytes([75, 80]) + bytes(0x150 - 0x116) + bytes([temp, 0, 0, 0])}


class ThermalsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.sys = self.dir.name

    def test_a_machine_that_tells_nothing(self):
        self.assertEqual(Thermals(self.sys).read(1.0), {"ram": [], "cpu": [], "ssd": [], "ram_errors": None})

    def test_everything_it_can_read(self):
        files = {f"bus/pci/devices/0000:{bus}:{at}/{k}": v for bus, base in (("7f", 50), ("ff", 74)) for n, (at, dev) in
                 enumerate((("14.0", "0x6fb0"), ("14.1", "0x6fb1"))) for k, v in channel(dev, base + n).items()}
        files |= {f"bus/pci/devices/0000:00:01.0/{k}": v for k, v in channel("0x1234", 99).items()}      # another device
        files |= {"devices/system/cpu/cpu0/topology/physical_package_id": "0", "devices/system/cpu/cpu0/thermal_throttle/package_throttle_total_time_ms": "0",
                  "devices/system/cpu/cpu9/topology/physical_package_id": "1", "devices/system/cpu/cpu9/thermal_throttle/package_throttle_total_time_ms": "500",
                  "class/hwmon/hwmon0/name": "coretemp", "class/hwmon/hwmon0/temp1_label": "Package id 1", "class/hwmon/hwmon0/temp1_input": "56000", "class/hwmon/hwmon0/temp1_max": "92000",
                  "class/hwmon/hwmon1/name": "nvme", "class/hwmon/hwmon1/temp1_input": "53850", "class/hwmon/hwmon1/temp1_max": "84850",
                  "devices/system/edac/mc/mc0/ce_count": "1", "devices/system/edac/mc/mc1/ce_count": "2"}
        tree(self.sys, files)
        t = Thermals(self.sys)
        r = t.read(10.0)
        # without the counters of the controllers only the share is missing
        self.assertEqual(r["ram"], [{"cpu": c, "channel": n, "temp": v, "throttled": None, "low": 75, "limit": 80} for c, n, v in ((0, 0, 50), (0, 1, 51), (1, 0, 74), (1, 1, 75))])
        self.assertEqual(r["cpu"], [{"cpu": 0, "temp": None, "limit": None, "throttled": 0.0}, {"cpu": 1, "temp": 56, "limit": 92, "throttled": 0.0}])
        self.assertEqual((r["ssd"], r["ram_errors"]), ([{"temp": 54, "limit": 85}], 3))
        tree(self.sys, {"devices/system/cpu/cpu9/thermal_throttle/package_throttle_total_time_ms": "1000"})
        self.assertEqual([c["throttled"] for c in t.read(12.0)["cpu"]], [0.0, 0.25])

    def test_a_share_is_of_the_last_samples_only(self):
        s = _Share()
        s.add(0, 0)
        self.assertEqual(s.add(50, 100), 0.5)
        for n in range(WINDOW + 1):
            last = s.add(50, 200 + 100 * n)
        self.assertEqual(last, 0.0)
        self.assertEqual(s.add(0, 0), 0.0)              # the counter began anew
        self.assertEqual(s.add(10, 100), 0.1)


if __name__ == "__main__":
    unittest.main()

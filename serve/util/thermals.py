"""What runs hot or is slowed by it, beside the cards: the RAM by channel, the processors and the SSDs. For GET /metrics `hardware.thermals`.

A processor is slowed by its own protection, which Linux counts in milliseconds. The memory controllers of Xeon E5/E7 v3 and v4 tell
the temperature of a module (DIMMTEMPSTAT_0, PCI configuration 0x150) and count the clocks a channel stands still (uncore event 0x86,
POWER_CRITICAL_THROTTLE_CYCLES). Other machines have no `ram`. Only reads; what cannot be read is left out.
"""
from __future__ import annotations

import collections
import ctypes
import os
import struct
from glob import glob

WINDOW = 30                                             # samples (seconds) a share of throttled time is taken over
CHANNELS = {"0x2fb0", "0x2fb1", "0x2fd0", "0x2fd1", "0x6fb0", "0x6fb1", "0x6fd0", "0x6fd1"}    # one device a channel, v3 and v4
DIMM_TEMP, DIMM_MARKS, CLOCKS, STOPPED = 0x150, 0x114, 0x00, 0x86
_PERF_EVENT_OPEN = 298                                  # x86-64, the only machines with these controllers


def _text(path):
    try:
        with open(path, encoding="ascii", errors="replace") as fp:
            return fp.read().strip()
    except OSError:
        return None


def _number(path):
    v = _text(path)
    return int(v) if v and v.lstrip("-").isdigit() else None


class _Share:
    """The part of the last WINDOW samples a counter ran for, from its running total and that of the time."""

    def __init__(self):
        self.seen = collections.deque(maxlen=WINDOW + 1)

    def add(self, part, whole):
        if self.seen and (part < self.seen[-1][0] or whole < self.seen[-1][1]):
            self.seen.clear()                           # the counter began anew
        self.seen.append((part, whole))
        part, whole = part - self.seen[0][0], whole - self.seen[0][1]
        return round(min(1.0, part / whole), 4) if whole > 0 else 0.0


class _Channel:
    def __init__(self, cpu, channel, config, counters):
        self.cpu, self.channel, self.config, self.counters, self.share = cpu, channel, config, counters, _Share()

    def read(self):
        out = {"cpu": self.cpu, "channel": self.channel, "temp": None, "throttled": None, "low": None, "limit": None}
        try:
            with open(self.config, "rb", 0) as fp:
                fp.seek(DIMM_TEMP)
                raw = fp.read(1)
                fp.seek(DIMM_MARKS)                     # the two temperatures the board gave the controller to act between
                marks = fp.read(2)
            out["temp"] = raw[0] if raw and 0 < raw[0] < 127 else None      # 0: no module, or no sensor
            if len(marks) == 2 and 40 <= marks[0] <= marks[1] <= 110:
                out["low"], out["limit"] = marks[0], marks[1]
        except OSError:
            pass
        if self.counters is not None:
            try:
                _, clocks, stopped = struct.unpack("3Q", os.read(self.counters, 24))
                out["throttled"] = self.share.add(stopped, clocks)
            except (OSError, struct.error):
                pass
        return out


def _count(kind, cpu):
    """A channel's clocks and those it stood still, counted together, so that sharing the counters with others changes nothing."""
    lead = -1
    libc = ctypes.CDLL(None, use_errno=True)
    for event in (CLOCKS, STOPPED):
        attr = bytearray(120)                           # struct perf_event_attr: type, size, config, ..., read_format = PERF_FORMAT_GROUP
        struct.pack_into("IIQQQQ", attr, 0, kind, len(attr), event, 0, 0, 8)
        fd = libc.syscall(_PERF_EVENT_OPEN, (ctypes.c_char * len(attr)).from_buffer(attr), -1, cpu, lead, 0)
        if fd < 0:
            if lead >= 0:
                os.close(lead)
            return None
        lead = fd if lead < 0 else lead
    return lead


def _channels(sys):
    """The memory channels, by processor: the devices of one lie on one bus, and its counters are numbered in the same order."""
    buses = collections.defaultdict(list)
    for d in sorted(glob(f"{sys}/bus/pci/devices/*")):
        if _text(d + "/device") in CHANNELS and _text(d + "/vendor") == "0x8086":
            buses[os.path.basename(d).rsplit(":", 1)[0]].append(d)
    units = sorted(glob(f"{sys}/bus/event_source/devices/uncore_imc_*"), key=lambda p: int(p.rsplit("_", 1)[1]))
    cpus = [int(c) for c in (_text(units[0] + "/cpumask") or "").split(",") if c.isdigit()] if units else []
    out = []
    for n, bus in enumerate(sorted(buses)):
        counted = len(units) == len(buses[bus]) and len(cpus) == len(buses)
        for i, d in enumerate(buses[bus]):
            kind = _number(units[i] + "/type") if counted else None
            out.append(_Channel(n, i, d + "/config", _count(kind, cpus[n]) if kind is not None else None))
    return out


class Thermals:
    def __init__(self, sys="/sys"):
        self.channels = _channels(sys)
        self.cpus = {}                                  # package -> its counter of throttled time
        for c in sorted(glob(f"{sys}/devices/system/cpu/cpu[0-9]*"), key=lambda p: int(p.rsplit("cpu", 1)[1])):
            package = _number(c + "/topology/physical_package_id")
            if package is not None and package not in self.cpus and _number(c + "/thermal_throttle/package_throttle_total_time_ms") is not None:
                self.cpus[package] = (c + "/thermal_throttle/package_throttle_total_time_ms", _Share())
        self.sensors, self.ssds = {}, []
        for h in sorted(glob(f"{sys}/class/hwmon/hwmon*")):
            name = _text(h + "/name")
            if name == "coretemp" and (_text(h + "/temp1_label") or "").startswith("Package id "):
                self.sensors[int(_text(h + "/temp1_label").rsplit(" ", 1)[1])] = h
            elif name == "nvme":
                self.ssds.append(h)
        self.errors = sorted(glob(f"{sys}/devices/system/edac/mc/mc*/ce_count"))

    def read(self, now):
        """`now`: seconds of a clock that does not jump."""
        def celsius(path):
            v = _number(path)
            return None if v is None else round(v / 1000)
        cpus = []
        for package in sorted(set(self.cpus) | set(self.sensors)):
            path, share = self.cpus.get(package, (None, None))
            ms = _number(path) if path else None
            cpus.append({"cpu": package, "temp": celsius(self.sensors[package] + "/temp1_input") if package in self.sensors else None,
                         "limit": celsius(self.sensors[package] + "/temp1_max") if package in self.sensors else None,
                         "throttled": share.add(ms / 1000, now) if ms is not None else None})
        # an SSD slows down from the temperature it warns at
        ssds = [{"temp": celsius(h + "/temp1_input"), "limit": celsius(h + "/temp1_max")} for h in self.ssds]
        errors = [n for n in map(_number, self.errors) if n is not None]
        return {"ram": [c.read() for c in self.channels], "cpu": cpus, "ssd": [s for s in ssds if s["temp"] is not None],
                "ram_errors": sum(errors) if errors else None}

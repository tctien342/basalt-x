"""What /proc/meminfo says of the RAM."""
from __future__ import annotations


def meminfo_mib(field: str) -> int | None:
    """A field of /proc/meminfo in MiB; None where there is no such file."""
    try:
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) >> 10
    except (OSError, ValueError, IndexError):
        pass
    return None


def arc_evictable_mib() -> int:
    """What the ZFS cache gives back on demand, in MiB; 0 without ZFS (as platform::arc_evictable_bytes)."""
    try:
        with open("/proc/spl/kstat/zfs/arcstats", encoding="ascii") as f:
            stats = {w[0]: int(w[2]) for w in map(str.split, f) if len(w) == 3 and w[2].isdigit()}
        size, minimum = stats["size"], stats["c_min"]
        clean = min(size, sum(stats[f"{kind}_evictable_{what}"] for kind in ("mru", "mfu") for what in ("data", "metadata")))
    except (OSError, ValueError, KeyError):
        return 0
    return (clean if size - clean >= minimum else max(0, size - minimum)) >> 20


def available_ram_mib() -> int | None:
    """MemAvailable and what the ZFS cache gives back, in MiB."""
    avail = meminfo_mib("MemAvailable")
    return None if avail is None else avail + arc_evictable_mib()

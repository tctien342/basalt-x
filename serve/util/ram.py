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


def available_ram_mib() -> int | None:
    """MemAvailable, in MiB."""
    return meminfo_mib("MemAvailable")

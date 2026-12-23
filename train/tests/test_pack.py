"""Reading a part of a file ahead into the page cache. No pack, no GPU."""
import os

from train import pack


def test_warm_reads_the_part_and_leaves_ram(tmp_path, monkeypatch):
    monkeypatch.setattr(pack, "WARM_CHUNK", 4096)
    f = tmp_path / "f"
    f.write_bytes(bytes(100_000))
    seen, real = [], os.preadv

    def preadv(fd, buffers, at):
        n = real(fd, buffers, at)
        seen.append((at, n))
        return n
    monkeypatch.setattr(os, "preadv", preadv)
    before = os.sched_getaffinity(0)
    assert pack.warm(f, 5000, 90_000, keep=0)
    ends = [5000] + [at + n for at, n in sorted(seen)]
    assert [at for at, _ in sorted(seen)] == ends[:-1] and ends[-1] == 95_000                 # every byte once
    assert os.sched_getaffinity(0) == before
    seen.clear()
    assert not pack.warm(f, 5000, 90_000, keep=pack.available() + (1 << 40)) and not seen

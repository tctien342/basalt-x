"""Reading a part of a file ahead into the page cache. No pack, no GPU."""
import os
from types import SimpleNamespace

import pytest

from train import pack


def test_the_expert_layout():
    def read(*lines):
        file = SimpleNamespace(read=lambda name: "\n".join(lines).encode())
        return pack.Pack._expert_layout(SimpleNamespace(file=file, cfg=SimpleNamespace(n_ff=64, n_embd=256)))
    size = 3 * 64 * 256 // 64 * 36
    assert read("# experts v6: x", f"0 40 40 0 {size + 16}") == {0: (40, 40, 0, size + 16)}
    assert read("# experts v5: x", "0 42 42 0 13824") == {0: (42, 42, 0, 13824)}
    for bad, why in ((("# experts v6: x", f"0 40 40 0 {size}"), "its types make"), (("# experts v6: x", "0 40 42 0 13840"), "NVFP4 beside"),
                     (("# experts v7: x", f"0 40 40 0 {size + 16} 40"), "versions 5 and 6")):
        with pytest.raises(ValueError, match=why):
            read(*bad)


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

"""tools/agnes_profile.py: Flash-Next's ranks on Agnes-3.1-Pro's layers."""
import struct

import pytest
from agnes_profile import SOURCE, convert


def profile(layers, experts, pairs):
    return struct.pack("<5I", 1, layers, experts, len(pairs), len(pairs)) + b"".join(struct.pack("<2H", *p) for p in pairs) + bytes(4 * layers * experts)


def test_every_layer_takes_the_ranks_of_its_source():
    out = convert(profile(48, 4, [(47, 3), (21, 0), (0, 1)]))
    assert struct.unpack_from("<5I", out) == (1, 56, 4, 5, 5)
    flat = struct.unpack_from("<10H", out, 20)
    assert list(zip(flat[::2], flat[1::2])) == [(55, 3), (21, 0), (25, 0), (29, 0), (0, 1)]
    table = struct.unpack_from("<224i", out, 40)
    assert (table[55 * 4 + 3], table[21 * 4], table[25 * 4], table[29 * 4], table[1], table[2]) == (0, 1, 2, 3, 4, -1)
    assert len(out) == 40 + 4 * 224
    assert [SOURCE[l] % 4 for l in range(56)] == [l % 4 for l in range(56)]      # a GDN layer stays one, a QSA layer too


def test_another_models_profile_is_refused():
    for data in (b"", profile(40, 4, []), profile(56, 4, [])):
        with pytest.raises(ValueError):
            convert(data)

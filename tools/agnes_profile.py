#!/usr/bin/env python3
"""A first expert profile for Agnes-3.1-Pro (56x512) out of one of Flash-Next (48x512): `agnes_profile.py FN.prof OUT.prof`.

`basalt serve` needs a profile to fill the VRAM expert tier, and none exists for this model before it has run. Its layers are Flash-Next's fine-tuned,
20-23 written out three times, so each expert starts at the rank of the one it came from; the server then learns its own (`--expert-profile-save`).
The format is src/core/expert_cache.cpp's: five uint32 (version 1, layers, experts, slots, pairs), the ranked (layer, expert) uint16 pairs, then the
rank of every expert as int32 (-1: not ranked)."""
import struct
import sys
from pathlib import Path

FN_LAYERS = 48
SOURCE = [*range(24), *range(20, 24), *range(20, 24), *range(24, 48)]      # Agnes's layer -> Flash-Next's


def convert(data: bytes) -> bytes:
    if len(data) < 20:
        raise ValueError("too short for an expert profile")
    version, layers, experts, _, n = struct.unpack_from("<5I", data)
    if version != 1 or layers != FN_LAYERS or n > layers * experts or len(data) < 20 + 4 * n:
        raise ValueError(f"not an expert profile of Flash-Next: version {version}, {layers}x{experts}, {n} pairs")
    flat = struct.unpack_from(f"<{2 * n}H", data, 20)
    ranked = [(layer, e) for l, e in zip(flat[::2], flat[1::2]) for layer, src in enumerate(SOURCE) if src == l]
    table = [-1] * (len(SOURCE) * experts)
    for rank, (layer, e) in enumerate(ranked):
        table[layer * experts + e] = rank
    return struct.pack("<5I", 1, len(SOURCE), experts, len(ranked), len(ranked)) + \
        struct.pack(f"<{2 * len(ranked)}H", *(x for pair in ranked for x in pair)) + struct.pack(f"<{len(table)}i", *table)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    if Path(sys.argv[2]).exists():
        sys.exit(f"{sys.argv[2]} exists: a learned profile is not written over")
    Path(sys.argv[2]).write_bytes(convert(Path(sys.argv[1]).read_bytes()))

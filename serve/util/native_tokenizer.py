"""The engine's tokenizer (src/program/tokenizer) through bin/libbasalt_tokenizer.so: the ids of tools/tokenizer.py, without its
build time and without holding the interpreter while it works."""
from __future__ import annotations

import ctypes as C
import json
from itertools import accumulate
from pathlib import Path

LIBRARY = Path(__file__).resolve().parents[2] / "bin" / "libbasalt_tokenizer.so"
CONTROL, USER_DEFINED = 3, 4            # token types: a literal read as a token when asked to, and always


def _library():
    lib = C.CDLL(str(LIBRARY))
    text, size = C.c_char_p, C.c_size_t
    lib.basalt_tokenizer_knows.argtypes = [text]
    lib.basalt_tokenizer_new.argtypes = [text, text, size, text, size, text, size, text, size]
    lib.basalt_tokenizer_new.restype = C.c_void_p
    lib.basalt_tokenizer_free.argtypes = [C.c_void_p]
    lib.basalt_tokenizer_encode.argtypes = [C.c_void_p, text, size, C.c_int, C.c_void_p, size, C.c_void_p, size, C.c_void_p, size, text, size]
    lib.basalt_tokenizer_encode.restype = C.c_longlong
    lib.basalt_tokenizer_size.argtypes = [C.c_void_p]
    lib.basalt_tokenizer_size.restype = size
    lib.basalt_tokenizer_bytes.argtypes = [C.c_void_p, C.c_int32, C.POINTER(size)]
    lib.basalt_tokenizer_bytes.restype = C.c_void_p
    return lib


def native_tokenizer(files: dict, rule: str):
    """The native tokenizer of a pack's files; None where the library is not built or does not know the pack's `rule`."""
    if not LIBRARY.exists():
        return None
    lib = _library()
    return NativeTokenizer(lib, files, rule) if lib.basalt_tokenizer_knows(rule.encode()) else None


class NativeTokenizer:
    def __init__(self, lib, files: dict, rule: str):
        self._lib, self._bytes, self._handle = lib, {}, None
        err = C.create_string_buffer(300)
        vocab, merges, types = files["vocab.json"], files["merges.txt"], files["token_type.json"]
        self._handle = lib.basalt_tokenizer_new(rule.encode(), vocab, len(vocab), merges, len(merges), types, len(types), err, len(err))
        if not self._handle:
            raise ValueError(f"tokenizer: {err.value.decode('utf-8', 'replace')}")
        self.size = lib.basalt_tokenizer_size(self._handle)
        self.special_tokens = {self.token_bytes(i).decode("utf-8"): i for i, kind in enumerate(json.loads(types)) if kind in (CONTROL, USER_DEFINED)}

    def __del__(self):
        if self._handle:
            self._lib.basalt_tokenizer_free(self._handle)

    def encode(self, text: str, parse_special: bool = False, plain=(), cuts=()) -> list[int]:
        """tools/tokenizer.py's `encode`; `plain` and `cuts` are offsets in characters."""
        raw = text.encode("utf-8")
        spans = [x for a, b in plain if a < b for x in (a, b)]
        cuts = sorted(cuts)
        if len(raw) != len(text) and (spans or cuts):
            at = byte_offsets(text, {*spans, *cuts})
            spans, cuts = [at[x] for x in spans], [at[x] for x in cuts]
        room = len(raw) + 1                                  # a token is at least one byte
        out, err = (C.c_int32 * room)(), C.create_string_buffer(300)
        n = self._lib.basalt_tokenizer_encode(self._handle, raw, len(raw), int(parse_special), (C.c_size_t * len(spans))(*spans), len(spans) // 2,
                                              (C.c_size_t * len(cuts))(*cuts), len(cuts), out, room, err, len(err))
        if n < 0:
            raise KeyError(err.value.decode("utf-8", "replace"))
        return out[:n]

    def token_bytes(self, i: int) -> bytes:
        """The raw bytes of one token (a multi-byte character can be split across tokens)."""
        got = self._bytes.get(i)
        if got is None:
            if not 0 <= i < self.size:
                raise IndexError(f"token id {i} is outside the vocabulary ({self.size})")
            n = C.c_size_t()
            got = self._bytes[i] = C.string_at(self._lib.basalt_tokenizer_bytes(self._handle, i, C.byref(n)), n.value)
        return got

    def decode(self, ids: list[int], errors: str = "replace") -> str:
        return b"".join(self.token_bytes(i) for i in ids).decode("utf-8", errors=errors)


def byte_offsets(text: str, points) -> dict[int, int]:
    """Character offsets of `text` -> their offsets in its UTF-8 bytes."""
    order = sorted(points)
    parts = (len(text[a:b].encode("utf-8")) for a, b in zip([0, *order], order))
    return dict(zip(order, accumulate(parts)))

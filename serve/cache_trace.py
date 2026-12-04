"""Redacted request and token fingerprints for prefix-cache diagnosis."""
from array import array
from collections import Counter
import hashlib
import json
import os
import secrets
import sys
import time

KEY = "_basalt_cache_trace_id"
ENABLED = os.environ.get("BASALT_CACHE_TRACE") == "1"
_SALT = secrets.token_bytes(32) if ENABLED else b""
_ITEM_SCOPE = secrets.token_hex(12) if ENABLED else ""
_ITEM_LIMIT = 16384
_ITEM_KINDS = {"message", "reasoning", "function_call", "function_call_output",
               "custom_tool_call", "custom_tool_call_output", "item_reference",
               "compaction", "web_search_call", "file_search_call", "computer_call",
               "computer_call_output", "image_generation_call"}
_ITEM_ROLES = {"system", "developer", "user", "assistant", "tool"}


def _item_trace(item):
    kind = item.get("type") if isinstance(item, dict) else None
    role = item.get("role") if isinstance(item, dict) else None
    if kind is None and (isinstance(item, str) or
                         (isinstance(role, str) and role in _ITEM_ROLES and "content" in item)):
        kind = "message"
    fingerprint = _digest(json.dumps(item, ensure_ascii=True, separators=(",", ":"),
                                    sort_keys=True).encode())
    return (fingerprint,
            kind if isinstance(kind, str) and kind in _ITEM_KINDS else "other",
            role if isinstance(role, str) and role in _ITEM_ROLES else "other")


def _digest(data):
    return hashlib.blake2b(data, key=_SALT, digest_size=12).hexdigest()


def _json_digest(value):
    return _digest(json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode())


def emit(trace, stage, **values):
    try:
        sys.stdout.write("BASALT_CACHE_TRACE " + json.dumps(
            {"id": trace, "stage": stage, "at_ms": time.time_ns() // 1000000, **values}, separators=(",", ":")) + "\n")
        sys.stdout.flush()
    except OSError:
        pass


def begin(req, session):
    req.pop(KEY, None)
    if not ENABLED:
        return None
    trace = secrets.randbits(63) or 1
    req[KEY] = trace
    items = req.get("input")
    if isinstance(items, list):
        names = ("message", "reasoning", "function_call", "function_call_output",
                 "custom_tool_call", "custom_tool_call_output")
        counts = Counter(item.get("type") if isinstance(item, dict) and item.get("type") in names else "other"
                         for item in items)
        block = max(16, (len(items) + 63) // 64)
        parts = [_json_digest(items[i:i + block]) for i in range(0, len(items), block)]
        item_count = len(items)
        head = items[:16]
        labels = {"system", "developer", "user", "assistant", "tool"}
        head_roles = []
        for item in head:
            role = item.get("role") if isinstance(item, dict) else None
            head_roles.append(role if isinstance(role, str) and role in labels else "other")
        head_hashes = [_json_digest(item) for item in head]
    else:
        counts, block, parts, item_count = {}, 1, [_json_digest(items)], 1
        head_roles, head_hashes = [], []
    captured = (items if isinstance(items, list) else [items])[:_ITEM_LIMIT]
    emit(trace, "wire", item_v=1, item_scope=_ITEM_SCOPE, items=[_item_trace(item) for item in captured],
         session=_json_digest(session), cache_key=_json_digest(req.get("prompt_cache_key")),
         instructions=_json_digest(req.get("instructions")), tools=_json_digest(req.get("tools")),
         item_count=item_count, kinds=counts, block=block, hashes=parts,
         head_roles=head_roles, head_hashes=head_hashes)
    return trace


def tokens(trace, stage, ids, **values):
    if not ENABLED or type(trace) is not int or not 0 < trace < 1 << 63:
        return
    block = max(16384, (len(ids) + 63) // 64)
    try:
        parts = [_digest(array("i", ids[i:i + block]).tobytes()) for i in range(0, len(ids), block)]
    except (TypeError, OverflowError):
        parts = []
    emit(trace, stage, tokens=len(ids), block=block, hashes=parts, **values)


def done(trace, *, seen, reused, generated, finish, cancelled, elapsed_ms):
    if not ENABLED or type(trace) is not int or not 0 < trace < 1 << 63:
        return
    reason = "cancel" if cancelled else finish
    if reason not in ("stop", "length", "cancel", "error", "tool_calls", "grammar_error"):
        reason = "other"
    emit(trace, "done", hashes=[], seen=seen, reuse=reused, output=generated,
         finish=reason, elapsed_ms=elapsed_ms)

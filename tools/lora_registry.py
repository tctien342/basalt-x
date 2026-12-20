#!/usr/bin/env python3
"""The LoRA registry's tools (serve/engine/lora_library.py reads the file they make).

    lora_registry.py import-xlsx <registry.xlsx> <out.json>      the research sheet (sheets LoRA and Alias) -> registry.json
    lora_registry.py gen-serve <registry.json>                   the expanded "adapters" and "aliases" block serve.json would hold
    lora_registry.py merge-audit <registry.json> <adapters.json> [out.json] [--canary <canary.out>]
                                                                 overlay the audited adapter entries (fetch + audit output) and OWNER_DECISIONS onto the
                                                                 registry; with --canary, promote what passed it (`promote`)

import-xlsx needs openpyxl (run it with an interpreter that has it, `python -I`) and nothing else; the other two need only the
repo (they import serve.engine.lora_library for the one expansion rule the server uses). The xlsx stays the human source; the
JSON it makes is then the file the server and the LoRA page edit. Renames applied on import: qwen4-35b-agent -> qwen4-35b-pi,
qwen4-35b-agent-uncen -> qwen4-35b-pi-uncen (the old names are not kept as aliases). An alias's `looped` (the `:looped` opt-in, default false; the sheet has
no column for it) is carried over from the <out.json> being overwritten.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

RENAMES = {"qwen4-35b-agent": "qwen4-35b-pi", "qwen4-35b-agent-uncen": "qwen4-35b-pi-uncen"}
# the sheet still calls the two renamed Pi aliases "planned" (the rename lands with the serve.json that carries this registry); they
# replace aliases that are served today, so the registry serves them
LIVE_RENAMED = frozenset(RENAMES.values())
# aliases the sheet does not list and a deployment keeps: the bare model name and the ucen-only name, hidden
HIDDEN_KEEP = {"qwen4": [], "qwen4-ucen": ["ucen"]}
BASE_REPO = "Qwen/Qwen4-35B-A3B"
SERVED = ("live", "testing")
SHA40 = re.compile(r"[0-9a-f]{40}")
REPO = re.compile(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+")


def num(v):
    """A sheet number as int or float; None for a blank or a word."""
    if isinstance(v, bool) or v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return int(f) if f == int(f) else f


def text(v) -> str:
    return "" if v is None else str(v).strip()


def words(s: str, n: int = 25) -> str:
    w = s.split()
    return s if len(w) <= n else " ".join(w[:n]) + "..."


def adapter_entry(row: dict) -> tuple[str, dict]:
    """One row of the LoRA sheet -> (id, registry entry)."""
    ident = text(row["ID adapter"])
    repo = text(row["Nguồn (HF repo hoặc local)"])
    kind_cell = text(row["Loại"]).lower()
    kind = "ucen" if kind_cell == "ucen" else "lora"
    rev = text(row["Revision / commit"])
    rev = rev if re.fullmatch(r"[0-9a-f]{7,40}", rev) else ""
    source = {"type": "hf" if REPO.fullmatch(repo) else "local", "repo": repo if REPO.fullmatch(repo) else "",
              "revision": rev, "subfolder": "", "format": "gguf" if kind_cell == "gguf-lora" else "peft"}
    if text(row["Đường dẫn trên server"]).startswith("/"):
        path = text(row["Đường dẫn trên server"])
    else:
        path = ""
    mib = num(row["Tốn VRAM khi nạp (MiB)"])
    entry = {"status": text(row["Trạng thái"]) or "planned", "kind": kind, "load": text(row["Nạp"]) or "lazy",
             "source": source, "path": path, "strength": num(row["Strength"]) if num(row["Strength"]) is not None else 1.0,
             "base_model": text(row["Base model train"]), "license": "", "targets": text(row["Module đích"]),
             "rank": num(row["Rank r"]), "alpha": num(row["Alpha"]), "rslora": False,
             "engine_bytes": int(mib * 1048576) if mib else None, "reason": text(row["Mục đích / mô tả"]),
             "about": words(text(row["Mục đích / mô tả"])), "notes": text(row["Ghi chú"]),
             "upstream": text(row["File / định dạng upstream"]), "priority": text(row["Ưu tiên / tương thích"]),
             "checked": text(row["Ngày kiểm tra repo"]), "update": {"latest": None, "checked_at": None, "available": False}}
    if kind == "ucen":
        entry["load"] = "lazy"      # in the pack: nothing to load or pin
        for k in ("path", "rank", "alpha", "engine_bytes"):
            entry.pop(k)
        entry["source"] = {"type": "local", "repo": "", "revision": "", "subfolder": "", "format": "pack"}
    return ident, entry


def alias_entry(row: dict) -> tuple[str, dict]:
    name = text(row["Alias (model id)"])
    name = RENAMES.get(name, name)
    ads = [a.strip() for a in text(row["Adapters (theo thứ tự, cách nhau dấu phẩy)"]).split(",") if a.strip()]
    status = text(row["Trạng thái"]) or "planned"
    if name in LIVE_RENAMED:
        status = "live"
    return name, {"adapters": ads, "hidden": text(row["Ẩn"]).lower() in ("yes", "y", "true", "1"),
                  "display": text(row["Mô tả hiển thị"]), "purpose": text(row["Mục đích"]), "status": status,
                  "adapter_check": text(row["Kiểm tra adapter"]), "routing_mode": text(row["Routing mode"]),
                  "auto_eligible": text(row["Auto eligibility"]) or "no", "about": words(text(row["Mục đích"])),
                  "trigger": text(row["Routing trigger (intent / client)"]), "guard": text(row["Routing guard (điều kiện)"]),
                  "defaults": {}, "looped": False, "prefill": "ucen" if "ucen" in ads else "base"}


def import_xlsx(path: str, old: dict | None = None) -> dict:
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True)

    def rows(sheet):
        head, *body = [list(r) for r in wb[sheet].iter_rows(values_only=True)]
        head = [text(h) for h in head]
        return [dict(zip(head, r)) for r in body if any(c is not None for c in r)]
    adapters = dict(adapter_entry(r) for r in rows("LoRA") if text(r["ID adapter"]))
    aliases = dict(alias_entry(r) for r in rows("Alias") if text(r["Alias (model id)"]))
    for name, ads in HIDDEN_KEEP.items():
        aliases.setdefault(name, {"adapters": ads, "hidden": True, "display": "", "purpose": "the bare model name (kept for old clients)",
                                  "status": "live", "routing_mode": "internal", "auto_eligible": "no", "about": "", "trigger": "",
                                  "guard": "", "defaults": {}, "prefill": "ucen" if ads else "base"})
    for name, al in aliases.items():      # the sheet has no such column: the `:looped` opt-in of the registry being replaced stays
        if (old or {}).get("aliases", {}).get(name, {}).get("looped") is True:
            al["looped"] = True
    check(adapters, aliases)
    return {"version": 1, "base": {"repo": BASE_REPO}, "adapters": adapters, "aliases": aliases}


def check(adapters: dict, aliases: dict) -> None:
    """The renames are done, nothing names an adapter the sheet lacks."""
    for old in RENAMES:
        if old in aliases:
            raise SystemExit(f"alias {old} is still present (renamed to {RENAMES[old]})")
    for name, al in aliases.items():
        for a in al["adapters"]:
            if a not in adapters:
                raise SystemExit(f"alias {name}: no adapter {a!r}")


HYPER = "hyper-connection targets unsupported (est. 4-10 days, 1.5x slower windows)"
# Owner decisions laid over the audit by every merge (so a regenerate keeps them): adapter id -> fields. alembic and ticket-router: removed
# (their aliases then become removed too, see follow_adapters); multilingual and ja-fix only change lm_head logits (suppress-only), so the
# canary may answer like the base (serve/README.md, "canary.allow_same").
OWNER_DECISIONS = {
    "alembic": {"status": "removed", "reason": HYPER},
    "ticket-router": {"status": "removed", "reason": HYPER},
    "multilingual": {"canary": {"allow_same": True, "why": "lm_head suppress-only: greedy English text may equal the base output"}},
    "ja-fix": {"canary": {"allow_same": True, "why": "lm_head suppress-only: greedy English text may equal the base output"}},
}


def short_alias(name: str) -> str:
    """The alias name as lora_gates.py canary words its rows: canary_<name without the qwen4-35b- / qwen4- prefix>."""
    return name.replace("qwen4-35b-", "").replace("qwen4-", "")


def promote(reg: dict, canary: str, evidence: str = "canary") -> list[str]:
    """Promote by canary evidence (the `ROW\tcanary_<alias>\tPASS|FAIL` rows of lora_gates.py canary, text): a `testing` alias whose row
    PASSed becomes `live` and not hidden (auto_eligible is not touched), and each `testing` adapter whose testing aliases all passed becomes
    `live`. `rejected`/`removed`/`planned` rows and aliases stay as they are. Returns the promoted alias names."""
    passed = set()
    for line in canary.splitlines():
        p = line.split("\t")
        if len(p) >= 3 and p[0] == "ROW" and p[1].startswith("canary_") and p[1] != "canary_total" and p[2] == "PASS":
            passed.add(p[1][len("canary_"):])
    testing = {n: a for n, a in reg["aliases"].items() if a.get("status") == "testing"}
    won = [n for n, a in testing.items() if short_alias(n) in passed and all(reg["adapters"].get(i, {}).get("status") in SERVED for i in a["adapters"])]
    for n in won:
        reg["aliases"][n]["status"], reg["aliases"][n]["hidden"] = "live", False
    for ident, e in reg["adapters"].items():
        refs = [n for n, a in testing.items() if ident in a["adapters"]]
        if e.get("status") == "testing" and refs and all(n in won for n in refs):
            e["status"], e["reason"] = "live", f"audit passed; canary passed ({evidence})"
    return won


def merge_audit(reg: dict, audited: dict, canary: str | None = None, evidence: str = "canary") -> dict:
    """Each audited adapter entry (its fields) laid over the registry's; a field the audit does not carry stays. `source` and
    `update` merge one level deep. `audited` is the id -> entry map, or the audit's file ({"version", "adapters": {...}}). Then the
    aliases follow their adapters (`follow_adapters`)."""
    out = json.loads(json.dumps(reg))
    if isinstance(audited.get("adapters"), dict):
        audited = audited["adapters"]
    for ident, fields in audited.items():
        entry = out["adapters"].setdefault(ident, {})
        for k, v in fields.items():
            if k in ("source", "update") and isinstance(v, dict) and isinstance(entry.get(k), dict):
                entry[k] = {**entry[k], **v}
            else:
                entry[k] = v
    for ident, fields in OWNER_DECISIONS.items():
        if ident in out["adapters"]:
            out["adapters"][ident].update(fields)
    follow_adapters(out)
    if canary is not None:
        promote(out, canary, evidence)
    return out


def follow_adapters(reg: dict) -> None:
    """An alias is only as served as its adapters: one with a rejected, removed or unknown adapter is `blocked` (with the reason); a
    `planned` alias whose adapters are all removed is `removed`; a `planned` alias whose adapters all passed the audit (live or testing) and that has a testing one becomes `testing` and hidden
    (it goes live only after the canary); every alias `about` stays at 25 words. A testing alias of a single adapter takes that
    adapter's English `about`."""
    for name, al in reg["aliases"].items():
        ads = [reg["adapters"].get(a, {}) for a in al["adapters"]]
        bad = [a for a in al["adapters"] if reg["adapters"].get(a, {}).get("status") in (None, "rejected", "removed")]
        if al["status"] == "removed":
            continue
        if bad and all(reg["adapters"].get(a, {}).get("status") == "removed" for a in al["adapters"]):
            al["status"] = "removed"                  # every adapter of it was removed: not served, not offered
            al["reason"] = "; ".join(sorted({reg["adapters"][a].get("reason") or "adapter removed" for a in al["adapters"]}))[:200]
        elif bad or al.get("auto_eligible") == "blocked":
            al["status"] = "blocked"
            why = [f"adapter {a} {reg['adapters'].get(a, {}).get('status') or 'unknown'}: {reg['adapters'].get(a, {}).get('reason') or ''}" for a in bad]
            al["reason"] = (" ; ".join(why) or al.get("guard") or "blocked")[:200]
        elif al["status"] == "planned" and ads and all(a.get("status") in SERVED for a in ads) and any(a.get("status") == "testing" for a in ads):
            al["status"], al["hidden"] = "testing", True
            loras = [a for a in ads if a.get("kind") == "lora"]
            if len(loras) == 1 and loras[0].get("about"):
                al["about"] = loras[0]["about"]
        al["about"] = words(al.get("about") or "")


def write_json(path: str, data: dict) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    Path(tmp).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: list[str]) -> int:
    if len(argv) >= 3 and argv[0] == "import-xlsx":
        old = json.loads(Path(argv[2]).read_text(encoding="utf-8")) if Path(argv[2]).exists() else None   # (keeps its `looped` opt-ins)
        write_json(argv[2], import_xlsx(argv[1], old))
        return 0
    if len(argv) == 2 and argv[0] == "gen-serve":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from serve.engine import lora_library
        adapters, aliases = lora_library.expand_registry(json.loads(Path(argv[1]).read_text(encoding="utf-8")))
        print(json.dumps({"adapters": adapters, "aliases": aliases}, indent=1))
        return 0
    if argv[:1] == ["merge-audit"] and len(argv) in (3, 4, 5, 6):
        args, canary = list(argv[1:]), None
        if "--canary" in args:
            i = args.index("--canary")
            if i + 1 >= len(args):
                print(__doc__, file=sys.stderr)
                return 2
            canary = (args[i + 1], Path(args[i + 1]).read_text(encoding="utf-8"))
            del args[i:i + 2]
        if len(args) in (2, 3):
            reg = json.loads(Path(args[0]).read_text(encoding="utf-8"))
            merged = merge_audit(reg, json.loads(Path(args[1]).read_text(encoding="utf-8")), canary[1] if canary else None,
                                 f"{Path(canary[0]).parent.name}/{Path(canary[0]).name}" if canary else "canary")
            write_json(args[2] if len(args) == 3 else args[0], merged)
            return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

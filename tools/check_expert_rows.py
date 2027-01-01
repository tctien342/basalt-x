#!/usr/bin/env python3
"""Every look into a table of the experts' places or use counts on the decode and prompt paths goes by the layer's row (ExpertLayout::row).
A lookup by the layer itself still gives the right bytes, only slowly, and only on a model with repeated layers: no test of tokens sees it."""
import re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
WHERE = ["src/models/qwen4exp/decode", "src/models/qwen4exp/prefill", "src/core/peer_experts_run.cpp"]
TABLE = r"(?:\b(?:host_res|remote_res|d_res|h_res|res0|res1|ptab0|shadow0|shadow1|usage|heat_counts|res_|x\.res|hist_res))"
LOOK = re.compile(TABLE + r"(?:\.data\(\))?\s*(?:\[|\+)\s*(.*)")
CALL = re.compile(r"(?:->|\.)(?:slot_of|resident_blob|has_resident|(?<=->)admit)\(((?:[^,()]|\((?:[^()]|\([^()]*\))*\))*),")
BY_ROW = re.compile(r"\brow\(|\btable_row\(|\bat\(|\buser_row\(|^\s*at\]")
LAYER = re.compile(r"\b(?:n_expert_?|E|NE)\b")
# by the layer on purpose: "every expert is on the card" stays false when rows are shared, and the window keeps its ordinary graph
OK = {("lifecycle.cpp", "if (hits.h_res[l * g.n_expert + e] < 0) {")}
bad, seen = [], 0
for w in WHERE:
    p = ROOT / w
    for f in sorted(p.rglob("*") if p.is_dir() else [p]):
        if f.suffix not in (".cpp", ".hpp", ".cu", ".cuh"): continue
        for i, line in enumerate(f.read_text().split("\n"), 1):
            code = line.split("//")[0]
            for m in LOOK.finditer(code):
                index = m.group(1)
                if BY_ROW.search(index[:120]): seen += 1
                elif LAYER.search(index[:60]): bad.append((f, i, line.strip()))
            for m in CALL.finditer(code):
                if "m.slot_of(" in code or BY_ROW.search(m.group(1)): seen += 1
                else: bad.append((f, i, line.strip()))
bad = [x for x in bad if (x[0].name, x[2]) not in OK]
for f, i, line in bad: print(f"{f.relative_to(ROOT)}:{i}: by the layer, not by its row: {line[:150]}")
if seen < 40: print(f"only {seen} lookups found: the patterns no longer fit the code"); sys.exit(1)
print(f"{seen} lookups by row, {len(bad)} by layer")
sys.exit(1 if bad else 0)

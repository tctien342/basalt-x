#!/usr/bin/env python3
"""slice.py: run.json + per-owner slices of one bench run. Stdlib only.

  slice.py meta  --run-dir D --cand DIR [--env K=V ...] [--flags TEXT] [--expect prefill,decode,long] [--ref-arms f2off] [--repo GIT_DIR] [--note TEXT]    D/meta.json
  slice.py build --run-dir D [--trace DIR] [--prev run.json|auto] [--no-index]       D/run.json, D/slices/{A,B,C,lead}.{json,md}, runs/INDEX.tsv row, runs/latest (complete runs only)
  slice.py show  --run-dir D --owner A|B|C|lead

Input: D/rows.jsonl (bench.py), the engine logs it names (M5PH lines through each row's byte range, phase_parse.py), D/meta.json, the plan's trace dir (XID, aer.log, smi.csv).
Entries are keyed by row name (`name@arm` for a reference arm such as f2off, `name@phase-on` for a decode row measured with the phase recorder on). Headline S1/S2m/S4x/MTP and the QFN decode deltas
come from phase-OFF decode rows only; every prefill/decode/long step line is labeled [phase-on] / [phase-off]. Owners: A = `prefill*` entries and pf.* ids; B = `decode*` and dw.*; C = `long*` and kv.* ex.* ids;
lead = everything, validity, Xid/AER, residency. An entry whose validity is FAIL is INVALID: no delta, no QFN comparison, never a win.
`complete` = no ERROR row, no SKIP in an expected group, every expected group has an OK row, no new Xid: only a complete run moves runs/latest.
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phase_parse  # noqa: E402

QFN = {"S1": 75.5, "S2m": 114.4, "prefill_long_tok_s": 2400.0}   # QFN 16e (live Qwen4): decode tok/s (S1: 1 slot, S2m: 2 slots) and the long prefill rate
DEFS = {"S1": "decode.slots1.spec4 agg_tok_s: 1 slot, tokens over the wall time from the first request to its end (the prompt read included), the definition of tools/batch_identity.py / batch_gpu_test.py",
        "S2m": "decode.slots2.spec4 agg_tok_s: 2 slots, ALL slots' tokens over the wall time (aggregate, not per slot; QFN 114.4 is greater than its S1 75.5)",
        "S4x": "decode.slots4.spec4 agg_tok_s: 4 slots aggregate",
        "phase": "every prefill/decode/long row says phase-on or phase-off: the recorder (--exp phase_log=1) adds graph event nodes that break PDL edges, so phase-on speeds are not comparable with QFN or a clean candidate. Headline S1/S2m/S4x, MTP accept and the QFN decode deltas use phase-OFF decode rows only (arms B4 spec 4, B1 spec 1); phase-on decode rows (arm A, key name@phase-on) give the per-window breakdown and a delta against the previous run's same row. Prefill rows are phase-on in A and f2off (matched), the bridge arm and the long arm are phase-on too (tier counters)",
        "xarm": "an extra decode arm of the plan's arms table (arms.py; rows keyed decode.slotsN.specS@<name>, owner from the table): own tok/s and mtp accept, delta vs the base phase-off row of the same slots/spec in this run (vs_base) and vs the previous run's same key; never a headline or QFN number; shed by priority when the window is short. drafts = the engine's `drafts accepted X of Y` lines of the row's log range, summed. [unseeded] = the requests carry no seed: garbage checks only",
        "identity": "scenario identity (arm ID: its own engine, --diag-tier-frozen --diag-tier-vram 100, phase off): greedy 32 tokens alone vs together at 2 and 4 slots with ONE pinned expert placement: the only together = alone VERDICT. In the timing arms (A, B4, B1) the tier adapts, greedy diverges legitimately: validity.info records the mismatch and never makes a row INVALID",
        "agent1k5": "bridge arm rows: _first = the first send of the 1.5K prompt (the bridge prefix / warm-up tokens may be reused), _cold = a TRUE prefix miss (a nonce first in the system message; INVALID if the engine reports any reused token), .warm = the re-send of the first prompt",
        "decode_tok_s": "tokens after the last slot was admitted over the time to the last slot's end (the prompt read is not in it); per_slot_tok_s = decode_tok_s / slots",
        "mtp_accept": "drafts accepted / drafts offered (BDONE / DONE fields)",
        "read_tok_s": "fresh prompt tokens / the engine's prompt ms (DONE); bridge arm: the bridge's timings.prompt_per_second",
        "share_wall": "phase sum_ms / wall_ms of the M5PH lines of the kinds the id's group is measured in (pf: pf lines, dw: dw lines, others: all); nested phases do not add to 1",
        "pcie_bytes_per_token": "(counters kv.bytes_pcie + pf.stage_h2d) / (fresh prompt tokens for prefill, generated tokens otherwise); counters are bytes",
        "lend_mib / reclaim_mib": "sum of the counters whose id contains lend / reclaim, bytes -> MiB",
        "boundary": "a window's M5PH line may be written when the next window begins: a step's phase range is +-1 window"}
OWNERS = {"A": ("prefill", ("pf.",)), "B": (("decode", "identity"), ("dw.",)), "C": ("long", ("kv.", "ex.")), "lead": (None, None)}
DELTA_KEYS = ("read_tok_s", "prompt_ms", "ttft_s", "agg_tok_s", "decode_tok_s", "mtp_accept", "prefill_tok_s")
PCIE = ("kv.bytes_pcie", "pf.stage_h2d")


def jload(p, default=None):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return default


def write_atomic(p, text):
    p = Path(p); tmp = p.with_name(p.name + ".tmp"); tmp.write_text(text); os.replace(tmp, p)


# ------------------------------------------------------------------ meta
def sh(cmd, cwd=None):
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def cmd_meta(a):
    c = Path(a.cand); nat = c / "bin" / "basalt"
    meta = {"cand": {"dir": str(c), "name": c.name, "native_sha256": (sh(["sha256sum", str(nat)]).split() or [""])[0][:16],
                     "bridge_commit": (Path(c, "bridge", "COMMIT").read_text().strip() if Path(c, "bridge", "COMMIT").exists() else ""),
                     "bridge_tree": (Path(c, "BRIDGE.tree").read_text().strip() if Path(c, "BRIDGE.tree").exists() else ""),
                     "heads": sh(["git", "for-each-ref", "--format=%(refname:short) %(objectname:short)", "refs/heads/m5n*"], a.repo).splitlines() if a.repo else []},
            "env": dict(kv.split("=", 1) for kv in a.env), "flags": a.flags, "expect": [x for x in a.expect.split(",") if x], "ref_arms": [x for x in a.ref_arms.split(",") if x],
            "note": a.note, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    write_atomic(Path(a.run_dir) / "meta.json", json.dumps(meta, indent=1))


# ------------------------------------------------------------------ build
def derived(ph, m):
    c = ph["counters"]
    pcie = sum(c.get(k, 0) for k in PCIE)
    toks = m.get("fresh_tokens") or m.get("generated") or m.get("tokens")
    return {"pcie_bytes": pcie, "pcie_bytes_per_token": round(pcie / toks, 1) if pcie and toks else None,
            "lend_mib": round(sum(v for k, v in c.items() if "lend" in k) / 2 ** 20, 2) if any("lend" in k for k in c) else None,
            "reclaim_mib": round(sum(v for k, v in c.items() if "reclaim" in k) / 2 ** 20, 2) if any("reclaim" in k for k in c) else None}


def facts(path):
    try:
        txt = Path(path).read_text(errors="replace")
    except OSError:
        return {}
    out = {}
    m = re.search(r"main card copies (\d+) \((\d+) MiB free", txt)
    if m:
        out["main_card_copies"] = int(m.group(1)); out["mib_free_at_tier_open"] = int(m.group(2))
    ms = re.findall(r"VRAM expert tier (?:[\d.]+ GiB, )?(\d+) of (\d+) experts per layer", txt)
    if ms:
        out["vram_expert_tier_last"] = int(ms[-1][0]); out["experts_per_layer"] = int(ms[-1][1])
    out["lines"] = [ln.strip()[:160] for ln in txt.splitlines() if re.search(r"weights:|peer GPU|prompt path|CPU pool|gpus:|crash|out of memory|illegal address", ln)][:8]
    return out


def hw(trace):
    r = {"xid": [], "aer_delta": {}, "peak_used_mib": {}}
    if not trace or not Path(trace).is_dir():
        return r
    t = Path(trace)
    if (t / "XID").exists():
        r["xid"] = [ln.strip()[:200] for ln in (t / "XID").read_text(errors="replace").splitlines() if ln.strip()]
    rows = [ln.split() for ln in (t / "aer.log").read_text().splitlines() if "aer" in ln] if (t / "aer.log").exists() else []
    if len(rows) >= 2:
        for k in (1, 2):
            a0, a1 = rows[0][k].split("="), rows[-1][k].split("=")
            try:
                r["aer_delta"][a0[0]] = int(a1[1]) - int(a0[1])
            except (ValueError, IndexError):
                pass
    if (t / "smi.csv").exists():
        for ln in (t / "smi.csv").read_text(errors="replace").splitlines()[1:]:
            f = [x.strip() for x in ln.split(",")]
            try:
                r["peak_used_mib"][f[1]] = max(r["peak_used_mib"].get(f[1], 0), int(f[5].split()[0]))
            except (ValueError, IndexError):
                pass
    return r


def pct(a, b):
    return round((b - a) / a * 100, 1) if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a else None


def cmd_build(a):
    run = Path(a.run_dir); runs_root = run.parent
    meta = jload(run / "meta.json", {}) or {}
    rows = [json.loads(ln) for ln in (run / "rows.jsonl").read_text().splitlines() if ln.strip()] if (run / "rows.jsonl").exists() else []
    ref_arms = set(meta.get("ref_arms") or ["f2off"])
    ent, resid, errors, skips, logs = {}, {}, [], [], {}
    for r in rows:
        if r["scenario"] == "load":
            logs[r["arm"]] = {"load_s": r["metrics"].get("load_s")}
            continue
        if r["scenario"] == "residency":
            resid.setdefault(r["arm"], {})[r["params"]["label"]] = r["metrics"]
            continue
        ph_on = r.get("phase", "on") != "off"   # a row without the field counts as phase-on: never a headline
        ref = r["arm"] in ref_arms
        xa = bool(r.get("xarm"))   # a row of the plan's extra-arms table: its own key name@<arm>, owner from the table, never a headline / QFN number
        key = r["name"] + ("@" + r["arm"] if (ref or xa) else "@phase-on" if (r["scenario"] == "decode" and ph_on) else "")
        e = {"name": r["name"], "scenario": r["scenario"], "arm": r["arm"], "phase": "on" if ph_on else "off", "ref_arm": ref, "xarm": xa, "owner": r.get("owner") if xa else None, "unseeded": (r.get("params") or {}).get("seed") == "none", "status": r["status"], "note": r.get("note", ""), "params": r["params"], "metrics": r["metrics"],
             "validity": r.get("validity"), "info": list((r.get("validity") or {}).get("info") or []), "phases": {}, "counters": {}, "gauges": {}, "kinds": {}, "unknown": [], "derived": {}}
        if r["status"] == "ERROR":
            errors.append(key)
        if r["status"] == "SKIP":
            skips.append(key)
        lg = r.get("log")
        if lg and r["status"] == "OK" and (run / lg["file"]).exists():
            ph = phase_parse.parse_range(run / lg["file"], lg["start"], lg["end"])
            e["derived"] = derived(ph, r["metrics"])
            dr = phase_parse.drafts_in_range(run / lg["file"], lg["start"], lg["end"])
            if dr["requests"]:
                e["derived"]["drafts"] = dr
            e.update(phases=ph["phases"], counters=ph["counters"], gauges=ph["gauges"], kinds=ph["kinds"], unknown=ph["unknown"], m5ph_lines=ph["lines"], m5ph_bad=ph["bad"])
        e["valid"] = r["status"] == "OK" and (not e["validity"] or e["validity"]["verdict"] == "PASS")
        ent[key] = e
    for k, e in list(ent.items()):   # a reference arm (feature off) of the same run: the main row's greedy hash must equal it
        if e["ref_arm"] and e["validity"] and e["validity"].get("hash") and e["validity"]["verdict"] == "PASS":
            main = ent.get(e["name"])
            if main and main["validity"] and main["validity"].get("hash") and main["validity"]["hash"] != e["validity"]["hash"] and main["validity"]["verdict"] == "PASS":
                main["validity"]["verdict"] = "FAIL"; main["valid"] = False
                main["validity"]["reasons"].append("greedy hash %s differs from the %s arm's %s" % (main["validity"]["hash"], e["arm"], e["validity"]["hash"]))
    for arm in list(logs):
        f = str(run / ("engine-%s.log" % arm)) if (run / ("engine-%s.log" % arm)).exists() else None
        logs[arm]["facts"] = facts(f) if f else {}
    prev_path = Path(a.prev) if a.prev and a.prev != "auto" else (runs_root / "latest" / "run.json")
    prev = jload(prev_path) if a.prev != "none" and prev_path.exists() else None
    if prev and prev.get("run_id") == run.name:
        prev = None   # re-slicing the run that `latest` points to
    pe = (prev or {}).get("scenarios", {})
    for k, e in ent.items():
        e["delta"], e["qfn"] = {}, {}
        p = pe.get(k)
        if e["valid"] and p and p.get("valid"):
            for mk in DELTA_KEYS:
                if mk in e["metrics"] and isinstance(p["metrics"].get(mk), (int, float)):
                    e["delta"][mk] = {"prev": p["metrics"][mk], "now": e["metrics"][mk], "pct": pct(p["metrics"][mk], e["metrics"][mk])}
            e["delta_phases"] = {pid: {"prev_p50": p["phases"][pid]["p50_ms"], "now_p50": ph["p50_ms"], "pct": pct(p["phases"][pid]["p50_ms"], ph["p50_ms"])}
                                 for pid, ph in e["phases"].items() if pid in p.get("phases", {})}
        # QFN decode baselines: only a phase-off decode row (its key has no @phase-on suffix); prefill rows are phase-on in both arms and say so
        qk = {"decode.slots1.spec4": ("S1", "agg_tok_s"), "decode.slots2.spec4": ("S2m", "agg_tok_s"), "prefill.cold64k": ("prefill_long_tok_s", "read_tok_s"), "long.s256k.prefill": ("prefill_long_tok_s", "read_tok_s")}.get(k)
        if qk and e["valid"] and not e["ref_arm"] and isinstance(e["metrics"].get(qk[1]), (int, float)) and (e["scenario"] != "decode" or e["phase"] == "off"):
            e["qfn"] = {"metric": qk[0], "qfn": QFN[qk[0]], "now": e["metrics"][qk[1]], "pct": pct(QFN[qk[0]], e["metrics"][qk[1]]), "phase": e["phase"]}
    for k, e in ent.items():   # an extra arm against the base row (phase-off B4 / B1) of the same slots / spec in this run
        e["vs_base"] = {}
        base = ent.get(e["name"]) if e["xarm"] else None
        if base and base["valid"] and base["phase"] == "off" and e["valid"]:
            for mk in ("agg_tok_s", "decode_tok_s", "mtp_accept"):
                if isinstance(e["metrics"].get(mk), (int, float)) and isinstance(base["metrics"].get(mk), (int, float)):
                    e["vs_base"][mk] = {"base": base["metrics"][mk], "now": e["metrics"][mk], "pct": pct(base["metrics"][mk], e["metrics"][mk])}
    g = lambda k, m: (ent.get(k) or {}).get("metrics", {}).get(m) if (ent.get(k) or {}).get("valid") else None
    head = {"S1": g("decode.slots1.spec4", "agg_tok_s"), "S2m": g("decode.slots2.spec4", "agg_tok_s"), "S4x": g("decode.slots4.spec4", "agg_tok_s"),
            "S1_spec1": g("decode.slots1.spec1", "agg_tok_s"), "S2m_spec1": g("decode.slots2.spec1", "agg_tok_s"), "S4x_spec1": g("decode.slots4.spec1", "agg_tok_s"),
            "mtp_accept_s1": g("decode.slots1.spec4", "mtp_accept"), "prefill_cold4k_tok_s": g("prefill.cold4k", "read_tok_s"), "prefill_cold64k_tok_s": g("prefill.cold64k", "read_tok_s"),
            "prefill_warm64k_ms": g("prefill.warm64k", "prompt_ms"), "agent1k5_cold_ttft_s": g("prefill.agent1k5_cold", "ttft_s"), "agent1k5_first_ttft_s": g("prefill.agent1k5_first", "ttft_s"), "agent1k5_warm_ttft_s": g("prefill.agent1k5.warm", "ttft_s"),
            "long_s256k_decode_tok_s_phase_on": g("long.s256k.decode", "decode_tok_s"), "long_fill4x128k_decode_tok_s_phase_on": g("long.fill4x128k", "decode_tok_s")}
    # S1 / S2m / S4x / MTP accept: phase-off decode rows only (arm B1 / B4). The prefill numbers are phase-on (A, f2off, bridge arm), the long ones too (the tier counters need the recorder).
    bad = [{"name": k, "reasons": e["validity"]["reasons"]} for k, e in ent.items() if e["validity"] and e["validity"]["verdict"] == "FAIL"]
    h = hw(a.trace)
    expect = meta.get("expect") or []
    groups_ok = all(any(e["scenario"] == s and e["status"] == "OK" and not e["xarm"] for e in ent.values()) for s in expect)
    skip_in = [k for k in skips if ent[k]["scenario"] in expect and not ent[k]["xarm"]]
    complete = bool(ent) and not errors and not skip_in and groups_ok and not h["xid"]
    run_id = run.name
    doc = {"v": 1, "run_id": run_id, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "cand": meta.get("cand", {}), "env": meta.get("env", {}), "flags": meta.get("flags", ""),
           "note": meta.get("note", ""), "expect": expect, "definitions": DEFS, "qfn_16e": QFN, "prev_run_id": (prev or {}).get("run_id"), "scenarios": ent, "headline": head,
           "validity": {"rows": sum(1 for e in ent.values() if e["validity"]), "fail": len(bad), "failed": bad}, "residency": {"arms": resid, "engine": logs}, "hw": h,
           "errors": errors, "skipped": skips, "complete": complete}
    write_atomic(run / "run.json", json.dumps(doc, indent=1))
    (run / "slices").mkdir(exist_ok=True)
    for o in OWNERS:
        sj, md = make_slice(doc, o)
        write_atomic(run / "slices" / (o + ".json"), json.dumps(sj, indent=1))
        write_atomic(run / "slices" / (o + ".md"), md)
    if not a.no_index:
        idx = runs_root / "INDEX.tsv"; cols = ["run_id", "utc", "cand", "native", "complete", "rows", "invalid", "S1", "S2m", "S4x", "cold64k_tok_s", "s256k_decode", "xid"]
        line = "\t".join(str(x) for x in [run_id, doc["created_utc"], doc["cand"].get("name", ""), doc["cand"].get("native_sha256", ""), complete, len(ent), len(bad), head["S1"], head["S2m"], head["S4x"],
                                          head["prefill_cold64k_tok_s"], head["long_s256k_decode_tok_s_phase_on"], len(h["xid"])])
        old = idx.read_text() if idx.exists() else "\t".join(cols) + "\n"
        old = "".join(ln + "\n" for ln in old.splitlines() if ln.split("\t")[0] != run_id)
        write_atomic(idx, old + line + "\n")
        if complete:
            lk = runs_root / "latest"; tmp = runs_root / ".latest.tmp"
            if tmp.is_symlink() or tmp.exists():
                tmp.unlink()
            tmp.symlink_to(run.name); os.replace(tmp, lk)
    print("slice: %s complete=%s entries=%d invalid=%d skipped=%d errors=%d xid=%d" % (run_id, complete, len(ent), len(bad), len(skips), len(errors), len(h["xid"])))
    return doc


# ------------------------------------------------------------------ slices
def mine(owner, e):
    grp = OWNERS[owner][0]
    if grp is not None and e.get("xarm"):
        return e["owner"] == owner     # an extra-arm row goes to the owner the table names (and to lead)
    return grp is None or e["name"].startswith(grp)


def own_phases(owner, e):
    pre = OWNERS[owner][1]
    return {k: v for k, v in e["phases"].items() if pre is None or k.startswith(pre)}


def fmt_m(e):
    m = e["metrics"]; out = []
    for k, lab, f in (("read_tok_s", "read %s tok/s", "%.0f"), ("prompt_ms", "prompt %s ms", "%.0f"), ("reused", "reused %s", "%d"), ("ttft_s", "ttft %s s", "%.2f"), ("agg_tok_s", "agg %s tok/s", "%.1f"),
                      ("decode_tok_s", "decode %s tok/s", "%.1f"), ("mtp_accept", "mtp %s", "%.3f"), ("prefill_tok_s", "fill %s tok/s", "%.0f")):
        if isinstance(m.get(k), (int, float)):
            out.append(lab % (f % m[k]))
    if isinstance(m.get("slots_identical"), int):
        out.append("%d of %d slots identical (together == alone)" % (m["slots_identical"], m["slots"]))
    return ", ".join(out) or e["status"]


def make_slice(doc, owner):
    ents = {k: e for k, e in doc["scenarios"].items() if mine(owner, e)}
    top = sorted(({"entry": k, "id": pid, "sum_ms": p["sum_ms"], "share_wall": p["share_wall"], "p50_ms": p["p50_ms"]} for k, e in ents.items() if e["valid"] and not e["ref_arm"] for pid, p in own_phases(owner, e).items()),
                 key=lambda x: -x["sum_ms"])[:5]
    sj = {"owner": owner, "run_id": doc["run_id"], "prev_run_id": doc["prev_run_id"], "complete": doc["complete"], "cand": doc["cand"].get("name"), "top5_phases": top, "entries": {}}
    for k, e in ents.items():
        sj["entries"][k] = {"status": e["status"], "valid": e["valid"], "metrics": e["metrics"], "validity": e["validity"], "delta": e["delta"], "qfn": e["qfn"], "derived": e["derived"], "phase": e["phase"], "xarm": e["xarm"], "owner": e["owner"], "vs_base": e["vs_base"],
                            "phases": own_phases(owner, e), "delta_phases": {p: d for p, d in e.get("delta_phases", {}).items() if p in own_phases(owner, e)},
                            "counters": {c: v for c, v in e["counters"].items() if OWNERS[owner][1] is None or c.startswith(OWNERS[owner][1])}, "unknown_ids": e["unknown"]}
    if owner == "lead":
        sj.update(headline=doc["headline"], validity=doc["validity"], hw=doc["hw"], residency=doc["residency"], errors=doc["errors"], skipped=doc["skipped"])
    L = ["# slice %s: run %s, cand %s, vs %s%s" % (owner, doc["run_id"], doc["cand"].get("name"), doc["prev_run_id"] or "no previous run", "" if doc["complete"] else "  [INCOMPLETE run]")]
    bad = [b for b in doc["validity"]["failed"] if b["name"] in ents]
    L.append("validity: %d rows judged, %d INVALID%s" % (sum(1 for e in ents.values() if e["validity"]), len(bad), " (no delta, no QFN comparison, never a win)" if bad else ""))
    for b in bad[:6]:
        L.append("  INVALID %s: %s" % (b["name"], "; ".join(b["reasons"])[:150]))
    L.append("## steps")
    for k, e in ents.items():
        if e["status"] != "OK":
            L.append("%-30s %s %s" % (k, e["status"], e["note"][:90])); continue
        if not e["valid"]:
            L.append("%-30s INVALID  (%s)" % (k, fmt_m(e))); continue
        d = e["delta"]; dk = next((x for x in DELTA_KEYS if x in d), None)
        extra = (" | vs prev %s %+.1f%%" % (dk, d[dk]["pct"]) if dk and d[dk]["pct"] is not None else "") + (" | vs QFN %s %+.1f%%" % (e["qfn"]["metric"], e["qfn"]["pct"]) if e["qfn"] and e["qfn"]["pct"] is not None else "")
        L.append("%-30s %s%s%s" % (k, fmt_m(e), extra, " [phase-%s]" % e["phase"] if e["scenario"] in ("prefill", "decode", "long", "identity") else "") + (" | vs base agg %+.1f%%" % e["vs_base"]["agg_tok_s"]["pct"] if e.get("vs_base", {}).get("agg_tok_s", {}).get("pct") is not None else "") + (" | drafts %d of %d" % (e["derived"]["drafts"]["accepted"], e["derived"]["drafts"]["offered"]) if e["xarm"] and e["derived"].get("drafts") else "") + (" [unseeded]" if e["unseeded"] else "") + (" [extra arm, owner %s]" % e["owner"] if e["xarm"] else "") + (" | info: %s" % "; ".join(i[:60] for i in e["info"][:2]) + (" (+%d)" % (len(e["info"]) - 2) if len(e["info"]) > 2 else "") if e["info"] else ""))
    if owner != "lead":
        L.append("## top 5 phases by ms (%s ids)" % "/".join(OWNERS[owner][1]))
        for t in top:
            L.append("%-28s %-18s sum %9.1f ms p50 %7.2f ms share %s" % (t["entry"], t["id"], t["sum_ms"], t["p50_ms"], "-" if t["share_wall"] is None else "%.1f%%" % (t["share_wall"] * 100)))
        L.append("## phases p50 ms (delta vs prev p50), counters")
        for k, e in ents.items():
            if not e["valid"] or e["status"] != "OK" or e["ref_arm"]:
                continue
            ph = own_phases(owner, e)
            if not ph:
                continue
            dp = e.get("delta_phases", {})
            L.append("%s: " % k + ", ".join("%s %.2f%s" % (p[3:] if p[2] == "." else p, v["p50_ms"], " (%+.0f%%)" % dp[p]["pct"] if p in dp and dp[p]["pct"] is not None else "") for p, v in sorted(ph.items(), key=lambda x: -x[1]["sum_ms"])[:8]))
            cs = {c: v for c, v in e["counters"].items() if c.startswith(OWNERS[owner][1])}
            if cs or e["derived"].get("pcie_bytes_per_token"):
                L.append("   counters: " + ", ".join("%s=%s" % (c, v) for c, v in list(cs.items())[:5]) + ("; pcie %s B/token" % e["derived"]["pcie_bytes_per_token"] if e["derived"].get("pcie_bytes_per_token") else ""))
    else:
        hd = doc["headline"]
        L.append("## headline, valid rows only (S*, mtp: phase-OFF decode rows; prefill/agent/long: phase-on): " + ", ".join("%s %s" % (k, v) for k, v in hd.items() if v is not None))
        L.append("## QFN 16e: S1 %.1f, S2m %.1f, long prefill %.0f tok/s" % (QFN["S1"], QFN["S2m"], QFN["prefill_long_tok_s"]))
        L.append("## Xid %d %s; AER delta %s; peak used MiB %s" % (len(doc["hw"]["xid"]), "; ".join(doc["hw"]["xid"][:2]), doc["hw"]["aer_delta"], doc["hw"]["peak_used_mib"]))
        for arm, labs in doc["residency"]["arms"].items():
            for lab, m in labs.items():
                L.append("vram %-3s %-14s %s | VmLck %s MiB" % (arm, lab, " ".join("g%d %d/%dfree" % (v["gpu"], v["used_mib"], v["free_mib"]) for v in m["vram"]), m.get("vmlck_mib")))
        for arm, lg in doc["residency"]["engine"].items():
            f = lg.get("facts", {})
            L.append("engine %s: load %s s, main card copies %s, tier %s/%s" % (arm, lg.get("load_s"), f.get("main_card_copies"), f.get("vram_expert_tier_last"), f.get("experts_per_layer")))
        for k, e in ents.items():
            dv = e["derived"]
            if e["valid"] and (dv.get("pcie_bytes_per_token") or dv.get("lend_mib") or e["gauges"].get("ex.copies_card0") is not None):
                L.append("%s: pcie %s B/token, lend %s MiB, reclaim %s MiB, copies c0/c1 %s/%s" % (k, dv.get("pcie_bytes_per_token"), dv.get("lend_mib"), dv.get("reclaim_mib"), e["gauges"].get("ex.copies_card0"), e["gauges"].get("ex.copies_card1")))
        if doc["errors"] or doc["skipped"]:
            L.append("## errors %s; skipped %s" % (doc["errors"], doc["skipped"]))
        L.append("top 5 phases overall: " + ", ".join("%s/%s %.0f ms" % (t["entry"].split(".")[0], t["id"], t["sum_ms"]) for t in top))
    if len(L) > 60:
        L = L[:59] + ["... %d more lines in slices/%s.json" % (len(L) - 59, owner)]
    return sj, "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("meta"); m.add_argument("--run-dir", required=True); m.add_argument("--cand", required=True); m.add_argument("--env", action="append", default=[]); m.add_argument("--flags", default="")
    m.add_argument("--expect", default="prefill,decode,long"); m.add_argument("--ref-arms", default="f2off"); m.add_argument("--repo", default=""); m.add_argument("--note", default="")
    b = sub.add_parser("build"); b.add_argument("--run-dir", required=True); b.add_argument("--trace", default=""); b.add_argument("--prev", default="auto"); b.add_argument("--no-index", action="store_true")
    s = sub.add_parser("show"); s.add_argument("--run-dir", required=True); s.add_argument("--owner", required=True)
    a = ap.parse_args()
    if a.cmd == "meta":
        cmd_meta(a)
    elif a.cmd == "build":
        cmd_build(a)
    else:
        print((Path(a.run_dir) / "slices" / (a.owner + ".md")).read_text(), end="")


if __name__ == "__main__":
    main()

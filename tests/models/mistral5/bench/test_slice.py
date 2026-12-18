#!/usr/bin/env python3
"""test_slice.py: the CPU-only test of the telemetry bench (no GPU, no engine).

    python3 tests/models/mistral5/bench/test_slice.py

1. fixtures/engine.log (M5PH lines of pf / dw / mtp / ev, an unknown id, a bad line) + rows built from its step markers (one INVALID row) -> run.json + slices/{A,B,C,lead}: shape, ownership,
   the invalid row has no delta and no QFN comparison, unknown ids kept, md <= 60 lines.
2. a second run -> deltas against the first (valid rows only), INDEX.tsv, runs/latest; a run with an ERROR row does not move runs/latest.
3. bench.py --mock end to end (mock_engine.py, the mock bridge): rows, refs-out, slices; MOCK_GARBAGE=1 must produce FAIL validity rows (skipped without ../../../../tools/batch_identity.py).
Prints PASS or FAIL lines; exit 0 only when all pass.
"""
import json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
import phase_parse  # noqa: E402

fails = 0


def check(ok, what, detail=""):
    global fails
    fails += 0 if ok else 1
    print("%s  %s%s" % ("PASS" if ok else "FAIL", what, "  (%s)" % detail if detail else ""), flush=True)


def validate(inst, sch, root, path="$"):
    """a tiny JSON Schema subset: type, required, properties, additionalProperties, enum, const, $ref (#/$defs/x)"""
    errs = []
    if "$ref" in sch:
        sch = root["$defs"][sch["$ref"].split("/")[-1]]
    ty = sch.get("type")
    if ty:
        names = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None), "number": (int, float), "integer": int}
        if not any(isinstance(inst, names[t]) for t in (ty if isinstance(ty, list) else [ty])):
            return ["%s: not %s" % (path, ty)]
    if "const" in sch and inst != sch["const"]:
        errs.append("%s: not %r" % (path, sch["const"]))
    if "enum" in sch and inst not in sch["enum"]:
        errs.append("%s: %r not in %s" % (path, inst, sch["enum"]))
    if isinstance(inst, dict):
        errs += ["%s: missing %s" % (path, k) for k in sch.get("required", []) if k not in inst]
        for k, s in sch.get("properties", {}).items():
            if k in inst:
                errs += validate(inst[k], s, root, path + "." + k)
        if isinstance(sch.get("additionalProperties"), dict):
            for k, v in inst.items():
                if k not in sch.get("properties", {}):
                    errs += validate(v, sch["additionalProperties"], root, path + "." + k)
    return errs


def span(data, name):
    b = data.index(("fixture-step %s begin\n" % name).encode()); b += len(("fixture-step %s begin\n" % name).encode())
    return b, data.index(("fixture-step %s end\n" % name).encode())


PASS_V = lambda h: {"verdict": "PASS", "reasons": [], "hash": h, "head": "ids 5,6,7", "head_ids": [5, 6, 7]}


def make_run(root, rid, boost=1.0, error=False, f2off_hash=None, no_off=False, id_fail=False):
    run = root / rid; run.mkdir(parents=True)
    shutil.copy(HERE / "fixtures" / "engine.log", run / "engine-A.log")
    data = (run / "engine-A.log").read_bytes()
    log = lambda n: dict(zip(("start", "end"), span(data, n)), file="engine-A.log")
    rows = [("load.A", "load", {"load_s": 160.0}, None, {"file": "engine-A.log", "start": 0, "end": len(data)}),
            ("prefill.cold4k", "prefill", {"prompt_tokens": 4096, "fresh_tokens": 4096, "reused": 0, "prompt_ms": 1900.0, "read_tok_s": 2150.0 * boost}, PASS_V("aaa"), log("prefill.cold4k")),
            ("prefill.warm4k", "prefill", {"prompt_tokens": 4096, "fresh_tokens": 1, "reused": 4095, "prompt_ms": 40.0, "read_tok_s": None}, PASS_V("aaa"), log("prefill.warm4k")),
            ("prefill.cold64k", "prefill", {"prompt_tokens": 65536, "fresh_tokens": 65536, "reused": 0, "prompt_ms": 30000.0, "read_tok_s": 2200.0},
             {"verdict": "FAIL", "reasons": ["token 7 is 30 of 32 ids", "greedy hash bbb differs from the cold run's ccc"], "hash": "bbb", "head": "ids 7,7,7", "head_ids": [7] * 32}, log("prefill.cold64k")),
            # arm A: phase ON decode rows (the breakdown): slower than the clean ones below
            ("decode.slots1.spec4", "decode", {"slots": 1, "spec": 4, "agg_tok_s": 70.0 * boost, "decode_tok_s": 72.0, "mtp_accept": 0.61, "tokens": 256, "generated": 256}, PASS_V("ddd"), log("decode.slots1.spec4")),
            ("decode.slots2.spec4", "decode", {"slots": 2, "spec": 4, "agg_tok_s": 105.0 * boost, "decode_tok_s": 108.0, "mtp_accept": 0.6, "tokens": 512}, PASS_V("eee"), log("decode.slots2.spec4")),
            ("long.s256k.decode", "long", {"prompt_tokens": 262144, "decode_tok_s": 30.0 * boost, "generated": 256}, PASS_V("fff"), log("long.s256k.decode")),
            ("residency.A.after_load", "residency", {"vram": [{"gpu": 0, "used_mib": 15000, "free_mib": 900}, {"gpu": 1, "used_mib": 14900, "free_mib": 1000}], "vmlck_mib": 4096.0, "vmrss_mib": 9000.0}, None, None)]
    if error:
        rows.append(("long.fill4x128k", "long", {}, None, None))
    if f2off_hash:
        rows.append(("prefill.cold4k", "prefill", {"prompt_tokens": 4096, "fresh_tokens": 4096, "reused": 0, "prompt_ms": 9000.0, "read_tok_s": 450.0}, PASS_V(f2off_hash), log("prefill.cold4k")))
    with open(run / "rows.jsonl", "w") as f:
        if not no_off:   # arm B4: phase OFF decode rows (no engine log lines), the headline S1 / S2m source
            for name, m in (("decode.slots1.spec4", {"slots": 1, "spec": 4, "agg_tok_s": 80.0 * boost, "decode_tok_s": 84.0, "mtp_accept": 0.62, "tokens": 256}),
                            ("decode.slots2.spec4", {"slots": 2, "spec": 4, "agg_tok_s": 120.0 * boost, "decode_tok_s": 125.0, "mtp_accept": 0.6, "tokens": 512})):
                v = PASS_V("ddd")
                if name == "decode.slots2.spec4":   # the unpinned timing arm: together != alone is INFO, the row stays valid
                    v["info"] = ["slot 1 together != alone (greedy 32 tokens; adaptive tier, not a verdict)"]
                f.write(json.dumps({"name": name, "scenario": "decode", "arm": "B4", "phase": "off", "status": "OK", "note": "", "params": {}, "metrics": m, "validity": v, "log": None, "t": 0}) + "\n")
        xm = lambda nm, owner, sc_name, agg, seed, st="OK": {"name": sc_name, "scenario": "decode", "arm": nm, "xarm": True, "owner": owner, "phase": "off", "status": st, "note": "budget" if st == "SKIP" else "", "params": {"seed": seed},
                                                              "metrics": {} if st == "SKIP" else {"slots": 1, "spec": 4, "agg_tok_s": agg * boost, "decode_tok_s": agg * boost + 3, "mtp_accept": 0.7, "tokens": 256},
                                                              "validity": None if st == "SKIP" else PASS_V("zzz"), "log": None if st == "SKIP" else log("decode.slots1.spec4"), "t": 0}
        for xr in (xm("p2m", "B", "decode.slots1.spec4", 90.0, "fixed"), xm("p2m-ns", "B", "decode.slots1.spec4", 88.0, "none"), xm("pa", "A", "decode.slots1.spec4", 85.0, "fixed"), xm("drawn", "B", "decode.slots4.spec4", 0, "none", "SKIP")):
            f.write(json.dumps(xr) + "\n")   # the extra arms of the plan's table (owner from the table, an extra-arm SKIP never makes the run incomplete)
        for n, bad in ((2, id_fail), (4, False)):   # arm ID: the pinned identity rows, a mismatch there is a FAIL
            v = PASS_V("iii"); v["verdict"] = "FAIL" if bad else "PASS"; v["reasons"] = ["slot 1 together != alone (greedy 32 tokens, pinned tier)"] if bad else []
            f.write(json.dumps({"name": "identity.slots%d" % n, "scenario": "identity", "arm": "ID", "phase": "off", "status": "OK", "note": "", "params": {}, "metrics": {"slots": n, "slots_differ": int(bad)}, "validity": v, "log": None, "t": 0}) + "\n")
        for name, sc, m, v, lg in rows:
            f.write(json.dumps({"phase": "on", "name": name, "scenario": sc, "arm": "f2off" if (f2off_hash and name == "prefill.cold4k" and v and v["hash"] == f2off_hash) else "A", "status": "ERROR" if name == "long.fill4x128k" else "OK", "note": "engine exited" if name == "long.fill4x128k" else "",
                                "params": {"label": "after_load"} if sc == "residency" else {}, "metrics": m, "validity": v, "log": lg, "t": 0}) + "\n")
    subprocess.run([sys.executable, str(HERE / "slice.py"), "meta", "--run-dir", str(run), "--cand", str(root), "--expect", "prefill,decode,long,identity", "--flags", "--gpu 0,1"], check=True)
    return run


def build(run, no_index=False):
    r = subprocess.run([sys.executable, str(HERE / "slice.py"), "build", "--run-dir", str(run)] + (["--no-index"] if no_index else []), capture_output=True, text=True)
    return r


def main():
    schema = json.loads((HERE / "schema.json").read_text())
    check(phase_parse.aggregate([{"k": "dw", "wall_ms": 10, "ph": {"dw.x": [1, 2.0, 2.0]}}])["phases"]["dw.x"]["share_wall"] == 0.2, "phase_parse: share_wall = sum_ms / wall_ms of the dw lines")
    with tempfile.TemporaryDirectory(prefix="m5n_bench_test_") as td:
        root = Path(td) / "runs"; root.mkdir()
        r1 = make_run(root, "cand-1-20261218T000000Z"); p = build(r1)
        check(p.returncode == 0 and "complete=True" in p.stdout, "run 1 builds and is complete", (p.stdout + p.stderr).strip()[-200:])
        d1 = json.loads((r1 / "run.json").read_text())
        errs = validate(d1, schema, schema)
        check(not errs, "run.json matches schema.json", "; ".join(errs[:3]))
        check(all((r1 / "slices" / (o + ext)).exists() for o in ("A", "B", "C", "lead") for ext in (".json", ".md")), "4 slices, json + md")
        check(len(d1["scenarios"]["prefill.cold4k"]["phases"]) >= 8 and "pf.mystery" in d1["scenarios"]["prefill.cold4k"]["phases"], "phases of a step parsed, the unknown id pf.mystery kept")
        check("pf.mystery" in d1["scenarios"]["prefill.cold4k"]["unknown"], "unknown ids listed")
        ph = d1["scenarios"]["prefill.cold4k"]["phases"]["pf.expert_gemm"]
        check(ph["n"] == 56 and abs(ph["sum_ms"] - 905.0) < 1e-6 and ph["windows"] == 2 and abs(ph["share_wall"] - 905.0 / 1910.0) < 1e-3, "pf.expert_gemm n/sum/windows/share", str(ph))
        check(d1["scenarios"]["long.s256k.decode"]["counters"].get("kv.miss") == 75 and d1["scenarios"]["long.s256k.decode"]["derived"]["pcie_bytes_per_token"] == round(9000000 / 256, 1), "kv counters and pcie bytes/token")
        check(d1["scenarios"]["long.s256k.decode"]["derived"]["reclaim_mib"] == 128.0 and d1["scenarios"]["prefill.cold4k"]["derived"]["lend_mib"] == 256.0, "lend / reclaim MiB from the counters")
        check(d1["scenarios"]["decode.slots1.spec4@phase-on"]["m5ph_lines"] == 3 and d1["scenarios"]["long.s256k.decode"]["m5ph_bad"] == 1, "line counts; a bad M5PH line is counted, not fatal")
        inv = d1["scenarios"]["prefill.cold64k"]
        check(not inv["valid"] and inv["qfn"] == {} and inv["delta"] == {} and d1["headline"]["prefill_cold64k_tok_s"] is None and d1["validity"]["fail"] == 1,
              "INVALID row: no QFN comparison, no delta, no headline number", json.dumps(d1["validity"])[:160])
        on, off = d1["scenarios"]["decode.slots1.spec4@phase-on"], d1["scenarios"]["decode.slots1.spec4"]
        check(on["phase"] == "on" and off["phase"] == "off" and on["arm"] == "A" and off["arm"] == "B4", "decode rows carry their phase label and arm")
        check(d1["headline"]["S1"] == 80.0 and d1["headline"]["S2m"] == 120.0 and d1["headline"]["mtp_accept_s1"] == 0.62, "headline S1 / S2m / MTP come from the phase-OFF rows (80 / 120 / 0.62, not the phase-on 70 / 105 / 0.61)", str(d1["headline"]))
        check(off["qfn"]["pct"] == round((80.0 - 75.5) / 75.5 * 100, 1) and off["qfn"]["now"] == 80.0 and on["qfn"] == {}, "the QFN delta comes from the phase-off row; the phase-on row has none", "%s | %s" % (off["qfn"], on["qfn"]))
        check(on["phases"] and "dw.router" in on["phases"] and not off["phases"], "the per-window breakdown (dw phases) belongs to the phase-on row")
        no_off = make_run(root, "noff-1-20261217T000000Z", no_off=True); build(no_off, no_index=True)
        dn = json.loads((no_off / "run.json").read_text())
        check(dn["headline"]["S1"] is None and dn["headline"]["S2m"] is None and dn["scenarios"]["decode.slots1.spec4@phase-on"]["qfn"] == {}, "no phase-off decode row: no headline S1, no QFN delta from the phase-on row")
        check(d1["residency"]["engine"]["A"]["facts"].get("vram_expert_tier_last") == 105 and d1["residency"]["engine"]["A"]["facts"].get("experts_per_layer") == 512, "the real engine line 'VRAM expert tier 9.48 GiB, 105 of 512 experts per layer' is parsed", str(d1["residency"]["engine"]["A"]["facts"]))
        xa, xn, xo = (d1["scenarios"].get("decode.slots1.spec4@" + n) or {} for n in ("p2m", "p2m-ns", "pa"))
        check(xa.get("xarm") and xa["owner"] == "B" and xa["phase"] == "off" and xa["valid"] and "decode.slots1.spec4" in d1["scenarios"] and d1["scenarios"]["decode.slots1.spec4"]["xarm"] is False,
              "an extra-arm row has its own key name@<arm> next to the base key", str(sorted(d1["scenarios"])))
        check(d1["headline"]["S1"] == 80.0 and d1["headline"]["mtp_accept_s1"] == 0.62 and xa["qfn"] == {} and xn["qfn"] == {}, "an extra-arm row is never a headline or QFN number (S1 stays the base 80.0)")
        check(xa["vs_base"]["agg_tok_s"]["pct"] == 12.5 and xa["vs_base"]["agg_tok_s"]["base"] == 80.0 and xa["derived"]["drafts"] == {"requests": 2, "accepted": 5, "offered": 9, "accept": round(5 / 9, 4)},
              "extra arm: delta vs the base row of the same slots/spec in this run, drafts accepted X of Y summed from its engine-log range", str((xa["vs_base"], xa["derived"].get("drafts"))))
        mdb, mda, mdl = ((r1 / "slices" / (o + ".md")).read_text() for o in ("B", "A", "lead"))
        check("decode.slots1.spec4@p2m " in mdb and "vs base agg +12.5%" in mdb and "drafts 5 of 9" in mdb and "[unseeded]" in mdb and "[extra arm, owner B]" in mdb and "decode.slots1.spec4@pa" not in mdb
              and "decode.slots1.spec4@pa" in mda and "@p2m" not in mda and "decode.slots1.spec4@p2m" in mdl and "decode.slots1.spec4@pa" in mdl, "extra-arm rows go to the owner the table names (and lead); unseeded / vs base / drafts are shown")
        check(d1["complete"] and "decode.slots4.spec4@drawn" in d1["skipped"], "an extra-arm SKIP row is listed but does not make the run incomplete")
        i2 = d1["scenarios"]["decode.slots2.spec4"]
        check(i2["valid"] and i2["validity"]["verdict"] == "PASS" and i2["info"] and "info:" in (r1 / "slices" / "B.md").read_text() and d1["validity"]["failed"] and all(not x["name"].startswith("decode.slots2.spec4") for x in d1["validity"]["failed"]),
              "a together != alone mismatch in a timing arm is INFO: the row stays valid, the slice shows it, it is not in the INVALID list", str(i2["info"]))
        check(d1["scenarios"]["identity.slots2"]["valid"] and d1["scenarios"]["identity.slots4"]["valid"] and "identity.slots4" in (r1 / "slices" / "B.md").read_text() and "identity.slots4" in (r1 / "slices" / "lead.md").read_text()
              and "identity.slots4" not in (r1 / "slices" / "A.md").read_text() and d1["complete"], "identity rows (arm ID, phase off): in the B and lead slices, the group is expected and present")
        idf = make_run(root, "idf-1-20261217T010000Z", id_fail=True); build(idf, no_index=True)
        di = json.loads((idf / "run.json").read_text())
        check(not di["scenarios"]["identity.slots2"]["valid"] and any(x["name"] == "identity.slots2" for x in di["validity"]["failed"]) and di["scenarios"]["identity.slots2"]["qfn"] == {} and di["scenarios"]["identity.slots2"]["delta"] == {},
              "a together != alone mismatch in the ID arm is a FAIL: identity.slots2 INVALID", str(di["validity"]["failed"])[:160])
        check("[phase-off]" in (r1 / "slices" / "B.md").read_text() and "[phase-on]" in (r1 / "slices" / "B.md").read_text() and "[phase-on]" in (r1 / "slices" / "A.md").read_text(), "step lines are labeled phase-on / phase-off")
        sl = {o: json.loads((r1 / "slices" / (o + ".json")).read_text()) for o in ("A", "B", "C", "lead")}
        own = lambda o, pre: all(e["owner"] == o if e["xarm"] else k.startswith(pre) for k, e in sl[o]["entries"].items())
        check(own("A", "prefill") and own("B", ("decode", "identity")) and own("C", "long"), "slice entries by owner scenario (an extra-arm row by the owner of the table)")
        ids = lambda o: {i for e in sl[o]["entries"].values() for i in e["phases"]}
        check(ids("A") and all(i.startswith("pf.") for i in ids("A")) and all(i.startswith("dw.") for i in ids("B")) and ids("C") and all(i.startswith(("kv.", "ex.")) for i in ids("C")), "slice phase ids by owner prefix", "%s %s %s" % (sorted(ids("A"))[:2], sorted(ids("B"))[:2], sorted(ids("C"))[:2]))
        check(len(sl["A"]["top5_phases"]) == 5 and sl["A"]["top5_phases"][0]["id"] == "pf.chunk", "top 5 phases by ms", str(sl["A"]["top5_phases"][:2]))
        mds = {o: (r1 / "slices" / (o + ".md")).read_text() for o in sl}
        check(all(len(t.splitlines()) <= 60 for t in mds.values()), "each md <= 60 lines", str({o: len(t.splitlines()) for o, t in mds.items()}))
        check("INVALID prefill.cold64k" in mds["A"] and "INVALID prefill.cold64k" in mds["lead"] and "prefill" not in mds["B"].split("## steps")[1].split("## top")[0], "INVALID row listed in A and lead, absent from B")
        check("vram A" in mds["lead"] and "Xid 0" in mds["lead"] and "headline" in mds["lead"], "lead slice: headline, Xid, residency")
        check((root / "latest").is_symlink() and os.readlink(root / "latest") == r1.name and (root / "INDEX.tsv").read_text().count("\n") == 2, "runs/latest -> run 1, INDEX.tsv header + 1 row")
        r2 = make_run(root, "cand-2-20261218T010000Z", boost=1.1); p = build(r2)
        d2 = json.loads((r2 / "run.json").read_text())
        dl = d2["scenarios"]["decode.slots1.spec4"]["delta"]["agg_tok_s"]
        check(d2["prev_run_id"] == r1.name and dl["pct"] == 10.0, "run 2: delta vs runs/latest (+10.0% agg tok/s)", str(dl))
        check(d2["scenarios"]["decode.slots1.spec4@phase-on"]["delta"]["agg_tok_s"]["pct"] == 10.0 and d2["scenarios"]["decode.slots1.spec4@phase-on"]["qfn"] == {}, "run 2: the phase-on row has its own delta vs the previous phase-on row, and still no QFN delta")
        check(d2["scenarios"]["decode.slots1.spec4@p2m"]["delta"]["agg_tok_s"]["pct"] == 10.0, "run 2: an extra-arm row has a delta vs the previous run's same key (+10.0%)")
        check(d2["scenarios"]["prefill.cold64k"]["delta"] == {}, "run 2: the INVALID row still has no delta")
        check(os.readlink(root / "latest") == r2.name and (root / "INDEX.tsv").read_text().count("\n") == 3, "runs/latest -> run 2, INDEX.tsv 2 rows")
        r3 = make_run(root, "cand-3-20261218T020000Z", error=True); p = build(r3)
        check("complete=False" in p.stdout and os.readlink(root / "latest") == r2.name, "an ERROR row: run not complete, runs/latest stays", p.stdout.strip()[-120:])
        r4 = make_run(root, "cand-4-20261218T030000Z", f2off_hash="zzz"); p = build(r4, no_index=True)
        d4 = json.loads((r4 / "run.json").read_text())
        check(not d4["scenarios"]["prefill.cold4k"]["valid"] and "prefill.cold4k@f2off" in d4["scenarios"] and any("f2off" in x for x in d4["scenarios"]["prefill.cold4k"]["validity"]["reasons"]),
              "a reference arm (f2off) with another greedy hash makes the main row INVALID", str(d4["scenarios"]["prefill.cold4k"]["validity"]["reasons"]))
        p = build(r2)
        check(json.loads((r2 / "run.json").read_text())["prev_run_id"] == r1.name or json.loads((r2 / "run.json").read_text())["prev_run_id"] is None, "re-slicing the latest run does not compare it with itself")

        # arms.py: the extra-arms table of the plan
        import importlib.util
        sp = importlib.util.spec_from_file_location("arms", HERE / "arms.py"); arms = importlib.util.module_from_spec(sp); sp.loader.exec_module(arms)
        tb = Path(td) / "arms.tsv"
        T = "\t".join
        E1, E2, E3 = "MISTRAL5_DRAFT_BATCH=1,MISTRAL5_SETTLE_BATCH=1", "MISTRAL5_DRAFT_BATCH=1,MISTRAL5_SETTLE_BATCH=1,MISTRAL5_MEASURED=1", "MISTRAL5_DRAWN=1,MISTRAL5_MEASURED=1"
        tb.write_text("\n".join(["# comment", T(["greedy", "B", "decode", "-", "1", "4", "0", "fixed", "off", "1"]), T(["p2", "B", "decode", E1, "2,4", "4", "1.0", "fixed", "off", "2"]),
                                  T(["p2m", "B", "decode", E2, "1,2,4", "4", "1.0", "fixed", "off", "5"]), T(["p2m-ns", "B", "decode", E2, "1,2,4", "4", "1.0", "none", "off", "5"]),
                                  T(["drawn", "B", "decode", E3, "1,2,4", "4", "1.0", "none", "off", "4"]), T(["drawn-t", "B", "decode", E3 + ",MISTRAL5_DRAW_TEMP=0.7", "1", "4", "1.0", "none", "off", "3"]),
                                  T(["bad", "B", "decode", "-", "1", "4", "1.0", "maybe", "off", "1"]), T(["A", "B", "decode", "-", "1", "4", "1.0", "fixed", "off", "1"]), "short\trow"]) + "\n")
        rows_, errs_ = arms.parse(str(tb))
        check([r["name"] for r in rows_] == ["greedy", "p2", "p2m", "p2m-ns", "drawn", "drawn-t"] and len(errs_) == 3, "arms table: comments skipped, 6 rows read, 3 bad rows (seed, reserved name, columns) reported not fatal", str(errs_))
        gs, dr = arms.plan(rows_, 100000)
        check(len(gs) == 5 and [g["into"] for g in gs].count("B4") == 1 and next(g for g in gs if g["into"] == "B4")["rows"][0]["name"] == "greedy"
              and next(len(g["rows"]) for g in gs if g["env"] and "MISTRAL5_MEASURED=1" in g["env"] and "MISTRAL5_DRAWN=1" not in g["env"]) == 2 and not dr,
              "arms: greedy (env -, phase off, spec 4) runs inside B4; p2m + p2m-ns share ONE engine load; 5 groups for 6 rows")
        check([g["best"] for g in gs] == sorted((g["best"] for g in gs), reverse=True), "arms: groups run in the order of their best priority (highest first)")
        gs, dr = arms.plan(rows_, 738)
        check(sorted(r["name"] for r in dr) == ["drawn-t", "greedy", "p2"] and sorted(r["name"] for g in gs for r in g["rows"]) == ["drawn", "p2m", "p2m-ns"] and sum(g["est"] for g in gs) <= 738,
              "arms: 738 s (no options): the lowest priorities are shed first (greedy 1, p2 2, drawn-t 3); p2m, p2m-ns, drawn stay", str([r["name"] for r in dr]))
        gs, dr = arms.plan(rows_, 72)
        check(not gs and len(dr) == 6, "arms: 72 s (--long): nothing fits, every row is a SKIP")
        p = subprocess.run([sys.executable, str(HERE / "arms.py"), "plan", "--table", str(tb), "--allow-s", "738"], capture_output=True, text=True)
        check(p.returncode == 0 and sum(1 for ln in p.stdout.splitlines() if ln.startswith("GROUP\t")) == 2 and "SKIP\tgreedy" in p.stdout and "ENV\tMISTRAL5_DRAWN" in p.stdout and p.stdout.count("ERR\t") == 3 and "EST\t" in p.stdout,
              "arms.py plan prints GROUP / SKIP / ENV / ERR / EST lines", p.stdout[-200:])
        p = subprocess.run([sys.executable, str(HERE / "arms.py"), "plan", "--table", str(Path(td) / "nope.tsv"), "--allow-s", "738"], capture_output=True, text=True)
        check(p.returncode == 0 and p.stdout.strip().startswith("EST\t0"), "arms: a missing table = no extra arms")

        if (ROOT / "tools" / "batch_identity.py").exists() and (ROOT / "data" / "bench" / "mistral5" / "prefill.ids").exists():
            out = Path(td) / "mock"; (out).mkdir()
            run = out / "mockcand-20261218T030000Z"
            base = [sys.executable, str(HERE / "bench.py"), "run", "--mock", "--arm", "A", "--spec", "4", "--env", "MISTRAL5_PHASE=1", "--scale", "0.01", "--repeats", "1", "--max-new", "24"]
            p = subprocess.run(base + ["--out-dir", str(run), "--scenario", "prefill,decode,long"], capture_output=True, text=True, timeout=300)
            check(p.returncode == 0, "bench.py --mock run (prefill, decode, long), phase on", (p.stdout + p.stderr)[-300:])
            offb = [sys.executable, str(HERE / "bench.py"), "run", "--mock", "--arm", "B4", "--phase", "off", "--spec", "4", "--scale", "0.01", "--repeats", "1", "--max-new", "24", "--out-dir", str(run), "--scenario", "decode"]
            p = subprocess.run(offb, capture_output=True, text=True, timeout=300)
            check(p.returncode == 0 and "M5PH" not in (run / "engine-B4.log").read_text() and "M5PH" in (run / "engine-A.log").read_text(), "bench.py --mock run, phase OFF arm B4: no M5PH lines in its log, some in arm A's", (p.stdout + p.stderr)[-200:])
            xr = [sys.executable, str(HERE / "bench.py"), "run", "--mock", "--arm", "x_greedy", "--phase", "off", "--spec", "4", "--scale", "0.01", "--repeats", "1", "--max-new", "24", "--out-dir", str(run), "--scenario", "-",
                  "--xrun", "greedy|B|1|0|fixed", "--xrun", "p2m-ns|B|1,2|1.0|none"]
            p = subprocess.run(xr, capture_output=True, text=True, timeout=300)
            rows_x = [json.loads(ln) for ln in (run / "rows.jsonl").read_text().splitlines()]
            gx = [r for r in rows_x if r.get("xarm") and r["arm"] == "greedy"]; nx = [r for r in rows_x if r.get("xarm") and r["arm"] == "p2m-ns"]
            check(p.returncode == 0 and len(gx) == 1 and len(nx) == 2 and gx[0]["owner"] == "B" and gx[0]["params"]["temperature"] == 0.0 and nx[0]["params"]["seed"] == "none" and all(r["validity"]["verdict"] == "PASS" for r in gx + nx)
                  and not any(r["scenario"] == "residency" and r["arm"] in ("greedy", "p2m-ns") for r in rows_x), "bench.py --xrun (scenario -): extra-arm rows under their own arm, temp 0 / unseeded recorded, validity PASS, no extra residency rows", (p.stdout + p.stderr)[-250:])
            check(not any("greedy" in k or "p2m" in k for sc in ("decode",) for k in json.loads((run / "refs-out" / "decode.json").read_text())) , "extra-arm rows never write a stored reference hash")
            p = subprocess.run(offb[:-4] + ["--arm", "Bx", "--out-dir", str(run), "--scenario", "decode", "--", "--exp", "phase_log=1"], capture_output=True, text=True, timeout=60)
            check(p.returncode != 0 and "phase off" in (p.stdout + p.stderr), "--phase off refuses phase_log in the engine arguments", (p.stdout + p.stderr)[-120:])
            p = subprocess.run([sys.executable, str(HERE / "bench.py"), "bridge", "--mock", "--out-dir", str(run), "--arm", "bridge"], capture_output=True, text=True, timeout=120)
            check(p.returncode == 0, "bench.py bridge --mock", (p.stdout + p.stderr)[-300:])
            p = subprocess.run([sys.executable, str(HERE / "bench.py"), "detok", "--mock", "--out-dir", str(run)], capture_output=True, text=True, timeout=60)
            check(p.returncode == 0 and "heads decoded" in p.stdout, "bench.py detok --mock", p.stdout.strip()[-100:])
            idb = [sys.executable, str(HERE / "bench.py"), "run", "--mock", "--arm", "ID", "--phase", "off", "--spec", "4", "--scale", "0.01", "--repeats", "1", "--max-new", "24", "--out-dir", str(run), "--scenario", "identity"]
            p = subprocess.run(idb + ["--", "--diag-tier-frozen", "--diag-tier-vram", "100"], capture_output=True, text=True, timeout=300)
            check(p.returncode == 0, "bench.py --mock run, arm ID (identity, pinned flags)", (p.stdout + p.stderr)[-200:])
            p = subprocess.run(idb[:-4] + ["--arm", "IDx", "--out-dir", str(run), "--scenario", "identity"], capture_output=True, text=True, timeout=60)
            check(p.returncode != 0 and "diag-tier-frozen" in (p.stdout + p.stderr), "scenario identity is refused without --diag-tier-frozen --diag-tier-vram in the engine arguments", (p.stdout + p.stderr)[-120:])
            rows = [json.loads(ln) for ln in (run / "rows.jsonl").read_text().splitlines()]
            names = {r["name"]: r for r in rows}
            cold = names["prefill.agent1k5_cold"]
            check(cold["metrics"]["reused"] == 0 and cold["validity"]["verdict"] == "PASS" and names["prefill.agent1k5_first"]["metrics"]["reused"] > 0 and names["prefill.agent1k5.warm"]["metrics"]["reused"] > 0,
                  "bridge arm: first (partial reuse), warm (reuse), a TRUE cold row with 0 reused tokens, PASS", str(cold["metrics"]))
            check(names["identity.slots2"]["validity"]["verdict"] == "PASS" and names["identity.slots4"]["validity"]["verdict"] == "PASS" and names["identity.slots4"]["metrics"]["slots_differ"] == 0, "mock identity rows: PASS, every slot together == alone")
            need = ["prefill.cold4k", "prefill.warm4k", "decode.slots1.spec4", "decode.slots4.spec4", "long.s256k.prefill", "long.s256k.decode", "long.fill4x128k", "prefill.agent1k5_first", "prefill.agent1k5_cold", "prefill.agent1k5.warm"]
            check(all(n in names and names[n]["status"] == "OK" for n in need), "mock rows for every scenario", str([n for n in need if n not in names or names[n]["status"] != "OK"]))
            check(all(r["validity"]["verdict"] == "PASS" for r in rows if r["validity"]), "mock run: every validity PASS", str([(r["name"], r["validity"]["reasons"]) for r in rows if r["validity"] and r["validity"]["verdict"] != "PASS"])[:300])
            check(all(r["validity"]["hash"] and r["validity"]["head"] for r in rows if r["validity"]), "every judged row has a head and a greedy hash")
            check((run / "refs-out" / "prefill.json").exists() and (run / "refs-out" / "decode.json").exists(), "refs-out/<scenario>.json written")
            subprocess.run([sys.executable, str(HERE / "slice.py"), "meta", "--run-dir", str(run), "--cand", str(root), "--expect", "prefill,decode,long,identity"], check=True)
            p = build(run)
            md = json.loads((run / "run.json").read_text())
            xg = md["scenarios"].get("decode.slots1.spec4@greedy") or {}
            check(xg.get("xarm") and xg["vs_base"] and xg["derived"].get("drafts", {}).get("requests", 0) > 0 and md["headline"]["S1"] == md["scenarios"]["decode.slots1.spec4"]["metrics"]["agg_tok_s"], "mock run: the greedy extra row has vs_base and drafts from the engine log, the headline stays the base row", str(xg.get("derived")))
            check(p.returncode == 0 and md["complete"] and md["headline"]["S1"] and md["scenarios"]["decode.slots2.spec4@phase-on"]["phases"].get("dw.router") and not md["scenarios"]["decode.slots2.spec4"]["phases"], "mock run slices (complete, S1 from the phase-off arm, dw phases from the phase-on arm)", p.stdout.strip()[-150:])
            cr = Path(td) / "mockcr" / "mockcr-20261218T050000Z"; cr.parent.mkdir()
            p = subprocess.run([sys.executable, str(HERE / "bench.py"), "bridge", "--mock", "--out-dir", str(cr), "--arm", "bridge"], capture_output=True, text=True, env=dict(os.environ, MOCK_COLD_REUSE="1"), timeout=120)
            rows = {json.loads(ln)["name"]: json.loads(ln) for ln in (cr / "rows.jsonl").read_text().splitlines()}
            c = rows["prefill.agent1k5_cold"]
            check(c["validity"]["verdict"] == "FAIL" and any("not a prefix miss" in x for x in c["validity"]["reasons"]) and rows["prefill.agent1k5_first"]["validity"]["verdict"] == "PASS",
                  "a cold row with reused tokens is INVALID ('not a prefix miss'); the first-send row is not", str(c["validity"]["reasons"])[:150])
            dv = Path(td) / "mockdv" / "mockdv-20261218T060000Z"; dv.parent.mkdir()
            env = dict(os.environ, MOCK_DIVERGE="1")
            p1 = subprocess.run(base + ["--out-dir", str(dv), "--scenario", "decode"], capture_output=True, text=True, env=env, timeout=300)
            p2 = subprocess.run(idb + ["--out-dir", str(dv), "--", "--diag-tier-frozen", "--diag-tier-vram", "100"], capture_output=True, text=True, env=env, timeout=300)
            rows = {json.loads(ln)["name"]: json.loads(ln) for ln in (dv / "rows.jsonl").read_text().splitlines()}
            dec, idn = rows["decode.slots2.spec4"], rows["identity.slots2"]
            check(p1.returncode == 0 and dec["validity"]["verdict"] == "PASS" and dec["validity"]["info"] and "together != alone" in dec["validity"]["info"][0],
                  "MOCK_DIVERGE, timing arm: together != alone is INFO (verdict PASS)", str(dec["validity"])[:200])
            check(p2.returncode == 0 and idn["validity"]["verdict"] == "FAIL" and any("together != alone" in x for x in idn["validity"]["reasons"]) and idn["metrics"]["slots_differ"] >= 1,
                  "MOCK_DIVERGE, ID arm: together != alone is a FAIL", str(idn["validity"])[:200])
            bad = Path(td) / "mockbad" / "mockbad-20261218T040000Z"; bad.parent.mkdir()
            env = dict(os.environ, MOCK_GARBAGE="1")
            p = subprocess.run(base + ["--out-dir", str(bad), "--scenario", "prefill"], capture_output=True, text=True, env=env, timeout=300)
            rows = [json.loads(ln) for ln in (bad / "rows.jsonl").read_text().splitlines()]
            warm = [r for r in rows if r["name"] == "prefill.warm4k"]
            check(warm and warm[0]["validity"]["verdict"] == "FAIL" and any("repeated" in x or "token 7" in x for x in warm[0]["validity"]["reasons"]) and any("differs" in x for x in warm[0]["validity"]["reasons"]),
                  "MOCK_GARBAGE: the warm row FAILs (repeated token + hash differs from the cold run)", str(warm[0]["validity"]["reasons"] if warm else rows)[:200])
        else:
            print("INFO  tools/batch_identity.py or the fixtures are not there: the mock engine part is skipped")
    print("test_slice: " + ("PASS" if fails == 0 else "FAIL (%d)" % fails))
    return 0 if fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

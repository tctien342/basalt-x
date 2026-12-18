#!/usr/bin/env python3
"""arms.py: the optional extra decode arms table of plan-bench.sh (owners ask for env-flag arms per candidate; one mechanism, no per-owner code). Stdlib only.

    arms.py plan --table FILE --allow-s N       the engine groups to run and the rows shed to fit N seconds, as tab-separated lines (see below)

Table (tab-separated, `#` comments, a missing file = no extra arms), 10 columns:
    name  owner(A|B|C|lead)  scenario(decode)  env(KEY=V,KEY=V or -)  slots(1,2,4)  spec(4|1)  temp(1.0|0)  seed(fixed|none)  phase(on|off)  priority(int, 1 = dropped first when short)
  seed fixed = the bench's fixed seed (1000 + slot); none = no seed in the request (MISTRAL5_DRAWN only runs unseeded; such rows keep only the garbage checks, labeled [unseeded]).
One engine load per distinct (env, spec, phase): rows that share them run in the same engine; env `-` + phase off + spec 4 (1) runs inside the base B4 (B1) arm, no load.
Rows are shed lowest priority first (a later table row first on a tie) until the estimate fits N seconds; the groups run in the order of their best priority (highest first).
Output lines:  GROUP into arm env spec phase est_s best_prio names xruns | SKIP name reason | ENV key | ERR line message | EST kept_s kept dropped
  into = B4|B1|- ; xruns = space separated `name|owner|slots|temp|seed` (bench.py run --xrun).
"""
import argparse, re, sys

LOAD_S = 183          # an engine load (~2.7 min) + the stop / restart between arms
PER_SLOTS_S = 30      # one slot count of the decode timing (3 repeats of 256 tokens + the greedy references)
WARM_S = 20
RESERVED = {"A", "B4", "B1", "C", "D", "ID", "f2off", "long512", "nsys", "base", "bridge"}
OWNERS = ("A", "B", "C", "lead")


def parse(path):
    rows, errs = [], []
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return rows, errs
    seen = set()
    for i, ln in enumerate(lines, 1):
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        f = ln.rstrip("\n").split("\t")
        bad = None
        if len(f) != 10:
            bad = "%d columns, 10 wanted" % len(f)
        else:
            name, owner, sc, env, slots, spec, temp, seed, phase, prio = [x.strip() for x in f]
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,20}", name) or name in RESERVED or name in seen:
                bad = "name %r invalid, reserved or repeated" % name
            elif owner not in OWNERS:
                bad = "owner %r not in A|B|C|lead" % owner
            elif sc != "decode":
                bad = "scenario %r (only decode)" % sc
            elif env != "-" and not all(re.fullmatch(r"[A-Z][A-Z0-9_]*=[^\s,]*", kv) for kv in env.split(",")):
                bad = "env %r is not KEY=V,KEY=V or -" % env
            elif not re.fullmatch(r"\d+(,\d+)*", slots) or not set(map(int, slots.split(","))) <= {1, 2, 4}:
                bad = "slots %r (1, 2, 4)" % slots
            elif spec not in ("1", "4"):
                bad = "spec %r (1|4)" % spec
            elif temp not in ("1.0", "0"):
                bad = "temp %r (1.0|0)" % temp
            elif seed not in ("fixed", "none"):
                bad = "seed %r (fixed|none)" % seed
            elif phase not in ("on", "off"):
                bad = "phase %r (on|off)" % phase
            elif not re.fullmatch(r"\d+", prio):
                bad = "priority %r is not an integer" % prio
        if bad:
            errs.append((i, bad)); continue
        seen.add(name)
        rows.append({"i": len(rows), "name": name, "owner": owner, "env": [] if env == "-" else sorted(env.split(",")), "slots": slots, "spec": int(spec), "temp": temp, "seed": seed, "phase": phase, "prio": int(prio)})
    return rows, errs


def groups(rows):
    g = {}
    for r in rows:
        g.setdefault((tuple(r["env"]), r["spec"], r["phase"]), []).append(r)
    out = []
    for (env, spec, phase), rs in g.items():
        into = ("B4" if spec == 4 else "B1") if (not env and phase == "off") else "-"
        est = (0 if into != "-" else LOAD_S) + sum(PER_SLOTS_S * len(r["slots"].split(",")) + WARM_S for r in rs)
        out.append({"env": list(env), "spec": spec, "phase": phase, "into": into, "rows": rs, "est": est, "best": max(r["prio"] for r in rs), "first": min(r["i"] for r in rs)})
    out.sort(key=lambda x: (-x["best"], x["first"]))
    return out


def plan(rows, allow_s):
    kept, dropped = list(rows), []
    while kept and sum(g["est"] for g in groups(kept)) > allow_s:
        v = min(kept, key=lambda r: (r["prio"], -r["i"]))
        kept.remove(v); dropped.append(v)
    return groups(kept), dropped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("--table", required=True); p.add_argument("--allow-s", type=int, required=True)
    a = ap.parse_args()
    rows, errs = parse(a.table)
    for i, m in errs:
        print("ERR\t%d\t%s" % (i, m))
    gs, dropped = plan(rows, a.allow_s)
    for g in gs:
        names = [r["name"] for r in g["rows"]]
        print("GROUP\t%s\tx_%s\t%s\t%d\t%s\t%d\t%d\t%s\t%s" % (g["into"], names[0], " ".join(g["env"]) or "-", g["spec"], g["phase"], g["est"], g["best"], ",".join(names),
                                                              " ".join("%s|%s|%s|%s|%s" % (r["name"], r["owner"], r["slots"], r["temp"], r["seed"]) for r in g["rows"])))
    for r in sorted(dropped, key=lambda r: r["i"]):
        print("SKIP\t%s\tshed: priority %d, the plan has %d s for extra arms" % (r["name"], r["prio"], max(a.allow_s, 0)))
    keys = sorted({kv.split("=")[0] for g in gs for kv in g["env"]})
    for k in keys:
        print("ENV\t" + k)
    print("EST\t%d\t%s\t%s" % (sum(g["est"] for g in gs), ",".join(r["name"] for g in gs for r in g["rows"]) or "-", ",".join(r["name"] for r in dropped) or "-"))


if __name__ == "__main__":
    main()

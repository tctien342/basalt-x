#!/usr/bin/env python3
"""phase_parse.py: parse the engine log's `M5PH ` lines into per-range aggregates. Stdlib only.

    phase_parse.py LOG [--start N --end M] [--out FILE]      aggregate of the byte range [N, M) of LOG (default: all) as JSON

A line is `M5PH {json}` (a log prefix before it is fine): {"v":1,"k":"dw|pf|mtp|ev","seq","t","slot","rows","segs","pos","wall_ms",
"ph":{id:[n,sum_ms,max_ms]},"c":{id:n},"g":{id:v}}. Unknown ids and keys are kept. A line that is not valid JSON is counted in `bad`.
aggregate() returns {"lines","bad","kinds":{k:{"lines","wall_ms"}},"phases":{id:{n,windows,sum_ms,p50_ms,p90_ms,max_ms,share_wall}},
"counters":{id:sum},"gauges":{id:last},"gauges_max":{id:max},"unknown":[ids not in KNOWN]}.
share_wall = sum_ms / the wall_ms of the lines of the kinds the id's group is measured in (GROUP_KINDS); nested phases do not add up to 1.
"""
import argparse, json, re, sys

PREFIX = "M5PH "
KNOWN = set("""pf.begin pf.lend pf.stage_h2d pf.peer_launch pf.peer_join pf.p2p_rows pf.router pf.expert_gemm pf.gdp pf.sdsa pf.dense
pf.kv_write pf.end_reclaim pf.chunk pf.cpu_rows dw.stage dw.embed dw.gdp dw.sdsa_idx dw.kvt_select dw.kvt_fetch dw.sdsa_attend dw.router
dw.experts_gpu0 dw.experts_peer dw.experts_cpu dw.shared dw.head dw.sample dw.settle dw.mtp_draft dw.verify_accept dw.graph_launch
dw.graph_capture dw.host_gap kv.ensure kv.trim kv.lend kv.reclaim kv.hits_sink kv.hits_ring kv.hits_lru kv.miss kv.bytes_pcie
ex.promote ex.copies_card0 ex.copies_card1""".split())
GROUP_KINDS = {"pf": ("pf",), "dw": ("dw",)}          # every other group (kv, ex, unknown): all kinds
ALL_KINDS = ("dw", "pf", "mtp", "ev")


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    i = (len(xs) - 1) * q
    lo = int(i)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


def records(data):
    """-> (list of dict, bad count) from a bytes/str slice of a log"""
    if isinstance(data, bytes):
        data = data.decode("utf8", "replace")
    out, bad = [], 0
    for ln in data.splitlines():
        i = ln.find(PREFIX)
        if i < 0:
            continue
        try:
            o = json.loads(ln[i + len(PREFIX):])
            if not isinstance(o, dict):
                raise ValueError
            out.append(o)
        except ValueError:
            bad += 1
    return out, bad


def aggregate(recs, bad=0):
    kinds, ph, cnt, gau, gmax = {}, {}, {}, {}, {}
    for r in recs:
        k = r.get("k", "?")
        kd = kinds.setdefault(k, {"lines": 0, "wall_ms": 0.0})
        kd["lines"] += 1
        kd["wall_ms"] += float(r.get("wall_ms") or 0.0)
        for pid, v in (r.get("ph") or {}).items():
            p = ph.setdefault(pid, {"n": 0, "wins": [], "max": 0.0})
            p["n"] += int(v[0]); p["wins"].append(float(v[1])); p["max"] = max(p["max"], float(v[2]) if len(v) > 2 else float(v[1]))
        for cid, v in (r.get("c") or {}).items():
            cnt[cid] = cnt.get(cid, 0) + v
        for gid, v in (r.get("g") or {}).items():
            gau[gid] = v
            gmax[gid] = max(gmax.get(gid, v), v)
    phases = {}
    for pid, p in sorted(ph.items()):
        grp = pid.split(".")[0]
        den = sum(kinds[k]["wall_ms"] for k in GROUP_KINDS.get(grp, ALL_KINDS) if k in kinds)
        s = sum(p["wins"])
        phases[pid] = {"n": p["n"], "windows": len(p["wins"]), "sum_ms": round(s, 3), "p50_ms": round(pct(p["wins"], .5), 3),
                       "p90_ms": round(pct(p["wins"], .9), 3), "max_ms": round(p["max"], 3), "share_wall": round(s / den, 4) if den > 0 else None}
    return {"lines": len(recs), "bad": bad, "kinds": {k: {"lines": v["lines"], "wall_ms": round(v["wall_ms"], 3)} for k, v in kinds.items()},
            "phases": phases, "counters": cnt, "gauges": gau, "gauges_max": gmax, "unknown": sorted(i for i in list(ph) + list(cnt) + list(gau) if i not in KNOWN)}


def parse_range(path, start=0, end=None):
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read() if end is None else f.read(max(0, end - start))
    recs, bad = records(data)
    return aggregate(recs, bad)


DRAFTS = re.compile(rb"drafts accepted (\d+) of (\d+)")


def drafts_in_range(path, start=0, end=None):
    """the engine's per-request `drafts accepted X of Y` lines of the byte range, summed: {"requests","accepted","offered","accept"}"""
    with open(path, "rb") as f:
        f.seek(start)
        data = f.read() if end is None else f.read(max(0, end - start))
    ms = DRAFTS.findall(data)
    acc, off = sum(int(a) for a, _ in ms), sum(int(b) for _, b in ms)
    return {"requests": len(ms), "accepted": acc, "offered": off, "accept": round(acc / off, 4) if off else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log"); ap.add_argument("--start", type=int, default=0); ap.add_argument("--end", type=int); ap.add_argument("--out")
    a = ap.parse_args()
    res = parse_range(a.log, a.start, a.end)
    (open(a.out, "w") if a.out else sys.stdout).write(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()

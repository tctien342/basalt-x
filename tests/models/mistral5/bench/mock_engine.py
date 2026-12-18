#!/usr/bin/env python3
"""mock_engine.py: a CPU stand-in for the engine's stdin protocol (GEN / BGEN / QUIT) that writes M5PH lines on stderr. For bench.py --mock and the dry plan only:
no model, deterministic tokens (greedy: a hash of the prompt and the position; sampled: seeded), invented timings. Env MOCK_GARBAGE=1: a re-sent prompt (reused > 0) answers
a repeated token (the validity gate must FAIL it). Stdlib only."""
import hashlib, json, os, select, sys, time

seq = 0
seen = set()
GARBAGE = os.environ.get("MOCK_GARBAGE") == "1"
DIVERGE = os.environ.get("MOCK_DIVERGE") == "1"   # greedy tokens of batch slot 1 differ from the solo run (an unpinned expert tier)
buf = b""


def have_line():
    global buf
    if b"\n" in buf:
        return True
    return bool(select.select([0], [], [], 0)[0])


def read_line(block=True):
    global buf
    while b"\n" not in buf:
        if not block and not select.select([0], [], [], 0)[0]:
            return None
        d = os.read(0, 1 << 20)
        if not d:
            return "QUIT"
        buf += d
    ln, buf = buf.split(b"\n", 1)
    return ln.decode()


def m5ph(k, slot, rows, pos, wall, ph, c=None):
    global seq
    if os.environ.get("MISTRAL5_PHASE") != "1":   # the recorder is off unless asked (a phase-off arm has no M5PH lines)
        return
    seq += 1
    g = {"ex.copies_card0": 108, "ex.copies_card1": 96}
    sys.stderr.write("M5PH " + json.dumps({"v": 1, "k": k, "seq": seq, "t": int(time.time() * 1000), "slot": slot, "rows": rows, "segs": 1, "pos": pos,
                                           "wall_ms": round(wall, 3), "ph": ph, "c": c or {}, "g": g}) + "\n")
    sys.stderr.flush()


def parse(line):
    f = line.split()
    kv = {}
    for t in f:
        if "=" in t and not t[0].isdigit():
            kv[t.split("=")[0]] = t.split("=", 1)[1]
    ids = [int(x) for x in f[-1].split(",") if x.strip().isdigit()] if "," in f[-1] or f[-1].isdigit() else []
    return f, kv, ids


def toks(ids, n, kv, off=0):
    if float(kv.get("temperature", "1")) == 0:
        h = hashlib.sha256(("%d,%s" % (len(ids), ids[:8] + ids[-8:])).encode()).digest()
        base = int.from_bytes(h[:4], "big")
        return [1000 + (base + 7919 * (i + off)) % 250000 for i in range(n)]
    sd = int(kv.get("seed", "0"))
    return [1000 + (sd * 2654435761 + (i + off) * 40503 * 7 + len(ids) * 31 + (i + off) ** 2) % 250000 for i in range(n)]


def prefill(ids, resume):
    fresh = max(0, len(ids) - resume)
    t0 = time.time()
    pos = resume
    while pos < len(ids):
        rows = min(4096, len(ids) - pos)
        time.sleep(rows / 4.0e6)
        w = rows / 2000.0
        m5ph("pf", 0, rows, pos + rows, w, {"pf.router": [28, w * .08, .05], "pf.expert_gemm": [28, w * .6, .9], "pf.stage_h2d": [28, w * .15, .2],
                                           "pf.sdsa": [8, w * .05, .1], "pf.chunk": [1, w, w], "pf.mystery": [1, .1, .1]}, {"pf.stage_h2d": rows * 4096})
        pos += rows
    return fresh, (time.time() - t0) * 1000.0


def window(slot, rows, pos):
    time.sleep(0.001)
    w = 13.0
    m5ph("dw", slot, rows, pos, w, {"dw.router": [28, .9, .05], "dw.experts_gpu0": [28, 3.1, .2], "dw.experts_peer": [28, 2.2, .2], "dw.sdsa_attend": [8, 1.0, .2],
                                    "dw.head": [1, .6, .6], "dw.mtp_draft": [1, 1.4, 1.4], "dw.host_gap": [1, .8, .8]}, {"kv.miss": 3, "kv.bytes_pcie": 20000})


def main():
    sys.stderr.write("main card copies 108 (500 MiB free as the tier opened)\nVRAM expert tier 108 of 512 experts per layer\n")
    sys.stdout.write("INFO mock=1\nREADY\n"); sys.stdout.flush()
    live = {}      # slot -> dict(left, ids, kv, acc, off, n, pos, win)
    while True:
        line = None
        if live and not have_line():
            pass
        else:
            line = read_line()
        if line is None:
            for b in list(live):
                s = live[b]
                k = min(3, s["left"])
                nt = toks(s["ids"], k, s["kv"], s["n"])
                if DIVERGE and b == 1 and float(s["kv"].get("temperature", "1")) == 0:
                    nt = [t + 1 for t in nt]
                s["out"] += nt; s["n"] += k; s["left"] -= k; s["win"] += 1; s["off"] += 3; s["acc"] += k - 1
                sys.stdout.write("BT %d %s\n" % (b, " ".join(map(str, s["out"][-k:]))))
                window(b, 4, len(s["ids"]) + s["n"])
                if s["left"] <= 0:
                    sys.stdout.write("BDONE %d %d length %.1f %d %d %d\n" % (b, s["n"], s["win"] * 13.0, s["acc"], s["off"], s["win"]))
                    sys.stderr.write("basalt serve: finished, %d generated in 1 ms (1.0 tok/s), drafts accepted %d of %d, 0 checkpoints\n" % (s["n"], s["acc"], s["off"])); sys.stderr.flush(); del live[b]
            sys.stdout.flush()
            continue
        if line == "QUIT":
            return
        f, kv, ids = parse(line)
        if f[0] not in ("GEN", "BGEN"):
            sys.stdout.write("ERR unknown %s\n" % f[0]); sys.stdout.flush(); continue
        solo = f[0] == "GEN"
        slot = 0 if solo else int(f[1]); max_new = int(f[1 if solo else 2])
        key = tuple(ids)
        resume = len(ids) - 1 if key in seen else 0
        seen.add(key)
        fresh, pms = prefill(ids, resume)
        sys.stdout.write("REUSED %d\n" % resume)
        out = toks(ids, max_new, kv)
        if GARBAGE and resume > 0:
            out = [7] * max_new
        if solo:
            t0 = time.time()
            for i in range(0, max_new, 3):
                for t in out[i:i + 3]:
                    sys.stdout.write("T %d\n" % t)
                window(0, 4, len(ids) + i)
            sys.stdout.write("DONE %d %d %.1f %.1f length %d %d %d\n" % (max_new, len(ids), pms, (time.time() - t0) * 1000, max_new * 2 // 3, max_new, resume))
            sys.stderr.write("basalt serve: finished, %d generated in 1 ms (1.0 tok/s), drafts accepted %d of %d, 0 checkpoints\n" % (max_new, max_new * 2 // 3, max_new)); sys.stderr.flush()
        else:
            sys.stdout.write("T %d\nBADM %d 1\n" % (out[0], slot))
            if DIVERGE and slot == 1 and float(kv.get("temperature", "1")) == 0:
                out = [t + 1 for t in out]
            live[slot] = {"left": max_new - 1, "ids": ids, "kv": kv, "acc": 0, "off": 0, "n": 1, "pos": len(ids), "win": 0, "out": out[:1]}
            if max_new == 1:
                sys.stdout.write("BDONE %d 1 length 0.0 0 0 0\n" % slot); del live[slot]
        sys.stdout.flush()


if __name__ == "__main__":
    main()

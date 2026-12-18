#!/usr/bin/env python3
"""bench.py: the Mistral 5 Nano telemetry bench driver (engine-direct stdin protocol + one bridge arm). Stdlib only; the engine is started HERE and stopped before the
step returns (the plan frees the GPU first and never runs a second engine). Output: OUT/rows.jsonl (one JSON row per timed step, see README.md), OUT/engine-<arm>.log
(the engine's stderr: M5PH lines, parsed later by phase_parse.py through each row's byte range), OUT/refs-out/<scenario>.json (greedy hashes of this run).

  bench.py run     --scenario prefill,decode,long,long512,nsys --arm A --out-dir D (--engine BIN --model PACK | --mock) [options] [-- ENGINE ARGS]
  bench.py bridge  --base URL | --mock --out-dir D [--arm bridge] [--engine-log LIVE.log --log-name NAME]    the 1.5K agent prompt, cold + warm, through the bridge (real TTFT)
  bench.py detok   --out-dir D --base URL | --mock     fills the text head of the rows from the bridge's /detokenize and re-judges their validity
  bench.py snap    --out-dir D --arm A --label L [--pid P]    a residency row (nvidia-smi + the process's VmLck) for an engine the plan started
  bench.py selftest

Scenarios (one engine per `run`; the plan picks the engine arguments):
  prefill  cold + warm re-send of a 4K and a 64K prompt (steps cold4k,warm4k,cold64k,warm64k; --steps to pick). Each request is greedy, 32 new tokens: the timing and the validity reference in one.
  decode   --slots 1,2,4 (default): 3 x (256 tokens, temperature 1.0, min_p 0.005, seed fixed) of 1024-token fixture prompts, one per slot; then the greedy 32-token alone and together (INFO only).
  --xrun NAME|OWNER|SLOTS|TEMP|SEED (repeatable; --scenario - for none): after the scenarios, decode again in the same engine for an extra arm of the plan's table (arms.py): rows keep their name, arm = NAME, xarm = true, owner = OWNER.
  identity --id-slots 2,4: ONLY in an engine run with `--diag-tier-frozen --diag-tier-vram 100` (the repo's batch_gpu_test pinning: one expert placement for alone and together): the greedy 32-token
           reference of each prompt alone, then the slots together; FAIL when any slot differs. This is the only together = alone verdict.
  long     one slot at 256K (cold greedy, warm sampled decode with the tier counters, warm greedy) + 4 slots filled to 128K each (greedy 256 tokens). Needs `--kv-host-cells` in the engine args.
  long512  4 slots filled to 520000 tokens each (release candidate; a fresh engine; the plan runs it for --long).
  nsys     (--nsys-session NAME; the engine runs under `nsys launch`) one 4K prefill and 192 decode tokens (~64 windows) captured: rows in scenario `nsys`, never timing rows.
Validity (every prefill/decode/long row): the head of the output, the hash of its greedy ids, and a verdict: FAIL on <unk>/id 0, ids out of the vocabulary, a token repeated in more than half
of the output, mostly control tokens, empty output, U+FFFD / non-printable text; FAIL when the greedy hash differs from the in-run reference (warm = cold; together = alone in the identity scenario) or from
--ref-dir/<scenario>.json. In the timing arms (decode) the expert tier adapts, the placement differs between runs and greedy diverges legitimately: together != alone and the stored hash are
recorded as validity.info and never make a row INVALID. A FAIL row is invalid: slice.py never reports it as a win.
"""
import argparse, atexit, ctypes, hashlib, http.client, http.server, importlib.util, json, os, re, shlex, signal, statistics, subprocess, sys, threading, time, unicodedata, urllib.parse
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("BENCH_REPO") or HERE.parents[3])   # the source tree: tools/batch_identity.py, data/bench/mistral5
VOCAB, UNK, CONTROL_MAX = 262144, 0, 1000
GREEDY, SAMPLED = "temperature=0", "temperature=1.0 min_p=0.005 seed=%d"
SAMPLED_NS = "temperature=1.0 min_p=0.005"   # no seed in the request (MISTRAL5_DRAWN only runs unseeded)
NSYS = "/usr/local/bin/nsys"
_ENGINES = []


def kill_all(*_):
    for e in _ENGINES:
        try:
            e.p.kill()
        except Exception:  # noqa: BLE001
            pass


atexit.register(kill_all)
for _s in (signal.SIGTERM, signal.SIGINT):
    signal.signal(_s, lambda *a: (kill_all(), sys.exit(143)))


def die_with_parent():
    try:
        ctypes.CDLL("libc.so.6").prctl(1, signal.SIGKILL)   # PR_SET_PDEATHSIG
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ validity
def hash_ids(ids):
    return hashlib.sha1((",".join(map(str, ids))).encode()).hexdigest()[:12]


def check_ids(ids):
    r = []
    if not ids:
        return ["empty output"]
    if any(t < 0 or t >= VOCAB for t in ids):
        r.append("id outside the vocabulary")
    if UNK in ids:
        r.append("unk id 0 in the output")
    if len(ids) >= 8:
        t, c = Counter(ids).most_common(1)[0]
        if c > len(ids) / 2:
            r.append("token %d is %d of %d ids" % (t, c, len(ids)))
        ctl = sum(1 for x in ids if x < CONTROL_MAX)
        if ctl > len(ids) / 2:
            r.append("%d of %d ids are control tokens" % (ctl, len(ids)))
    return r


def check_text(s):
    r = []
    if not s.strip():
        return ["empty text"]
    if "\ufffd" in s:
        r.append("U+FFFD in the text")
    if "<unk>" in s:
        r.append("<unk> in the text")
    if any(unicodedata.category(c) in ("Cc", "Cs", "Co", "Cn") and c not in "\n\t\r" for c in s):
        r.append("non-printable characters")
    body = [c for c in s if not c.isspace()]
    if len(body) >= 16 and Counter(body).most_common(1)[0][1] > len(body) / 2:
        r.append("one character is over half of the text")
    return r


def judge(ids=None, text=None, ref=None, ref_what="", extra=()):
    """-> validity dict. ids = the greedy ids to hash (<= 32) / the output ids to check; text = the output text (bridge arm or detok)"""
    reasons = list(extra)
    h = None
    if ids is not None:
        reasons += check_ids(ids)
        h = hash_ids(ids[:32])
    if text is not None:
        reasons += check_text(text)
        h = h or hashlib.sha1(text.encode()).hexdigest()[:12]
    if ref and h and h != ref:
        reasons.append("greedy hash %s differs from %s %s" % (h, ref_what, ref))
    return {"verdict": "FAIL" if reasons else "PASS", "reasons": reasons, "hash": h,
            "head": (text or "")[:80].replace("\n", " ") if text is not None else "ids " + ",".join(map(str, (ids or [])[:12])),
            "head_ids": list(ids[:32]) if ids is not None else None}


# ------------------------------------------------------------------ prompts
def load_pool(fx):
    out = []
    for n in ("prefill", "conv", "struct", "prose"):
        for ln in (Path(fx) / (n + ".ids")).read_text().splitlines():
            out += [int(t) for t in ln.split(",") if t.strip()]
    return out


def long_ids(pool, seed, n):
    """n ids: 256-id blocks of the fixtures, reshuffled each pass with a fixed seed (a different seed gives a different first block: a prefix miss)"""
    import random
    rng = random.Random(seed)
    blocks = [pool[i:i + 256] for i in range(0, len(pool) - 255, 256)]
    out = []
    while len(out) < n:
        order = list(range(len(blocks)))
        rng.shuffle(order)
        for i in order:
            out += blocks[i]
            if len(out) >= n:
                break
    return out[:n]


def fixture_prompt(fx, name, n, uniq=0):
    """the fixture's first n ids (the fixtures are short: the whole file when it is shorter); uniq > 0 changes id 1, so the prompt shares no prefix with another run's"""
    ids = [int(t) for t in (Path(fx) / (name + ".ids")).read_text().splitlines()[0].split(",") if t.strip()][:n]
    if uniq and len(ids) > 1:
        ids[1] = 1000 + 17 * uniq
    return ids


# ------------------------------------------------------------------ engine
class Eng:
    def __init__(self, cmd, log_path, env=None):
        self.log_path = str(log_path); self.log = open(self.log_path, "wb"); self.events = []; self.info = []
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1,
                                  env={**os.environ, **(env or {})}, preexec_fn=die_with_parent)
        _ENGINES.append(self)
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise RuntimeError("engine exited before READY (see %s)" % self.log_path)
            if ln.startswith("INFO "):
                self.info.append(ln.strip())
            if ln.startswith("READY"):
                break

    def send(self, line):
        self.p.stdin.write(line + "\n"); self.p.stdin.flush()

    def read(self):
        ln = self.p.stdout.readline()
        if not ln:
            raise RuntimeError("engine exited (see %s)" % self.log_path)
        ln = ln.rstrip("\n")
        if ln[:2] in ("BT", "BA", "BD", "RE", "T "):   # BT BADM BDONE REUSED T
            self.events.append((time.monotonic(), ln))
        return ln

    def log_off(self):
        time.sleep(0.3)   # a window's line may be written when the next one begins: the boundary of a step is +-1 window
        return os.path.getsize(self.log_path)

    def solo(self, ids, max_new, keys=GREEDY):
        t0 = time.monotonic()
        self.send("GEN %d %s %s" % (max_new, keys, ",".join(map(str, ids))))
        toks, resume, tf, tl = [], 0, None, None
        while True:
            ln = self.read(); f = ln.split()
            if not f:
                continue
            if f[0] == "T":
                toks.append(int(f[1])); tl = time.monotonic(); tf = tf or tl
            elif f[0] == "REUSED":
                resume = int(f[1])
            elif f[0] == "ERR":
                raise RuntimeError(ln[:200])
            elif f[0] == "DONE":
                return {"toks": toks, "resume": resume, "prompt": int(f[2]), "prompt_ms": float(f[3]), "decode_ms": float(f[4]), "finish": f[5],
                        "acc": int(f[6]), "off": int(f[7]), "wall_s": time.monotonic() - t0, "ttft_s": (tf - t0) if tf else None,
                        "decode_tok_s": (len(toks) - 1) / (tl - tf) if tf and tl and tl > tf and len(toks) > 1 else None}

    def batch(self, bi, jobs, max_new, keys):
        """jobs [(slot, ids)]; keys: str or a function slot -> str. -> (toks by slot, stats)"""
        self.events = []
        t0 = time.monotonic()
        lines = [(b, "%s %s" % (keys(b) if callable(keys) else keys, ",".join(map(str, ids)))) for b, ids in jobs]
        toks, _ = bi.run_slots(self, lines, max_new)
        ev = self.events
        adm = [t for t, l in ev if l.startswith("BADM")]
        t_adm = max(adm) if adm else t0
        t_end = max([t for t, l in ev if l.startswith("BDONE")] or [time.monotonic()])
        total = sum(len(v) for v in toks.values())
        late = sum(len(l.split()) - 2 for t, l in ev if l.startswith("BT ") and t >= t_adm)
        acc = off = 0
        for t, l in ev:
            f = l.split()
            if f[0] == "BDONE" and len(f) >= 7:
                acc += int(f[5]); off += int(f[6])
        dec = max(t_end - t_adm, 1e-9)
        return toks, {"tokens": total, "wall_s": round(t_end - t0, 3), "agg_tok_s": round(total / max(t_end - t0, 1e-9), 2), "prefill_wall_s": round(t_adm - t0, 3),
                      "decode_s": round(dec, 3), "decode_tok_s": round(late / dec, 2), "drafts_accepted": acc, "drafts_offered": off}

    def stop(self):
        try:
            self.send("QUIT"); self.p.wait(timeout=120)
        except Exception:  # noqa: BLE001
            self.p.kill()
        finally:
            self.log.close()
            if self in _ENGINES:
                _ENGINES.remove(self)


def load_bi():
    s = importlib.util.spec_from_file_location("batch_identity", ROOT / "tools" / "batch_identity.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


# ------------------------------------------------------------------ rows, residency
def vram(mock):
    if mock or os.environ.get("BENCH_SMI") == "mock":
        return [{"gpu": 0, "used_mib": 15000, "free_mib": 900}, {"gpu": 1, "used_mib": 14900, "free_mib": 1000}]
    cmd = os.environ.get("BENCH_SMI") or "nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits"
    out = subprocess.run(shlex.split(cmd), capture_output=True, text=True, timeout=30).stdout
    return [{"gpu": int(a), "used_mib": int(b), "free_mib": int(c)} for a, b, c in (re.split(r"\s*,\s*", ln.strip()) for ln in out.splitlines() if ln.strip())]


def proc_mib(pid, key):
    try:
        for ln in open("/proc/%d/status" % pid):
            if ln.startswith(key + ":"):
                return round(int(ln.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return None


class Bench:
    def __init__(self, a):
        self.a = a; self.out = Path(a.out_dir); self.out.mkdir(parents=True, exist_ok=True)
        self.rows = open(self.out / "rows.jsonl", "a"); self.t_start = time.monotonic()
        self.deadline = self.t_start + a.budget_s if getattr(a, "budget_s", 0) else None
        self.pf_rate = None; self.refs_out = {}
        self.refs_in = {}
        self.xarm = None   # (name, owner) while an extra-arm run (--xrun) is measured: its rows get arm = name, no stored reference

    def ref(self, scenario, name):
        d = getattr(self.a, "ref_dir", "")
        if self.xarm:
            return None
        if d and scenario not in self.refs_in:
            p = Path(d) / (scenario + ".json")
            self.refs_in[scenario] = json.loads(p.read_text()) if p.exists() else {}
        return self.refs_in.get(scenario, {}).get(name)

    def emit(self, name, scenario, params, metrics, validity=None, log=None, status="OK", note=""):
        row = {"name": name, "scenario": scenario, "arm": self.xarm[0] if self.xarm else self.a.arm, "phase": getattr(self.a, "phase", "on"), "status": status, "note": note, "params": params, "metrics": metrics,
               "validity": validity, "log": log, "t": round(time.time(), 1)}
        if self.xarm:
            row["xarm"] = True; row["owner"] = self.xarm[1]
        self.rows.write(json.dumps(row) + "\n"); self.rows.flush()
        v = validity["verdict"] if validity else "-"
        print("ROW\t%s\t%s\t%s %s" % (name, status if status != "OK" else ("FAIL" if v == "FAIL" else "INFO"), json.dumps(metrics)[:220], ("; ".join(validity["reasons"]) if validity and validity["reasons"] else "")), flush=True)
        if validity and validity.get("hash") and validity["verdict"] == "PASS" and not self.xarm and scenario in ("prefill", "decode", "long", "identity"):
            self.refs_out.setdefault(scenario, {})[name] = validity["hash"]

    def can_afford(self, secs):
        return self.deadline is None or time.monotonic() + secs * 1.15 <= self.deadline

    def timed(self, eng, name, scenario, params, fn, est_s=0.0):
        if not self.can_afford(est_s):
            self.emit(name, scenario, params, {}, None, None, "SKIP", "budget: %.0f s estimated, %.0f s left" % (est_s, (self.deadline or 0) - time.monotonic()))
            return None
        o0 = eng.log_off()
        try:
            metrics, validity = fn()
            status, note = "OK", ""
        except Exception as e:  # noqa: BLE001
            metrics, validity, status, note = {}, None, "ERROR", repr(e)[:300]
        o1 = eng.log_off()
        self.emit(name, scenario, params, metrics, validity, {"file": os.path.basename(eng.log_path), "start": o0, "end": o1}, status, note)
        if status == "ERROR":
            raise RuntimeError("%s: %s" % (name, note))
        return metrics

    def residency(self, eng, label):
        self.emit("residency.%s.%s" % (self.a.arm, label), "residency", {"label": label},
                  {"vram": vram(self.a.mock), "vmlck_mib": proc_mib(eng.p.pid, "VmLck"), "vmrss_mib": proc_mib(eng.p.pid, "VmRSS")}, None,
                  {"file": os.path.basename(eng.log_path), "start": 0, "end": os.path.getsize(eng.log_path)})

    def save_refs(self):
        d = self.out / "refs-out"; d.mkdir(exist_ok=True)
        for sc, m in self.refs_out.items():
            p = d / (sc + ".json")
            cur = json.loads(p.read_text()) if p.exists() else {}
            cur.update(m); tmp = p.with_suffix(".tmp"); tmp.write_text(json.dumps(cur, indent=1, sort_keys=True)); os.replace(tmp, p)


# ------------------------------------------------------------------ scenarios
def sc_prefill(b, eng, a, pool):
    cold = {}
    for step in a.steps.split(","):
        kind, size = re.fullmatch(r"(cold|warm)(\d+)k", step).groups()
        n = max(64, int(int(size) * 1024 * a.scale)); name = "prefill.%s%sk" % (kind, size)
        if kind == "warm" and size not in cold:
            b.emit(name, "prefill", {"tokens": n}, {}, None, None, "SKIP", "no cold%sk step before it" % size); continue
        ids = cold[size][0] if kind == "warm" else long_ids(pool, a.seed + n, n)

        def fn():
            r = eng.solo(ids, 32)
            fresh = r["prompt"] - r["resume"]
            m = {"prompt_tokens": r["prompt"], "reused": r["resume"], "fresh_tokens": fresh, "prompt_ms": r["prompt_ms"], "read_tok_s": round(fresh / r["prompt_ms"] * 1000, 1) if r["prompt_ms"] > 0 and fresh > 0 else None,
                 "ttft_s": round(r["ttft_s"], 3) if r["ttft_s"] else None, "wall_s": round(r["wall_s"], 3), "generated": len(r["toks"])}
            if kind == "cold":
                b.pf_rate = m["read_tok_s"] or b.pf_rate
            inref = None if kind == "cold" else cold[size][1]
            v = judge(ids=r["toks"], ref=inref or b.ref("prefill", name), ref_what="the cold run's" if inref else "the stored reference")
            if kind == "cold":
                cold[size] = (ids, v["hash"])
            if kind == "warm" and r["resume"] < n // 2:
                v["reasons"].append("warm re-send reused only %d of %d tokens" % (r["resume"], r["prompt"])); v["verdict"] = "FAIL"
            return m, v
        b.timed(eng, name, "prefill", {"tokens": n, "kind": kind, "arm_spec": a.spec}, fn, 0 if kind == "warm" else n / (b.pf_rate or 1500.0))
    b.residency(eng, "after_prefill")


RUN_NO = [0]


def sc_decode(b, eng, a, pool, bi, resid=True):
    names = ("conv", "struct", "prose")
    eng.solo(fixture_prompt(a.fixtures, "prose", 256, 99), 16)   # warm-up (graphs, the tier), not recorded
    run_no = RUN_NO   # one counter per process: an extra-arm run in the same engine must not re-send the base run's prompts (prefix cache)
    kvs = (lambda s: GREEDY) if a.temp == 0 else (lambda s: SAMPLED_NS) if a.seed_mode == "none" else (lambda s: SAMPLED % (1000 + s))
    for n in [int(x) for x in a.slots.split(",")]:
        def fn(n=n):
            base = [fixture_prompt(a.fixtures, names[j % 3], a.prompt_tokens, 0) for j in range(n)]
            alone = [eng.solo(p, 32)["toks"] for p in base]                                  # the greedy reference of each prompt, alone in slot 0
            reasons, info, runs, acc, off = [], [], [], 0, 0
            for _ in range(a.repeats):
                run_no[0] += 1
                jobs = [(j, fixture_prompt(a.fixtures, names[j % 3], a.prompt_tokens, run_no[0] * 4 + j + 1)) for j in range(n)]   # a unique prompt each run: no prefix reuse in the timing
                toks, st = eng.batch(bi, jobs, a.max_new, kvs)
                for s, t in toks.items():
                    reasons += ["sampled slot %d: %s" % (s, x) for x in check_ids(t)]
                runs.append(st); acc += st["drafts_accepted"]; off += st["drafts_offered"]
            tog, _ = eng.batch(bi, list(enumerate(base)), 32, GREEDY)
            for j in range(n):
                if tog[j][:32] != alone[j][:32]:
                    info.append("slot %d together != alone (greedy 32 tokens; adaptive tier, not a verdict)" % j)
            med = lambda k: round(statistics.median(r[k] for r in runs), 2)
            m = {"slots": n, "spec": a.spec, "prompt_tokens": a.prompt_tokens, "max_new": a.max_new, "tokens": runs[0]["tokens"], "agg_tok_s": med("agg_tok_s"), "decode_tok_s": med("decode_tok_s"),
                 "per_slot_tok_s": round(med("decode_tok_s") / n, 2), "mtp_accept": round(acc / off, 4) if off else None, "runs": [r["agg_tok_s"] for r in runs]}
            ref = b.ref("decode", "decode.slots%d.spec%s" % (n, a.spec))
            v = judge(ids=alone[0], extra=reasons)
            v["hash"] = hash_ids([t for x in alone for t in x[:32]])
            if ref and v["hash"] != ref:
                info.append("greedy hash %s differs from the stored reference %s (adaptive tier, not a verdict)" % (v["hash"], ref))
            v["info"] = info
            return m, v
        b.timed(eng, "decode.slots%d.spec%s" % (n, a.spec), "decode", {"slots": n, "spec": a.spec, "temperature": a.temp, "min_p": 0.005, "seed": a.seed_mode}, fn, est_s=30 * n)
    if resid:
        b.residency(eng, "after_decode")


def sc_identity(b, eng, a, pool, bi):
    """together == alone with ONE pinned expert placement (the engine runs --diag-tier-frozen --diag-tier-vram 100): the only place this is a verdict"""
    names = ("conv", "struct", "prose")
    eng.solo(fixture_prompt(a.fixtures, "prose", 256, 99), 16)   # warm-up (graphs), not recorded
    for n in [int(x) for x in a.id_slots.split(",")]:
        def fn(n=n):
            base = [fixture_prompt(a.fixtures, names[j % 3], a.prompt_tokens, 0) for j in range(n)]
            alone = [eng.solo(p, 32)["toks"] for p in base]
            tog, _ = eng.batch(bi, list(enumerate(base)), 32, GREEDY)
            reasons = [x for t in tog.values() for x in check_ids(t)]
            diff = [j for j in range(n) if tog[j][:32] != alone[j][:32]]
            reasons += ["slot %d together != alone (greedy 32 tokens, pinned tier)" % j for j in diff]
            v = judge(ids=alone[0], extra=reasons)
            v["hash"] = hash_ids([t for x in alone for t in x[:32]])
            ref = b.ref("identity", "identity.slots%d" % n)
            if ref and v["hash"] != ref:
                v["reasons"].append("greedy hash %s differs from the stored reference %s" % (v["hash"], ref)); v["verdict"] = "FAIL"
            return {"slots": n, "prompt_tokens": a.prompt_tokens, "tokens": 32, "slots_identical": n - len(diff), "slots_differ": len(diff)}, v
        b.timed(eng, "identity.slots%d" % n, "identity", {"slots": n, "spec": a.spec, "pinned": True}, fn, est_s=25 * n)
    b.residency(eng, "after_identity")


def sc_long(b, eng, a, pool, bi):
    n256 = max(256, int(262144 * a.scale)); n128 = max(256, int(131072 * a.scale)); ids = long_ids(pool, a.seed + 256, n256)
    h = {}

    def cold():
        r = eng.solo(ids, 32)
        h["cold"] = judge(ids=r["toks"])
        b.pf_rate = (r["prompt"] - r["resume"]) / r["prompt_ms"] * 1000 if r["prompt_ms"] > 0 else b.pf_rate
        return ({"prompt_tokens": r["prompt"], "reused": r["resume"], "prompt_ms": r["prompt_ms"], "read_tok_s": round(b.pf_rate or 0, 1), "wall_s": round(r["wall_s"], 2)},
                judge(ids=r["toks"], ref=b.ref("long", "long.s256k.prefill"), ref_what="the stored reference"))
    b.timed(eng, "long.s256k.prefill", "long", {"tokens": n256}, cold, n256 / (b.pf_rate or 1500.0))

    def dec():
        r = eng.solo(ids, a.max_new, SAMPLED % 4242)
        return ({"prompt_tokens": r["prompt"], "reused": r["resume"], "decode_tok_s": round(r["decode_tok_s"], 2) if r["decode_tok_s"] else None, "generated": len(r["toks"]),
                 "mtp_accept": round(r["acc"] / r["off"], 4) if r["off"] else None, "prompt_ms": r["prompt_ms"]}, judge(ids=r["toks"]))
    b.timed(eng, "long.s256k.decode", "long", {"tokens": n256, "slots": 1, "max_new": a.max_new}, dec, 60)

    def warm():
        r = eng.solo(ids, 32)
        ref = (h.get("cold") or {}).get("hash")
        return ({"reused": r["resume"], "prompt_ms": r["prompt_ms"]}, judge(ids=r["toks"], ref=ref, ref_what="the cold run's"))
    if "cold" in h:
        b.timed(eng, "long.s256k.warm", "long", {"tokens": n256}, warm, 30)

    def fill(n, mnew, name):
        def fn():
            jobs = [(j, long_ids(pool, a.seed + 1000 * (j + 1) + n, n)) for j in range(4)]
            toks, st = eng.batch(bi, jobs, mnew, GREEDY)
            reasons = [x for t in toks.values() for x in check_ids(t)]
            st["prefill_tok_s"] = round(4 * n / max(st["prefill_wall_s"], 1e-9), 1)
            st["mtp_accept"] = round(st["drafts_accepted"] / st["drafts_offered"], 4) if st["drafts_offered"] else None
            v = judge(ids=toks[0], extra=reasons, ref=b.ref("long", name), ref_what="the stored reference")
            v["hash"] = hash_ids([t for j in sorted(toks) for t in toks[j][:32]])
            return st, v
        b.timed(eng, name, "long", {"slots": 4, "tokens_each": n, "max_new": mnew}, fn, 4 * n / (b.pf_rate or 1500.0) + 30)
    if a.scenario_cur == "long512":
        fill(max(256, int(520000 * a.scale)), 64, "long.fill4x512k")
    else:
        fill(n128, a.max_new, "long.fill4x128k")
    b.residency(eng, "after_" + a.scenario_cur)


def sc_nsys(b, eng, a, pool):
    ids = long_ids(pool, a.seed + 77, max(64, int(4096 * a.scale)))
    eng.solo(long_ids(pool, a.seed + 78, 512), 8)    # warm-up, not captured
    (b.out / "nsys").mkdir(exist_ok=True)
    for name, fn_ in (("cap4k", lambda: eng.solo(ids, 1)), ("dec64w", lambda: eng.solo(fixture_prompt(a.fixtures, "prose", 256), 192, GREEDY))):
        rep = str(b.out / "nsys" / ("%s-%s" % (a.arm, name)))
        if not a.mock:
            subprocess.run([NSYS, "start", "--session=" + a.nsys_session, "--output=" + rep, "--force-overwrite=true", "--sample=none", "--cpuctxsw=none", "--export=sqlite", "--stats=false"], check=True, capture_output=True, timeout=300)
        try:
            r = fn_()
        finally:
            if not a.mock:
                subprocess.run([NSYS, "stop", "--session=" + a.nsys_session], capture_output=True, timeout=900)
        b.emit("nsys." + name, "nsys", {"session": a.nsys_session}, {"prompt_ms": r["prompt_ms"], "generated": len(r["toks"]), "report": rep + ".nsys-rep"}, None, None)


# ------------------------------------------------------------------ the bridge arm
def hreq(base, method, path, body=None, timeout=300):
    u = urllib.parse.urlparse(base)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=timeout)
    try:
        c.request(method, path, json.dumps(body) if body is not None else None, {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, r.read().decode("utf8", "replace")
    finally:
        c.close()


def chat(base, alias, messages, **kw):
    body = dict({"model": alias, "messages": messages, "stream": True, "stream_options": {"include_usage": True}}, **kw)
    u = urllib.parse.urlparse(base); res = {"text": "", "reasoning": "", "timings": {}, "usage": {}, "error": None, "t_first": None}
    t0 = time.time(); c = http.client.HTTPConnection(u.hostname, u.port, timeout=900)
    try:
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        if r.status != 200:
            res["error"] = "HTTP %d %s" % (r.status, r.read()[:200].decode("utf8", "replace")); return res
        for raw in r:
            raw = raw.decode("utf8", "replace").strip()
            if not raw.startswith("data:") or raw[5:].strip() == "[DONE]":
                continue
            o = json.loads(raw[5:])
            res["usage"] = o.get("usage") or res["usage"]; res["timings"] = o.get("timings") or res["timings"]
            for ch in o.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content"):
                    res["text"] += d["content"]
                rc = d.get("reasoning_content") or d.get("reasoning")
                if rc:
                    res["reasoning"] += rc
                if (d.get("content") or rc) and res["t_first"] is None:
                    res["t_first"] = time.time()
    except Exception as e:  # noqa: BLE001
        res["error"] = repr(e)[:200]
    finally:
        c.close()
    res["wall"] = round(time.time() - t0, 2); res["ttft"] = round(res["t_first"] - t0, 3) if res["t_first"] else None
    return res


WORDS = "amber basalt cedar delta ember fjord granite harbor iris juniper kelp lumen marble nectar onyx prairie quartz raven sable tundra umber velvet willow xenon yarrow zephyr".split()


def filler(header, words, seed):
    import random
    rng = random.Random(seed); out, n, i = [header], 0, 0
    while n < words:
        out.append("Entry %06d: %s." % (i, " ".join(rng.choice(WORDS) for _ in range(14)))); n += 16; i += 1
    return "\n".join(out)


def run_bridge(a):
    b = Bench(a)
    base, srv = a.base, None
    if a.mock:
        srv = MockHttp(); base = srv.base
    alias = os.environ.get("M5N_ALIAS", "mistral5-nano-base")

    def count(text):
        s, body = hreq(base, "POST", "/v1/messages/count_tokens", {"model": alias, "max_tokens": 1, "messages": [{"role": "user", "content": text}]})
        return json.loads(body)["input_tokens"]
    ratio = count(filler("calibration", 3000, 1)) / 3000.0
    for i, tgt in enumerate((200, 2000)):    # warm-up: the bridge's system prefix and the kernels, not recorded
        chat(base, alias, [{"role": "user", "content": filler("[m5n-bench warm %d] answer in one word: done." % tgt, int(tgt / ratio), 900 + i)}], max_tokens=8, temperature=0, reasoning_effort="low")
    text = filler("[m5n-bench agent] Below is a short log. Read it, then answer in one word: done.", int(800 / ratio), 1500 + a.seed)
    nonce = os.urandom(6).hex()   # a prompt nothing can match: the nonce is the very first line of the system message (and of the user text), unique to this run
    cold_text = filler("[m5n-bench agent cold %s] Below is a short log. Read it, then answer in one word: done." % nonce, int(800 / ratio), 2500 + a.seed)
    live = a.engine_log
    first_hash = None
    # first = the first send of the agent prompt (the bridge's own prefix and the warm-up's tokens may be reused); warm = the re-send; cold = a TRUE prefix miss (nonce first)
    for name, kind, txt, nonce_sys in (("prefill.agent1k5_first", "first", text, None), ("prefill.agent1k5.warm", "warm", text, None), ("prefill.agent1k5_cold", "cold", cold_text, nonce)):
        o0 = os.path.getsize(live) if live and os.path.exists(live) else 0
        msgs = ([{"role": "system", "content": "[m5n-bench nonce %s]" % nonce_sys}] if nonce_sys else []) + [{"role": "user", "content": txt}]
        r = chat(base, alias, msgs, max_tokens=48, temperature=0, reasoning_effort="low")
        time.sleep(0.5)
        o1 = os.path.getsize(live) if live and os.path.exists(live) else 0
        log = {"file": a.log_name, "start": o0, "end": o1} if live else None
        if r["error"]:
            b.emit(name, "prefill", {"kind": kind}, {}, None, log, "ERROR", r["error"]); continue
        t = r["timings"] or {}
        body = (r["reasoning"] or "") + "\n" + (r["text"] or "")
        pn, cn = t.get("prompt_n"), t.get("cache_n") or 0
        extra = []
        if kind == "cold" and cn > 0:
            extra.append("not a prefix miss: %d of %d prompt tokens were reused (a true cold row needs 0)" % (cn, (pn or 0) + cn))
        v = judge(text=body, ref=first_hash if kind == "warm" else (b.ref("prefill", name) if kind == "first" else None),
                  ref_what="the first send's" if kind == "warm" else "the stored reference", extra=extra)
        if kind == "first":
            first_hash = v["hash"]
        v["head"] = body.replace("\n", " ")[:80]
        b.emit(name, "prefill", {"kind": kind, "via": "bridge", "nonce": nonce_sys}, {"prompt_tokens": (pn or 0) + cn, "prompt_n": pn, "reused": cn, "read_tok_s": t.get("prompt_per_second"), "ttft_s": r["ttft"], "wall_s": r["wall"]}, v, log)
    b.save_refs()
    if srv:
        srv.stop()


class MockHttp:
    """the bridge's three routes the bridge arm and detok use, in-process (--mock)"""
    def __init__(self):
        seen = self.seen = set()

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *x):
                pass

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0); req = json.loads(self.rfile.read(n) or b"{}")
                if self.path.endswith("count_tokens"):
                    txt = req["messages"][0]["content"]; out = {"input_tokens": len(txt) // 4}
                elif self.path == "/detokenize":
                    out = {"content": " ".join("w%d" % t for t in req["tokens"])}
                else:
                    txt = "\n".join(m["content"] for m in req["messages"]); hit = txt in seen; seen.add(txt)
                    nonce = req["messages"][0]["content"].startswith("[m5n-bench nonce") and os.environ.get("MOCK_COLD_REUSE") != "1"   # a true miss reuses nothing (MOCK_COLD_REUSE=1: the bridge's own prefix is reused)
                    chunks = [{"choices": [{"delta": {"content": "done. mock answer text for the dry run"}}]},
                              {"choices": [], "usage": {"completion_tokens": 8}, "timings": {"prompt_n": 40 if hit else len(txt) // 4, "cache_n": 700 if hit else 0 if nonce else 666, "prompt_per_second": 900.0}}]
                    self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                    for c in chunks:
                        self.wfile.write(("data: %s\n\n" % json.dumps(c)).encode())
                    self.wfile.write(b"data: [DONE]\n\n"); return
                body = json.dumps(out).encode()
                self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.base = "http://127.0.0.1:%d" % self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def stop(self):
        self.srv.shutdown()


def run_detok(a):
    srv = MockHttp() if a.mock else None
    base = srv.base if srv else a.base
    p = Path(a.out_dir) / "rows.jsonl"; rows = [json.loads(ln) for ln in p.read_text().splitlines() if ln.strip()]
    n = 0
    for r in rows:
        v = r.get("validity")
        if not v or not v.get("head_ids"):
            continue
        try:
            s, body = hreq(base, "POST", "/detokenize", {"tokens": v["head_ids"]}, timeout=60)
            if s != 200:
                continue
            text = json.loads(body)["content"]
        except Exception:  # noqa: BLE001
            continue
        v["head"] = text[:80].replace("\n", " "); v["head_text"] = True
        extra = [x for x in check_text(text) if x not in v["reasons"]]
        if extra:
            v["reasons"] += extra; v["verdict"] = "FAIL"
        n += 1
    tmp = p.with_suffix(".tmp"); tmp.write_text("".join(json.dumps(r) + "\n" for r in rows)); os.replace(tmp, p)
    print("ROW\tdetok\tINFO\theads decoded for %d rows" % n)
    if srv:
        srv.stop()


# ------------------------------------------------------------------ main
def run_engine(a, extra):
    b = Bench(a); pool = load_pool(a.fixtures); bi = load_bi()
    env = dict(kv.split("=", 1) for kv in a.env)
    if a.phase == "off":   # the clean speed arm: no recorder at all (it adds graph event nodes that break PDL edges)
        if any("phase_log" in x for x in extra) or env.get("MISTRAL5_PHASE") == "1":
            raise SystemExit("--phase off with phase_log / MISTRAL5_PHASE=1 in the engine arguments")
        env["MISTRAL5_PHASE"] = "0"
    if "identity" in a.scenario.split(",") and not ("--diag-tier-frozen" in extra and "--diag-tier-vram" in extra):
        raise SystemExit("scenario identity needs --diag-tier-frozen and --diag-tier-vram N in the engine arguments (one expert placement for alone and together)")
    if a.mock:
        cmd = [sys.executable, str(HERE / "mock_engine.py")]
        env["BENCH_SMI"] = "mock"
    else:
        cmd = [a.engine, "--model", a.model, "--serve", "--max-context", str(a.max_context), "--max-running", str(a.max_running), "--prompt-cache", "6", "--conversation-cache-mib", "2048"]
        if a.spec is not None:
            cmd += ["--spec", str(a.spec)]
        cmd += extra
        if a.nsys_session:
            cmd = [NSYS, "launch", "--session-new=" + a.nsys_session, "--trace=cuda,nvtx,osrt", "--cuda-graph-trace=node", "--cuda-memory-usage=false", "--cuda-event-trace=false"] + cmd
    t0 = time.monotonic()
    eng = Eng(cmd, b.out / ("engine-%s.log" % a.arm), env)
    b.emit("load." + a.arm, "load", {"cmd": " ".join(shlex.quote(c) for c in cmd[:40])}, {"load_s": round(time.monotonic() - t0, 1)}, None, {"file": os.path.basename(eng.log_path), "start": 0, "end": os.path.getsize(eng.log_path)})
    b.residency(eng, "after_load")
    try:
        for sc in [x for x in a.scenario.split(",") if x != "-"]:
            a.scenario_cur = sc
            if sc == "prefill":
                sc_prefill(b, eng, a, pool)
            elif sc == "decode":
                sc_decode(b, eng, a, pool, bi)
            elif sc == "identity":
                sc_identity(b, eng, a, pool, bi)
            elif sc in ("long", "long512"):
                sc_long(b, eng, a, pool, bi)
            elif sc == "nsys":
                sc_nsys(b, eng, a, pool)
            else:
                raise SystemExit("unknown scenario " + sc)
        for xr in a.xrun:    # extra arms of the table (arms.py): the same engine, rows under their own arm name
            name, owner, slots, temp, seed = xr.split("|")
            a.slots, a.temp, a.seed_mode, b.xarm, a.scenario_cur = slots, float(temp), seed, (name, owner), "decode"
            sc_decode(b, eng, a, pool, bi, resid=False)
            b.xarm = None
    finally:
        eng.stop(); b.save_refs()


def main():
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--"); extra = argv[i + 1:]; argv = argv[:i]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("--scenario", required=True); r.add_argument("--arm", required=True); r.add_argument("--out-dir", required=True)
    r.add_argument("--engine"); r.add_argument("--model"); r.add_argument("--mock", action="store_true"); r.add_argument("--spec", type=int)
    r.add_argument("--max-context", type=int, default=131072); r.add_argument("--max-running", type=int, default=4); r.add_argument("--slots", default="1,2,4"); r.add_argument("--id-slots", default="2,4")
    r.add_argument("--temp", type=float, default=1.0); r.add_argument("--seed-mode", default="fixed", choices=("fixed", "none"), help="decode requests: the fixed bench seed, or no seed (unseeded)")
    r.add_argument("--xrun", action="append", default=[], help="extra decode run in the same engine: NAME|OWNER|SLOTS|TEMP|SEED (from the plan's arms table)")
    r.add_argument("--repeats", type=int, default=3); r.add_argument("--max-new", type=int, default=256); r.add_argument("--prompt-tokens", type=int, default=1024)
    r.add_argument("--steps", default="cold4k,warm4k,cold64k,warm64k"); r.add_argument("--budget-s", type=float, default=0); r.add_argument("--ref-dir", default="")
    r.add_argument("--scale", type=float, default=1.0, help="multiplies every prompt size (the dry run uses a small one)"); r.add_argument("--seed", type=int, default=5150)
    r.add_argument("--fixtures", default=str(ROOT / "data" / "bench" / "mistral5")); r.add_argument("--env", action="append", default=[]); r.add_argument("--nsys-session", default="")
    r.add_argument("--phase", choices=("on", "off"), default="on", help="label of the rows: the engine runs with the phase recorder (on) or without it (off, the headline speed arms)")
    g = sub.add_parser("bridge"); g.add_argument("--base"); g.add_argument("--mock", action="store_true"); g.add_argument("--out-dir", required=True); g.add_argument("--arm", default="bridge")
    g.add_argument("--engine-log", default=""); g.add_argument("--log-name", default="engine-bridge.log"); g.add_argument("--ref-dir", default=""); g.add_argument("--seed", type=int, default=5150)
    d = sub.add_parser("detok"); d.add_argument("--base"); d.add_argument("--mock", action="store_true"); d.add_argument("--out-dir", required=True)
    s = sub.add_parser("snap"); s.add_argument("--out-dir", required=True); s.add_argument("--arm", required=True); s.add_argument("--label", required=True); s.add_argument("--pid", type=int)
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        if not a.mock and not (a.engine and a.model):
            ap.error("run needs --engine and --model (or --mock)")
        run_engine(a, extra)
    elif a.cmd == "bridge":
        if not a.mock and not a.base:
            ap.error("bridge needs --base (or --mock)")
        run_bridge(a)
    elif a.cmd == "detok":
        run_detok(a)
    elif a.cmd == "snap":
        a.mock = False; a.budget_s = 0; b = Bench(a)
        b.emit("residency.%s.%s" % (a.arm, a.label), "residency", {"label": a.label}, {"vram": vram(False), "vmlck_mib": proc_mib(a.pid, "VmLck") if a.pid else None, "vmrss_mib": proc_mib(a.pid, "VmRSS") if a.pid else None}, None, None)
    else:
        import tempfile
        out = tempfile.mkdtemp(prefix="bench_selftest_")
        rc = subprocess.call([sys.executable, __file__, "run", "--mock", "--scenario", "prefill,decode,long", "--arm", "T", "--spec", "4", "--env", "MISTRAL5_PHASE=1", "--out-dir", out, "--scale", "0.01", "--repeats", "1", "--max-new", "24"])
        print("selftest rows in", out, "rc", rc); sys.exit(rc)


if __name__ == "__main__":
    main()

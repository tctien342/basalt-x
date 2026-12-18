# tests/models/mistral5/bench: the telemetry bench (scope D, m5n-tel)

Purpose: one GPU window per candidate that measures prefill, decode, long context (host KV tier) and residency of Mistral 5 Nano, parses the engine's `M5PH` phase lines, and cuts the result
into one slice per owner (A prefill, B decode, C KV tier, lead everything). Every timing row carries an output-validity verdict; a FAIL row is INVALID and is never reported as a win.
Python stdlib only. No GPU is needed except for `bench.py run` against a real engine and `bench.py bridge --base`.

## Files
| file | role |
|---|---|
| `bench.py` | driver. `run` (engine-direct stdin protocol: GEN / BGEN; scenarios prefill, decode, long, long512, nsys), `bridge` (1.5K agent prompt cold+warm through the bridge), `detok` (output heads through the bridge's `/detokenize`), `snap` (a residency row), `selftest`. `--mock` uses `mock_engine.py` and an in-process mock bridge |
| `phase_parse.py` | `M5PH {json}` lines of an engine log byte range -> per phase id n / windows / sum / p50 / p90 / max / share of wall, counters, gauges. Unknown ids are kept |
| `arms.py` | `plan`: the extra-arms table -> engine groups and the rows shed to fit the window |
| `slice.py` | `meta` (candidate identity), `build` (run.json + `slices/{A,B,C,lead}.{json,md}`, `runs/INDEX.tsv`, `runs/latest`), `show` |
| `schema.json` | JSON Schema (2020-12) of run.json |
| `mock_engine.py` | CPU stand-in for the engine protocol writing M5PH lines (dry runs and the selftest only) |
| `test_slice.py` | the CPU test: fixture log -> run.json/slices, deltas, INDEX, latest, a reference-arm mismatch, and a mock end-to-end run incl. a garbage engine (`MOCK_GARBAGE=1`) |
| `fixtures/engine.log` | hand-written engine log: pf / dw / mtp / ev lines, an unknown id, a bad line |

The plan that runs it in a window is outside the repo: `/root/Strata/m5n/bench/plan-bench.sh` (usage and the time estimate are at its top).

## Run
```
python3 tests/models/mistral5/bench/test_slice.py                       # CPU test, ~10 s: prints PASS lines and `test_slice: PASS`
bash /root/Strata/m5n/bench/plan-bench.sh --dry [--long] [--nsys] CAND   # whole plan against the mocks, no GPU, writes bench/runs-dry/<cand>-<UTC>/
BENCH_CAND=/root/Strata/m5n/cand-N [BENCH_LONG=1] [BENCH_NSYS=1] flock ... win.sh plan-bench.sh   # the real window (<= 55 min)
python3 bench.py run --scenario prefill,decode --arm A --out-dir D --engine BIN --model PACK --spec 4 -- --gpu 0,1 --gpu-mode peer --exp phase_log=1   # one engine-direct arm by hand
python3 slice.py build --run-dir D --trace D/trace
```
`bench.py` reads `tools/batch_identity.py` (the BGEN protocol driver) and `data/bench/mistral5` from the source tree (`BENCH_REPO` overrides the location of the tree).

## Phase-on / phase-off
The phase recorder (`--exp phase_log=1`, `MISTRAL5_PHASE=1`) adds graph event nodes that break PDL edges: phase-on tok/s is not comparable with QFN or with a clean candidate. So every row says `phase: on|off` (`bench.py run --phase`):
- **phase-OFF** (arms B4 = decode spec 4, B1 = decode spec 1; neither flag, `bench.py` sets `MISTRAL5_PHASE=0` and refuses `phase_log` in the engine arguments): the headline S1 / S2m / S4x, MTP accept, validity and the QFN decode deltas. No M5PH lines, so no phase table.
- **phase-ON** (arm A: prefill + decode spec 4 with 1 repeat; C long; the bridge arm; f2off; long512; nsys): the per-window breakdown and each row's delta against the previous run's same row. A phase-on decode row is keyed `decode.slotsN.specS@phase-on` in run.json
  and never gets a QFN delta or a headline slot. Prefill rows stay phase-on in A and f2off (matched) and say so in the slices (`[phase-on]`); the same for the long and bridge rows.

## Extra arms of the owners (arms table)
Owners ask for env-flag decode arms per candidate. One mechanism: `/root/Strata/m5n/bench/arms-extra.tsv` (env `BENCH_ARMS` overrides, a missing file = none), read by `plan-bench.sh` through `arms.py plan`. Columns (tab-separated, `#` comments):
`name owner(A|B|C|lead) scenario(decode) env(KEY=V,KEY=V|-) slots(1,2,4) spec(4|1) temp(1.0|0) seed(fixed|none) phase(on|off) priority`.
- One engine load per distinct (env, spec, phase): rows that share them run in the same engine (`bench.py run --scenario - --xrun NAME|OWNER|SLOTS|TEMP|SEED`, repeatable); env `-` + phase off + spec 4 (1) runs inside the B4 (B1) arm, no load. Groups run after B1 in the order of their best priority.
- When the window is short the lowest priority rows are shed first (a SKIP row `arm_<name>` in plan.tsv); the plan allows TMAX - base estimate - 120 s (no options: 738 s; `--long`: none fits).
- Rows: scenario decode, same name as the base row, key `decode.slotsN.specS@<name>`, arm = name, `xarm: true`, owner from the table (slices of that owner and lead). Own agg / decode tok/s and mtp accept, `vs base` = delta against the base phase-off row of the same slots/spec in this run, delta vs the previous run's same key,
  `derived.drafts` = the engine's `drafts accepted X of Y` lines of the row's log range summed (requests, accepted, offered). Never a headline or QFN number; an extra-arm SKIP does not make the run incomplete.
- `seed none`: the requests carry no seed (MISTRAL5_DRAWN only runs unseeded): garbage checks only, labeled `[unseeded]`. `temp 0`: greedy requests. Extra rows never store or compare a reference hash.
- The plan logs the env names (INFO when one is not in the native: the arm would equal the base) and, if the candidate has a source tree, whether it contains `eb802504b` (`BENCH_NEEDS`).
- Unit tests: `BENCH_UNITS` (default the phase recorder test + `build-m5n-dec/mistral5_mtp_draw_gpu_test`, SKIP when a binary is missing) run before the first engine, one plan row each (`phase_gpu_test`, `mtp_draw_gpu_test`).

## Rows, definitions
`rows.jsonl`: one JSON object per step: name (`prefill.cold4k`, `decode.slots2.spec4`, `long.s256k.decode`, `long.fill4x128k`, `prefill.agent1k5.cold`, ...), scenario, arm, status OK|SKIP|ERROR,
metrics, validity, and `log` = the engine log file + byte range of the step (the M5PH lines in that range belong to the step; a window's line may be written when the next one begins, so the edges are +-1 window).
- S1 / S2m / S4x = `agg_tok_s` of 1 / 2 / 4 slots: all slots' tokens over the wall time from the first request to the last one's end, prompt read included (the definition of `tools/batch_identity.py`
  and `batch_gpu_test.py`; aggregate, not per slot). `decode_tok_s` = tokens after the last admission over the time to the end (no prompt read). `mtp_accept` = drafts accepted / offered.
  Headline values come from phase-off rows only. Decode timing: 3 repeats of 256 tokens (arm A: 1) at temperature 1.0, min_p 0.005, seed 1000+slot, unique prompt per run (id 1 changed), median reported. The QFN 16e baselines (S1 75.5, S2m 114.4, long prefill 2400 tok/s) were measured on Qwen4 through the bridge: the comparison is a reference, not a matched A/B.
- Prefill: `read_tok_s` = fresh tokens / the engine's prompt ms; warm = the same ids re-sent (reuse ms = `prompt_ms`). Prompts are real fixture text ids in 256-id blocks reshuffled with a fixed seed.
- Residency rows: nvidia-smi per card (used / free MiB) after load / after prefill / after decode, VmLck / VmRSS of the engine pid (pinned host RAM); expert copies, lend / reclaim MiB (counters containing `lend` / `reclaim`, bytes), PCIe bytes per token (`kv.bytes_pcie` + `pf.stage_h2d`) come from the M5PH counters and gauges.
- Validity (prefill, decode, long): FAIL on id 0 (unk), ids outside the vocabulary, one token over half of the output, mostly control tokens (< 1000), empty output, U+FFFD / `<unk>` / non-printable text (bridge arm and `detok`);
  FAIL when the greedy 32-token hash differs from the in-run reference (warm = cold), from `--ref-dir/<scenario>.json`, or from the same step of a reference arm (`f2off`, F2 off) of the same run.
  **Together vs alone is a verdict only in the ID arm** (scenario `identity`): its own engine runs `--diag-tier-frozen --diag-tier-vram 100` (the pinning of `tests/models/mistral5/batch_gpu_test.py`: the same expert placement for alone and together; `bench.py` refuses the scenario without both flags), spec 4,
  phase off; greedy 32 tokens of each prompt alone, then 2 and 4 slots together (`--id-slots`); rows `identity.slots2` / `identity.slots4`, PASS only when every slot is identical, owners B + lead.
  In the timing arms (A, B4, B1) the adaptive expert tier places experts differently from run to run, so greedy diverges legitimately (near-ties, CPU vs GPU rounding): a together != alone mismatch (and a difference from a stored decode hash) is recorded as `validity.info`
  (shown as `| info:` in the slice) and never makes a row INVALID; the garbage checks (id 0, repeats, control tokens, text) and the reference-arm hash of matched prefill rows (f2off vs A) still apply.
- Bridge arm rows: `prefill.agent1k5_first` = the first send of the 1.5K prompt (the bridge's own prefix and the warm-up's tokens may be reused: partial reuse allowed), `prefill.agent1k5_cold` = a TRUE prefix miss (a per-run nonce is the very first line of the system message and of the user text; if the bridge reports any reused token the row is
  INVALID "not a prefix miss"), `prefill.agent1k5.warm` = the re-send of the first prompt (its greedy text must equal the first send's). Headline: `agent1k5_cold_ttft_s` (true cold), `agent1k5_first_ttft_s`, `agent1k5_warm_ttft_s`.
  The head of the output is ids until `detok` replaces it with text. `refs-out/<scenario>.json` of a run holds its PASS hashes: copy one to `bench/refs/` to bless it.
- `complete` (run.json) = no ERROR row, no SKIP in an expected group, each expected group has an OK row, no Xid. Only a complete run moves `runs/latest`; the previous-run deltas read it.

## Side effects
`bench.py run` starts the engine (GPU, pinned RAM) and stops it before it returns (also on SIGTERM; the child dies with the parent). `slice.py build` writes run.json, slices/, `runs/INDEX.tsv` and the `runs/latest` symlink next to the run dir.
Nothing else is touched. Seven engine loads in a default window (A, B4, B1, C, D, f2off, ID; with `--long` f2off is replaced by long512) plus the extra arms of the table (owner B's: p2m + p2m-ns and drawn fit, 2 more loads): the estimate is 41 min + 11.6 = 52 min, and with `--long` the ID arm is guarded by the late check and is the arm skipped first (55 min cap; the identity group is then missing and the run is not `complete`); see the top of the plan.

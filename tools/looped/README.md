# tools/looped

NumPy reference for the Looped-Qwen4 recurrent-depth ops, and the fixture the native parity test reads.

- `loop_ref.py` — `flush`, `entry`, `mixer`, `loop_cd` in float64 on the engine loop file (`serve/engine/loop.py`
  `read_engine_file`), with the low-rank products rounded to bfloat16 as MLX does. Two commands (run from the repository
  root with `PYTHONPATH=.`):
  - `fixture ENGINE_FILE OUT.bin` writes `loop_fixture_t{2,3}.bin` (layout in the script's docstring): fixed-seed pending
    inputs (R, bo, inj) for T = 1, 2, 8 and the expected flushed outputs of every op.
  - `check SIDECAR_DIR DEPTH` compares the reference against a float32 transcription of the published `loop.py` formulas
    on the raw MLX sidecar tensors (so it also checks the conversion's folding).
- Dependencies: numpy and `serve.engine.loop` (the Qwen4 commands above). No weights are bundled; no GPU or network. It writes only the file given.
- Parity note: the bf16 roundings (input, rank-128 intermediate, output) make the expected values sensitive to rounding
  flips: reference vs transcription is ~5e-7 of the output rms with rounding off and up to ~4e-5 with it on, so a native
  kernel that keeps the intermediate in f32 should be compared with a tolerance of that order, not 1e-6.

## Looped Flash-Next (engine file version 2)

`loop_ref.py` also holds the version 2 semantics (selected by the engine file's `version`): FP64 math on the BF16-stored A/B, no
rms_match, norm weights as stored, 16 mixers (layers 16..31); the layout and folding are in `serve/engine/loop.py`. Commands (from the
repository root with `PYTHONPATH=.`):

- `loop_ref.py fn CKPT PASSES OUT_DIR [--pack PACK] [--name NAME]` converts a v3 `ckpt_final.safetensors` (+ its json) once and writes
  `OUT_DIR/engine/NAME-t{P}.bsltloop`, `NAME-t{P}-pass{1..P-1}.bsltlora`, `NAME-t{P}-coda.bsltlora` and
  `OUT_DIR/fixtures/loop_fixture_fn_t{P}-NAME.bin` (layout in the script's docstring), printing size and sha256. `--pack` takes the
  geometry from the model pack's meta (as the bridge does for PEFT adapters); without it the Flash-Next geometry is used.
- `loop_ref.py fn-check CKPT PASSES` compares the reference with a float32 numpy port of `layers.py` (`stage_from_ckpt` + `forward`) on the
  raw checkpoint, and measures what storing A/B as BF16 costs against FP32 weights, on three kinds of random states.

The loop LoRA files are ordinary BSLTLORA files (kind 13 = router); the pass gates and alpha/rank are folded into B, `scale` is 1.0.
Dependencies: numpy, `serve.engine.loop`, `serve.engine.lora` (and `serve.engine.modelfile` for `--pack`). No GPU, no network.
Tests: `python3 -m unittest serve.tests.test_loop serve.tests.test_loop_fn` (the second builds a 70 M-float synthetic checkpoint, ~40 s).

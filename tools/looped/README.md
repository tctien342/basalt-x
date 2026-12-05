# tools/looped

NumPy reference for the Looped-Qwen4 recurrent-depth ops, and the fixture the native parity test reads.

- `loop_ref.py` — `flush`, `entry`, `mixer`, `loop_cd` in float64 on the engine loop file (`serve/engine/loop.py`
  `read_engine_file`), with the low-rank products rounded to bfloat16 as MLX does. Two commands (run from the repository
  root with `PYTHONPATH=.`):
  - `fixture ENGINE_FILE OUT.bin` writes `loop_fixture_t{2,3}.bin` (layout in the script's docstring): fixed-seed pending
    inputs (R, bo, inj) for T = 1, 2, 8 and the expected flushed outputs of every op.
  - `check SIDECAR_DIR DEPTH` compares the reference against a float32 transcription of the published `loop.py` formulas
    on the raw MLX sidecar tensors (so it also checks the conversion's folding).
- Dependencies: numpy and `serve.engine.loop`. No weights are bundled; no GPU or network. It writes only the file given.
- Parity note: the bf16 roundings (input, rank-128 intermediate, output) make the expected values sensitive to rounding
  flips: reference vs transcription is ~5e-7 of the output rms with rounding off and up to ~4e-5 with it on, so a native
  kernel that keeps the intermediate in f32 should be compared with a tolerance of that order, not 1e-6.

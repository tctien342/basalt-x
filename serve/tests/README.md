# serve/tests

`test_webui_telemetry.py` exercises the physical pool INFO contract, live and finished request identity, and auto vision routes using fake encoder replies. `test_webui_dispatch.py` exercises dispatch ownership without model weights.

`test_ucen_bridge.py` uses a mock native worker to verify alias dispatch, startup capability checks and mixed-profile prefix isolation. It does not load model weights or use CUDA. `test_room_admission.py` covers priority after a slot end, bounded backfill probes and cancellation promotion without a GPU.

`test_lora.py` covers config parsing, PEFT-to-file conversion against a NumPy dense-delta reference (names, GDN order, scales, refusals, cache keys), which aliases an engine serves, and HTTP routing with the `lora=` wire key through the mock worker. It uses no CUDA.

`test_looped_alias.py` covers the config's `loop`/`loop-depth`, the engine words `loop_words` builds (with `serve.engine.loop` mocked), the `:looped` variants an engine reporting INFO `loop=N` serves or refuses, the ` loop=1` wire key on GEN-family commands and PMATCH (plain wire unchanged), and the plain/looped partition, through the mock worker. It uses no CUDA.

`test_loop.py` covers the loop converter (round trip with folding, alignment, cache reuse, every refusal, damaged files) and the NumPy reference `tools/looped/loop_ref.py` (identity cases, bf16 rounding, fixture layout) on synthetic sidecars. It uses no CUDA.

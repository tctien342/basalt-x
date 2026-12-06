# serve/tests

`test_webui_telemetry.py` exercises the physical pool INFO contract, live and finished request identity, and auto vision routes using fake encoder replies. `test_webui_dispatch.py` exercises dispatch ownership without model weights.

`test_ucen_bridge.py` uses a mock native worker to verify alias dispatch, startup capability checks and mixed-profile prefix isolation. It does not load model weights or use CUDA. `test_room_admission.py` covers priority after a slot end, bounded backfill probes and cancellation promotion without a GPU.

`test_lora.py` covers config parsing, PEFT-to-file conversion against a NumPy dense-delta reference (names, GDN order, scales, refusals, cache keys), which aliases an engine serves, and HTTP routing with the `lora=` wire key through the mock worker. It uses no CUDA.

`test_qwen4_max_thinking.py` also covers the `think_wide` key per pass (thinking passes only; every pass of a plain-alias max request when INFO says `max_loop=1`; never the other efforts). `test_config.py` also covers the `max-loop` engine key. `test_looped_alias.py` covers the config's `loop`/`loop-depth`, the engine words `loop_words` builds (with `serve.engine.loop` mocked), the `:looped` variants an engine reporting INFO `loop=N` serves or refuses, the ` loop=1` wire key on GEN-family commands and PMATCH (plain wire unchanged), and the plain/looped partition, through the mock worker. It uses no CUDA.

`test_loop.py` covers the loop converter (round trip with folding, alignment, cache reuse, every refusal, damaged files) and the NumPy reference `tools/looped/loop_ref.py` (identity cases, bf16 rounding, fixture layout) on synthetic sidecars. It uses no CUDA.

`test_mini_tools.py` covers the mini tools themselves (`serve/mini_batch.py`): exact calculator results and limits, datetime forms, DST gaps and timezones, regex limits and timeouts, batch semantics and actionable errors. `test_thinking_batch.py` covers the private call end to end with the Qwen4 dialect and a mock engine: parser split sweeps (thinking, after `</think>`, after a preamble, in code, after a client call, unfinished, oversized), the exact appended ids and resumed thinking for xhigh/max, chained batches and the batch limit, the request policy (tool choice, formats, own grammar, reserved name, thinking off unchanged), the grammar, the flag, and Chat/Responses SSE with client calls passing through. No CUDA.

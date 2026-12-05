# serve

`server.py` launches the bridge. With an immutable `--ucen-artifact`, the base name and `-ucen` alias route through one native worker; the worker must advertise `INFO ucen=1` before READY.

The status console exposes `kv_pool` only when the running native worker reports a valid physical free/total cell pair. Slot context remains logical. The live and completed request records carry the resolved model name, context and prepared thinking effort; in vision `auto` they also record CPU, in-engine GPU or cache, and encoder-reported milliseconds for fresh work when available.

Qwen4 continuous batch supports `--loop-guard-mode off|observe|full` (default `full`). A request `loop_guard` field can only lower the mode; `repeat_ok: true` exempts the reply. Native logs record slot, event, phase level, period and cycle length. Full mode penalizes a predicted thinking-cycle continuation and can end thinking using the same continuation as a budget close; answer termination remains `stop`, with `usage.loop_guard: "terminated"` in Chat and Responses. No steering-text pass is injected.

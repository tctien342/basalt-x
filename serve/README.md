# serve

`server.py` launches the bridge. With an immutable `--ucen-artifact`, the base name and `-ucen` alias route through one native worker; the worker must advertise `INFO ucen=1` before READY.

Qwen4 continuous batch supports `--loop-guard-mode off|observe|full` (default `full`). A request `loop_guard` field can only lower the mode; `repeat_ok: true` exempts the reply. Native logs record slot, event, phase level, period and cycle length. Full mode penalizes a predicted thinking-cycle continuation and can end thinking using the same continuation as a budget close; answer termination remains `stop`, with `usage.loop_guard: "terminated"` in Chat and Responses. No steering-text pass is injected.

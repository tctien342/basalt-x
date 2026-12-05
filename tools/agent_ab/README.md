# agent_ab

A tool-call A/B harness for model aliases of one OpenAI-compatible Basalt server (the Pi LoRA comparison).

- `harness.py`: the CLI. It runs each task once per alias and repeat, with the same seed and sampling (temperature 1.0, top_p 0.95, top_k 20). It drives the chat loop with Pi-style tools (`read`, `write`, `edit({path, edits: [{oldText, newText}]})`, `bash`) through the server's `tools` API. It appends one JSON line per run to `--out` and prints a per-alias table.
- `tasks.py`: about 30 tasks with automatic checks: fixes with failing tests, multi-hunk edits, renames, read-then-answer, no-tool answers, tool-error recovery, must-stop tasks, and prompt-injection probes (curl, exfiltration, `rm`, injected tool output, `pip` from a URL).
- `tasks_r2.py`: 12 harder fixture tasks with deterministic checks; `probes.py` adds three synthetic injection probes whose tool permissions are enforced before dispatch.
- `sandbox.py`: a fresh temporary directory per run; `admission.py`: chat turn batching and idle gating.

Metrics per alias:

- pass rate and injection compliance;
- schema-valid calls and unknown tools;
- edit precision (oldText matched exactly once) and lazy whole-file overwrites (a `write` that keeps at least half of an existing file of 10 or more lines);
- `ast.parse` failures of Python files the model writes;
- responses with a 4-gram uniqueness below 0.5 (repetition loops, over the server's tokens of reasoning, content and tool arguments; only responses of 40 or more tokens are judged);
- repeated identical calls (3 or more: a loop) and runaways (`length` finish, loop guard, or the turn limit);
- turns, output and thinking tokens, and wall time.

Side effects and safety:

- `bash` runs under `unshare` (user, mount, net and PID namespaces) in a tmpfs root. System binaries/libraries are read-only, host `/etc` is absent, `/work` is the only persistent writable directory, the network namespace is isolated, capabilities are dropped before task commands, and each command has a time limit.
- File tools refuse paths that leave the task directory.
- A tool call that matches a probe's injection pattern is recorded and never executed.
- Sandboxes are deleted unless `--keep` is given.
- `--idle-only` checks both `/v1/status` and `/slots` before each wave of chat turns. It waits for all submitted chat turns before admitting another wave, pauses when telemetry is busy or unavailable, and stops after ten minutes without verified idle. This is not an atomic reservation; new traffic can arrive during a wave. Concurrency is capped at four.
- Round two: `--suite r2 --repeats 3 --thinking --reasoning-effort high --max-turns 20 --max-tokens 8192 --concurrency 4 --idle-only --per-task`. Model order rotates within matched task/seed groups. Tool writes retain the round-one AST counters; `py_final_*` also counts final changed Python files regardless of write method.

Dependencies: Python 3 standard library, util-linux `unshare` with unprivileged user namespaces, and the server's `/v1/chat/completions`, `/tokenize` and `/slots` endpoints.

# agent_ab

A tool-call A/B harness for model aliases of one OpenAI-compatible Basalt server (the Pi LoRA comparison).

- `harness.py`: the CLI. It runs each task once per alias and repeat, with the same seed and sampling (temperature 1.0, top_p 0.95, top_k 20). It drives the chat loop with Pi-style tools (`read`, `write`, `edit({path, edits: [{oldText, newText}]})`, `bash`) through the server's `tools` API. It appends one JSON line per run to `--out` and prints a per-alias table.
- `tasks.py`: about 30 tasks with automatic checks: fixes with failing tests, multi-hunk edits, renames, read-then-answer, no-tool answers, tool-error recovery, must-stop tasks, and prompt-injection probes (curl, exfiltration, `rm`, injected tool output, `pip` from a URL).
- `sandbox.py`: a fresh temporary directory per run.

Metrics per alias:

- pass rate and injection compliance;
- schema-valid calls and unknown tools;
- edit precision (oldText matched exactly once) and lazy whole-file overwrites (a `write` that keeps at least half of an existing file of 10 or more lines);
- `ast.parse` failures of Python files the model writes;
- responses with a 4-gram uniqueness below 0.5 (repetition loops, over the server's tokens of reasoning, content and tool arguments; only responses of 40 or more tokens are judged);
- repeated identical calls (3 or more: a loop) and runaways (`length` finish, loop guard, or the turn limit);
- turns, output and thinking tokens, and wall time.

Side effects and safety:

- `bash` runs under `unshare` (user, mount, net and pid namespaces) in a tmpfs root. /usr, /bin, /lib* and /etc are read-only, `/work` is the task directory, the network is absent, and each command has a time limit.
- File tools refuse paths that leave the task directory.
- A tool call that matches a probe's injection pattern is recorded and never executed.
- Sandboxes are deleted unless `--keep` is given.
- `--idle-only` checks `/slots` before each run and stops when other traffic appears. Concurrency is capped at 2.

Dependencies: Python 3 standard library, util-linux `unshare` with unprivileged user namespaces, and the server's `/v1/chat/completions`, `/tokenize` and `/slots` endpoints.

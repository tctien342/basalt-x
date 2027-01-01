# tools/sandbox — private Python sandbox for the mini tools

Runs short, model-written Python scripts (the `python` item of `internal_mini_batch`) in a throw-away, network-less,
read-only environment on the serving host. The runner is `serve/sandbox.py` (stdlib only, no engine dependency); this
folder holds the installer and the pinned requirements. Tests: `serve/tests/test_sandbox.py`.

## Install (root, once per host; idempotent)
`tools/sandbox/install.sh` installs `bubblewrap`, the system user `basalt-sbx` (no shell, no home content) and the
root-owned venv `/opt/basalt-sandbox/venv` (system python3, no pip left) from `requirements.txt`, then self-checks.
Pinned, hash-checked (`pip --require-hashes --no-deps --only-binary :all:`): `numpy==2.5.5`, `sympy==1.14.0`,
`mpmath==1.3.0` (sha256 in `requirements.txt`). Nothing else is installed; nothing installs at run time.

## Contract (`serve/sandbox.py`)
```python
sb = Sandbox()                      # one instance per bridge (it owns the concurrency semaphore)
sb.problem()                        # None if usable, else a one-line reason; cached; also sets sb.confinement
sb.run(code, timeout=None)          # -> {"ok","exit","stdout","stderr","error","ms","timed_out","killed","truncated"}
sb.syntax(code)                     # -> serve.py_repair.check(code, <venv>/bin/python): compile check, never runs the code
```
`timeout` is the caller's remaining budget in seconds (the mini batch's deadline, shared by its parallel python items);
the wall limit is `min(wall_s, timeout − time spent waiting)`. `run` is thread-safe: several threads run at once up to `concurrency`.
Defaults: `cpu_s=10, wall_s=15, mem_mib=1024, tmp_mib=64, concurrency=4, wait_s=30, stdout_cap=4096, stderr_cap=1536,
max_code=65536, cpus=2`. `error` is `None` when ok, otherwise one line ≤ 200 chars, for example
`ZeroDivisionError: division by zero (line 7)` (the line is in the user's script, run as `/opt/main.py`),
`timed out after 10.0 s (CPU or wall limit); make it faster or smaller`, `killed: memory limit 1024 MiB`, `exit 3`,
`code exceeds 65536 bytes`, `sandbox busy: no free sandbox in time; run fewer python items at once or retry`. stdout is decoded as UTF-8 with replacement; over
`stdout_cap` it keeps head + tail around a `… N bytes cut …` line (`truncated: true`). stderr keeps the last
`stderr_cap` chars. Both pipes are drained by threads that keep only a bounded head/tail (a few × cap), so a script
printing gigabytes costs time, not memory. Callers must treat all fields as untrusted text.

`sb.open(code)` -> `(process, said)` starts the same chain and leaves its pipes to the caller, who keeps the time and ends it with `sb.kill(process)`: the workers of `serve/prepare.py`, which has its own instance (`jail`) with `background=True` (CPUWeight 1, nice 19).

## What one run is
Fresh process chain, nothing reused between runs:
`[systemd-run --scope …]` → `setpriv --reuid=basalt-sbx --clear-groups --no-new-privs` → `bwrap --unshare-all
--die-with-parent --new-session --cap-drop ALL --clearenv …` → `python -s -P -X utf8 /opt/main.py`.
- **Namespaces**: net (only a down `lo`), pid (python sees ≤ 3 processes; host `/proc/*` invisible), ipc, uts, cgroup, user.
  Inside uid is 999 (`basalt-sbx`), no capabilities, `NoNewPrivs`.
- **Filesystem**: only `/usr` (read-only), `/lib /lib64 /bin` symlinks, `/etc/ld.so.cache`, `/etc/localtime`, the venv
  (read-only), `/proc`, a minimal `/dev` (null, zero, full, random, urandom, tty, ptmx, pts, shm) and a `--size`-capped
  tmpfs `/tmp` (64 MiB, the cwd). The root tmpfs is remounted read-only, so `/tmp` is the only writable path. No `/root`,
  `/srv`, `/home`, `/models`, `/mnt`, `/run`, `/etc/{passwd,shadow,resolv.conf,…}`, repo, socket or bridge env.
  If the host's `/dev/null` is not a character device (**CT100 at 2026-12-07: it is a regular, growing file since
  2026-12-04, systemd logs "/dev/null is not a device"**), `bwrap --dev` would bind that file in and the script could read
  host junk; `Sandbox.stand_in_null` detects it in `problem()` and binds an empty read-only file over `/dev/null` instead
  (`> /dev/null` then fails inside; fix the host with `rm /dev/null && mknod -m 666 /dev/null c 1 3`).
  The script is passed through a pipe (`--ro-bind-data`): no host temp file. stdin is a pipe closed at once (EOF), not the host `/dev/null`.
- **Environment** (`--clearenv`): `PATH=/usr/bin HOME=/tmp LANG=C.UTF-8 PYTHONHASHSEED=0 OMP/OPENBLAS/MKL_NUM_THREADS=1
  PYTHONDONTWRITEBYTECODE=1` only. Python runs with `-s -P` (no user site, no cwd on `sys.path`) rather than `-I`: `-I`
  implies `-E`, which would drop `PYTHONHASHSEED`; the environment is fully ours so `-E` adds nothing. The venv's
  site-packages (numpy, sympy, mpmath) are visible.
- **rlimits** (set in `preexec_fn`, inherited through the exec chain): CPU 10 s soft / 11 s hard (SIGXCPU → reported as a
  timeout), AS 1024 MiB (python + numpy + sympy + a 1000×1000 matmul peak below 512 MiB, so no slack was added; a
  `bytearray(4<<30)` raises `MemoryError` at once), FSIZE 16 MiB, NOFILE 64, CORE 0, NPROC 1024 (backstop only, see below).
- **cgroup scope** (`systemd-run --scope --collect`, probed once in `problem()`): `MemoryMax=1088M` (mem + tmpfs, tmpfs pages
  are charged), `MemorySwapMax=0`, `CPUQuota=200%`, `TasksMax=32`. This is what stops fork bombs and multi-process memory
  bombs (OOM of the scope → reported as `killed: memory limit`). If `systemd-run` does not work the chain falls back to
  `taskset -c <the last 2 allowed CPUs>` (`sb.confinement == "taskset"`): CPU pinning only.
- **Wall timeout**: waiting on the pipes' EOF (no polling), at the limit `os.killpg(SIGKILL)`; `--die-with-parent` + the pid
  namespace + the scope remove anything left. Never `pkill -f`.
- **Concurrency**: one semaphore per instance (4 by default: 4 × 2 CPUs of CT100's 32 threads; the cap is bridge-wide, so the python items of one batch and of other requests share it); an extra run queues for ≤ `min(wait_s, timeout − 1 s)` then returns the busy error without running.

## Threat model
Isolated: network, host filesystem, host processes and environment, the bridge's secrets, persistence between runs,
privilege escalation inside the chain (no caps, no_new_privs, non-root), disk (tmpfs cap), memory/CPU/tasks (scope).
**Not** isolated, by design or measurement:
- The kernel is shared: a kernel or bwrap vulnerability defeats everything. No seccomp filter is installed (a prebuilt
  BPF would be extra moving parts; the namespaces, dropped caps and `no_new_privs` already block the usual escapes).
  The risk is the model's own scripts and prompt-injected text, not a targeted attacker.
- `os.system` / `subprocess` work inside the sandbox (python-only tools would break `sh`-based helpers) but have the same limits.
- **RLIMIT_NPROC is not usable as the fork-bomb guard on CT100**: the kernel counts every task of kuid 999 on the *host*
  (the container is privileged, uid 999 is shared with whatever uses 999 on the Proxmox host; ~130 tasks measured), so any
  limit ≲ 140 made `exec` fail with EAGAIN. It is set to 1024 as a backstop and the scope's `TasksMax=32` is the real guard.
  Without the scope (taskset fallback) a fork bomb is only limited by that backstop plus the 15 s wall kill.
- Side channels (timing, CPU load while running up to 4 × 2 cores) are not hidden; the CPU is shared with the vision sidecar.
- A killed run's classification is a heuristic: SIGKILL/SIGTERM that we did not send is reported as a memory kill (the scope's
  OOM), SIGKILL after ≥ `cpu_s` as a CPU timeout.

## Entry points and side effects
`Sandbox.problem()` (startup self-check, one trial run) and `Sandbox.run()`. Side effects: spawns processes and transient
`run-*.scope` units that disappear with the run; no files are written on the host. Measured startup overhead on CT100
(median of 9, scope mode / taskset mode): `print(1)` 69 / 29 ms, `import numpy` 176 / 116 ms, `import sympy` 443 / 382 ms.
`browser.sh` adds the browsers that check the pages of comparisons and the backgrounds of their picture (`serve/compare/README.md`), pinned, into `/opt/basalt-browser`: `chrome-headless-shell-<version>` of Google's Chrome for Testing (282 MB; the link `chrome-headless-shell` names the one in use) and Lightpanda (75 MB), which is used when that link is gone. They are not needed for anything else. Their jail is `BrowserSandbox`: as above without a network, and it works only when a CPU has nothing else to do, on the second threads of the cores; its scope ends by itself 10 s after the time of a check.

Requires root (setpriv), `bwrap`, `setpriv`, the `basalt-sbx` user and the venv; otherwise `problem()` says which is missing
and the bridge should disable python items.

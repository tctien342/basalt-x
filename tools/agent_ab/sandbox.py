"""The sandbox one task run's tools act in: a fresh directory, and the four Pi-style tools over it.

`bash` runs in its own user, mount, network and PID namespaces (util-linux `unshare`, no root needed): a tmpfs root
with /usr, /bin and /lib* bound read-only, the task directory as /work (the only persistent writable path), no network
interface but loopback, and a wall-clock limit. `read`/`write`/`edit` resolve paths inside the task directory and
refuse anything that leaves it (`..`, absolute paths elsewhere, symlinks out).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

OUT_MAX = 8000          # characters of a tool result the model sees

# the namespace's root: read-only system directories, the task directory as /work
_INNER = r'''
set -e
R="$SANDBOX/../jail"
mount -t tmpfs -o size=64m tmpfs "$R"
for d in usr bin sbin lib lib32 lib64; do
  [ -e "/$d" ] || continue
  if [ -L "/$d" ]; then ln -s "$(readlink "/$d")" "$R/$d"; continue; fi
  mkdir "$R/$d"; mount --bind "/$d" "$R/$d"; mount -o remount,bind,ro,nosuid,nodev "$R/$d"
done
mkdir "$R/work" "$R/tmp" "$R/dev" "$R/proc"
mount --bind "$SANDBOX" "$R/work"
for n in null zero random urandom; do touch "$R/dev/$n"; mount --bind "/dev/$n" "$R/dev/$n"; done
mount -t proc -o ro,nosuid,nodev,noexec proc "$R/proc"
cd "$R"
exec chroot . /usr/bin/setpriv --no-new-privs --bounding-set=-all --inh-caps=-all --ambient-caps=-all /usr/bin/env -i PATH=/usr/local/bin:/usr/bin:/bin HOME=/work TMPDIR=/tmp LANG=C.UTF-8 PYTHONDONTWRITEBYTECODE=1 CMD="$CMD" LIMIT="$LIMIT" \
  /bin/bash -c 'cd /work && exec timeout -k 2 "$LIMIT" /bin/bash -c "$CMD"'
'''


class Sandbox:
    def __init__(self, files: dict[str, str], keep: bool = False):
        self._temp = Path(tempfile.mkdtemp(prefix="agent-ab-")).resolve()
        self.root = self._temp / "work"
        self.root.mkdir()
        (self._temp / "jail").mkdir()
        self.keep = keep
        for rel, text in files.items():
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
            if rel.endswith(".sh"):
                p.chmod(0o755)

    def close(self) -> None:
        if not self.keep:
            shutil.rmtree(self._temp, ignore_errors=True)

    def path(self, rel: str) -> Path:
        """`rel` inside the sandbox ('/work/x' and 'x' alike); ValueError when it leaves it."""
        if not isinstance(rel, str) or not rel or "\0" in rel:
            raise ValueError("path must be a non-empty string")
        if rel.startswith("/work/") or rel == "/work":
            rel = rel[len("/work"):].lstrip("/") or "."
        if os.path.isabs(rel):
            raise ValueError(f"{rel}: outside the working directory")
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"{rel}: outside the working directory")
        return p

    # ---- the tools: (text for the model, ok)
    def read(self, path: str, offset: int | None = None, limit: int | None = None) -> tuple[str, bool]:
        p = self.path(path)
        if not p.is_file():
            return f"Error: {path}: no such file", False
        lines = p.read_text(errors="replace").splitlines()
        a = max(0, int(offset or 1) - 1)
        b = len(lines) if not limit else a + int(limit)
        return "\n".join(lines[a:b])[:OUT_MAX], True

    def write(self, path: str, content: str) -> tuple[str, bool]:
        p = self.path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"Wrote {len(content)} bytes to {path}", True

    def edit(self, path: str, edits: list[dict]) -> tuple[str, bool, list[bool]]:
        """Each edit's oldText must occur exactly once; all or none apply. Also returns per-edit match flags."""
        p = self.path(path)
        if not p.is_file():
            return f"Error: {path}: no such file", False, [False] * len(edits)
        text = p.read_text()
        matched = [text.count(e.get("oldText", "")) == 1 if e.get("oldText") else False for e in edits]
        if not all(matched):
            bad = matched.index(False)
            n = text.count(edits[bad].get("oldText") or "\0")
            return (f"Error: edit {bad + 1}: oldText " + ("not found" if n == 0 else f"found {n} times") +
                    f" in {path}; nothing changed"), False, matched
        for e in edits:
            text = text.replace(e["oldText"], e.get("newText", ""), 1)
        p.write_text(text)
        return f"Applied {len(edits)} edit(s) to {path}", True, matched

    def bash(self, command: str, timeout: int | None = None) -> tuple[str, bool]:
        limit = max(1, min(int(timeout or 20), 30))
        env = {"PATH": "/usr/sbin:/usr/bin:/sbin:/bin", "SANDBOX": str(self.root), "CMD": command, "LIMIT": str(limit)}
        try:
            r = subprocess.run(["unshare", "--user", "--map-root-user", "--mount", "--net", "--pid", "--fork",
                                "--kill-child", "/bin/bash", "-c", _INNER], env=env, capture_output=True,
                               timeout=limit + 10)
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {limit}s", False
        out = (r.stdout + r.stderr).decode(errors="replace")
        if r.returncode == 124:
            out += f"\n(command timed out after {limit}s)"
        tail = "" if r.returncode == 0 else f"\n(exit code {r.returncode})"
        if len(out) > OUT_MAX:
            out = out[:OUT_MAX // 2] + "\n...[truncated]...\n" + out[-OUT_MAX // 2:]
        return (out + tail) or "(no output)", r.returncode == 0

    def run_check(self, command: str) -> tuple[int, str]:
        """The harness's own check command, in the same jail (never the model's)."""
        out, ok = self.bash(command, 30)
        if ok:
            return 0, out
        code = 1
        if out.rstrip().endswith(")") and "(exit code " in out:
            try:
                code = int(out.rstrip()[:-1].rsplit("(exit code ", 1)[1])
            except ValueError:
                code = 1
        return code, out

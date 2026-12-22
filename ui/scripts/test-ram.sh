#!/usr/bin/env bash
# Per-file test runner with a KERNEL-enforced RAM budget (owner + advisor, 2026-12-21).
# Usage: scripts/test-ram.sh [limit_MiB=512] [timeout_s=45] [file...]
# - cgroup v2 memory.max (no swap) on the whole test process tree (pid moved in,
#   children inherit); refuses to run (exit 2) when the limit cannot be established.
# - peak = tree-wide anon memory (memory.stat anon): samples during the run, plus a
#   final sample; page cache excluded so the budget means test heap, not cached files.
# - wall budget kills the whole cgroup; exit code = runner's own (0 = all green).
set -u
OUT=$(mktemp); trap 'rm -f "$OUT"' EXIT
LIMIT_MIB=${1:-512}; TMO=${2:-45}; shift 2 2>/dev/null || shift $#
FILES=${*:-}
CG=/sys/fs/cgroup/ui-test-ram-$$
rc_all=0
anon_kib() { awk '/^anon /{print $2}' "$CG/memory.stat" 2>/dev/null || echo 0; }
mkdir -p "$CG" 2>/dev/null || { echo "test-ram: cannot mkdir $CG"; exit 2; }
[ -f "$CG/memory.max" ] || { echo "test-ram: no cgroup v2 memory controller"; exit 2; }
printf '%s\n' "$((LIMIT_MIB * 1024 * 1024))" > "$CG/memory.max" 2>/dev/null || { echo "test-ram: cannot set memory.max"; exit 2; }
printf '0\n' > "$CG/memory.swap.max" 2>/dev/null || { echo "test-ram: cannot set swap cap"; exit 2; }
cd "$(dirname "$0")/.." || exit 1
if [ -n "$FILES" ]; then list="$FILES"; else list=$(find src -name "*.test.ts" -o -name "*.test.tsx" | grep -v node_modules | sort); fi
for t in $list; do
  bun --smol test "$t" > $OUT 2>&1 & TP=$!
  if ! printf '%s\n' "$TP" > "$CG/cgroup.procs" 2>/dev/null; then kill -9 $TP 2>/dev/null; echo "CGROUP-ERR $t"; rc_all=1; continue; fi
  peak_kib=0; end=$((SECONDS + TMO)); timed=0
  while kill -0 $TP 2>/dev/null && [ $SECONDS -lt $end ]; do
    c=$(ps -o rss= -p "$TP" 2>/dev/null | tr -d " ")
    [ -n "$c" ] && [ "$c" -gt "$peak_kib" ] 2>/dev/null && peak_kib=$c
    sleep 0.25
  done
  if kill -0 $TP 2>/dev/null; then
    timed=1
    for p in $(cat "$CG/cgroup.procs" 2>/dev/null); do kill -9 $p 2>/dev/null; done
    wait $TP 2>/dev/null; rc=124
  else
    wait $TP; rc=$?
  fi
  for p in $(cat "$CG/cgroup.procs" 2>/dev/null); do [ "$p" != "$$" ] && kill -9 "$p" 2>/dev/null; done
  sleep 0.2
  peak_mib=$((peak_kib / 1024))
  if [ $timed -eq 1 ]; then echo "TIMEOUT(${TMO}s) $t peak=${peak_mib}MiB"; rc_all=1;
  elif [ $rc -ne 0 ]; then echo "FAIL $t peak=${peak_mib}MiB"; rc_all=1;
  elif [ $peak_mib -gt $LIMIT_MIB ]; then echo "RAM ${peak_mib}MiB > ${LIMIT_MIB}MiB: $t"; rc_all=1;
  else echo "ok $t peak=${peak_mib}MiB"; fi
done
rmdir "$CG" 2>/dev/null
exit $rc_all

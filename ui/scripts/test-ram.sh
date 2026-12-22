#!/usr/bin/env bash
# Per-file test runner with a RAM/time budget (owner directive 2026-12-21).
# Usage: scripts/test-ram.sh [threshold_MB=512] [timeout_s=45]
# Fails (exit 1) if any test file exceeds the peak-RSS budget, the wall budget, or fails.
set -u
THRESH=${1:-512}; TMO=${2:-45}; rc_all=0
cd "$(dirname "$0")/.." || exit 1
for t in $(find src -name "*.test.ts" -o -name "*.test.tsx" | grep -v node_modules | sort); do
  bun --smol test "$t" > /tmp/javis-test-ram.out 2>&1 & TP=$!
  peak=0; end=$((SECONDS+TMO))
  while kill -0 $TP 2>/dev/null && [ $SECONDS -lt $end ]; do
    r=$(ps -o rss= -p $TP 2>/dev/null | tr -d " ")
    [ -n "$r" ] && [ "$r" -gt "$peak" ] && peak=$((r/1024))
    sleep 0.3
  done
  if kill -0 $TP 2>/dev/null; then
    kill -9 $TP 2>/dev/null; wait $TP 2>/dev/null
    echo "TIMEOUT(${TMO}s) $t peak=${peak}MB"; rc_all=1
  else
    wait $TP; rc=$?
    [ $rc -ne 0 ] && { echo "FAIL $t"; rc_all=1; }
  fi
  [ $peak -gt $THRESH ] && { echo "RAM ${peak}MB > ${THRESH}MB: $t"; rc_all=1; }
  echo "ok $t peak=${peak}MB"
done
exit $rc_all

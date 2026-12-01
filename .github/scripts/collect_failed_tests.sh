#!/usr/bin/env bash
# Writes the ids of the failed tests found in a pytest log to the `failed`
# output of the calling step. Usage: collect_failed_tests.sh <pytest log>
set -uo pipefail

log=$1
# Sorted, because the summary order changes between runs with pytest-xdist and
# the nightly report compares this list with the one from the previous run.
# Only the first 30 ids are kept, so a change beyond them is not seen.
failed=$(grep -E '^(FAILED|ERROR) ' "$log" 2>/dev/null | sed -E 's/ - .*$//' | LC_ALL=C sort -u || true)
count=$(printf '%s' "$failed" | grep -c . || true)
{
  echo "failed<<EOF_FAILED"
  printf '%s\n' "$failed" | head -n 30
  if [ "$count" -gt 30 ]; then echo "... and $((count - 30)) more"; fi
  echo "EOF_FAILED"
} >> "$GITHUB_OUTPUT"

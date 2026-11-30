#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
count="${1:-5}"
[[ "$count" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive repeat count" >&2; exit 2; }
mkdir -p experiments/results
batch=$(mktemp -d experiments/results/online_depth_batch.XXXXXXXX)
printf 'trial,exit_code,log\n' > "$batch/status.csv"
failed=0
for ((trial=1; trial<=count; trial++)); do
  log="$batch/trial_$trial.log"
  status=0
  PANDA_ONLINE_DEPTH=1 bash run_mock_replan_handoff.sh >"$log" 2>&1 || status=$?
  printf '%s,%s,%s\n' "$trial" "$status" "$log" >> "$batch/status.csv"
  printf 'Trial %s/%s exit=%s: %s\n' "$trial" "$count" "$status" "$log"
  if (( status != 0 )); then failed=1; fi
done
printf 'Batch results: %s\n' "$batch/status.csv"
exit "$failed"

#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
source .venv-curobo/bin/activate
export MUJOCO_GL=egl MPLBACKEND=Agg CUROBO_USE_LRU_CACHE=1
mkdir -p experiments/results
session=$(mktemp -d experiments/results/mock_handoff.XXXXXXXX)
prepare_options=()
if [[ "${PANDA_DEPTH_HANDOFF:-0}" == 1 || "${PANDA_ONLINE_DEPTH:-0}" == 1 ]]; then
  prepare_options=(--depth)
fi
if [[ "${PANDA_ONLINE_DEPTH:-0}" == 1 ]]; then
  touch "$session/online_depth"
fi
timeout 125s python experiments/replan_from_stop.py --prepare "$session/initial.csv" "${prepare_options[@]}"
timeout --signal=INT --kill-after=10s 240s bash run_mock_cancel_probe.sh \
  --handoff "${session##*/}" &
probe_pid=$!
trap 'kill -INT "$probe_pid" 2>/dev/null || true; wait "$probe_pid" 2>/dev/null || true' EXIT

deadline=$((SECONDS + 80))
capture_started=0
until [[ -f "$session/stopped.json" ]]; do
  kill -0 "$probe_pid" 2>/dev/null || { wait "$probe_pid"; exit 1; }
  if (( SECONDS >= deadline )); then
    echo "Timed out waiting for stopped joint feedback" >&2
    exit 1
  fi
  if [[ -f "$session/capture_requested" && "$capture_started" == 0 ]]; then
    capture_started=1
    timeout 4s python experiments/runtime_depth_fixture.py "$session" || {
      echo "Runtime depth capture failed; waiting for mock cancellation" >&2
      wait "$probe_pid"
      exit 1
    }
  fi
  sleep 0.2
done

timeout 125s python experiments/replan_from_stop.py "$session/stopped.json" \
  "$session/initial.csv" "$session/replanned.csv" \
  | tee "$session/planning.log"
wait "$probe_pid"
echo "Handoff artifacts: $session"

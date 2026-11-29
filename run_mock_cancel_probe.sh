#!/usr/bin/env bash
set -eo pipefail

project="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export APPTAINERENV_ROS_DOMAIN_ID="$((100 + RANDOM % 100))"
export APPTAINERENV_ROS_LOCALHOST_ONLY=0
args=()
if [[ "${1:-}" == --handoff ]]; then
  args=(--handoff /workspace/experiments/results/"$2")
fi

apptainer exec --fakeroot --pwd /root --bind "$project:/workspace" \
  "$project/container/rootfs/ubuntu22" bash -lc '
set -eo pipefail
source /opt/ros/humble/setup.bash
unset DISPLAY
log=$(mktemp)
ros2 launch moveit_resources_panda_moveit_config demo.launch.py \
  ros2_control_hardware_type:=mock_components >"$log" 2>&1 &
launch_pid=$!
trap "kill -INT $launch_pid 2>/dev/null || true; wait $launch_pid 2>/dev/null || true" EXIT
for ((attempt = 0; attempt < 100; attempt++)); do
  if grep -aEq "Configured and activated.*panda_arm_controller" "$log" &&
     grep -aEq "Configured and activated.*joint_state_broadcaster" "$log"; then
    trajectory=/workspace/experiments/results/panda_curobo_trajectory.csv
    if [[ "${1:-}" == --handoff ]]; then
      trajectory="$2/initial.csv"
    fi
    python3 /workspace/experiments/mock_cancel_probe.py --mock-only \
      "$trajectory" \
      /workspace/experiments/results/panda_mock_cancel.json "$@"
    exit
  fi
  sleep 0.5
done
tail -n 50 "$log"
exit 1
' mock-cancel "${args[@]}"

#!/usr/bin/env bash
set -eo pipefail

cd "$(dirname "$0")"
source .venv-curobo/bin/activate

export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST=8.9
export CUROBO_USE_LRU_CACHE=1
export MUJOCO_GL=egl
export MPLBACKEND=Agg

python experiments/curobo_dynamic_replanning.py

echo
echo "Dynamic replanning artifacts:"
stem=experiments/results/curobo_dynamic_replanning
if [[ "${PANDA_DEPTH_OBSTACLE:-0}" == 1 ]]; then
  stem=experiments/results/curobo_depth_replanning
fi
ls -lh "$stem.mp4" "$stem.png" "${stem}_metrics.json" "${stem}_trajectory.csv"

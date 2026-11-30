# GPU-Accelerated Robot Motion Planning

A reproducible motion-planning and dynamic-replanning project for the Franka Panda robot, built with **cuRobo, CUDA, PyTorch, MuJoCo, ROS 2 Humble, MoveIt2, and OMPL**.

The project runs GPU collision-aware trajectory generation on an RTX 4090, injects an obstacle into the robot's future path, validates that the current state remains safe, and generates a new collision-free trajectory online.

> 本项目以 Franka Panda 为对象，使用 cuRobo 在 GPU 上进行运动规划与动态障碍重规划，通过 MuJoCo 回放轨迹，并在 ROS 2 模拟控制器上验证轨迹执行。项目提供 MoveIt 2 / OMPL 基线对比和 30 个固定种子场景的实验结果。

## Highlights

[中文项目导读与前置知识](docs/PROJECT_GUIDE_ZH.md)

- CUDA-accelerated IK, collision checking, and trajectory optimization with cuRobo 0.7.8.
- Dynamic collision-world updates and online replanning.
- Automatic blocker validation: current state safe, future path invalidated.
- MuJoCo EGL rendering for headless servers.
- ROS 2 Humble, MoveIt2, OMPL RRTConnect, and ros2_control baseline.
- Deterministic 30-scene benchmark with CSV, JSON, plots, and Markdown reports.
- Apptainer isolation and Slurm GPU scheduling.

## Demo

![Dynamic obstacle replanning](experiments/results/curobo_dynamic_replanning.png)

[Watch the dynamic replanning video](experiments/results/curobo_dynamic_replanning.mp4)

The red solid geometry is the real collision obstacle. A translucent red halo is added only for visibility and does not affect planning or metrics.

## Results

### Multi-scene dynamic replanning

Thirty deterministic target and obstacle scenes were generated with random seed 20261123.
The smallest end-effector-to-obstacle-center distance across successful scenes was **8.18 cm**. This fixed set supports repeatable regression checks. Its size limits conclusions about generalization.

| Metric | Result |
|---|---:|
| Successful scenes | 28 / 30 |
| Success rate | **93.33%** |
| Replanning latency mean | 86.12 ms |
| Replanning latency P50 | **71.62 ms** |
| Replanning latency P95 | 141.58 ms |
| Mean joint-space path length | 0.6870 rad |
| Mean trajectory duration | 1.4979 s |
| Mean minimum EE-center clearance | 13.62 cm |
| Smallest EE-to-obstacle-center distance among successful scenes | **8.18 cm** |

![Multi-scene benchmark](experiments/results/multiscene_benchmark.png)

The two failures are intentionally retained:

- One scene could not construct a blocker that was safe for the current state while invalidating the future path.
- One scene failed collision-constrained IK within the configured search budget.

This preserves the real 93.33% success rate instead of filtering the dataset to report an artificial 100%.

### cuRobo GPU vs. MoveIt2 OMPL CPU

Both planners used the same Panda start configuration and target pose for 20 trials.

| Metric | cuRobo GPU | OMPL RRTConnect CPU |
|---|---:|---:|
| Success rate | 100% | 100% |
| Planning latency P50 | **34.391 ms** | 42.486 ms |
| Planning latency P95 | **37.528 ms** | 56.277 ms |
| Mean joint path length | **0.7144 rad** | 2.5865 rad |
| Mean trajectory duration | **1.2200 s** | 1.5435 s |

![Planner comparison](experiments/results/planner_comparison.png)

RRTConnect is a baseline for finding a feasible path quickly. These measurements describe this task, hardware, and planner configuration.

### Timing scope

The cuRobo scripts warm up the planner before collecting results and report `MotionGenResult.solve_time`. The benchmark wrappers do not add a `torch.cuda.synchronize()` wall-clock measurement. World updates and blocker selection take place outside the reported solve time. The single-run initial and replan timings alone cannot isolate first-call overhead.

### ROS 2 mock trajectory tracking

The Panda mock controller executed 62 cuRobo waypoints and returned 59 valid action-feedback samples. The seven joint RMSE values ranged from 0.000296 to 0.003508 rad. Joint 6 had the largest absolute error, 0.007913 rad. These are measurements from one mock-controller run.

### Single dynamic obstacle run

| Metric | Result |
|---|---:|
| Initial planning latency | 140.192 ms |
| Online replanning latency | **73.568 ms** |
| Obstacle position | 54.1% of the original path |
| Real obstacle size | 3.5 × 3.5 × 6.0 cm |
| Original-path EE-center distance | 0.0 cm |
| Replanned-path EE-center distance | **12.38 cm** |

A zero original-path distance verifies that the obstacle actually blocks the old path. The replanned trajectory increases the measured distance to 12.38 cm.

## System Architecture

```mermaid
flowchart LR
    A[Target pose and robot state] --> B[cuRobo GPU planner]
    B --> C[Initial collision-free trajectory]
    C --> D[Dynamic obstacle enters]
    D --> E[Update collision world]
    E --> F{Current state valid?}
    F -- No --> G[Reject blocker candidate]
    G --> E
    F -- Yes --> H{Future old path blocked?}
    H -- No --> G
    H -- Yes --> I[GPU online replanning]
    I --> J[New collision-free trajectory]
    J --> K[MuJoCo EGL rendering]
    J --> L[CSV and JSON metrics]
    M[MoveIt2 OMPL baseline] --> N[Planner comparison]
    B --> N
```

## Repository Layout

```text
robot_motion_control/
├── container/
│   ├── definition/                  # Apptainer definition files
│   └── tools/
├── ros2_ws/src/planner_benchmark/   # MoveIt2 OMPL baseline
├── experiments/
│   ├── panda_curobo_mujoco.py
│   ├── curobo_benchmark.py
│   ├── curobo_obstacle_visualization.py
│   ├── curobo_dynamic_replanning.py
│   ├── curobo_multiscene_benchmark.py
│   └── results/                     # Curated reproducibility artifacts
├── run_demo.sh
├── run_planner_comparison.sh
├── run_obstacle_visualization.sh
├── run_dynamic_replanning.sh
├── run_multiscene_benchmark.sh
├── setup_curobo_source.sh
└── PROJECT_WALKTHROUGH.md           # Detailed Chinese walkthrough
```

Large generated environments are intentionally excluded:

- Python virtual environments
- Apptainer rootfs
- downloaded cuRobo source
- ROS build/install/log directories
- intermediate videos and temporary results

## Environment

The validated environment is:

| Component | Version |
|---|---|
| Operating system | Ubuntu 22.04 |
| GPU | NVIDIA GeForce RTX 4090, 24 GB |
| Driver / CUDA runtime | 550.90.07 / CUDA 12.4 |
| Python | 3.10 |
| PyTorch | 2.4.0+cu124 |
| cuRobo | 0.7.8 |
| Warp | 1.7.2 |
| MuJoCo | 3.2.7 |
| ROS 2 | Humble |
| MoveIt2 | Humble packages |
| Container runtime | Apptainer 1.4.2 |

Warp is pinned to 1.7.2 because newer releases may require a newer NVIDIA driver.

## Setup

### 1. Create the Python environment

```bash
python3 -m venv .venv-curobo
source .venv-curobo/bin/activate
python -m pip install --upgrade pip
```

Install the CUDA 12.4 PyTorch build:

```bash
python -m pip install   --index-url https://download.pytorch.org/whl/cu124   torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0
```

Install the tested simulation dependencies:

```bash
python -m pip install   warp-lang==1.7.2   mujoco==3.2.7   matplotlib   imageio   imageio-ffmpeg
```

### 2. Download and install cuRobo

The setup script downloads the pinned cuRobo 0.7.8 source archive:

```bash
bash setup_curobo_source.sh
```

Then install it as an editable package:

```bash
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST=8.9
export MAX_JOBS=8

python -m pip install   -e third_party/curobo   --no-build-isolation
```

Verify the GPU and compiled extensions before running experiments.

### 3. ROS 2 / MoveIt2 baseline

ROS 2 Humble and MoveIt2 are isolated in the Apptainer Ubuntu 22.04 environment. The large writable rootfs is not committed. Rebuild it from the files under container/definition or adapt the scripts to an existing ROS 2 Humble installation.

## Run

On a Slurm-managed GPU server, replace PROJECT_ROOT with the repository path.

### Basic GPU planning and MuJoCo rendering

```bash
srun --gpus=1 bash -lc 'cd PROJECT_ROOT && bash run_demo.sh'
```

### cuRobo vs. MoveIt2 OMPL comparison

```bash
srun --gpus=1 bash -lc 'cd PROJECT_ROOT && bash run_planner_comparison.sh'
```

### Static obstacle visualization

```bash
srun --gpus=1 bash -lc 'cd PROJECT_ROOT && bash run_obstacle_visualization.sh'
```

### Dynamic obstacle online replanning

```bash
srun --gpus=1 bash -lc 'cd PROJECT_ROOT && bash run_dynamic_replanning.sh'
```

### Thirty-scene benchmark

```bash
srun --gpus=1 bash -lc 'cd PROJECT_ROOT && bash run_multiscene_benchmark.sh'
```

The benchmark uses a fixed seed, continues after individual scene failures, and writes:

- experiments/results/multiscene_runs.csv
- experiments/results/multiscene_summary.json
- experiments/results/multiscene_benchmark.png
- experiments/results/MULTISCENE_BENCHMARK.md

## Dynamic Replanning Logic

A naive implementation can place an obstacle on a future end-effector point while accidentally colliding with another link at the current robot state. cuRobo correctly rejects this as INVALID_START_STATE_WORLD_COLLISION.

The implemented scene generator searches candidate path fractions and obstacle sizes. A candidate is accepted only when:

1. the current execution state is valid in the updated world;
2. a later state on the original path is invalid;
3. the obstacle and selected path fraction are recorded for reproducibility.

The replanning goal is computed from the known reachable terminal joint configuration of the original successful trajectory. This reduces random IK failure without hiding collision constraints.

## ROS 2 and Real-Robot Path

The planning and benchmark framework can be reused for a real robot, but deployment is not a one-file model swap. It requires:

1. the vendor URDF/Xacro, joint limits, and collision geometry;
2. a matching cuRobo robot YAML and collision-sphere model;
3. MoveIt2 SRDF and planning-group configuration;
4. a ROS 2 FollowJointTrajectory-compatible controller;
5. base, camera, and workspace calibration;
6. velocity, acceleration, workspace, collision, and emergency-stop limits;
7. simulation and low-speed validation before normal operation.

The current repository is accurately described as GPU planning, ROS 2 interface validation, and MuJoCo simulation—not real-hardware deployment.

## Artifacts

| Artifact | Description |
|---|---|
| [Dynamic replanning video](experiments/results/curobo_dynamic_replanning.mp4) | Detect–replan–execute sequence |
| [Dynamic metrics](experiments/results/curobo_dynamic_replanning_metrics.json) | Single-scene quantitative result |
| [Multi-scene report](experiments/results/MULTISCENE_BENCHMARK.md) | 30-scene aggregate analysis |
| [Multi-scene raw runs](experiments/results/multiscene_runs.csv) | Per-scene data |
| [Planner comparison report](experiments/results/PLANNER_COMPARISON.md) | cuRobo vs. OMPL |
| [Detailed walkthrough](PROJECT_WALKTHROUGH.md) | Chinese implementation guide |

## Simulated depth calibration

The standalone MuJoCo depth calibration can be run with
`python experiments/mujoco_depth_fixture.py`. It renders one metric depth
frame from a fixed overhead camera, extracts the box pixels using simulator
geometry labels, and reconstructs the box center in a rotated and translated
base frame. It assumes a known box height and checks the estimated center
against simulator ground truth. The default dynamic replanning benchmarks use
programmatic obstacle injection. To exercise the depth input on the GPU server:

```bash
srun --gpus=1 env PANDA_DEPTH_OBSTACLE=1 bash run_dynamic_replanning.sh
```

This controlled mode renders each candidate in a separate overhead scene,
uses simulator segmentation and known box dimensions, and sends the recovered
center to cuRobo's collision world. The existing current-state and blocked-path
checks still gate replanning toward the original terminal pose. Its artifacts
use the `curobo_depth_replanning` prefix.

### RTX 4090 validation

In one controlled run, the camera captured 172 box pixels and the recovered
center was 0.153 mm from simulation ground truth. The updated collision model
preserved the current state and invalidated a later state on the original
trajectory. cuRobo replanned to the original terminal pose with 62 waypoints.

| Metric | Result |
|---|---:|
| Initial planner solve time | 146.22 ms |
| Replanning solve time | 78.91 ms |
| Minimum end-effector-to-box-center distance, original path | approximately 0.2 mm |
| Minimum end-effector-to-box-center distance, replanned path | 123.6 mm |

Solve times exclude depth rendering, point reconstruction, candidate selection,
and collision-world updates. The distance is measured from the end effector
to the box center. Whole-robot collision clearance was not measured.

### Paired depth benchmark

```bash
srun --gpus=1 env PANDA_DEPTH_PAIRED=1 bash run_multiscene_benchmark.sh
```

Each of the 30 fixed-seed scenes shares one initial trajectory, trigger state,
selected box, and terminal pose. Ground-truth replanning runs first. The depth
trial uses the estimated center of that same box and rechecks the trigger and
blocked states. Scenes without a valid blocker remain in the report as
unattempted depth trials. The CSV and JSON are saved as
`depth_paired_runs.csv` and `depth_paired_summary.json`.

Depth pipeline timing starts before the simulated frame is rendered and ends
after the state checks or planner attempt, with GPU synchronization outside
the start boundary and inside the end boundary. It includes renderer setup,
reconstruction, and world updates. Planner solve time is recorded separately.

On the RTX 4090, the ground-truth branch succeeded in 29 of 30 scenes
and the depth branch in 28 of 30. One scene had no valid blocker, so its
depth trial was not attempted. Of the 29 attempted depth trials, one
returned `IK_FAIL`. A single paired run does not identify whether the
center estimate caused the failure.

| Depth metric | P50 | P95 | Samples |
|---|---:|---:|---:|
| Box-center error | 0.93 mm | 1.66 mm | 29 |
| Depth-to-replanning attempt | 142.94 ms | 311.45 ms | 29 |
| Planner solve time | 71.40 ms | 135.83 ms | 28 successes |

The exported trajectory preserves the original and replanned sample intervals.
The metrics include the maximum start-position mismatch and the change in
finite-difference joint velocity across the join.

### ROS 2 mock cancellation and replanning

```bash
srun --gpus=1 bash run_mock_replan_handoff.sh
```

The experiment cancels the original trajectory, observes the stopped joint
state through ROS 2, and uses that state to plan around a programmatically
inserted obstacle. The same Panda mock controller executes the new trajectory.

| Measurement | One RTX 4090 run |
|---|---:|
| Cancellation request to `CANCELED` | 21.87 ms |
| Cancellation request to stable joint-state observation | 209.75 ms |
| Replanning solve time | 345.93 ms |
| Replanned waypoints / execution feedback samples | 79 / 72 |
| Maximum joint-angle mismatch at resumed start | 3.61 × 10⁻⁸ rad |
| Largest per-joint tracking RMSE on resumed motion | 0.00242 rad |

The resumed action returned `SUCCEEDED`, the launch stopped, and Slurm
reported exit code 0. The stabilization time includes the observation window.
The solve time excludes cancellation, candidate search, and dispatch.
This scenario uses a simulated controller and a programmatically placed box.
The separate depth benchmark uses simulated camera input.
The session folder under `experiments/results/mock_handoff.*` contains the
initial trajectory, stopped state, replanned trajectory, and planning log.

### Simulated depth and ROS 2 mock handoff

```bash
srun --gpus=1 env PANDA_DEPTH_HANDOFF=1 bash run_mock_replan_handoff.sh
```

One RTX 4090 run recovered the box center from 172 simulated depth points,
verified that it blocked waypoint 33 of the original plan, and used the same
estimate to replan from the controller's observed stopped state. The old
action returned `CANCELED`, the resumed action returned `SUCCEEDED`, and the
mock launch shut down normally.

| Measurement | Result |
|---|---:|
| Depth capture and reconstruction | 87.17 ms |
| Box-center error against simulation truth | 0.153 mm |
| Cancel request to stable joint-state observation | 209.99 ms |
| Replanning solve from the stopped state | 381.25 ms |
| Resumed waypoints / feedback samples | 80 / 73 |
| Maximum resumed start mismatch | 3.57 × 10⁻⁸ rad |
| Largest per-joint tracking RMSE | 0.00250 rad |

The frame is captured before execution and cancellation is scheduled.
The measurements describe separate stages of one controlled run.
The 381.25 ms value is planner solve time and excludes capture, cancellation,
and dispatch.

An experimental runtime mode (`PANDA_ONLINE_DEPTH=1`) requests a fresh
MuJoCo frame while the slowed mock trajectory is active. The frame must
match the prevalidated fixed-box observation before it triggers cancellation.
The planner then uses the refreshed estimate. The report records request-to-cancel
latency separately from rendering and reconstruction.

On one RTX 4090 run, the frame request to cancel request took 300.15 ms,
and cancellation to stable joint-state observation took 219.76 ms.
Replanning took 474.56 ms of solver time and produced 81 waypoints.
The resumed action returned `SUCCEEDED` with 74 feedback samples and a
largest per-joint RMSE of 0.00251 rad. Slurm exited with code 0.
The observed stopped pose matched the first original waypoint within
reported precision. A subsequent run added a motion gate before the frame
request and validated interruption after measurable initial motion:

```bash
srun --gpus=1 env PANDA_ONLINE_DEPTH=1 bash run_mock_replan_handoff.sh
```

| Measurement | Motion-gated RTX 4090 run |
|---|---:|
| Largest observed joint displacement from the first waypoint before frame request | 0.00100024 rad |
| Frame request to cancel request | 391.26 ms |
| Cancel request to stable joint-state observation | 248.70 ms |
| Replanning solver time | 347.87 ms |
| Resumed waypoints / feedback samples | 78 / 71 |
| Maximum resumed start mismatch | 5.94 × 10⁻⁸ rad |
| Largest per-joint tracking RMSE | 0.00261 rad |

The old action returned `CANCELED`, the resumed action returned
`SUCCEEDED`, and Slurm exited with code 0. The frame request is gated on
observed joint motion and uses a slowed mock trajectory and a fixed,
prevalidated simulation obstacle.

### Repeatability and stage timing

```bash
source .venv-curobo/bin/activate
srun --gpus=1 python experiments/repeat_depth_pair.py \
  --paired-csv experiments/results/depth_paired_runs.csv --repeats 10
srun --gpus=1 bash run_online_depth_repeats.sh 5
```

The first command finds the truth-success/depth-IK-failure scene in the
previous CSV. It regenerates that seed's scenario once, then holds the initial
trajectory, stop configuration, selected box and terminal pose fixed across
repeats. Truth-first and depth-first order alternate. CUDA-synchronized
capture, world update, state checks and planner-call wall times are logged
separately from planner solve time. If regeneration selects another blocker,
the saved preparation geometry makes that difference inspectable.

The second command repeats the fixed mock handoff and records every exit code
and log. Successful sessions also retain `execution.json`, including the
elapsed time from stable feedback to observing the replanned file and from
sending the resumed goal to acceptance. The former includes process startup,
planning and file polling. These entry points await GPU and ROS 2 batch validation.

## Limitations

- The baseline injects obstacle poses directly. The depth experiment uses simulated frames, simulator object labels, and known box dimensions.
- EE-center distance is an interpretable visualization metric; full safety assessment must use whole-robot collision distance.
- MuJoCo provides simulated depth rendering and kinematic trajectory playback. Torque control has not been evaluated.
- The benchmark covers 30 deterministic scenes on one robot and one GPU.
- Real-robot safety and controller validation remain future work.

## Next Steps

- Depth-camera or point-cloud updates to the cuRobo world.
- ROS 2 action bridge from cuRobo trajectories to ros2_control.
- Multi-obstacle and moving-obstacle benchmarks.
- Real robot model and controller adaptation.
- Task-level grasping or embodied-agent integration.

## Safety

All current execution is simulation-only. Real-robot deployment requires the vendor driver, accurate robot and collision models, calibration, conservative limits, emergency-stop procedures, and low-speed validation.

## References

- [NVIDIA cuRobo](https://github.com/NVlabs/curobo)
- [ROS 2 Control](https://github.com/ros-controls/ros2_control)
- [MuJoCo](https://github.com/google-deepmind/mujoco)
- [MoveIt 2](https://github.com/moveit/moveit2)

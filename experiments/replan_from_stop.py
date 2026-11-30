"""Replan a mock-controller trajectory from its observed stopped state."""

import csv
from collections import Counter
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from curobo_multiscene_benchmark import (
    JOINT_NAMES, load_base_world, update_world, solve, terminal_goal,
    make_planner, joint_state, end_effector_positions, valid_flag,
)
from curobo_dynamic_replanning import plan_with_dynamic_obstacle


def prepare_initial_trajectory(output_path):
    """Use the same initial motion as the validated dynamic-obstacle demo."""
    result = plan_with_dynamic_obstacle()
    positions = result["initial"]
    times = np.arange(len(positions)) * result["initial_dt"]
    np.savetxt(output_path, np.column_stack([times, positions]), delimiter=",",
               header="time_s," + ",".join(JOINT_NAMES), comments="")
    if "--depth" in sys.argv:
        from mujoco_depth_fixture import capture_box_center

        truth, dims = result["blocker_position"], result["blocker_dims"]
        started = perf_counter()
        center, count, _ = capture_box_center(truth, dims)
        capture_ms = (perf_counter() - started) * 1000
        planner, tensor_args = result["planner"], result["tensor_args"]
        world = load_base_world()
        world["cuboid"]["depth_blocker"] = {
            "pose": [*center.tolist(), 1.0, 0.0, 0.0, 0.0],
            "dims": dims.tolist(),
        }
        update_world(planner, world)
        index = result["blocked_index"]
        valid, status = planner.check_start_state(joint_state(tensor_args, positions[index]))
        if valid_flag(valid) or "WORLD_COLLISION" not in str(status):
            raise RuntimeError(f"Depth obstacle did not block the selected old waypoint: {status}")
        observation = {
            "obstacle_source": "simulated_depth",
            "center_m": center.tolist(),
            "fixture_center_m": truth.tolist(),
            "dimensions_m": dims.tolist(),
            "blocked_waypoint": index,
            "point_count": count,
            "center_error_m": float(np.linalg.norm(center - truth)),
            "capture_and_reconstruction_ms": capture_ms,
        }
        output_path.with_name("observation.json").write_text(json.dumps(observation, indent=2))
        print(json.dumps(observation), flush=True)


def main():
    stopped_path, initial_path, output_path = map(Path, sys.argv[1:])
    stopped = json.loads(stopped_path.read_text(encoding="utf-8"))
    if stopped["joint_names"] != JOINT_NAMES:
        raise ValueError("Stopped-state joint order does not match Panda")
    q = np.asarray(stopped["stopped_positions_rad"])
    if q.shape != (7,) or not np.isfinite(q).all():
        raise ValueError("Invalid stopped-state joints")
    with initial_path.open(newline="", encoding="utf-8") as stream:
        old = np.array([[float(row[name]) for name in JOINT_NAMES]
                        for row in csv.DictReader(stream)])
    planner, tensor_args = make_planner()
    start = joint_state(tensor_args, q)
    goal = terminal_goal(planner, tensor_args, old[-1])
    nearest = int(np.argmin(np.linalg.norm(old - q, axis=1)))
    centers = end_effector_positions(planner, tensor_args, old)

    base_world = load_base_world()
    update_world(planner, base_world)
    start_valid, start_status = planner.check_start_state(start)
    if not valid_flag(start_valid):
        raise RuntimeError(f"Measured stopped state is invalid before obstacle insertion: {start_status}")
    terminal_state = joint_state(tensor_args, old[-1])
    terminal_valid, terminal_status = planner.check_start_state(terminal_state)
    if not valid_flag(terminal_valid):
        raise RuntimeError(f"Original terminal state is invalid in the base world: {terminal_status}")

    failures = Counter()
    observation_path = initial_path.with_name("runtime_depth.json")
    if not observation_path.is_file():
        observation_path = initial_path.with_name("observation.json")
    observation = json.loads(observation_path.read_text()) if observation_path.is_file() else None
    # A box centered on the future tool can overlap a different link at the
    # stopped pose. Probe around the future tool in the Panda base frame.
    directions = np.vstack((np.zeros(3), np.eye(3), -np.eye(3)))
    candidates = [
        (index, [width, width, max(0.04, width * 1.5)], center + radius * direction)
        for index in range(max(nearest + 2, len(old) // 4), len(old) - 2, 3)
        for center in (centers[index],)
        for width in (0.02, 0.035)
        for radius in (0.025, 0.045, 0.065)
        for direction in directions
        if radius == 0.025 or direction.any()
    ]
    if observation is not None:
        candidates = [(observation["blocked_waypoint"], observation["dimensions_m"],
                       np.asarray(observation["center_m"]))]
        if observation["blocked_waypoint"] <= nearest:
            raise RuntimeError("Depth obstacle waypoint is no longer ahead of the stopped state")
    for index, dimensions, center in candidates:
        world = load_base_world()
        world.setdefault("cuboid", {})["stop_replan_blocker"] = {
            "pose": [*center.tolist(), 1.0, 0.0, 0.0, 0.0],
            "dims": dimensions,
        }
        update_world(planner, world)
        start_valid, status = planner.check_start_state(start)
        if not valid_flag(start_valid):
            failures[f"START_{status}"] += 1
            continue
        terminal_valid, status = planner.check_start_state(terminal_state)
        if not valid_flag(terminal_valid):
            failures[f"TERMINAL_{status}"] += 1
            continue
        old_valid, status = planner.check_start_state(joint_state(tensor_args, old[index]))
        if valid_flag(old_valid) or "WORLD_COLLISION" not in str(status):
            failures[f"OLD_PATH_{status}"] += 1
            continue
        plan, status = solve(planner, start, goal, attempts=32)
        if plan is None:
            failures[f"REPLAN_{status}"] += 1
            print(f"Candidate {index}, dimensions {dimensions}: {status}", flush=True)
            continue
        positions = plan["positions"]
        gap = float(np.max(np.abs(positions[0] - q)))
        if gap > 1e-4:
            raise RuntimeError(f"Replanned start differs from feedback by {gap:.6g} rad")
        times = np.arange(len(positions)) * plan["dt"]
        temporary = output_path.with_suffix(".tmp")
        np.savetxt(temporary, np.column_stack([times, positions]), delimiter=",",
                   header="time_s," + ",".join(JOINT_NAMES), comments="")
        temporary.replace(output_path)
        print(json.dumps({"blocked_waypoint": index, "blocker_center_m": center.tolist(),
                          "obstacle_source": "simulated_depth" if observation else "programmatic",
                          "start_gap_rad": gap,
                          "solve_ms": plan["latency_ms"], "waypoints": len(positions)}))
        return
    raise RuntimeError(
        f"No executable replan from stopped state near old waypoint {nearest}. "
        f"Candidates: {len(candidates)}. Failure counts: {dict(failures)}"
    )


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--prepare":
        prepare_initial_trajectory(Path(sys.argv[2]))
    else:
        main()

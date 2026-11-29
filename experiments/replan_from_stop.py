"""Replan a mock-controller trajectory from its observed stopped state."""

import csv
import json
import sys
from pathlib import Path

import numpy as np

from curobo_multiscene_benchmark import (
    JOINT_NAMES, load_base_world, update_world, solve, terminal_goal,
    make_planner, joint_state, end_effector_positions, valid_flag,
)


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

    for index in range(max(nearest + 2, len(old) // 2), len(old) - 1, 3):
        world = load_base_world()
        world.setdefault("cuboid", {})["stop_replan_blocker"] = {
            "pose": [*centers[index].tolist(), 1.0, 0.0, 0.0, 0.0],
            "dims": [0.035, 0.035, 0.06],
        }
        update_world(planner, world)
        start_valid, _ = planner.check_start_state(start)
        old_valid, _ = planner.check_start_state(joint_state(tensor_args, old[index]))
        if not valid_flag(start_valid) or valid_flag(old_valid):
            continue
        plan, _ = solve(planner, start, goal, attempts=32)
        if plan is None:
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
        print(json.dumps({"blocked_waypoint": index, "start_gap_rad": gap,
                          "solve_ms": plan["latency_ms"], "waypoints": len(positions)}))
        return
    raise RuntimeError("No executable replan found from the measured stopped state")


if __name__ == "__main__":
    main()

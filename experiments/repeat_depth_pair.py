"""Repeat one paired scene with fixed geometry and alternating planner order."""

import argparse
import csv
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from curobo_multiscene_benchmark import (
    N_SCENES, RANDOM_SEED, TARGET_RANGES, joint_state, make_planner,
    run_scene, solve, update_world, valid_flag,
)
from mujoco_depth_fixture import capture_box_center


def timed(operation):
    torch.cuda.synchronize()
    started = perf_counter()
    result = operation()
    torch.cuda.synchronize()
    return result, (perf_counter() - started) * 1000


def branch(planner, blocker, old_state, terminal_state, goal, source):
    world = deepcopy(blocker["world"])
    row = {"source": source, "success": False}
    try:
        if source == "depth":
            row["status"] = "DEPTH_CAPTURE_ERROR"
            measured, row["capture_wall_ms"] = timed(
                lambda: capture_box_center(blocker["position"], blocker["dims"]))
            center, count, _ = measured
            row["depth_points"] = count
            row["center_error_m"] = float(np.linalg.norm(center - blocker["position"]))
            world["cuboid"]["benchmark_blocker"]["pose"][:3] = center.tolist()

        row["status"] = "WORLD_UPDATE_ERROR"
        _, row["world_update_wall_ms"] = timed(lambda: update_world(planner, world))

        def check():
            for name, state, expected in (
                ("START", blocker["replan_start"], True),
                ("OLD_PATH", old_state, False),
                ("TERMINAL", terminal_state, True),
            ):
                valid, status = planner.check_start_state(state)
                if valid_flag(valid) != expected:
                    return f"{name}_{status}"
                if not expected and "WORLD_COLLISION" not in str(status):
                    return f"{name}_{status}"
            return None

        row["status"] = "STATE_CHECK_ERROR"
        invalid, row["state_checks_wall_ms"] = timed(check)
        if invalid:
            row["status"] = invalid
            return row

        row["status"] = "SOLVE_ERROR"
        solved, row["plan_call_wall_ms"] = timed(
            lambda: solve(planner, blocker["replan_start"], goal, attempts=32))
        result, status = solved
        row.update(success=result is not None, status=status)
        if result is not None:
            row["planner_solve_ms"] = result["latency_ms"]
    except Exception as error:
        row["error"] = str(error)
    return row


def find_failure(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        matches = [int(row["scene_id"]) for row in csv.DictReader(stream)
                   if row["success"].lower() == "true" and "IK_FAIL" in row["depth_status"]]
    if len(matches) != 1:
        raise ValueError(f"Expected one truth-success/depth-IK_FAIL scene, found {matches}. Use --scene.")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--scene", type=int, choices=range(1, N_SCENES + 1), metavar="1..30")
    choice.add_argument("--paired-csv", type=Path)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("experiments/results/repeat_depth_pair"))
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least two")
    if not torch.cuda.is_available():
        raise RuntimeError("Run inside a Slurm GPU job")
    scene = args.scene if args.scene is not None else find_failure(args.paired_csv)
    offsets = np.random.default_rng(RANDOM_SEED).uniform(
        TARGET_RANGES[:, 0], TARGET_RANGES[:, 1], size=(N_SCENES, 3))
    planner, tensor_args = make_planner()
    rows = []

    def replay(blocker, initial, goal):
        old_state = joint_state(tensor_args, initial[blocker["path_index"]])
        terminal_state = joint_state(tensor_args, initial[-1])
        for repeat in range(args.repeats):
            order = ("truth", "depth") if repeat % 2 == 0 else ("depth", "truth")
            for index, source in enumerate(order, 1):
                result = branch(planner, blocker, old_state, terminal_state, goal, source)
                rows.append({"scene": scene, "repeat": repeat + 1, "order": index, **result})
                print(json.dumps(rows[-1]), flush=True)
        return {"status": "PREPARED", "blocked_waypoint": blocker["path_index"],
                "center_m": blocker["position"].tolist(), "dimensions_m": blocker["dims"].tolist()}

    prepared = run_scene(planner, tensor_args, planner.get_retract_config(),
                         offsets[scene - 1], scene, on_prepared=replay)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {"scene": scene, "seed": RANDOM_SEED, "requested_repeats": args.repeats,
               "preparation": prepared, "trials": len(rows)}
    for source in ("truth", "depth"):
        subset = [row for row in rows if row["source"] == source]
        summary[source] = {"successes": sum(row["success"] for row in subset),
                           "statuses": dict(Counter(row["status"] for row in subset))}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if rows:
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with (args.output / "runs.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    print(json.dumps(summary, indent=2))
    if not rows:
        raise RuntimeError(f"Scene preparation failed: {prepared['status']}")


if __name__ == "__main__":
    main()

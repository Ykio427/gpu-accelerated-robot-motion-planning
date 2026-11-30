"""Refresh the depth observation for the prevalidated mock obstacle."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from mujoco_depth_fixture import capture_box_center


def main(session):
    observation = json.loads((session / "observation.json").read_text())
    started = perf_counter()
    center, count, _ = capture_box_center(
        observation["fixture_center_m"], observation["dimensions_m"])
    deviation = np.linalg.norm(center - observation["center_m"])
    if not np.isfinite(deviation) or deviation > 1e-5:
        raise RuntimeError("Runtime frame differs from the prevalidated obstacle")
    observation.update(
        center_m=center.tolist(),
        point_count=count,
        capture_and_reconstruction_ms=(perf_counter() - started) * 1000,
        center_error_m=float(np.linalg.norm(center - observation["fixture_center_m"])),
    )
    temporary = session / "runtime_depth.tmp"
    temporary.write_text(json.dumps(observation, indent=2))
    temporary.replace(session / "runtime_depth.json")


if __name__ == "__main__":
    main(Path(sys.argv[1]))

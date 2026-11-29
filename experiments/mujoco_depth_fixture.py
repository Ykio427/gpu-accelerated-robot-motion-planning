"""Validate metric depth and base-frame reconstruction with a known box."""

import json

import mujoco
import numpy as np

from depth_projection import depth_to_base_points


SCENE = """
<mujoco>
  <visual><global offwidth="320" offheight="240"/></visual>
  <worldbody>
    <body name="base_frame" pos="0.1 -0.2 0.03" euler="0 0 30">
      <camera name="depth" pos="0 0 1.7" fovy="45"/>
      <geom name="blocker" type="box" pos="0.18 0.12 0.2"
            size="0.06 0.04 0.1"/>
      <geom type="plane" size="1 1 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""


def capture_box_center(position, dimensions):
    """Render an axis-aligned box and recover its center from its top face."""
    half_size = np.asarray(dimensions) / 2
    scene = SCENE.replace("0.18 0.12 0.2", " ".join(map(str, position)))
    scene = scene.replace("0.06 0.04 0.1", " ".join(map(str, half_size)))
    model = mujoco.MjModel.from_xml_string(scene)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    camera_id = model.camera("depth").id
    base_id = model.body("base_frame").id
    box_id = model.geom("blocker").id
    with mujoco.Renderer(model, height=240, width=320) as renderer:
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera="depth")
        depth = renderer.render()
        renderer.disable_depth_rendering()
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="depth")
        segments = renderer.render()

    # Simulator geom IDs supply a known mask for this calibration fixture.
    mask = (segments[..., 0] == box_id) & (
        segments[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    )
    points = depth_to_base_points(
        depth, mask, model.cam_fovy[camera_id],
        data.cam_xpos[camera_id], data.cam_xmat[camera_id],
        data.xpos[base_id], data.xmat[base_id],
    )
    if len(points) < 20:
        raise RuntimeError("Too few depth pixels on the calibration box")

    # From above, measure the top footprint and use the known box height.
    top = points[np.abs(points[:, 2] - points[:, 2].max()) < 0.001]
    if len(top) < 20:
        raise RuntimeError("Too few points on the calibration box top")
    lower_xy = top[:, :2].min(axis=0)
    upper_xy = top[:, :2].max(axis=0)
    center = np.r_[(lower_xy + upper_xy) / 2, np.median(top[:, 2]) - half_size[2]]
    return center, len(points), len(top)


def main():
    position = [0.18, 0.12, 0.2]
    center, point_count, top_count = capture_box_center(position, [0.12, 0.08, 0.2])
    error = float(np.linalg.norm(center - position))
    print(json.dumps({
        "depth_points": point_count,
        "top_surface_points": top_count,
        "estimated_center_base_m": center.tolist(),
        "center_error_m": error,
    }, indent=2))
    if error > 0.005:
        raise RuntimeError("Reconstructed center differs by more than 5 mm")


if __name__ == "__main__":
    main()

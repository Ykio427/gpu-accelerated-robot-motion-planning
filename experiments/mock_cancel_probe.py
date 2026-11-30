"""Measure cancellation and post-cancel joint settling on a Panda mock controller."""

import argparse
import csv
import json
import math
from pathlib import Path
from time import monotonic

import rclpy
from action_msgs.msg import GoalStatus
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectoryPoint


JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
MIN_OLD_MOTION_RAD = 1e-3


def wait_for(node, condition, timeout):
    deadline = monotonic() + timeout
    while not condition():
        if monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for the mock controller")
        rclpy.spin_once(node, timeout_sec=min(0.05, max(0.0, deadline - monotonic())))


def load_goal(path, minimum_duration=0.5, time_scale=2.0):
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = JOINTS
    previous_time = -1.0
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            time_s = float(row["time_s"])
            positions = [float(row[name]) for name in JOINTS]
            if (not math.isfinite(time_s) or time_s < 0 or time_s <= previous_time or
                    not all(map(math.isfinite, positions))):
                raise ValueError("Invalid joint positions or waypoint timestamps")
            previous_time = time_s
            point = JointTrajectoryPoint()
            point.positions = positions
            point.time_from_start = Duration(seconds=0.5 + time_scale * time_s).to_msg()
            goal.trajectory.points.append(point)
    if len(goal.trajectory.points) < 2 or previous_time < minimum_duration:
        raise ValueError("Trajectory has insufficient points or duration")
    return goal


def run_probe(node, goal, handoff=None):
    samples = []

    def on_state(message):
        positions = dict(zip(message.name, message.position))
        if all(name in positions and math.isfinite(positions[name]) for name in JOINTS):
            samples.append((monotonic(), [positions[name] for name in JOINTS]))

    subscription = node.create_subscription(JointState, "/joint_states", on_state, qos_profile_sensor_data)
    client = ActionClient(node, FollowJointTrajectory, "/panda_arm_controller/follow_joint_trajectory")
    if not client.wait_for_server(timeout_sec=15):
        raise TimeoutError("Panda trajectory action is unavailable")
    wait_for(node, lambda: bool(samples), 5)
    sent = client.send_goal_async(goal)
    wait_for(node, sent.done, 5)
    handle = sent.result()
    if not handle.accepted:
        raise RuntimeError("Mock controller rejected the trajectory")
    result = handle.get_result_async()
    accepted_at = monotonic()
    trigger = accepted_at + (0.62 if handoff is not None else 0.75)
    wait_for(node, lambda: result.done() or monotonic() >= trigger, 2)
    if result.done():
        raise RuntimeError("Trajectory ended before cancellation")
    depth_trigger_ms = None
    depth_failure = None
    motion_before_trigger = None
    if handoff is not None and (handoff / "online_depth").is_file():
        initial_positions = goal.trajectory.points[0].positions

        def measured_motion():
            stamp, positions = samples[-1]
            if stamp <= trigger:
                return 0.0
            return max(abs(a - b) for a, b in zip(positions, initial_positions))

        try:
            wait_for(node, lambda: measured_motion() >= MIN_OLD_MOTION_RAD or result.done(), 3)
        except TimeoutError:
            depth_failure = "Old trajectory did not produce measurable joint motion"
        if result.done():
            raise RuntimeError("Old action ended before the runtime depth request")
        if depth_failure is None:
            motion_before_trigger = measured_motion()
            requested_frame = monotonic()
            (handoff / "capture_requested").touch()
            observed = handoff / "runtime_depth.json"
            try:
                wait_for(node, lambda: observed.is_file() or result.done(), 4)
            except TimeoutError:
                pass
            if not observed.is_file() or result.done():
                depth_failure = "Runtime depth observation failed"
            depth_trigger_ms = (monotonic() - requested_frame) * 1000
    requested = monotonic()
    cancel = handle.cancel_goal_async()
    wait_for(node, cancel.done, 5)
    if not cancel.result().goals_canceling:
        raise RuntimeError("Controller did not accept cancellation")
    wait_for(node, result.done, 5)
    if result.result().status != GoalStatus.STATUS_CANCELED:
        raise RuntimeError("Trajectory did not reach CANCELED status")
    if depth_failure:
        raise RuntimeError(f"{depth_failure}; mock motion canceled")
    canceled = monotonic()

    def settled():
        recent = [sample for sample in samples if sample[0] > canceled and
                  sample[0] >= monotonic() - 0.25]
        return (len(recent) >= 3 and recent[-1][0] - recent[0][0] >= 0.18 and
                all(max(values) - min(values) <= 1e-4
                    for values in zip(*(sample[1] for sample in recent))))

    wait_for(node, settled, 5)
    final_time, positions = samples[-1]
    report = {
        "terminal_action_status": "CANCELED",
        "cancel_to_result_ms": (canceled - requested) * 1000,
        "cancel_to_stable_observation_ms": (final_time - requested) * 1000,
        "joint_names": JOINTS,
        "stopped_positions_rad": positions,
    }
    if handoff is not None:
        if depth_trigger_ms is not None:
            report["capture_request_to_cancel_ms"] = depth_trigger_ms
            report["old_motion_before_depth_request_rad"] = motion_before_trigger
            report["minimum_old_motion_rad"] = MIN_OLD_MOTION_RAD
        stopped_path = handoff / "stopped.json"
        replan_wait_started = monotonic()
        temporary = handoff / "stopped.tmp"
        temporary.write_text(json.dumps(report), encoding="utf-8")
        temporary.replace(stopped_path)
        replanned_path = handoff / "replanned.csv"
        wait_for(node, replanned_path.is_file, 150)
        report["stopped_to_replan_observed_ms"] = (monotonic() - replan_wait_started) * 1000
        new_goal = load_goal(replanned_path, minimum_duration=0.0)
        gap = max(abs(a - b) for a, b in zip(
            new_goal.trajectory.points[0].positions, samples[-1][1]))
        if gap > 1e-4:
            raise RuntimeError(f"Controller state shifted before resuming: {gap:.6g} rad")
        errors = []

        def on_feedback(message):
            feedback = message.feedback
            positions = feedback.actual.positions
            targets = feedback.desired.positions
            if feedback.joint_names == JOINTS and len(positions) == len(targets) == 7:
                errors.append([a - b for a, b in zip(positions, targets)])

        resumed_sent = monotonic()
        sent = client.send_goal_async(new_goal, feedback_callback=on_feedback)
        wait_for(node, sent.done, 5)
        handle = sent.result()
        if not handle.accepted:
            raise RuntimeError("Controller rejected the replanned trajectory")
        report["resumed_send_to_accept_ms"] = (monotonic() - resumed_sent) * 1000
        resumed = handle.get_result_async()
        wait_for(node, resumed.done, 30)
        outcome = resumed.result()
        if outcome.status != GoalStatus.STATUS_SUCCEEDED or outcome.result.error_code != 0:
            raise RuntimeError("Replanned trajectory execution failed")
        if not errors:
            raise RuntimeError("Replanned trajectory returned no usable tracking feedback")
        report["resumed_status"] = "SUCCEEDED"
        report["resumed_start_gap_rad"] = gap
        report["resumed_feedback_samples"] = len(errors)
        report["resumed_joint_rmse_rad"] = [
            math.sqrt(sum(value**2 for value in joint) / len(errors))
            for joint in zip(*errors)
        ]
    node.destroy_subscription(subscription)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock-only", action="store_true", required=True)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--handoff", type=Path)
    args = parser.parse_args()
    online = args.handoff is not None and (args.handoff / "online_depth").is_file()
    goal = load_goal(args.trajectory, time_scale=12.0 if online else 2.0)
    rclpy.init(args=[])
    node = rclpy.create_node("panda_mock_cancel_probe")
    try:
        result = run_probe(node, goal, args.handoff)
        payload = json.dumps(result, indent=2) + "\n"
        args.output.write_text(payload, encoding="utf-8")
        if args.handoff is not None:
            (args.handoff / "execution.json").write_text(payload, encoding="utf-8")
        print(payload)
    except KeyboardInterrupt:
        raise SystemExit("Mock probe interrupted before completion") from None
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

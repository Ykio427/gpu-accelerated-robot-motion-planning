"""Assemble and inspect a simulated trajectory transition."""

import numpy as np


def assemble_handoff(initial, replanned, trigger_index, initial_dt, replan_dt):
    initial = np.asarray(initial, dtype=float)
    replanned = np.asarray(replanned, dtype=float)
    if (initial.ndim != 2 or replanned.ndim != 2 or
            initial.shape[1] != replanned.shape[1] or
            not 0 < trigger_index < len(initial) or len(replanned) < 2):
        raise ValueError("Expected two joint trajectories and an interior trigger")
    if not np.all(np.isfinite([initial_dt, replan_dt])) or min(initial_dt, replan_dt) <= 0:
        raise ValueError("Trajectory sample intervals must be finite and positive")
    if not np.isfinite(initial).all() or not np.isfinite(replanned).all():
        raise ValueError("Trajectory positions must be finite")

    prefix = initial[:trigger_index + 1]
    position_gap = float(np.max(np.abs(prefix[-1] - replanned[0])))
    if position_gap > 1e-4:
        raise ValueError(f"Replan starts away from the trigger state: {position_gap:.6g} rad")
    times = np.r_[
        np.arange(len(prefix)) * initial_dt,
        trigger_index * initial_dt + np.arange(1, len(replanned)) * replan_dt,
    ]
    phases = np.r_[np.zeros(len(prefix)), np.ones(len(replanned) - 1)]
    combined = np.vstack([prefix, replanned[1:]])
    incoming_velocity = (prefix[-1] - prefix[-2]) / initial_dt
    outgoing_velocity = (replanned[1] - prefix[-1]) / replan_dt
    metrics = {
        "trigger_time_s": float(times[trigger_index]),
        "max_start_position_gap_rad": position_gap,
        "max_sampled_velocity_change_rad_s": float(
            np.max(np.abs(outgoing_velocity - incoming_velocity))
        ),
    }
    return times, phases, combined, metrics

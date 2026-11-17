# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pencil-box episodes: the task policy with its two inline recoveries, and the
seeded failure scenarios that exercise the five other recovery skills.

Failures in the scenarios are induced on purpose (stale grasp targets, a
sleeve left over the tray, objects placed out of reach). They are controlled
stress tests, not estimates of how often these failures happen naturally.
"""

from __future__ import annotations

import numpy as np

from ..core import TABLE_Z, MotionError
from .recoveries import (
    grasp_quality,
    pickup_reachable,
    placing_pose_reachable,
    recover_clear_sleeve,
    recover_funnel_rim,
    recover_grasp_rebalance,
    recover_reacquire_pickup,
    recover_relay_pen,
    recover_relocate_tray,
    recover_rock_tray,
    sleeve_obstructs_tray,
)
from .task import NOMINAL, pick, place

# Scenario recoveries, grouped as they were evaluated (seeds 300-305 and 800-805).
HANDLING_SCENARIOS = ("grasp_rebalance", "clear_sleeve", "relocate_tray")
JAM_AND_RELAY_SCENARIOS = ("rock_tray", "relay_pen")


def recovery_attempts(events):
    """One row per started task-policy or handling-scenario recovery.

    A recovery that never reaches its end event (for example an IK failure
    inside it) counts as an aborted, failed attempt.
    """
    starts = {
        "recovery_reacquire_pickup": ("reacquire_pickup", {"grasp_verified", "empty_grasp"}),
        "recovery_funnel_rim": ("funnel_rim", {"funnel_succeeded", "funnel_failed"}),
    }
    for skill in HANDLING_SCENARIOS:
        starts["recovery_" + skill] = (skill, {skill + "_succeeded", skill + "_failed"})
    attempts = []
    for i, event in enumerate(events):
        if event["event"] not in starts:
            continue
        skill, endings = starts[event["event"]]
        end = next(
            (e for e in events[i + 1 :] if e["event"] in endings | {"execution_error"}), None
        )
        success = end is not None and (
            end["event"] in {"grasp_verified", "funnel_succeeded"}
            or end["event"] == skill + "_succeeded"
        )
        row = {"skill": skill, "success": success}
        if end is None or end["event"] == "execution_error":
            row["aborted"] = True
        attempts.append(row)
    return attempts


def run_task_policy(env, cached_targets=False, recover=True):
    """Pick the pencil and seat it in the tray, recovering a missed grasp or a bad placement.

    With `cached_targets` the policy uses the nominal (stale) object poses
    instead of the observed ones, which makes real pickup and placement
    failures likely in a randomized layout.
    """
    env.event("settle_scene")
    env.hold(0.8)
    failures, recoveries = [], []
    pen, pyaw = NOMINAL["apple_pencil"]
    ok = pick(env, pen if cached_targets else None, pyaw if cached_targets else None)
    if not ok:
        failures.append("empty_grasp")
        env.checkpoint("empty_grasp")
        if not recover:
            return {"success": False, "failures": failures, "recoveries": recoveries}
        ok = recover_reacquire_pickup(env)
        recoveries.append({"skill": "reacquire_pickup", "success": ok})
        if not ok:
            return {"success": False, "failures": failures, "recoveries": recoveries}
    tray, tyaw = NOMINAL["pencil_tray"]
    success = place(env, tray if cached_targets else None, tyaw if cached_targets else None)
    if not success:
        failures.append("misplaced_pen")
        env.checkpoint("misplaced_pen")
        if recover:
            success = recover_funnel_rim(env)
            recoveries.append({"skill": "funnel_rim", "success": success})
    return {"success": success, "failures": failures, "recoveries": recoveries}


# ----- seeded scenario layouts ---------------------------------------------------


def scenario_layout(skill, seed):
    """Seeded initial layout that sets up the failure handled by `skill`."""
    rng = np.random.default_rng(seed)
    layout = {name: (np.array(pos).copy(), float(yaw)) for name, (pos, yaw) in NOMINAL.items()}
    if skill in HANDLING_SCENARIOS:
        return _handling_layout(skill, layout, rng)
    if skill in JAM_AND_RELAY_SCENARIOS:
        return _jam_and_relay_layout(skill, layout, rng)
    raise ValueError(skill)


def _handling_layout(skill, layout, rng):
    """Pencil XY +/-8 mm and yaw +/-0.06 rad, tray yaw -1.35 +/-0.06 rad, then per skill:

    grasp_rebalance: pencil shifted 22-30 mm along its barrel (a cached grasp
    then holds it off-centre and it tilts under gravity); clear_sleeve: sleeve
    pulled 105-120 mm along the tray axis, still covering it; relocate_tray:
    tray moved to XY (0.43, -0.19) m, outside the left arm's placing reach.
    """
    layout["apple_pencil"][0][:2] += rng.uniform(-0.008, 0.008, 2)
    layout["apple_pencil"] = (layout["apple_pencil"][0], -0.84 + rng.uniform(-0.06, 0.06))
    yaw = -1.35 + rng.uniform(-0.06, 0.06)
    if skill == "clear_sleeve":
        tray = np.array([0.32, -0.035, TABLE_Z + 0.00155])
        tray[:2] += rng.uniform(-0.008, 0.008, 2)
        extension = rng.uniform(0.105, 0.120)
        sleeve = tray + extension * np.array([np.cos(yaw), np.sin(yaw), 0])
        sleeve[2] = TABLE_Z + 0.0001
        layout["pencil_tray"] = (tray, yaw)
        layout["pencil_sleeve"] = (sleeve, yaw)
    elif skill == "relocate_tray":
        tray = np.array([0.43, -0.19, TABLE_Z + 0.0001])
        tray[:2] += rng.uniform(-0.008, 0.008, 2)
        layout["pencil_tray"] = (tray, yaw)
        layout["pencil_sleeve"] = (np.array([0.27, -0.30, TABLE_Z + 0.0001]), -1.35)
    else:  # grasp_rebalance
        yaw_pen = -0.84
        pen = np.array(NOMINAL["apple_pencil"][0])
        pen += rng.uniform(0.022, 0.030) * np.array([np.cos(yaw_pen), np.sin(yaw_pen), 0])
        layout["apple_pencil"] = (pen, yaw_pen)
        tray = np.array([0.32, -0.035, TABLE_Z + 0.0001])
        tray[:2] += rng.uniform(-0.008, 0.008, 2)
        layout["pencil_tray"] = (tray, yaw)
    return layout


def _jam_and_relay_layout(skill, layout, rng):
    """Pencil and tray XY +/-6 mm and yaw +/-0.04 rad; relay_pen also moves the pencil
    to XY (0.43, -0.19) m, outside the left arm's pickup reach."""
    for name in ("apple_pencil", "pencil_tray"):
        position, yaw = layout[name]
        position[:2] += rng.uniform(-0.006, 0.006, 2)
        layout[name] = (position, yaw + rng.uniform(-0.04, 0.04))
    if skill == "relay_pen":
        position = np.array([0.43, -0.19, TABLE_Z + 0.0039])
        position[:2] += rng.uniform(-0.006, 0.006, 2)
        layout["apple_pencil"] = (position, -1.35 + rng.uniform(-0.04, 0.04))
        layout["pencil_sleeve"] = (np.array([0.26, -0.30, TABLE_Z + 0.0001]), -1.35)
    return layout


# ----- scenario episodes -----------------------------------------------------------


def run_scenario(env, skill):
    """Produce the scenario's failure, checkpoint it, and run `skill` from that state."""
    env.event("settle_scene")
    env.hold(0.8)
    if skill in HANDLING_SCENARIOS:
        failure, ok = _handling_failure_and_recovery(env, skill)
        return {
            "success": bool(ok),
            "failures": [failure],
            "recoveries": [{"skill": skill, "success": bool(ok)}],
        }
    if skill == "rock_tray":
        if not pick(env):
            raise MotionError("Could not pick pen for placement attempt")
        tray, rotation = env.observe("pencil_tray")
        yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
        env.event("stale_longitudinal_placement", bias_m=0.022)
        if place(env, tray + 0.022 * rotation[:, 0], yaw):
            raise MotionError("Placement did not reproduce the intended failure")
        failure = "pen_caught_on_rounded_tray_end"
        recovery = recover_rock_tray
    elif skill == "relay_pen":
        if pickup_reachable(env):
            raise MotionError("Left hand can already pick up the pen")
        env.event("left_pickup_ik_failed")
        failure = "pen_outside_left_pickup_reach"
        recovery = recover_relay_pen
    else:
        raise ValueError(skill)
    env.checkpoint(failure)
    start = env.d.time
    ok = recovery(env)
    return {
        "success": bool(ok),
        "failures": [failure],
        "recoveries": [
            {
                "skill": skill,
                "start_s": float(start),
                "end_s": float(env.d.time),
                "success": bool(ok),
            }
        ],
    }


def _handling_failure_and_recovery(env, skill):
    if skill == "grasp_rebalance":
        position, yaw = NOMINAL["apple_pencil"]
        if not pick(env, position, yaw):
            raise MotionError("Scenario setup could not pick the pencil")
        quality = grasp_quality(env)
        if quality["acceptable"]:
            raise MotionError("Scenario did not produce a rejected grasp")
        failure = "off_centre_tilted_grasp"
        env.event("grasp_quality_rejected", quality=quality)
        env.checkpoint(failure)
        return failure, recover_grasp_rebalance(env)
    if skill == "clear_sleeve":
        blocked, count = sleeve_obstructs_tray(env)
        if not blocked:
            raise MotionError("Scenario has no blocking sleeve")
        failure = "placement_path_obstructed_by_sleeve"
        env.event("placement_preflight_blocked", blocked_samples=count)
        env.checkpoint(failure)
        return failure, recover_clear_sleeve(env)
    if placing_pose_reachable(env):
        raise MotionError("Scenario tray is already reachable")
    failure = "tray_outside_placing_arm_reach"
    env.event("placement_ik_failed")
    env.checkpoint(failure)
    return failure, recover_relocate_tray(env)

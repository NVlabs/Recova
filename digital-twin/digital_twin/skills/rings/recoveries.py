# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The six ring recovery skills.

Each skill starts from the live failed state, checks that its failure is
actually present, recovers through the actuators, and then finishes the
task. Success means the released green ring is seated on the blue ring.
"""

from __future__ import annotations

import math

import numpy as np

from ..core import READY, TABLE_Z, MotionError
from .task import (
    PEG_TOP,
    TARGET,
    clear_idle_arm,
    insert_ring,
    insertion_metrics,
    interarm_contacts,
    pick_ring,
    tilted_grasp,
)

# ----- shared motions ------------------------------------------------------------


def park_right_clear(env):
    """Swing the right arm away from the peg so the left arm can reach across."""
    goal = READY["right"].copy()
    goal[0] = -0.65
    env.joint_move(
        "right", goal, joint_speed=0.4, settle=0.4, event="park_right_for_left_retrieval"
    )


def grasp_body(env, body, arm="right", lift=0.09, height_offset=-0.002, rotation=None):
    """Grasp a ring lying on the table and lift it; raise unless both fingers hold it."""
    point, _ = env.observe(body)
    R = tilted_grasp() if rotation is None else rotation
    env.event("approach_" + body, arm=arm, position=point.tolist())
    env.hold(0.25, opening=0.085, arm=arm)
    env.move(point + [0, 0, 0.075], R, arm=arm, speed=0.04)
    env.move(point + [0, 0, height_offset], R, arm=arm, speed=0.02)
    env.hold(0.8, opening=0.030, arm=arm)
    site, _ = env.site(arm)
    env.move(site + [0, 0, lift], R, arm=arm, speed=0.035)
    env.hold(0.3)
    contacts = env.finger_contacts(body, arm)
    env.event(
        "body_grasp_checked",
        body=body,
        arm=arm,
        contacts=contacts,
        position=env.observe(body)[0].tolist(),
    )
    if len(contacts) != 2:
        raise MotionError(f"{arm} did not retain {body} in both fingers")
    return R


def carry_to_table(env, body, target_xy, arm="right", waypoints=()):
    """Carry a held ring (via optional waypoints) and set it down at `target_xy`."""
    point, _ = env.observe(body)
    site, R = env.site(arm)
    offset = R.T @ (point - site)
    for waypoint in waypoints:
        env.move(np.asarray(waypoint) - R @ offset, R, arm=arm, speed=0.04)
    target = np.array([*target_xy, TABLE_Z + 0.011])
    env.move(target + [0, 0, 0.075] - R @ offset, R, arm=arm, speed=0.04)
    env.move(target - R @ offset, R, arm=arm, speed=0.02)
    env.event("release_" + body + "_on_table", arm=arm)
    env.hold(0.7, opening=0.09, arm=arm)
    site, R = env.site(arm)
    env.move(site - 0.07 * R[:, 2], R, arm=arm, speed=0.035)
    env.hold(0.6)
    env.event(
        "table_stage_checked",
        body=body,
        arm=arm,
        position=env.observe(body)[0].tolist(),
        contacts=env.finger_contacts(body, arm),
    )


# ----- failure detectors -----------------------------------------------------------


def pickup_reachable(env, arm="right"):
    """Whether `arm` has IK solutions for the approach, grasp and lift poses of the green ring."""
    ring, _ = env.observe(TARGET)
    ik = env.ik[arm]
    R = tilted_grasp()
    for dz in [0.085, -0.002, 0.09]:
        try:
            ik.multistart(ring + [0, 0, dz], R, env.d.qpos[ik.qadr])
        except MotionError:
            return False
    return True


def neighbor_in_grasp_corridor(env):
    """Whether the orange ring lies where the closing fingers would sweep around green.

    Returns (blocked, orange position relative to green in grasp axes).
    """
    green, _ = env.observe(TARGET)
    orange, _ = env.observe("orange_ring")
    relative = tilted_grasp().T @ (orange - green)
    blocked = bool(
        abs(relative[0]) < 0.035
        and 0.025 < abs(relative[1]) < 0.090
        and abs(orange[2] - green[2]) < 0.025
    )
    return blocked, relative


# ----- recovery skills -------------------------------------------------------------


def recover_reacquire_ring(env):
    """Re-grasp a missed ring: open, back off, re-observe the ring, regrasp and insert."""
    env.event(
        "recovery_reacquire_ring",
        ring_contacts=env.finger_contacts(),
        metrics=insertion_metrics(env.m, env.d),
    )
    env.hold(0.5, opening=0.09)
    point, R = env.site()
    env.move(point - 0.035 * R[:, 2], R, speed=0.04)
    env.hold(0.6)
    env.event("observe_ring_for_regrasp", position=env.observe(TARGET)[0].tolist())
    ok = pick_ring(env)
    if ok:
        ok = insert_ring(env, guarded=True)
    env.event("reacquire_ring_succeeded" if ok else "reacquire_ring_failed")
    return bool(ok)


def recover_recenter_ring(env):
    """Realign a ring on the peg rim: lift clear of the rim, re-observe, retry a guarded insertion.

    Requires an unthreaded ring still held in both jaws.
    """
    metrics = insertion_metrics(env.m, env.d)
    env.event("recovery_recenter_ring", metrics=metrics, peg_contact_force_n=env.contact_force())
    if len(env.finger_contacts()) != 2 or metrics["threaded"]:
        raise MotionError("Rim recovery requires an unthreaded ring held in both jaws")
    env.event("withdraw_ring_from_rim")
    point, R = env.site()
    env.move(point + [0, 0, 0.055], R, speed=0.025)
    env.hold(0.3)
    env.event(
        "rim_clearance_checked",
        ring_contacts=env.finger_contacts(),
        peg_contact_force_n=env.contact_force(),
        metrics=insertion_metrics(env.m, env.d),
    )
    ok = len(env.finger_contacts()) == 2 and env.contact_force() < 0.05
    if ok:
        ok = insert_ring(env, guarded=True)
    env.event("recenter_ring_succeeded" if ok else "recenter_ring_failed")
    return bool(ok)


def recover_yield_workspace(env):
    """Move the idle arm clear: on measured arm-arm contact, park the left arm, then insert.

    Requires the right hand to still hold the ring in both jaws.
    """
    contacts = interarm_contacts(env)
    env.event("recovery_yield_workspace", contacts=contacts)
    if not contacts or len(env.finger_contacts()) != 2:
        raise MotionError("Workspace-yield recovery requires an obstructed arm holding the ring")
    clear_idle_arm(env)
    remaining = interarm_contacts(env)
    env.event("arm_clearance_checked", contacts=remaining, ring_contacts=env.finger_contacts())
    ok = not remaining and len(env.finger_contacts()) == 2
    if ok:
        ok = insert_ring(env, guarded=True)
    env.event("yield_workspace_succeeded" if ok else "yield_workspace_failed")
    return bool(ok)


def recover_level_released_ring(env):
    """Level a ring stuck on the tip: press the tilted released ring down with spaced fingers.

    Descends in 2 mm steps until the ring is threaded (or contact gets too
    deep), then backs off and lets gravity carry the ring down the shaft.
    """
    before = insertion_metrics(env.m, env.d)
    env.event("recovery_level_released_ring", metrics=before)
    if before["held"] or before["seated"] or before["height_along_peg_m"] < 0.145:
        raise MotionError("Tip leveling requires a released ring caught near the peg tip")
    peg, Rp = env.observe("peg_stand")
    R = tilted_grasp()
    tip = peg + PEG_TOP * Rp[:, 2]
    env.hold(0.3, opening=0.030)
    env.event("approach_released_ring_for_leveling")
    env.move(tip - 0.05 * R[:, 2], R, speed=0.025)
    threaded = False
    env.event("press_released_ring_level")
    for height in np.linspace(0.040, -0.042, 42):
        env.move(tip - height * R[:, 2], R, speed=0.009, settle=0.08)
        metrics = insertion_metrics(env.m, env.d)
        env.event("leveling_contact_checked", metrics=metrics, peg_force_n=env.contact_force())
        if metrics["threaded"] or metrics["seated"]:
            threaded = True
            break
        if env.max_penetration > 0.003:
            break
    site, R = env.site()
    env.move(site - 0.08 * R[:, 2], R, speed=0.025)
    env.hold(1.5)
    ok = threaded and insertion_metrics(env.m, env.d)["seated"]
    env.event(
        "level_released_ring_succeeded" if ok else "level_released_ring_failed",
        metrics=insertion_metrics(env.m, env.d),
    )
    return bool(ok)


def recover_relay_unreachable_ring(env):
    """Retrieve with the other arm: the left arm moves a ring the right arm cannot reach.

    The left hand carries the ring around the peg to shared table space and
    returns the same way; the right hand then picks and inserts it.
    """
    right = pickup_reachable(env, "right")
    left = pickup_reachable(env, "left")
    env.event("recovery_relay_unreachable_ring", right_reachable=right, left_reachable=left)
    if right or not left:
        raise MotionError("Relay requires a ring outside right-arm reach but reachable by the left")
    park_right_clear(env)
    grasp_body(env, TARGET, arm="left")
    env.event("left_arm_retrieves_ring")
    carry_to_table(
        env,
        TARGET,
        [0.255, -0.18],
        arm="left",
        waypoints=([0.205, 0.06, 0.85], [0.205, -0.16, 0.85]),
    )
    # Retrace the clear side of the peg before joint-space parking: parking
    # straight from the shared table would sweep the left fingers into the shaft.
    env.event("return_left_around_peg")
    _, rotation = env.site("left")
    for point in ([0.19, -0.16, 0.85], [0.19, 0.10, 0.85]):
        env.move(point, rotation, arm="left", speed=0.04)
    clear_idle_arm(env)
    reachable = pickup_reachable(env, "right")
    env.event(
        "relay_reach_checked",
        right_reachable=reachable,
        ring_position=env.observe(TARGET)[0].tolist(),
    )
    ok = reachable and pick_ring(env)
    if ok:
        ok = insert_ring(env, guarded=True)
    env.event("relay_unreachable_ring_succeeded" if ok else "relay_unreachable_ring_failed")
    return bool(ok)


def recover_clear_neighbor_ring(env):
    """Move a blocking ring aside: grasp the orange ring from another direction and set it away.

    Requires an unheld green ring whose grasp corridor the orange ring blocks;
    then picks and inserts the green ring.
    """
    blocked, relative = neighbor_in_grasp_corridor(env)
    env.event(
        "recovery_clear_neighbor_ring", blocked=blocked, neighbor_in_hand_axes=relative.tolist()
    )
    if not blocked or env.finger_contacts():
        raise MotionError(
            "Neighbor clearing requires an unheld green ring with an obstructed grasp corridor"
        )
    green, _ = env.observe(TARGET)
    orange, _ = env.observe("orange_ring")
    delta = orange - green
    yaw = math.atan2(delta[1], delta[0]) - np.pi
    R = tilted_grasp(yaw=yaw)
    grasp_body(env, "orange_ring", rotation=R)
    if env.finger_contacts():
        raise MotionError("Neighbor clearing unexpectedly caught the green ring")
    env.event("carry_orange_clear_of_green")
    carry_to_table(env, "orange_ring", [0.21, -0.065])
    blocked, relative = neighbor_in_grasp_corridor(env)
    env.event(
        "neighbor_clearance_checked",
        blocked=blocked,
        separation_m=float(np.linalg.norm(env.observe("orange_ring")[0] - env.observe(TARGET)[0])),
    )
    ok = not blocked and pick_ring(env)
    if ok:
        ok = insert_ring(env, guarded=True)
    env.event("clear_neighbor_ring_succeeded" if ok else "clear_neighbor_ring_failed")
    return bool(ok)

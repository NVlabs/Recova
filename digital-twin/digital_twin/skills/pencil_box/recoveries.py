# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The seven pencil-box recovery skills.

Each skill starts from the live failed state, checks that its failure is
actually present, recovers through the actuators, and then finishes the
task (seating the pencil). Success means the released pencil is seated.
"""

from __future__ import annotations

import numpy as np

from ..core import READY, TABLE_Z, MotionError, down_rotation
from .task import PEN_HALF_LENGTH, PEN_RADIUS, pick, place, seating_metrics

PACKAGE_OPEN = 0.075  # jaw opening when approaching the tray or sleeve (m)
PACKAGE_GRIP = 0.030  # jaw opening that squeezes the tray or sleeve walls (m)


# ----- shared motions ------------------------------------------------------------


def park(env, arm):
    """Move a released hand back to the raised READY posture in joint space."""
    env.joint_move(arm, READY[arm], joint_speed=0.45, settle=0.3, event="park_" + arm)


def grasp_package(env, body, arm, local_x=0.0):
    """Pinch the tray or sleeve wall from above; raise unless both fingers touch it."""
    p, R = env.observe(body)
    yaw = np.arctan2(R[1, 0], R[0, 0])
    orientation = down_rotation(yaw + (np.pi if arm == "left" else 0))
    point = p + R @ [local_x, 0, 0.003]
    env.event("grasp_" + body, arm=arm)
    env.hold(0.25, opening=PACKAGE_OPEN, arm=arm)
    env.move(point + [0, 0, 0.06], orientation, arm=arm)
    env.move(point, orientation, arm=arm, speed=0.025)
    for opening in np.linspace(PACKAGE_OPEN, PACKAGE_GRIP, 45):
        env.hold(0.02, opening=opening, arm=arm)
    env.hold(0.5, opening=PACKAGE_GRIP, arm=arm)
    contacts = env.body_finger_contacts(body, arm)
    env.event("package_grasp_checked", arm=arm, body=body, contacts=contacts)
    if len(contacts) < 2:
        raise MotionError(f"{arm} did not grasp {body} bilaterally")
    return orientation


def release_package(env, arm, orientation):
    """Open, lift clear (at most to z = 0.82 m) and park the hand."""
    env.hold(0.45, opening=PACKAGE_OPEN, arm=arm)
    point, _ = env.site(arm)
    point[2] = min(point[2] + 0.06, 0.82)
    env.move(point, orientation, arm=arm, speed=0.04)
    park(env, arm)


def axis_rotation(axis, angle):
    """Rodrigues rotation matrix about `axis` by `angle` rad."""
    axis = np.asarray(axis) / np.linalg.norm(axis)
    skew = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)


# ----- failure detectors -----------------------------------------------------------


def sleeve_obstructs_tray(env):
    """Whether the sleeve roof covers the pencil's intended centreline in the tray.

    Returns (blocked, number of the 17 centreline samples under the sleeve).
    """
    tray, Rt = env.observe("pencil_tray")
    sleeve, Rs = env.observe("pencil_sleeve")
    samples = tray[None, :] + np.linspace(-0.08, 0.08, 17)[:, None] * Rt[:, 0]
    local = (samples - sleeve) @ Rs
    blocked = (abs(local[:, 0]) < 0.105) & (abs(local[:, 1]) < 0.025)
    return bool(np.any(blocked)), int(np.count_nonzero(blocked))


def placing_pose_reachable(env):
    """Whether the left arm has an IK solution for the low placing pose over the tray."""
    tray, R = env.observe("pencil_tray")
    yaw = np.arctan2(R[1, 0], R[0, 0])
    try:
        env.ik["left"].multistart(
            tray + [0, 0, 0.025], down_rotation(yaw + np.pi), env.d.qpos[env.ik["left"].qadr]
        )
        return True
    except MotionError:
        return False


def pickup_reachable(env, arm="left"):
    """Whether `arm` has an IK solution for grasping the pencil where it lies."""
    position, rotation = env.observe("apple_pencil")
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    orientation = down_rotation(yaw + (np.pi if arm == "left" else 0))
    try:
        env.ik[arm].multistart(position + [0, 0, -0.003], orientation, env.d.qpos[env.ik[arm].qadr])
        return True
    except MotionError:
        return False


def grasp_quality(env):
    """Off-centre offset and tilt of the held pencil; acceptable if <12 mm and <8 degrees."""
    site, Rs = env.site()
    pen, Rp = env.observe("apple_pencil")
    contacts = env.body_finger_contacts("apple_pencil", "left")
    offset = float((Rs.T @ (pen - site))[0])
    tilt = float(np.rad2deg(np.arcsin(np.clip(abs(Rp[2, 0]), 0, 1))))
    return {
        "offset_m": offset,
        "tilt_deg": tilt,
        "bilateral_contact": len(contacts) == 2,
        "acceptable": bool(len(contacts) == 2 and abs(offset) < 0.012 and tilt < 8),
    }


def pencil_on_table(env):
    """Whether the pencil touches the worktop."""
    pen_id, table_id = env.m.body("apple_pencil").id, env.m.geom("worktop").id
    return any(
        table_id in (c.geom1, c.geom2)
        and pen_id in (env.m.geom_bodyid[c.geom1], env.m.geom_bodyid[c.geom2])
        for c in env.d.contact
    )


# ----- recovery skills -------------------------------------------------------------


def recover_reacquire_pickup(env):
    """Re-grasp a missed pencil: open, re-observe the pencil and pick it again."""
    env.event("recovery_reacquire_pickup")
    env.hold(0.4, opening=0.06)
    return pick(env)


def recover_funnel_rim(env):
    """Nudge a misplaced pencil in, without lifting it.

    A pencil hung on a rounded tray end is first brushed axially toward the
    cavity. The open hand then straddles both tray rims, finger bottoms just
    above the rim, and the jaws sweep inward so gravity seats the centred pencil.
    """
    tray, Rt = env.observe("pencil_tray")
    yaw = np.arctan2(Rt[1, 0], Rt[0, 0])
    orientation = down_rotation(yaw + np.pi)
    env.event("recovery_funnel_rim", metrics=seating_metrics(env.m, env.d))
    pen, Rp = env.observe("apple_pencil")
    rel = Rt.T @ (pen - tray)
    if abs(rel[0]) > 0.010:
        # A lateral squeeze cannot free an end resting on the rounded rim.
        direction = np.sign(rel[0])
        endpoint = pen + direction * 0.095 * Rp[:, 0]
        endpoint[2] = tray[2] + 0.0145
        env.event("backoff_overhanging_end", offset_m=float(rel[0]))
        env.hold(0.3, opening=0)
        env.move(endpoint + [0, 0, 0.035], orientation)
        env.move(endpoint, orientation, speed=0.022)
        env.move(endpoint - direction * Rt[:, 0] * (abs(rel[0]) + 0.006), orientation, speed=0.014)
        point, rotation = env.site()
        env.move(point + [0, 0, 0.035], rotation, speed=0.04)
        env.hold(0.5)
        tray, Rt = env.observe("pencil_tray")
    env.hold(0.3, opening=0.075)
    env.move(tray + [0, 0, 0.07], orientation)
    env.move(tray + [0, 0, 0.0145], orientation, speed=0.022)
    env.event("funnel_sweep")
    for opening in np.linspace(0.075, 0.0, 100):
        env.hold(0.02, opening=opening)
    env.hold(0.8)
    env.hold(0.6, opening=0.075)
    point, rotation = env.site()
    env.move(point + [0, 0, 0.055], rotation, speed=0.04)
    env.hold(1.2)
    result = seating_metrics(env.m, env.d)
    env.event("funnel_succeeded" if result["seated"] else "funnel_failed", **result)
    return result["seated"]


def recover_grasp_rebalance(env):
    """Rebalance an off-center grasp: rest the tilted pencil on the table, regrasp its centre.

    The hand lowers in small steps while re-observing the pencil's lowest end,
    releases it just above the table, then picks the settled pencil at its
    centre and places it.
    """
    quality = grasp_quality(env)
    env.event("recovery_grasp_rebalance", quality=quality)
    if not quality["bilateral_contact"]:
        raise MotionError("Grasp rebalancing requires a held pen")
    env.event("stage_pen_on_table")
    pen, Rp = env.observe("apple_pencil")
    site, Rs = env.site()
    offset = Rs.T @ (pen - site)
    stage = np.array([0.28, 0.185, TABLE_Z + 0.045 + PEN_HALF_LENGTH * abs(Rp[2, 0]) + PEN_RADIUS])
    env.move(stage - Rs @ offset, Rs, speed=0.035)
    # The off-centre pencil can rotate within the compliant grasp, so its
    # lowest end is re-observed at every step instead of trusting a stale pose.
    for _ in range(25):
        pen, Rp = env.observe("apple_pencil")
        lowest = pen[2] - PEN_HALF_LENGTH * abs(Rp[2, 0]) - PEN_RADIUS
        if lowest <= TABLE_Z + 0.005:
            break
        site, Rs = env.site()
        site[2] -= min(0.004, lowest - TABLE_Z - 0.004)
        env.move(site, Rs, speed=0.012, settle=0.1)
    else:
        raise MotionError("Table staging did not approach its release height")
    env.hold(0.6, opening=0.07)
    site, Rs = env.site()
    env.move(site + [0, 0, 0.07], Rs, speed=0.04)
    env.hold(1.2)
    env.event("regrasp_staged_pen")
    ok = pick(env)
    quality = grasp_quality(env)
    env.event("rebalanced_grasp_checked", quality=quality)
    ok = ok and quality["acceptable"]
    if ok:
        ok = place(env)
    env.event("grasp_rebalance_succeeded" if ok else "grasp_rebalance_failed")
    return ok


def recover_clear_sleeve(env):
    """Withdraw a blocking sleeve: the left hand braces the tray, the right pulls the sleeve.

    Verifies that the placement centreline is uncovered, releases both
    packages, then picks and places the pencil.
    """
    blocked, count = sleeve_obstructs_tray(env)
    env.event("recovery_clear_sleeve", blocked_samples=count)
    if not blocked:
        raise MotionError("Sleeve-clearing recovery requires an obstructed tray")
    left_R = grasp_package(env, "pencil_tray", "left", local_x=-0.060)
    right_R = grasp_package(env, "pencil_sleeve", "right")
    sleeve_before, Rs = env.observe("pencil_sleeve")
    tray_before, _ = env.observe("pencil_tray")
    point, _ = env.site("right")
    env.event("withdraw_sleeve_while_bracing")
    env.move(point + Rs[:, 0] * 0.175, right_R, arm="right", speed=0.035)
    env.hold(0.4)
    blocked, count = sleeve_obstructs_tray(env)
    sleeve_after, _ = env.observe("pencil_sleeve")
    tray_after, _ = env.observe("pencil_tray")
    env.event(
        "sleeve_clearance_checked",
        blocked_samples=count,
        sleeve_displacement_m=float(np.linalg.norm(sleeve_after - sleeve_before)),
        tray_displacement_m=float(np.linalg.norm(tray_after - tray_before)),
    )
    release_package(env, "right", right_R)
    release_package(env, "left", left_R)
    if blocked:
        env.event("clear_sleeve_failed")
        return False
    ok = pick(env)
    if ok:
        ok = place(env)
    env.event("clear_sleeve_succeeded" if ok else "clear_sleeve_failed")
    return ok


def recover_relocate_tray(env):
    """Bring an unreachable tray in: the right arm carries it into the left arm's reach.

    Requires that the left arm cannot reach the placing pose; after the move
    it re-checks reach, then picks and places the pencil.
    """
    reachable = placing_pose_reachable(env)
    env.event("recovery_relocate_tray", initially_reachable=reachable)
    if reachable:
        raise MotionError("Tray relocation requires an unreachable placing pose")
    R = grasp_package(env, "pencil_tray", "right")
    point, _ = env.site("right")
    env.event("lift_unreachable_tray")
    env.move(point + [0, 0, 0.035], R, arm="right", speed=0.03)
    env.hold(0.4)
    contacts = env.body_finger_contacts("pencil_tray", "right")
    tray, _ = env.observe("pencil_tray")
    env.event("tray_lift_checked", contacts=contacts, height_above_table_m=float(tray[2] - TABLE_Z))
    if len(contacts) < 2 or tray[2] < TABLE_Z + 0.015:
        raise MotionError("Target tray did not lift with the right hand")
    site, Rs = env.site("right")
    offset = Rs.T @ (tray - site)
    goal = np.array([0.31, -0.025, TABLE_Z + 0.003]) - Rs @ offset
    env.event("bring_tray_into_shared_reach")
    env.move(goal + [0, 0, 0.035], Rs, arm="right", speed=0.04)
    env.move(goal, Rs, arm="right", speed=0.02)
    release_package(env, "right", R)
    env.hold(0.8)
    reachable = placing_pose_reachable(env)
    env.event(
        "target_reach_checked",
        reachable=reachable,
        tray_position=env.observe("pencil_tray")[0].tolist(),
    )
    if not reachable:
        env.event("relocate_tray_failed")
        return False
    ok = pick(env)
    if ok:
        ok = place(env)
    env.event("relocate_tray_succeeded" if ok else "relocate_tray_failed")
    return ok


def recover_rock_tray(env):
    """Tilt the tray to free a jammed pencil: lift and pitch it 42 degrees, then set it down.

    For an unseated pencil displaced along the tray axis (an end caught on the
    rounded tray end). Gravity slides the free pencil into the recess.
    """
    metrics = seating_metrics(env.m, env.d)
    env.event("recovery_rock_tray", metrics=metrics)
    if metrics["seated"] or abs(metrics["relative_position_m"][0]) < 0.008:
        raise MotionError("Tray tilting requires an axially displaced, unseated pen")
    orientation = grasp_package(env, "pencil_tray", "left")
    point, hand = env.site("left")
    env.move(point + [0, 0, 0.095], hand, arm="left", speed=0.03)
    env.hold(0.3)
    position, tray_rotation = env.observe("pencil_tray")
    contacts = env.body_finger_contacts("pencil_tray", "left")
    env.event(
        "tray_lift_checked",
        contacts=contacts,
        height_m=float(position[2] - TABLE_Z),
        pen_finger_contacts=env.finger_contacts(),
    )
    if len(contacts) < 2 or position[2] < TABLE_Z + 0.04 or env.finger_contacts():
        raise MotionError("Tray must lift bilaterally while the pen remains free")
    relative = seating_metrics(env.m, env.d)["relative_position_m"]
    direction = 1.0 if relative[0] >= 0 else -1.0
    site, hand = env.site("left")
    env.event("pitch_tray_to_slide_pen", axial_offset_m=relative[0], pitch_deg=-direction * 42.0)
    target_rotation = axis_rotation(tray_rotation[:, 1], -direction * np.deg2rad(42)) @ hand
    env.move(site, target_rotation, arm="left", speed=0.025)
    env.hold(1.0)
    _, actual_tray = env.observe("pencil_tray")
    env.event(
        "level_tray",
        metrics=seating_metrics(env.m, env.d),
        actual_pitch_deg=float(np.rad2deg(np.arcsin(actual_tray[2, 0]))),
    )
    env.move(site, hand, arm="left", speed=0.025)
    env.hold(0.5)
    tray, _ = env.observe("pencil_tray")
    site, actual_hand = env.site("left")
    env.move(site + [0, 0, TABLE_Z + 0.001 - tray[2]], actual_hand, arm="left", speed=0.02)
    release_package(env, "left", orientation)
    env.hold(1.5)
    ok = seating_metrics(env.m, env.d)["seated"]
    env.event(
        "rock_tray_succeeded" if ok else "rock_tray_failed", metrics=seating_metrics(env.m, env.d)
    )
    return ok


def recover_relay_pen(env):
    """Retrieve an unreachable pencil with the other arm (extra skill, not in the paper).

    The right hand lifts a pencil the left arm cannot reach, lowers it onto
    shared table space, and parks; the left hand then picks and places it.
    """
    left, right = pickup_reachable(env), pickup_reachable(env, "right")
    env.event("recovery_relay_pen", left_reachable=left, right_reachable=right)
    if left or not right:
        raise MotionError("Pen relay requires a failed left pickup and reachable right pickup")
    position, rotation = env.observe("apple_pencil")
    yaw = np.arctan2(rotation[1, 0], rotation[0, 0])
    orientation = down_rotation(yaw)
    env.hold(0.2, opening=0.045, arm="right")
    env.move(position + [0, 0, 0.085], orientation, arm="right")
    env.move(position + [0, 0, -0.003], orientation, arm="right", speed=0.025)
    env.hold(0.8, opening=0, arm="right")
    site, _ = env.site("right")
    env.event("right_lift_unreachable_pen")
    env.move(site + [0, 0, 0.085], orientation, arm="right", speed=0.04)
    env.hold(0.4)
    position, _ = env.observe("apple_pencil")
    contacts = env.body_finger_contacts("apple_pencil", "right")
    env.event("right_pen_grasp_checked", contacts=contacts, height_m=float(position[2] - TABLE_Z))
    if len(contacts) < 2 or position[2] < TABLE_Z + 0.05:
        raise MotionError("Right hand did not lift the unreachable pen")
    site, hand = env.site("right")
    offset = hand.T @ (position - site)
    target = np.array([0.23, 0.07, TABLE_Z + 0.060])
    env.event("transfer_pen_to_shared_table")
    env.move(target - hand @ offset, hand, arm="right", speed=0.04)
    # Lower the measured lowest end onto the table before releasing; this
    # includes any small contact-induced tilt of the grasp.
    for _ in range(25):
        position, rotation = env.observe("apple_pencil")
        gap = position[2] - PEN_HALF_LENGTH * abs(rotation[2, 0]) - TABLE_Z - 0.0039
        if gap < 0.002:
            break
        site, hand = env.site("right")
        env.move(
            site + [0, 0, -min(0.004, gap - 0.001)], hand, arm="right", speed=0.016, settle=0.1
        )
    else:
        raise MotionError("Pen did not approach the table within the lowering budget")
    env.hold(0.6, opening=0.06, arm="right")
    site, hand = env.site("right")
    env.move(site + [0, 0, 0.08], hand, arm="right", speed=0.04)
    park(env, "right")
    env.hold(1.0)
    reachable = pickup_reachable(env)
    position, _ = env.observe("apple_pencil")
    supported = pencil_on_table(env)
    env.event(
        "relay_pen_reach_checked",
        left_reachable=reachable,
        pen_position=position.tolist(),
        table_supported=supported,
        finger_contacts=env.finger_contacts(),
    )
    if not reachable or not supported or env.finger_contacts():
        raise MotionError("Staged pen must be released, table-supported and reachable")
    ok = pick(env) and place(env)
    env.event("relay_pen_succeeded" if ok else "relay_pen_failed")
    return ok

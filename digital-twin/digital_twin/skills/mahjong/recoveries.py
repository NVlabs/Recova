# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The twelve mahjong recovery skills (six for drawing, six for discarding).

Each `recover_*` function acts on the live failed state through the
actuators. `run_recovery` wraps one: it checkpoints the failure, brackets
the recovery with `recovery_start`/`recovery_end` events, and returns its
outcome.
"""

from __future__ import annotations

import numpy as np

from ..core import MotionError
from .task import (
    DISCARD_SPOT,
    DRAW_STAGING,
    FACEUP,
    STAND,
    SURFACE,
    TILE_PITCH,
    compact_discard_row,
    grasp_rotation,
    insert_drawn_tile,
    pick,
    place,
    rotation,
    stand_up,
    tip_face_up,
)


def require(value, message):
    if not value:
        raise MotionError(message)


def run_recovery(env, failure, skill, operation):
    """Checkpoint `failure`, run `operation` as recovery `skill`, and log its outcome."""
    env.checkpoint(failure)
    env.event("recovery_start", skill=skill, failure=failure)
    try:
        outcome = bool(operation())
    except Exception as exc:
        env.event("recovery_end", skill=skill, success=False, error=str(exc))
        raise
    env.event("recovery_end", skill=skill, success=outcome)
    return outcome


# ----- shared motions ------------------------------------------------------------


def clear_hands(env):
    """Open the right hand and return it to READY."""
    env.hold(0.25, opening=0.085, arm="right")
    env.home("right")


def stage_flat(env, name="target_tile", arm="right"):
    """Pick a flat tile and lay it flat at the staging spot on that arm's side."""
    closing = [0, 1, 0] if arm == "left" else None
    require(
        pick(env, name, arm, closing=closing, tilt=0.0 if arm == "left" else -0.15),
        "Could not retrieve flat tile",
    )
    _, r = env.observe(name)
    facing = FACEUP if r[2, 2] > 0 else rotation([0, 1, 0], np.pi)
    stage = [0.40, 0.17 if arm == "left" else -0.15, SURFACE + 0.014]
    place(env, stage, facing, name, arm)
    return True


def make_upright(env, name="target_tile", arm="right"):
    """Stand a flat tile up (stage it flat, then pivot); no-op if it is already upright."""
    _, r = env.observe(name)
    if r[2, 0] > 0.98:
        return True
    require(abs(r[2, 2]) > 0.95, "Spilled tile is not flat or upright")
    stage_flat(env, name, arm)
    return stand_up(env, name, arm)


def discard_held(env):
    """Stand the held discard in the discard area and tip it face up."""
    place(env, DISCARD_SPOT, STAND)
    return tip_face_up(env)


def finish_draw_from_held(env):
    """Complete the draw task from a held wall tile."""
    place(env, DRAW_STAGING, rotation([0, 1, 0], np.pi))
    require(stand_up(env), "Nominal supported pivot failed")
    return insert_drawn_tile(env)


# ----- recovery skills (both tasks) --------------------------------------------------


def recover_lower_regrasp(env):
    """Lower a missed grasp: after a grasp that closed too high, open, home, regrasp lower."""
    clear_hands(env)
    return pick(env, tilt=-0.15)


def recover_return_wrong_tile(env, name, arm, position, orientation):
    """Return (or undo) a wrong pick: put tile `name` back where it was and check it.

    In the discard task the wrong tile is the hand's end tile, so it goes back
    next to hand_1. Success: within 6 mm and 10 degrees of its original pose
    and released.
    """
    goal = position + [0, 0, 0.001]
    if env.task == "discard":
        anchor, _ = env.observe("hand_1")
        goal[:2] = [anchor[0], anchor[1] + 0.0307]
    place(env, goal, orientation, name, arm)
    env.home(arm)
    actual, rr = env.observe(name)
    return (
        np.linalg.norm(actual - position) < 0.006
        and np.trace(orientation.T @ rr) > 2.97
        and not env.finger_contacts(name, arm)
    )


# ----- discard recovery skills ---------------------------------------------------------


def recover_retrieve_early_release(env):
    """Retrieve an early release: stand the spilled discard up, regrasp it and discard it."""
    require(make_upright(env), "Cannot stand the spilled discard")
    require(pick(env, tilt=-0.15), "Could not pick recovered discard")
    return discard_held(env)


def recover_lever_top_edge(env):
    """Finish an incomplete tip: push the still-upright discard over with a full stroke."""
    return tip_face_up(env)


def recover_repack_two_tiles(env):
    """Rebuild a split hand row: the left hand re-places hand_1 and hand_0 next to hand_3."""
    env.home("right")
    anchor, _ = env.observe("hand_3")
    for name, multiple in [("hand_1", 1), ("hand_0", 2)]:
        require(pick(env, name, "left", tilt=-0.15), "Repack grasp failed")
        place(
            env,
            [anchor[0], anchor[1] + multiple * TILE_PITCH, SURFACE + 0.0205],
            STAND,
            name,
            "left",
        )
    env.hold(1.0)
    m = env.metrics()
    return m["row_compact"] and m["row_upright"]


def recover_restore_toppled_neighbor(env):
    """Restore a toppled neighbor: stand hand_0 up, put it back beside hand_1, close any gap."""
    env.home("left")
    require(make_upright(env, "hand_0", "left"), "Could not stand the toppled neighbour")
    require(pick(env, "hand_0", "left", tilt=-0.15), "Could not regrasp upright neighbour")
    anchor, _ = env.observe("hand_1")
    place(env, [anchor[0], anchor[1] + TILE_PITCH, SURFACE + 0.0205], STAND, "hand_0", "left")
    env.hold(1.0)
    if not env.metrics()["row_compact"]:
        require(compact_discard_row(env), "Restored neighbour left a gap in the hand")
    return env.metrics()["success"]


# ----- draw recovery skills ------------------------------------------------------------


def recover_retrieve_table_spill(env):
    """Retrieve a dropped wall tile: pick the spilled tile and lay it flat at the staging spot."""
    return stage_flat(env)


def recover_complete_supported_pivot(env):
    """Complete a failed stand-up: repeat the full 90-degree table-supported pivot."""
    return stand_up(env)


def recover_regrasp_and_square(env):
    """Correct a rotated insertion: regrasp along the tile's current yaw and re-place it square."""
    _, r = env.observe("target_tile")
    closing = r[:, 2].copy()
    if closing[0] > 0:
        closing = -closing
    env.event("grasp_current_yaw_and_square")
    require(pick(env, closing=closing, tilt=-0.15), "Yaw-aware regrasp failed")
    anchor, _ = env.observe("hand_4")
    place(env, [anchor[0], anchor[1] - 0.0307, SURFACE + 0.0205], STAND)
    env.hold(1.0)
    return env.metrics()["success"]


def recover_slide_end_to_contact(env):
    """Close the final row gap: grip the separated end tile and slide it against hand_4.

    Up to four servo corrections act on the measured remaining gap.
    """
    p, _ = env.observe("target_tile")
    orient = grasp_rotation([-1, 0, 0], -0.15)
    start = p + [0, 0, 0.009]
    env.event("grip_and_slide_end_tile")
    env.hold(0.3, opening=0.085)
    env.transit(start + [0, 0, 0.10], orient)
    env.move(start, orient, speed=0.025)
    env.close(0.003)
    actual, _ = env.site("right")
    p, _ = env.observe("target_tile")
    anchor, _ = env.observe("hand_4")
    command = actual + [anchor[0] - p[0], anchor[1] - TILE_PITCH - p[1], 0]
    env.move(command, orient, speed=0.012)
    for _ in range(4):
        p, _ = env.observe("target_tile")
        anchor, _ = env.observe("hand_4")
        error = anchor[1] - TILE_PITCH - p[1]
        if abs(error) < 0.001:
            break
        if error > 0.025:
            raise MotionError("End tile moved away from the push corridor")
        command[1] += error
        env.event("end_slide_servo", translation_y_m=float(error))
        env.move(command, orient, speed=0.01)
    env.hold(0.6, opening=0.085)
    sp, sr = env.site("right")
    env.move(sp + [0, -0.035, 0.08], sr, speed=0.04)
    env.hold(1.0)
    return env.metrics()["success"]

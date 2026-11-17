# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Mahjong episodes: the nominal task and six controlled fault cases per task.

Each fault case deliberately injects one bounded mistake into an otherwise
nominal run: a grasp that closes too high, picking the wrong tile, an early
release, an incomplete tip or pivot, a partial row slide, a toppled
neighbour, a yawed or short insertion. The matching recovery skill then
continues the same physics episode and the task is completed. These are
stress tests, not estimates of natural failure rates.
"""

from __future__ import annotations

import numpy as np

from ..core import MotionError
from .recoveries import (
    discard_held,
    finish_draw_from_held,
    recover_complete_supported_pivot,
    recover_lever_top_edge,
    recover_lower_regrasp,
    recover_regrasp_and_square,
    recover_repack_two_tiles,
    recover_restore_toppled_neighbor,
    recover_retrieve_early_release,
    recover_retrieve_table_spill,
    recover_return_wrong_tile,
    recover_slide_end_to_contact,
    require,
    run_recovery,
)
from .task import (
    DISCARD_SPOT,
    DRAW_STAGING,
    STAND,
    SURFACE,
    compact_discard_row,
    discard_task,
    draw_task,
    insert_drawn_tile,
    pick,
    place,
    rotation,
    stand_up,
    tip_face_up,
)

# Fault case -> recovery skill, per task.
CASES = {
    "discard": {
        "high_grasp": "lower_regrasp",
        "wrong_tile": "return_wrong_tile",
        "early_release": "retrieve_early_release",
        "short_tip": "lever_top_edge",
        "split_row": "repack_two_tiles",
        "fallen_neighbor": "restore_toppled_neighbor",
    },
    "draw": {
        "high_grasp": "lower_wall_regrasp",
        "wrong_tile": "restore_wrong_wall_pick",
        "early_release": "retrieve_table_spill",
        "short_pivot": "complete_supported_pivot",
        "yaw_error": "regrasp_and_square",
        "row_gap": "slide_end_to_contact",
    },
}


def run_case(env, case):
    """Run `case` ("nominal" or a fault case of env.task); returns task success."""
    env.hold(1.0)
    if case == "nominal":
        return (discard_task if env.task == "discard" else draw_task)(env)
    rng = np.random.default_rng(env.seed + 100000)
    skill = CASES[env.task][case]
    return (discard_case if env.task == "discard" else draw_case)(env, case, skill, rng)


# ----- fault cases shared by both tasks ------------------------------------------------


def high_grasp_case(env, skill, rng):
    """Grasp 36-39 mm above the tile (misses or slips), then lower and regrasp."""
    height = 0.036 + float(rng.uniform(0, 0.003))
    env.event(
        "fault_high_grasp", height_bias_m=height - (0.010 if env.task == "discard" else 0.002)
    )
    try:
        unexpected = pick(env, tilt=-0.15, height=height)
    except MotionError as exc:
        unexpected = False
        env.event("failed_approach", error=str(exc))
    if unexpected:
        raise MotionError("High-grasp stress did not trigger a failure")

    require(
        run_recovery(
            env, "empty_or_unreachable_high_grasp", skill, lambda: recover_lower_regrasp(env)
        ),
        "Lowered regrasp failed",
    )
    if env.task == "discard":
        require(discard_held(env), "Discard after regrasp failed")
        compact_discard_row(env)
        return env.metrics()["success"]
    return finish_draw_from_held(env)


def wrong_tile_case(env, skill):
    """Lift the wrong tile (hand end tile or a wall neighbour), put it back, then do the task."""
    name = "hand_0" if env.task == "discard" else "near_0_0"
    arm = "left" if env.task == "discard" else "right"
    position, orientation = env.observe(name)
    env.event("fault_wrong_identity", selected=name, intended="target_tile")
    require(pick(env, name, arm, tilt=-0.15), "Wrong-tile induction did not lift its selected tile")
    require(
        run_recovery(
            env,
            "wrong_tile_lifted",
            skill,
            lambda: recover_return_wrong_tile(env, name, arm, position, orientation),
        ),
        "Wrong tile was not restored",
    )
    return (discard_task if env.task == "discard" else draw_task)(env)


def early_release_case(env, skill, rng):
    """Release the tile mid-carry onto the table (about XY 0.405, -0.125 m) and retrieve it."""
    require(pick(env, tilt=-0.15 if env.task == "discard" else 0), "Initial grasp failed")
    point = [
        0.405 + float(rng.uniform(-0.004, 0.004)),
        -0.125 + float(rng.uniform(-0.004, 0.004)),
        SURFACE + 0.034,
    ]
    orientation = STAND if env.task == "discard" else rotation([0, 1, 0], np.pi)
    env.event("fault_early_release", premature_destination=point)
    place(env, point, orientation)
    if env.task == "discard":
        require(
            run_recovery(
                env,
                "tile_released_outside_discard_zone",
                skill,
                lambda: recover_retrieve_early_release(env),
            ),
            "Spill retrieval failed",
        )
        compact_discard_row(env)
        return env.metrics()["success"]
    require(
        run_recovery(
            env,
            "wall_tile_dropped_before_staging",
            skill,
            lambda: recover_retrieve_table_spill(env),
        ),
        "Table-spill retrieval failed",
    )
    require(stand_up(env), "Could not stand recovered draw tile")
    return insert_drawn_tile(env)


# ----- discard-only fault cases --------------------------------------------------------


def discard_case(env, case, skill, rng):
    if case == "high_grasp":
        return high_grasp_case(env, skill, rng)
    if case == "wrong_tile":
        return wrong_tile_case(env, skill)
    if case == "early_release":
        return early_release_case(env, skill, rng)
    require(pick(env, tilt=-0.15), "Initial discard grasp failed")
    place(env, DISCARD_SPOT, STAND)
    if case == "short_tip":
        # A 31 mm stroke leaves the discard standing.
        env.event("fault_short_tip")
        unexpected = tip_face_up(env, stroke=0.031)
        if unexpected:
            raise MotionError("Short tip unexpectedly completed")
        require(
            run_recovery(
                env, "discard_remained_upright", skill, lambda: recover_lever_top_edge(env)
            ),
            "Top-edge lever failed",
        )
        compact_discard_row(env)
    elif case == "split_row":
        # Stopping the row slide at 42% leaves a gap in the hand.
        require(tip_face_up(env), "Discard tipping failed")
        env.event("fault_partial_row_slide")
        compact_discard_row(env, fraction=0.42, feedback=False)
        if env.metrics()["row_compact"]:
            raise MotionError("Partial slide unexpectedly closed row")
        require(
            run_recovery(
                env, "hand_row_gap_remained", skill, lambda: recover_repack_two_tiles(env)
            ),
            "Two-tile repack failed",
        )
    elif case == "fallen_neighbor":
        # The left hand deliberately tips hand_0, the discard's neighbour, onto its back.
        require(tip_face_up(env), "Discard tipping failed")
        require(compact_discard_row(env), "Initial row compaction failed")
        env.event("fault_neighbor_topple")
        require(tip_face_up(env, "hand_0", "left"), "Neighbour did not topple as expected")
        require(
            run_recovery(
                env, "hand_neighbor_toppled", skill, lambda: recover_restore_toppled_neighbor(env)
            ),
            "Neighbour restoration failed",
        )
    env.hold(1.0)
    return env.metrics()["success"]


# ----- draw-only fault cases -----------------------------------------------------------


def draw_case(env, case, skill, rng):
    if case == "high_grasp":
        return high_grasp_case(env, skill, rng)
    if case == "wrong_tile":
        return wrong_tile_case(env, skill)
    if case == "early_release":
        return early_release_case(env, skill, rng)
    require(pick(env), "Initial wall grasp failed")
    place(env, DRAW_STAGING, rotation([0, 1, 0], np.pi))
    if case == "short_pivot":
        # A 0.78 rad pivot is too short; the tile falls back flat.
        env.event("fault_short_pivot")
        unexpected = stand_up(env, arc=0.78)
        if unexpected:
            raise MotionError("Short pivot unexpectedly completed")
        require(
            run_recovery(
                env,
                "tile_fell_back_after_underrotation",
                skill,
                lambda: recover_complete_supported_pivot(env),
            ),
            "Full pivot recovery failed",
        )
        return insert_drawn_tile(env)
    require(stand_up(env), "Initial stand-up failed")
    require(pick(env, tilt=-0.15), "Upright regrasp failed")
    anchor, _ = env.observe("hand_4")
    if case == "yaw_error":
        # Insert the tile yawed by 0.40 rad, 42 mm from the row end.
        env.event("fault_yawed_placement", yaw_rad=0.40)
        place(
            env,
            [anchor[0], anchor[1] - 0.042, SURFACE + 0.0205],
            rotation([0, 0, 1], 0.40) @ STAND,
        )
        _, r = env.observe("target_tile")
        if r[0, 2] < -0.98:
            raise MotionError("Yaw fault unexpectedly squared itself")
        return run_recovery(
            env, "drawn_tile_yawed_at_row_end", skill, lambda: recover_regrasp_and_square(env)
        )
    if case == "row_gap":
        # Insert the tile 46 mm from hand_4, leaving a gap at the row end.
        env.event("fault_short_row_insertion")
        place(env, [anchor[0], anchor[1] - 0.046, SURFACE + 0.0205], STAND)
        if env.metrics()["row_compact"]:
            raise MotionError("Row-gap fault unexpectedly compact")
        return run_recovery(
            env, "end_tile_left_separated", skill, lambda: recover_slide_end_to_contact(env)
        )
    raise ValueError(case)

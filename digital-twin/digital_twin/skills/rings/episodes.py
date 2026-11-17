# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ring episodes: the task policy with its three inline recoveries, and the seeded
failure scenarios that exercise the three other recovery skills.

Task-policy failures arise from cached (stale) targets or an idle arm left in
the approach corridor; the scenarios place objects so that the tip-stuck,
out-of-reach and blocking-neighbour failures occur. All of these are
controlled stress tests, not estimates of natural failure rates.
"""

from __future__ import annotations

import numpy as np

from ..core import MotionError
from .recoveries import (
    neighbor_in_grasp_corridor,
    pickup_reachable,
    recover_clear_neighbor_ring,
    recover_level_released_ring,
    recover_reacquire_ring,
    recover_recenter_ring,
    recover_relay_unreachable_ring,
    recover_yield_workspace,
)
from .task import (
    OBJECTS,
    PEG_GROUP,
    TARGET,
    RingEnvironment,
    clear_idle_arm,
    insert_ring,
    insertion_metrics,
    pick_ring,
    tilted_grasp,
)

INLINE_RECOVERIES = {
    "yield_workspace": recover_yield_workspace,
    "recenter_ring": recover_recenter_ring,
    "reacquire_ring": recover_reacquire_ring,
}
SCENARIO_RECOVERIES = {
    "level_released_ring": recover_level_released_ring,
    "relay_unreachable_ring": recover_relay_unreachable_ring,
    "clear_neighbor_ring": recover_clear_neighbor_ring,
}
# The failure that `insert_ring(guarded=True)` reports -> the recovery that handles it.
INSERTION_FAILURE_SKILL = {
    "idle_arm_blocks_insertion": "yield_workspace",
    "ring_caught_on_peg_rim": "recenter_ring",
    "ring_not_threaded": "recenter_ring",
}


def recovery_attempts(events):
    """One row per started recovery: skill, success, and `aborted` if it never finished."""
    skills = {**INLINE_RECOVERIES, **SCENARIO_RECOVERIES}
    rows = []
    for i, event in enumerate(events):
        skill = event["event"].removeprefix("recovery_")
        if event["event"] != "recovery_" + skill or skill not in skills:
            continue
        end = next(
            (
                e
                for e in events[i + 1 :]
                if e["event"] in {skill + "_succeeded", skill + "_failed", "execution_error"}
            ),
            None,
        )
        row = {"skill": skill, "success": bool(end and end["event"] == skill + "_succeeded")}
        if end is None or end["event"] == "execution_error":
            row["aborted"] = True
        rows.append(row)
    return rows


def run_task_policy(env, cached_pick=None, cached_peg=None, clear_idle=True, recover=True):
    """Pick and insert the green ring, recovering a missed pickup, a rim catch or arm contact.

    `cached_pick`/`cached_peg` replace the observed ring/peg positions with
    stale ones; `clear_idle=False` leaves the left arm in the approach corridor.
    """
    env.event("settle_circle_scene")
    env.hold(0.8)
    if clear_idle:
        clear_idle_arm(env)
    if not pick_ring(env, cached_pick):
        failure, skill = "ring_pickup_failed", "reacquire_ring"
    else:
        if insert_ring(env, cached_peg, guarded=True):
            return {"success": True, "failures": [], "recoveries": []}
        failure = env.last_failure
        skill = INSERTION_FAILURE_SKILL.get(failure)
    env.checkpoint(failure)
    ok = False
    if recover and skill:
        ok = INLINE_RECOVERIES[skill](env)
    return {"success": bool(ok), "failures": [failure], "recoveries": recovery_attempts(env.events)}


def scenario_layout(model_path, scenario, seed):
    """Seeded layout that sets up the failure handled by `scenario`.

    Green XY +/-6 mm, peg group XY +/-3 mm and orange XY +/-3 mm, then per scenario:
    level_released_ring: the peg group shifted +7.8..8.8 mm in X and -1.5..-0.5 mm
    in Y away from the cached peg estimate; relay_unreachable_ring: green at XY
    (0.30, 0.23) m +/-8 mm, outside the right arm's reach; clear_neighbor_ring:
    orange placed 56-60 mm from green along the finger-closing axis.
    Returns (layout, rejected candidates).
    """
    checker = RingEnvironment(model_path, seed)
    rng = np.random.default_rng(seed)
    rejected = []
    for attempt in range(100):
        layout = {n: np.r_[checker.m.body(n).pos, checker.m.body(n).quat] for n in OBJECTS}
        layout[TARGET][:2] += rng.uniform(-0.006, 0.006, 2)
        delta = rng.uniform(-0.003, 0.003, 2)
        layout["orange_ring"][:2] += rng.uniform(-0.003, 0.003, 2)
        if scenario == "level_released_ring":
            delta = np.array([rng.uniform(0.0078, 0.0088), rng.uniform(-0.0015, -0.0005)])
        elif scenario == "relay_unreachable_ring":
            layout[TARGET][:2] = np.array([0.30, 0.23]) + rng.uniform(-0.008, 0.008, 2)
        elif scenario == "clear_neighbor_ring":
            offset = tilted_grasp() @ np.array(
                [rng.uniform(-0.002, 0.002), rng.uniform(0.056, 0.060), 0.0]
            )
            layout["orange_ring"][:2] = layout[TARGET][:2] + offset[:2]
        else:
            raise ValueError("Unknown circle recovery scenario: " + scenario)
        for n in PEG_GROUP:
            layout[n][:2] += delta
        try:
            RingEnvironment(model_path, seed, layout)
            return layout, rejected
        except MotionError as exc:
            rejected.append(
                {
                    "candidate": attempt,
                    "poses": {n: p.tolist() for n, p in layout.items()},
                    "reason": str(exc),
                }
            )
    raise MotionError("Could not sample a valid additional circle scenario")


def run_scenario(env, scenario, recover=True):
    """Attempt the task in a scenario layout; on the scenario's failure, run its recovery."""
    env.event("settle_circle_scene")
    env.hold(0.8)
    skill = None
    if scenario == "relay_unreachable_ring":
        if not pickup_reachable(env, "right"):
            failure = "ring_outside_right_reach"
            env.event(
                "pickup_reach_failed",
                right_reachable=False,
                left_reachable=pickup_reachable(env, "left"),
            )
            skill = "relay_unreachable_ring"
        else:
            clear_idle_arm(env)
            ok = pick_ring(env) and insert_ring(env, guarded=True)
            if ok:
                return {"success": True, "failures": [], "recoveries": []}
            failure = "unclassified_relay_failure"
    else:
        clear_idle_arm(env)
        picked = pick_ring(env)
        if not picked:
            blocked, relative = neighbor_in_grasp_corridor(env)
            if blocked:
                failure = "neighbor_blocks_pickup"
                skill = "clear_neighbor_ring"
                env.event(failure, relative_neighbor=relative.tolist())
            else:
                failure = "ring_pickup_failed"
        else:
            # The tip scenario inserts at the cached (nominal) peg position and
            # releases without the threading guard.
            target = (
                env.m.body("peg_stand").pos.copy() if scenario == "level_released_ring" else None
            )
            ok = insert_ring(env, target, guarded=scenario != "level_released_ring")
            if ok:
                return {"success": True, "failures": [], "recoveries": []}
            metrics = insertion_metrics(env.m, env.d)
            if not metrics["held"] and metrics["height_along_peg_m"] > 0.145:
                failure = "released_ring_on_peg_tip"
                skill = "level_released_ring"
                env.event(failure, metrics=metrics)
            else:
                failure = env.last_failure or "circle_insertion_failed"
    env.checkpoint(failure)
    ok = False
    if recover and skill:
        ok = SCENARIO_RECOVERIES[skill](env)
    return {"success": bool(ok), "failures": [failure], "recoveries": recovery_attempts(env.events)}

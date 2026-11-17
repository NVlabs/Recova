# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical checks for the ring task policy and its six recovery skills."""

import mujoco
import numpy as np
import pytest

from digital_twin.skills import scene_model
from digital_twin.skills.rings import (
    TARGET,
    RingEnvironment,
    insertion_metrics,
    interarm_contacts,
    recover_clear_neighbor_ring,
    recover_level_released_ring,
    recover_reacquire_ring,
    recover_recenter_ring,
    recover_relay_unreachable_ring,
    recover_yield_workspace,
    recovery_attempts,
    sample_layout,
    scenario_layout,
)
from digital_twin.skills.rings.recoveries import neighbor_in_grasp_corridor, pickup_reachable

MODEL = scene_model("rings")


@pytest.fixture
def env():
    return RingEnvironment(MODEL)


def test_success_requires_support_and_the_shaft_inside_the_bore(env):
    adr = env.m.joint(TARGET + "_free").qposadr[0]
    blue, _ = env.observe("blue_ring")
    env.d.qpos[adr : adr + 3] = blue + [0, 0, 0.0152]
    mujoco.mj_forward(env.m, env.d)
    env.hold(1.0)
    metrics = insertion_metrics(env.m, env.d)
    assert metrics["seated"] and metrics["blue_support"] and not metrics["held"]
    settled = env.d.qpos[adr : adr + 3].copy()
    env.d.qpos[adr] += 0.0028
    mujoco.mj_forward(env.m, env.d)
    metrics = insertion_metrics(env.m, env.d)
    assert metrics["shaft_clearance_m"] < -0.0005 and not metrics["seated"]
    env.d.qpos[adr : adr + 3] = settled
    # A ring can touch the blue ring while the shaft is outside its hole.
    env.d.qpos[adr] += 0.04
    mujoco.mj_forward(env.m, env.d)
    metrics = insertion_metrics(env.m, env.d)
    assert metrics["shaft_offset_m"] > 0.03 and not metrics["seated"]
    env.d.qpos[adr : adr + 3] = blue + [0, 0, 0.16]
    mujoco.mj_forward(env.m, env.d)
    assert not insertion_metrics(env.m, env.d)["seated"]


def test_layout_sampling_moves_the_peg_group_together_and_rejects_overlaps(env):
    a, rejected = sample_layout(MODEL, 30, ring_xy=0.010, peg_xy=0.012)
    b, again = sample_layout(MODEL, 30, ring_xy=0.010, peg_xy=0.012)
    assert rejected and rejected == again
    for name in a:
        np.testing.assert_array_equal(a[name], b[name])
    shift = a["peg_stand"][:2] - env.m.body("peg_stand").pos[:2]
    assert np.max(abs(shift)) <= 0.012
    for name in ("purple_ring", "blue_ring"):
        np.testing.assert_allclose(a[name][:2] - env.m.body(name).pos[:2], shift)
    accepted = RingEnvironment(MODEL, 30, a)
    assert accepted.d.time == 0
    assert min((c.dist for c in accepted.d.contact), default=0) >= -0.0001


@pytest.mark.parametrize(
    "scenario", ["level_released_ring", "relay_unreachable_ring", "clear_neighbor_ring"]
)
def test_scenario_layouts_are_seeded_valid_and_keep_the_stack(env, scenario):
    first, rejected = scenario_layout(MODEL, scenario, 18)
    again, rejections = scenario_layout(MODEL, scenario, 18)
    assert rejected == rejections
    for name in first:
        np.testing.assert_array_equal(first[name], again[name])
        np.testing.assert_array_equal(first[name][3:], env.m.body(name).quat)
        assert first[name][2] == env.m.body(name).pos[2]
    peg_shift = first["peg_stand"][:3] - env.m.body("peg_stand").pos
    for name in ["blue_ring", "purple_ring"]:
        np.testing.assert_allclose(first[name][:3] - env.m.body(name).pos, peg_shift, atol=1e-15)
    candidate = RingEnvironment(MODEL, 18, first)
    assert min((c.dist for c in candidate.d.contact), default=0) >= -0.0001
    if scenario == "relay_unreachable_ring":
        assert not pickup_reachable(candidate, "right") and pickup_reachable(candidate, "left")
    elif scenario == "clear_neighbor_ring":
        assert neighbor_in_grasp_corridor(candidate)[0]
    else:
        assert 0.0078 <= peg_shift[0] <= 0.0088 and -0.0015 <= peg_shift[1] <= -0.0005


def test_nominal_scene_does_not_trigger_reach_or_neighbor_failures(env):
    assert pickup_reachable(env, "right")
    assert not neighbor_in_grasp_corridor(env)[0]
    with pytest.raises(RuntimeError, match="released ring"):
        recover_level_released_ring(env)


# The three longest recoveries are slow tests (several minutes of physics each).
SLOW = pytest.mark.slow


@pytest.mark.parametrize(
    "fixture,skill,handler",
    [
        pytest.param("missed_pickup", "reacquire_ring", recover_reacquire_ring, marks=SLOW),
        ("caught_on_rim", "recenter_ring", recover_recenter_ring),
        ("idle_arm_blocks", "yield_workspace", recover_yield_workspace),
        ("released_on_tip", "level_released_ring", recover_level_released_ring),
        pytest.param(
            "out_of_reach", "relay_unreachable_ring", recover_relay_unreachable_ring, marks=SLOW
        ),
        pytest.param(
            "neighbor_blocks", "clear_neighbor_ring", recover_clear_neighbor_ring, marks=SLOW
        ),
    ],
)
def test_recovery_continues_a_saved_failure(
    env, restore_checkpoint, assert_clean_physics, fixture, skill, handler
):
    restore_checkpoint(env, f"rings/{fixture}.npz")
    start = float(env.d.time)
    assert not insertion_metrics(env.m, env.d)["seated"]
    if skill == "yield_workspace":
        assert interarm_contacts(env) and len(env.finger_contacts()) == 2
    elif skill == "recenter_ring":
        assert env.contact_force() > 0.55 and len(env.finger_contacts()) == 2
    elif skill == "level_released_ring":
        before = insertion_metrics(env.m, env.d)
        assert not before["held"] and before["ring_tilt_deg"] > 20
    elif skill == "relay_unreachable_ring":
        assert not pickup_reachable(env, "right") and pickup_reachable(env, "left")
    elif skill == "clear_neighbor_ring":
        assert not env.finger_contacts() and neighbor_in_grasp_corridor(env)[0]
    else:
        assert not env.finger_contacts()
    model_poses = env.m.body_pos.copy()
    peg_before = env.observe("peg_stand")[0]
    assert handler(env)
    assert env.d.time > start
    env.hold(0.8)
    assert insertion_metrics(env.m, env.d)["seated"] and not env.finger_contacts()
    assert_clean_physics(env)
    np.testing.assert_array_equal(model_poses, env.m.body_pos)
    assert np.linalg.norm(env.observe("peg_stand")[0][:2] - peg_before[:2]) < 0.003
    if skill == "clear_neighbor_ring":
        orange = env.observe("orange_ring")[0]
        assert abs(orange[2] - (0.746 + 0.0075)) < 0.0002
        assert not env.finger_contacts("orange_ring")
    assert recovery_attempts(env.events) == [{"skill": skill, "success": True}]

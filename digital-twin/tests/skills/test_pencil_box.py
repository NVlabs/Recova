# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Physical checks for the pencil-box task policy and its seven recovery skills."""

import mujoco
import numpy as np
import pytest

from digital_twin.skills import scene_model
from digital_twin.skills.core import TABLE_Z, down_rotation
from digital_twin.skills.pencil_box import (
    NOMINAL,
    PencilEnvironment,
    recover_clear_sleeve,
    recover_grasp_rebalance,
    recover_relay_pen,
    recover_relocate_tray,
    recover_rock_tray,
    run_task_policy,
    scenario_layout,
    seating_metrics,
)
from digital_twin.skills.pencil_box.recoveries import (
    grasp_quality,
    pickup_reachable,
    placing_pose_reachable,
    sleeve_obstructs_tray,
)

MODEL = scene_model("pencil_box")


@pytest.fixture
def env():
    return PencilEnvironment(MODEL)


def test_ultra_finger_closing_axis_matches_policy_frame(env):
    """Site Y is the jaw-closing axis; down_rotation puts site X along the pencil."""
    model, data = env.m, env.d
    mujoco.mj_forward(model, data)
    finger = model.joint("left_left_finger").id
    world_axis = data.xaxis[finger]
    site_y = data.site("left_grasp_site").xmat.reshape(3, 3)[:, 1]
    assert abs(world_axis @ site_y) > 0.99999
    yaw = -0.84
    R = down_rotation(yaw)
    axis = np.array([np.cos(yaw), np.sin(yaw), 0])
    assert abs(R[:, 1] @ axis) < 1e-12
    assert R[:, 0] @ axis > 0.99999
    assert np.linalg.det(R) == pytest.approx(1)


def test_randomization_is_reproducible_bounded_and_changes_objects(env):
    a, b = PencilEnvironment(MODEL, 108, True), PencilEnvironment(MODEL, 108, True)
    assert a.initial_poses == b.initial_poses
    for name, pose in a.initial_poses.items():
        nominal, yaw = NOMINAL[name]
        delta = np.array(pose["position"]) - nominal
        assert np.max(abs(delta[:2])) <= 0.025
        assert delta[2] == 0
        assert abs(pose["yaw"] - yaw) <= np.deg2rad(12)
        assert np.linalg.norm(delta[:2]) > 0.001
    assert not np.array_equal(a.initial_qpos, env.initial_qpos)


def test_sampler_rejects_initial_overlap_before_simulation():
    env = PencilEnvironment(MODEL, 103, True)
    assert env.layout_rejections
    assert env.d.time == 0
    assert min((c.dist for c in env.d.contact), default=0) >= -0.0001


def test_invalid_layout_is_rejected_before_loading_the_model():
    with pytest.raises(ValueError, match="pen, tray and sleeve"):
        PencilEnvironment("not-loaded.xml", layout={"apple_pencil": ([0, 0, 0], 0)})
    layout = {**NOMINAL, "apple_pencil": ([np.nan, 0, 0], 0)}
    with pytest.raises(ValueError, match="finite"):
        PencilEnvironment("not-loaded.xml", layout=layout)


@pytest.mark.parametrize(
    "skill", ["grasp_rebalance", "clear_sleeve", "relocate_tray", "rock_tray", "relay_pen"]
)
def test_scenario_layouts_are_seeded(skill):
    first, again = scenario_layout(skill, 200), scenario_layout(skill, 200)
    for name in first:
        np.testing.assert_array_equal(first[name][0], again[name][0])
        assert first[name][1] == again[name][1]
    env = PencilEnvironment(MODEL, 200, layout=first)
    assert min((c.dist for c in env.d.contact), default=0) >= -0.0001


def test_seating_requires_floor_support_and_alignment(env):
    m, d = env.m, env.d
    tray, R = env.observe("pencil_tray")
    adr = m.joint("apple_pencil_free").qposadr[0]
    d.qpos[adr : adr + 3] = tray + R @ [0, 0, 0.02]
    d.qpos[adr + 3 : adr + 7] = d.body("pencil_tray").xquat
    mujoco.mj_forward(m, d)
    assert not seating_metrics(m, d)["seated"]
    env.hold(1.0)
    assert seating_metrics(m, d)["seated"]
    # The same XY centre with one end propped up is a failed insertion.
    d.qpos[adr : adr + 3] = tray + [0, 0, 0.015]
    tilt, q = np.array([np.cos(0.1), 0, np.sin(0.1), 0]), np.empty(4)
    mujoco.mju_mulQuat(q, d.body("pencil_tray").xquat, tilt)
    d.qpos[adr + 3 : adr + 7] = q
    mujoco.mj_forward(m, d)
    assert not seating_metrics(m, d)["seated"]


def test_task_policy_places_releases_and_settles(env, assert_clean_physics):
    result = run_task_policy(env)
    assert result["success"] and result["failures"] == []
    assert not env.finger_contacts()
    assert_clean_physics(env, max_penetration=0.002)
    lift = next(e for e in env.events if e["event"] == "grasp_verified")
    assert lift["pencil_z_m"] > TABLE_Z + 0.05 and len(lift["contacts"]) == 2
    before = env.observe("apple_pencil")[0]
    env.hold(1.0)
    assert np.linalg.norm(env.observe("apple_pencil")[0] - before) < 0.0002
    assert seating_metrics(env.m, env.d)["seated"]


def test_two_inline_recoveries_continue_the_failed_episode(tmp_path):
    """Seed 111 with cached targets: a missed pickup, then a misplaced pencil, both recovered."""
    env = PencilEnvironment(MODEL, 111, True)
    initial = env.initial_qpos.copy()
    result = run_task_policy(env, cached_targets=True)
    assert result["failures"] == ["empty_grasp", "misplaced_pen"]
    assert result["recoveries"] == [
        {"skill": "reacquire_pickup", "success": True},
        {"skill": "funnel_rim", "success": True},
    ]
    assert result["success"] and seating_metrics(env.m, env.d)["seated"]
    assert len(env.checkpoints) == 2
    assert all(not e["reset"] for e in env.events if e["event"] == "failure_checkpoint")
    assert np.all(np.diff([t for t, *_ in env.frames]) > 0)
    np.testing.assert_array_equal(env.initial_qpos, initial)
    # Nudging the pencil in never carries it into the air.
    start = next(e["time_s"] for e in env.events if e["event"] == "recovery_funnel_rim")
    z = env.m.joint("apple_pencil_free").qposadr[0] + 2
    assert max(q[z] for t, q, *_ in env.frames if t >= start) < TABLE_Z + 0.035
    env.save(tmp_path, result)
    checkpoint = np.load(tmp_path / "failure_01.npz")
    assert checkpoint["state_spec"] == int(mujoco.mjtState.mjSTATE_INTEGRATION)
    assert checkpoint["time_s"] > 30
    controls = np.load(tmp_path / "controls.npz")
    assert controls["times"][0] == 0 and np.all(np.diff(controls["times"]) > 0)


def _from_checkpoint(restore_checkpoint, skill, seed):
    env = PencilEnvironment(MODEL, seed, layout=scenario_layout(skill, seed))
    restore_checkpoint(env, f"pencil_box/{skill}_{seed}.npz")
    return env


def _finished_cleanly(env, assert_clean_physics):
    env.hold(0.8)
    assert seating_metrics(env.m, env.d)["seated"] and not env.finger_contacts()
    assert_clean_physics(env)


def test_rebalance_an_off_centre_grasp(restore_checkpoint, assert_clean_physics):
    env = _from_checkpoint(restore_checkpoint, "grasp_rebalance", 300)
    before = grasp_quality(env)
    assert before["bilateral_contact"] and not before["acceptable"]
    assert recover_grasp_rebalance(env)
    after = next(e for e in env.events if e["event"] == "rebalanced_grasp_checked")["quality"]
    assert after["acceptable"] and abs(after["offset_m"]) < 0.002 and after["tilt_deg"] < 2
    _finished_cleanly(env, assert_clean_physics)


def test_tilt_the_tray_to_free_a_jammed_pencil(restore_checkpoint, assert_clean_physics):
    env = _from_checkpoint(restore_checkpoint, "rock_tray", 800)
    metrics = seating_metrics(env.m, env.d)
    assert not metrics["seated"] and abs(metrics["relative_position_m"][0]) > 0.008
    assert recover_rock_tray(env)
    _finished_cleanly(env, assert_clean_physics)


@pytest.mark.slow
def test_withdraw_a_blocking_sleeve(restore_checkpoint, assert_clean_physics):
    env = _from_checkpoint(restore_checkpoint, "clear_sleeve", 300)
    assert sleeve_obstructs_tray(env)[0]
    assert recover_clear_sleeve(env)
    clear = next(e for e in env.events if e["event"] == "sleeve_clearance_checked")
    assert clear["blocked_samples"] == 0
    assert clear["sleeve_displacement_m"] > 0.15 and clear["tray_displacement_m"] < 0.01
    grasps = [e for e in env.events if e["event"] == "package_grasp_checked"]
    assert {e["arm"] for e in grasps} == {"left", "right"}
    _finished_cleanly(env, assert_clean_physics)


@pytest.mark.slow
def test_bring_an_unreachable_tray_in(restore_checkpoint, assert_clean_physics):
    env = _from_checkpoint(restore_checkpoint, "relocate_tray", 300)
    assert not placing_pose_reachable(env)
    assert recover_relocate_tray(env)
    lift = next(e for e in env.events if e["event"] == "tray_lift_checked")
    assert lift["height_above_table_m"] > 0.015 and len(lift["contacts"]) == 2
    assert next(e for e in env.events if e["event"] == "target_reach_checked")["reachable"]
    _finished_cleanly(env, assert_clean_physics)


@pytest.mark.slow
def test_relay_an_unreachable_pencil(restore_checkpoint, assert_clean_physics):
    env = _from_checkpoint(restore_checkpoint, "relay_pen", 800)
    assert not pickup_reachable(env) and pickup_reachable(env, "right")
    assert recover_relay_pen(env)
    _finished_cleanly(env, assert_clean_physics)

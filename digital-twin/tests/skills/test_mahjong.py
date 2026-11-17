# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks for the mahjong environments and one recovery from a saved failure."""

import numpy as np
import pytest

from digital_twin.skills import scene_model
from digital_twin.skills.mahjong import CASES, MahjongEnvironment, recover_lever_top_edge


@pytest.mark.parametrize("task", ["draw", "discard"])
def test_randomization_is_seeded_rigid_and_collision_free(task):
    model = scene_model("mahjong_" + task)
    a = MahjongEnvironment(model, task, seed=500, randomize=True)
    b = MahjongEnvironment(model, task, seed=500, randomize=True)
    nominal = MahjongEnvironment(model, task, seed=500)
    assert a.initial_poses == b.initial_poses
    assert nominal.randomization == {"hand_xy": [0.0, 0.0], "wall_xy": [0.0, 0.0]}
    for group in ("hand_xy", "wall_xy"):
        assert np.max(np.abs(a.randomization[group])) <= 0.006
    # Every tile moves with exactly one of the two rigid groups.
    shifts = {
        name: np.round(
            np.array(a.initial_poses[name]["position"][:2])
            - np.array(nominal.initial_poses[name]["position"][:2]),
            12,
        ).tolist()
        for name in a.tiles
    }
    assert {tuple(s) for s in shifts.values()} == {
        tuple(np.round(a.randomization[g], 12)) for g in ("hand_xy", "wall_xy")
    }
    assert min((c.dist for c in a.d.contact), default=0) >= -0.0001


@pytest.mark.parametrize("task", ["draw", "discard"])
def test_initial_scene_is_not_yet_a_success(task):
    env = MahjongEnvironment(scene_model("mahjong_" + task), task)
    metrics = env.metrics()
    assert not metrics["success"] and metrics["background_intact"]
    assert set(CASES[task]) and all(isinstance(s, str) for s in CASES[task].values())


def test_finish_an_incomplete_tip_from_a_saved_failure(restore_checkpoint):
    """Discard seed 500, short_tip case: the discard was left standing after a 31 mm stroke."""
    env = MahjongEnvironment(scene_model("mahjong_discard"), "discard", seed=500, randomize=True)
    saved = restore_checkpoint(env, "mahjong/discard_short_tip_500.npz")
    assert str(saved["failure"]) == "discard_remained_upright"
    assert env.observe("target_tile")[1][2, 0] > 0.95  # still upright
    assert recover_lever_top_edge(env)
    assert env.observe("target_tile")[1][2, 2] > 0.98 and env.supported("target_tile")
    assert not any(w.number for w in env.d.warning)
    assert env.max_penetration < 0.004

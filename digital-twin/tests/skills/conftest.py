# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the recovery-skill tests.

Long physics tests are skipped unless RECOVA_SLOW_TESTS=1 is set.
"""

import os
from pathlib import Path

import mujoco
import numpy as np
import pytest

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "skills"
RUN_SLOW = os.environ.get("RECOVA_SLOW_TESTS") == "1"


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long physics test (set RECOVA_SLOW_TESTS=1)")


def pytest_collection_modifyitems(config, items):
    if RUN_SLOW:
        return
    skip = pytest.mark.skip(reason="long physics test; set RECOVA_SLOW_TESTS=1 to run")
    for item in items:
        if "slow" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def restore_checkpoint():
    """Return a function that loads a saved failure state into an environment."""

    def restore(env, name):
        saved = np.load(FIXTURES / name)
        mujoco.mj_setState(env.m, env.d, saved["state"], int(saved["state_spec"]))
        mujoco.mj_forward(env.m, env.d)
        env.next_frame = float(env.d.time)
        return saved

    return restore


@pytest.fixture
def assert_clean_physics():
    """Return a check: no warnings, no external forces or extra constraints, shallow contacts."""

    def check(env, max_penetration=0.003):
        assert not any(w.number for w in env.d.warning)
        assert not np.any(env.d.xfrc_applied) and not np.any(env.d.qfrc_applied)
        assert env.m.neq == 2 and env.m.nmocap == 0  # only the two finger couplings
        assert env.max_penetration < max_penetration

    return check

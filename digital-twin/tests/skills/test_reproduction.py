# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bitwise reproduction of frozen evaluation episodes (slow; RECOVA_SLOW_TESTS=1).

The full check is `python -m digital_twin.skills.evaluate <suite> --output DIR --check`.
"""

import json

import pytest

from digital_twin.skills import scene_model
from digital_twin.skills.evaluate import FROZEN_DIGESTS, SUITES, episode_digest, episode_id


def test_every_frozen_episode_has_a_digest():
    digests = json.loads(FROZEN_DIGESTS.read_text())
    for name, suite in SUITES.items():
        assert sorted(digests[name]) == sorted(episode_id(*job) for job in suite.jobs())


@pytest.mark.slow
@pytest.mark.parametrize(
    "suite,mode,seed",
    [
        ("pencil_box_task", "nominal", 0),
        ("rings_task", "cached_peg", 200),
        ("mahjong_draw", "wrong_tile", 500),
    ],
)
def test_episode_matches_the_frozen_evaluation(tmp_path, suite, mode, seed):
    directory = tmp_path / episode_id(mode, seed)
    directory.mkdir()
    definition = SUITES[suite]
    with (directory / "events.log").open("w") as log:
        definition.episode(scene_model(definition.scene), mode, seed, directory, log)
    expected = json.loads(FROZEN_DIGESTS.read_text())[suite][directory.name]
    assert episode_digest(directory) == expected

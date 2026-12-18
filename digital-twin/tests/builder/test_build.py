# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check recording validation, portable scenes and the build-to-recovery handoff."""

import mujoco
import numpy as np
import pytest

from digital_twin.autobuild import TWIN_ROOT, recordings
from digital_twin.autobuild.guard import Guard
from digital_twin.autobuild.twin import resolve_twin
from digital_twin.autorecover.scene import prepare_scene
from digital_twin.builders import pencil_box, rings
from digital_twin.config import load_config
from digital_twin.scene.model import bundle_model
from digital_twin.skills import PAPER_NAMES, SCENES_DIR, scene_model
from digital_twin.storage import read_json, write_json
from digital_twin.workflow import trace


def test_protect_inputs_and_reject_invalid_recordings(episode, tmp_path):
    output = tmp_path / "twin"
    linked = recordings.link_into_data(episode, tmp_path / "links")
    guard = Guard.for_output(output, recordings=[episode])
    assert guard.write_violation(linked / "timestamp.npy")
    assert guard.write_violation(TWIN_ROOT / "scenes/rings/model.xml")
    assert guard.write_violation(TWIN_ROOT / "digital_twin/builders/custom.py")
    assert not guard.write_violation(output / "builder.py")
    np.save(episode / "timestamp.npy", [0, 1, 1])
    with pytest.raises(ValueError, match="increasing"):
        recordings.check_episode(episode)


def test_refuse_incompatible_arm(episode, tmp_path):
    metadata = episode / "metadata.json"
    write_json(metadata, {**read_json(metadata), "i2rt_revision": "unknown"})
    with pytest.raises(ValueError, match="revision"):
        rings.prepare(episode, tmp_path / "calibration", tmp_path / "output")


@pytest.mark.parametrize("name", PAPER_NAMES)
def test_scene_can_be_bundled_for_replay(name, tmp_path):
    bundle_model(scene_model(name), tmp_path / name)
    model = mujoco.MjModel.from_xml_path(str(tmp_path / name / "model.xml"))
    assert model.nu == 14 and model.ncam >= 4
    if name in {"pencil_box", "rings"}:
        notice = "assets/i2rt_LICENSE"
        assert (tmp_path / name / notice).read_bytes() == (SCENES_DIR / name / notice).read_bytes()


def test_packaging_from_a_short_recording_without_prior_builds(episode, tmp_path):
    layout = read_json(SCENES_DIR / "pencil_box/layout.json")
    config = pencil_box.prepare(episode, None, tmp_path / "pack", layout, tmp_path / "runs")
    scene = load_config(config).scene
    assert set(scene.tracked_bodies) == set(pencil_box.OBJECTS)


def test_replay_matches_recording_and_recovery(episode, twin, tmp_path):
    replay = trace.confirm(resolve_twin(twin), tmp_path / "work")
    np.testing.assert_array_equal(replay.clock, np.load(episode / "timestamp.npy"))
    for side, offset in [("left", 0), ("right", 7)]:
        expected = np.load(episode / f"action-{side}-pos.npy")
        expected[:, 6] *= 0.0475  # normalized opening to metres of finger travel
        np.testing.assert_array_equal(replay.commands[:, offset : offset + 7], expected)
    recovery = tmp_path / "recovery"
    prepare_scene(twin, recovery)
    trace.check_recovery(recovery, replay)
    demo = recovery / "scene/demo.npz"
    np.savez(demo, times=replay.clock, controls=replay.commands + 0.01)
    with pytest.raises(ValueError, match="different replay"):
        trace.check_recovery(recovery, replay)

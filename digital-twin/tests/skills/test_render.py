# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Rendering smoke test: a short saved episode becomes a 1280x720 video and a gallery."""

import json
import shutil

import imageio.v2 as imageio
import mujoco
import pytest

from digital_twin.skills import SCENES_DIR, scene_model
from digital_twin.skills.render import HEIGHT, WIDTH, render_episode, write_gallery
from digital_twin.skills.rings import RingEnvironment


@pytest.fixture
def short_run(tmp_path):
    shutil.copytree(SCENES_DIR / "rings", tmp_path / "scene")
    (tmp_path / "protocol.json").write_text(json.dumps({"suite": "rings_task"}))
    env = RingEnvironment(scene_model("rings"))
    env.event("settle_circle_scene")
    env.hold(0.3)
    env.event("recovery_reacquire_ring")
    env.hold(0.2)
    env.event("reacquire_ring_succeeded")
    env.save(tmp_path / "episodes" / "nominal_000", {"mode": "nominal", "success": True})
    return tmp_path


def test_saved_states_render_to_video_clips_and_gallery(short_run):
    try:
        mujoco.Renderer(mujoco.MjModel.from_xml_string("<mujoco/>"), 16, 16).close()
    except Exception as exc:  # no OpenGL backend on this machine
        pytest.skip(f"rendering unavailable: {exc}")
    episode = short_run / "episodes" / "nominal_000"
    info = render_episode(short_run, episode)
    assert info["clips"] and info["clips"][0]["skill"] == "reacquire_ring"
    assert info["clips"][0]["success"]
    reader = imageio.get_reader(episode / "rollout.mp4")
    frame = reader.get_data(0)
    assert frame.shape == (HEIGHT, WIDTH, 3)
    assert reader.count_frames() == info["frames"]
    assert (episode / info["clips"][0]["video"]).is_file()
    write_gallery(short_run)
    page = (short_run / "index.html").read_text()
    assert "nominal_000" in page and "rollout.mp4" in page

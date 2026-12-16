# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate a small YAM recording in the temporary build directory."""

import shutil

import imageio.v2 as imageio
import numpy as np
import pytest

from digital_twin.autobuild import recordings
from digital_twin.builders import rings
from digital_twin.scene.hardware import ULTRA_ARM_ROOT
from digital_twin.skills import SCENES_DIR
from digital_twin.storage import read_json, write_json


@pytest.fixture
def episode(tmp_path):
    folder = tmp_path / "stack" / "example"
    folder.mkdir(parents=True)
    arm = dict(
        kp=[80, 80, 80, 40, 10, 10, 5],
        kd=[5, 5, 5, 1.5, 1.5, 1.5, 0.2],
        joint_limits=[[-2.8, 3.2], [-0.15, 3.8], [-0.15, 3.2]] + [[-1.7, 1.7]] * 3,
        gripper_limits=[0, 1],
    )
    camera = dict(intrinsic_data=dict(fx=600, fy=600, ppx=320, ppy=240))
    write_json(
        folder / "metadata.json",
        dict(
            task_name="Stack the green ring.",
            arm_type="YAM_ULTRA",
            gripper_type="LINEAR_4310",
            i2rt_revision=read_json(ULTRA_ARM_ROOT / "provenance.json")["commit"],
            config={"gripper": {"pd_force_n": 2}},
            robot_info={"left": arm, "right": arm},
            camera_info={f"{view}_camera": camera for view in recordings.CAMERAS},
        ),
    )
    times = np.arange(12) / 30
    np.save(folder / "timestamp.npy", times)
    write_json(folder / "action-source.json", ["human"] * len(times))
    for side, sign in [("left", 1), ("right", -1)]:
        actions = np.tile([0.0, 0.1, 0.1, -0.2, 0.0, 0.0, 1.0], (len(times), 1))
        actions[:, 0] = sign * times / 10
        actions[:, 6] -= times
        np.save(folder / f"action-{side}-pos.npy", actions)
        np.save(folder / f"{side}-joint_pos.npy", actions[:, :6])
        np.save(folder / f"{side}-gripper_pos.npy", actions[:, 6:])
    top = recordings.video_path(folder, "top")
    with imageio.get_writer(str(top), fps=30, codec="libx264") as video:
        for frame in range(len(times)):
            video.append_data(np.full((480, 640, 3), 100 + frame, dtype=np.uint8))
    for view in recordings.CAMERAS:
        if view != "top":
            shutil.copyfile(top, recordings.video_path(folder, view))
    return recordings.check_episode(folder)


@pytest.fixture
def twin(tmp_path, episode):
    before = recordings.manifest(episode)
    folder = tmp_path / "new twin"
    rings.prepare(
        episode,
        folder / "calibration",
        folder,
        read_json(SCENES_DIR / "rings/reconstruction.json"),
        runs_dir=tmp_path / "runs",
    )
    yield folder
    assert not recordings.changed_files(episode, before)

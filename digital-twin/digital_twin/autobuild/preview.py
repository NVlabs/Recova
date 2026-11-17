# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cheap visual checks that need no physics replay.

`preview_initial` compiles a task configuration, places the robot at the
recorded initial joint state and the objects at their configured initial
poses, and renders every configured camera next to (and blended with) the
recording's first frame. A misplaced or misaligned object shows up in seconds
instead of after a multi-minute replay.

`compare_saved` renders saved replay states of a finished round at arbitrary
times next to the reference frames, for moments that are not keyframes.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageChops, ImageDraw

from ..analysis.evaluation import _comparison_panel
from ..analysis.views import reference_frame_index
from ..config import Render, load_config
from ..replay.inputs import inspect_actions, load_trajectory
from ..scene.model import build_scene, bundle_model, initialize
from ..scene.render import render_image
from ..storage import read_json, write_json


def _cameras(config):
    """(name, camera, video) for the main render camera and every additional view."""
    cameras = []
    if config.video is not None:
        cameras.append(("main", config.render.camera, config.video))
    for name, view in config.views.items():
        cameras.append((name, view.camera, view.video))
    return cameras


def _reference_frame(video, t, fraction, action_times):
    reader = imageio.get_reader(str(video.path))
    try:
        count = reader.count_frames()
        fps = float(reader.get_meta_data()["fps"])
        index = int(
            np.clip(
                reference_frame_index(video, fraction, t, action_times, count, fps), 0, count - 1
            )
        )
        return np.asarray(reader.get_data(index)), index / fps
    finally:
        reader.close()


GRID_STEP_PX = 40


def _grid(image, step=GRID_STEP_PX):
    """The image with a labelled pixel grid, for reading coordinates off a frame."""
    marked = image.copy()
    draw = ImageDraw.Draw(marked)
    width, height = marked.size
    for x in range(0, width, step):
        draw.line(
            [(x, 0), (x, height)],
            fill=(255, 255, 0) if x % (2 * step) == 0 else (120, 120, 0),
            width=1,
        )
        if x % (2 * step) == 0:
            draw.text((x + 2, 2), str(x), fill=(255, 255, 0))
    for y in range(0, height, step):
        draw.line(
            [(0, y), (width, y)],
            fill=(255, 255, 0) if y % (2 * step) == 0 else (120, 120, 0),
            width=1,
        )
        if y % (2 * step) == 0:
            draw.text((2, y + 2), str(y), fill=(255, 255, 0))
    return marked


def _save_pair(real, sim, label, real_time, sim_time, output, stem):
    real_image = Image.fromarray(real).convert("RGB")
    sim_image = Image.fromarray(sim).convert("RGB")
    paths = {
        "sim": output / f"{stem}_sim.png",
        "real": output / f"{stem}_real.png",
        "real_grid": output / f"{stem}_real_grid.png",
        "sim_grid": output / f"{stem}_sim_grid.png",
        "side_by_side": output / f"{stem}_sidebyside.png",
        "blend": output / f"{stem}_blend.png",
        "difference": output / f"{stem}_difference.png",
    }
    sim_image.save(paths["sim"])
    real_image.save(paths["real"])
    _grid(real_image).save(paths["real_grid"])
    _grid(sim_image).save(paths["sim_grid"])
    _comparison_panel(real_image, sim_image, label, real_time, sim_time).save(paths["side_by_side"])
    fitted = real_image.resize(sim_image.size)
    Image.blend(fitted, sim_image, 0.5).save(paths["blend"])
    ImageChops.difference(fitted, sim_image).save(paths["difference"])
    return {name: str(path) for name, path in paths.items()}


def _poses(model, data, bodies):
    poses = {}
    for name in bodies:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0:
            poses[name] = {
                "position": data.body(name).xpos.round(5).tolist(),
                "quaternion": data.body(name).xquat.round(5).tolist(),
            }
    sites = {}
    for name in ("left_grasp_site", "right_grasp_site"):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) >= 0:
            sites[name] = data.site(name).xpos.round(5).tolist()
    return {"tracked_bodies": poses, "grasp_sites": sites}


def preview_initial(config_path, output):
    """Render the initial scene of `config_path` against the first reference frames."""
    config = load_config(config_path)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="twin-preview-") as temporary:
        temporary = Path(temporary)
        inputs = temporary / "inputs"
        inspection = inspect_actions(config, inputs)
        bundle_model(config.scene.model, inputs / "base_scene")
        values = {p.name: p.initial for p in config.scene.parameters}
        model = build_scene(inputs / "base_scene", config, values, temporary / "scene")
        data, _ = initialize(model, config, inspection)
        action_times, _ = load_trajectory(inputs, inspection["trajectory_hash"])
        report = {
            "config": str(Path(config_path).resolve()),
            "time_s": 0.0,
            **_poses(model, data, config.scene.tracked_bodies),
            "images": {},
            "note": "Initial state only: robot at the recorded initial joints, objects at their configured poses, no physics step.",
        }
        for name, camera, video in _cameras(config):
            render = config.render.model_copy(update={"camera": camera})
            sim = render_image(model, data, render)
            real, real_time = _reference_frame(video, 0.0, 0.0, action_times)
            report["images"][name] = _save_pair(
                real,
                sim,
                f"{name} {video.source}".upper(),
                real_time,
                0.0,
                output,
                f"{name}_initial",
            )
    write_json(output / "preview.json", report)
    return report


def compare_saved(round_dir, times_s, output):
    """Render saved states of a completed round at `times_s` against reference frames."""
    round_dir = Path(round_dir).resolve()
    run_dir = round_dir.parent
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(run_dir / "config.json")
    simulation = read_json(round_dir / "simulation_config.json")
    render = Render.model_validate(simulation["render"])
    model = mujoco.MjModel.from_xml_path(str(round_dir / "model.xml"))
    data = mujoco.MjData(model)
    report = {"round": str(round_dir), "samples": []}
    with np.load(round_dir / "states.npz", allow_pickle=False) as states:
        state_times = states["times"]
        qpos, qvel = states["qpos"], states["qvel"]
    with np.load(round_dir / "trajectory.npz", allow_pickle=False) as trajectory:
        action_times = trajectory["times"]
    duration = float(state_times[-1])
    for t in times_s:
        index = int(np.argmin(np.abs(state_times - t)))
        data.qpos[:] = qpos[index]
        data.qvel[:] = qvel[index]
        data.time = float(state_times[index])
        mujoco.mj_forward(model, data)
        sample = {
            "requested_time_s": float(t),
            "state_time_s": data.time,
            **_poses(model, data, config.scene.tracked_bodies),
            "images": {},
        }
        for name, camera, video in _cameras(config):
            sim = render_image(model, data, render.model_copy(update={"camera": camera}))
            real, real_time = _reference_frame(
                video, data.time, data.time / max(duration, 1e-9), action_times
            )
            sample["images"][name] = _save_pair(
                real, sim, f"{name} {video.source}".upper(), real_time, data.time, output,
                f"{name}_t{data.time:07.2f}",
            )  # fmt: skip
        report["samples"].append(sample)
    write_json(output / "compare.json", report)
    return report

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Additional camera views: reference snapshots and simulation-vs-real comparisons.

Simulation images are rendered from actual saved states (the nearest saved
frame to each keyframe time); robot motion is never interpolated.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

from ..media import browser_video
from ..scene.model import initialize
from ..scene.render import RENDER_LOCK, render_image
from ..storage import write_json
from .evaluation import prepare_video_evidence


def reference_frame_index(video, fraction, t, action_times, count, fps):
    """Reference-video frame for keyframe `fraction` (simulation time `t`)."""
    if video.timing == "action_samples":
        return int(np.argmin(np.abs(action_times - t)))
    if video.time_offset_s is not None:
        return round((video.time_offset_s + t * video.time_scale) * fps)
    return round(fraction * (count - 1))


def snapshot_views(config, destination, action_times, duration):
    """Copy each view's video into the run inputs and save its keyframe references."""
    destination = Path(destination)
    for name, view in config.views.items():
        folder = destination / name
        folder.mkdir(parents=True)
        shutil.copy2(Path(view.video.path), folder / "reference.mp4")
        view.video.path = str((folder / "reference.mp4").resolve())
        browser_video(view.video.path, folder / "playback.mp4")
        reader = imageio.get_reader(view.video.path)
        try:
            count = reader.count_frames()
            fps = reader.get_meta_data()["fps"]
            if view.video.timing == "action_samples" and count != len(action_times):
                raise ValueError("Additional view/action sample counts differ: " + name)
            for i, fraction in enumerate(config.render.keyframe_fractions):
                t = fraction * duration
                index = reference_frame_index(view.video, fraction, t, action_times, count, fps)
                if 0 <= index < count:
                    Image.fromarray(reader.get_data(index)).save(
                        folder / f"{name}_reference_{i:03d}.png"
                    )
            write_json(
                folder / "alignment.json",
                {
                    "camera": view.camera,
                    "frame_count": count,
                    "fps": fps,
                    "timing": view.video.timing,
                    "evidence": view.evidence,
                    "calibration": "Uncalibrated unless separately supplied.",
                },
            )
        finally:
            reader.close()


def view_initial_images(model, config, inspection, directory):
    """Initial simulated image per view, followed by that view's reference snapshots."""
    paths = []
    if not config.views:
        return paths
    data, _ = initialize(model, config, inspection)
    for name, view in config.views.items():
        folder = Path(directory) / "initial_views" / name
        folder.mkdir(parents=True, exist_ok=True)
        render = config.render.model_copy(update={"camera": view.camera})
        path = folder / f"{name}_initial_sim.png"
        Image.fromarray(render_image(model, data, render)).save(path)
        paths.append(path)
        paths.extend(sorted(Path(view.video.path).parent.glob(f"{name}_reference_*.png")))
    return paths


def compare_views(model, config, states_path, directory, action_times):
    """Render saved states for every view and pair them with reference frames."""
    reports, images = {}, []
    directory = Path(directory)
    if not config.views:
        return reports, images
    with np.load(states_path, allow_pickle=False) as states:
        if states["qpos"].shape[1] != model.nq:
            raise ValueError("Additional-view model/state dimensions differ")
        duration = float(states["times"][-1])
        indices = sorted(
            {
                int(np.argmin(np.abs(states["times"] - f * duration)))
                for f in config.render.keyframe_fractions
            }
        )
        for name, view in config.views.items():
            output = directory / "views" / name
            (output / "frames").mkdir(parents=True, exist_ok=True)
            keyframes = []
            data = mujoco.MjData(model)
            with RENDER_LOCK:
                with mujoco.Renderer(
                    model, height=config.render.height, width=config.render.width
                ) as renderer:
                    for i, index in enumerate(indices):
                        data.qpos[:] = states["qpos"][index]
                        data.qvel[:] = states["qvel"][index]
                        data.time = float(states["times"][index])
                        mujoco.mj_forward(model, data)
                        renderer.update_scene(data, camera=view.camera)
                        path = f"frames/{name}_sim_{i:03d}.png"
                        Image.fromarray(renderer.render().copy()).save(output / path)
                        keyframes.append({"time_s": data.time, "image": path})
            report = prepare_video_evidence(view.video, keyframes, duration, output, action_times)
            report.update(
                camera=view.camera,
                view=name,
                evidence=view.evidence,
                state_sampling="Nearest saved physics state; paired real frames use that actual state time. No state interpolation.",
                calibration="Camera calibration remains an estimate unless explicitly supplied.",
            )
            write_json(output / "comparison.json", report)
            for pair in report["pairs"]:
                if pair.get("available"):
                    images.extend([output / pair["simulation"], output / pair["reference"]])
                    for field in ("comparison", "simulation", "reference"):
                        pair[field] = str((output / pair[field]).relative_to(directory))
            reports[name] = report
    write_json(directory / "additional_views.json", reports)
    return reports, images

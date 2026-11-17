# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile a twin for alignment work and calibrate its camera projections."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from ..autobuild.cameras import SceneCameras
from ..autobuild.preview import _cameras
from ..config import Render, load_config
from ..replay.inputs import inspect_actions, load_trajectory
from ..scene.model import build_scene, bundle_model, initialize
from ..storage import read_json


def compile_initial(config_path, workdir):
    """Compile `config_path` into `workdir`; return config, model, initial data, times and paths."""
    config = load_config(config_path)
    workdir = Path(workdir)
    inputs = workdir / "inputs"
    inspection = inspect_actions(config, inputs)
    bundle_model(config.scene.model, inputs / "base_scene")
    values = {p.name: p.initial for p in config.scene.parameters}
    model = build_scene(inputs / "base_scene", config, values, workdir / "scene")
    data, _ = initialize(model, config, inspection)
    times, controls = load_trajectory(inputs, inspection["trajectory_hash"])
    return SimpleNamespace(
        config=config,
        model=model,
        data=data,
        inspection=inspection,
        times=times,
        controls=controls,
        scene_xml=workdir / "scene" / "model.xml",
        inputs=inputs,
        views=_cameras(config),
    )


def round_scene(round_dir):
    """Config, model, saved states and times of a finished replay round."""
    round_dir = Path(round_dir).resolve()
    run_dir = round_dir.parent
    config = load_config(run_dir / "config.json")
    simulation = read_json(round_dir / "simulation_config.json")
    render = Render.model_validate(simulation["render"])
    model = mujoco.MjModel.from_xml_path(str(round_dir / "model.xml"))
    with np.load(round_dir / "states.npz", allow_pickle=False) as raw:
        states = {key: raw[key] for key in ("times", "qpos", "qvel")}
    with np.load(round_dir / "trajectory.npz", allow_pickle=False) as raw:
        action_times, controls = raw["times"], raw["controls"]
    return SimpleNamespace(
        config=config,
        render=render,
        model=model,
        states=states,
        action_times=action_times,
        controls=controls,
        round_dir=round_dir,
        run_dir=run_dir,
        scene_xml=round_dir / "model.xml",
        views=_cameras(config),
    )


def projections(scene_xml, data, render, cameras, workdir):
    """{camera: (P, residual_px)} calibrated projections of the named cameras."""
    calibrated = SceneCameras(scene_xml, data, render, destination=Path(workdir) / "cameras")
    result = {}
    for camera in cameras:
        P, residual, _ = calibrated.calibrate(camera)
        result[camera] = (P, residual)
    return result


def video_frame_index(action_times, t, store=None, video=None, duration=None):
    """Index of the recording frame showing simulation time t.

    With a mask store and its view's Video settings the configured timing is
    used (one frame per action sample, or an affine time mapping); otherwise
    the frame nearest in action-sample time.
    """
    if store is not None and video is not None:
        from ..analysis.views import reference_frame_index

        count = store.frame_count
        fps = float(store.meta.get("fps") or 30.0)
        fraction = t / duration if duration else 0.0
        index = reference_frame_index(video, fraction, t, np.asarray(action_times), count, fps)
        return int(np.clip(index, 0, count - 1))
    return int(np.argmin(np.abs(np.asarray(action_times) - t)))

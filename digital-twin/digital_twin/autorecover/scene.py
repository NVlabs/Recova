# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compile a twin once and keep what every trial needs next to its recovery records.

`prepare_scene` runs the same steps as a replay (inspect the recording, bundle
and build the scene, set the recorded initial state) and exports the result:

    <twin>/recovery/scene/model.xml, assets/   the compiled model the replay uses
    <twin>/recovery/scene/demo.npz             action sample times and actuator controls
    <twin>/recovery/scene/scene.json           durations, the replay's event schedule inputs,
                                               the initial joint state and the body names

Worker processes then load the scene with `load_scene`, which needs neither the
recording nor the twin's config.
"""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ..config import load_config
from ..replay.inputs import inspect_actions, load_trajectory
from ..scene.model import build_scene, bundle_model, initialize
from ..storage import read_json, sha256, write_json
from . import SCENE_DIRNAME

__all__ = ["Scene", "load_scene", "prepare_scene"]


@dataclass
class Scene:
    """A compiled twin and its recorded demonstration."""

    directory: Path
    meta: dict
    times: np.ndarray  # (T,) action sample times in seconds
    controls: np.ndarray  # (T, channels) actuator controls, in channel order

    @property
    def model_path(self):
        return self.directory / "model.xml"

    @property
    def duration(self):
        return float(self.meta["duration_s"])

    @property
    def timestep(self):
        return float(self.meta["timestep_s"])

    @property
    def actuator_ids(self):
        return np.asarray(self.meta["actuator_ids"], dtype=int)

    @property
    def initial_qpos(self):
        return np.asarray(self.meta["initial_qpos"], dtype=float)

    @property
    def free_bodies(self):
        return list(self.meta["free_bodies"])

    def schedule(self):
        """The replay's event times: action samples, video frames and evidence keyframes.

        The replay shortens the physics step in front of every one of these, so a
        run that follows the same schedule reproduces the twin's own replay bit for
        bit (digital_twin/replay/simulate.py).
        """
        duration = self.duration
        frame_times = np.arange(0.0, duration, 1 / self.meta["render_fps"]).tolist()
        if not frame_times or abs(frame_times[-1] - duration) > 1e-9:
            frame_times.append(duration)
        evidence = [float(f * duration) for f in self.meta["keyframe_fractions"]] + [0.0, duration]
        evidence += self.meta.get("observation_times", [])
        return sorted(set(self.times.tolist() + frame_times + evidence))


def _free_bodies(model):
    names = []
    for joint in range(model.njnt):
        if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE:
            names.append(model.body(model.jnt_bodyid[joint]).name)
    return names


def prepare_scene(twin_folder, recovery_dir, force=False):
    """Compile the twin into `<recovery_dir>/scene` (once) and return the loaded `Scene`."""
    twin_folder = Path(twin_folder)
    scene_dir = Path(recovery_dir) / SCENE_DIRNAME
    config_path = twin_folder / "config.json"
    config_hash = sha256(config_path)
    config = load_config(config_path)
    observation_times = (
        [float(s["time_s"]) for s in read_json(config.observations)["samples"]]
        if config.observations
        else []
    )
    station = twin_folder / "station.xml"
    station_hash = sha256(station) if station.is_file() else None
    meta_path = scene_dir / "scene.json"
    if meta_path.is_file() and not force:
        meta = read_json(meta_path)
        if (
            meta.get("config_sha256") == config_hash
            and meta.get("station_sha256") == station_hash
            and meta.get("observation_times", []) == observation_times
        ):
            return load_scene(scene_dir)
    scene_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="autorecover-compile-") as tmp:
        work = Path(tmp)
        inputs = work / "inputs"
        inspection = inspect_actions(config, inputs)
        bundle_model(config.scene.model, inputs / "base_scene")
        values = {p.name: p.initial for p in config.scene.parameters}
        model = build_scene(inputs / "base_scene", config, values, work / "scene")
        data, actuator_ids = initialize(model, config, inspection)
        times, controls = load_trajectory(inputs, inspection["trajectory_hash"])
        if config.replay.interpolation != "hold":
            raise ValueError(
                "Recovery runs need a zero-order-hold replay (replay.interpolation = hold)"
            )
        if scene_dir.exists():
            shutil.rmtree(scene_dir)
        scene_dir.mkdir(parents=True)
        shutil.copy2(work / "scene" / "model.xml", scene_dir / "model.xml")
        if (work / "scene" / "assets").is_dir():
            shutil.copytree(work / "scene" / "assets", scene_dir / "assets")
        np.savez_compressed(scene_dir / "demo.npz", times=times, controls=controls)
        meta = {
            "twin": str(twin_folder.name),
            "task": config.task,
            "duration_s": float(inspection["duration_s"]),
            "timestep_s": float(config.scene.timestep_s),
            "render_fps": float(config.render.fps),
            "keyframe_fractions": [float(f) for f in config.render.keyframe_fractions],
            "camera": config.render.camera,
            "observation_times": observation_times,
            "actuator_ids": [int(i) for i in actuator_ids],
            "actuators": [model.actuator(int(i)).name for i in actuator_ids],
            "initial_qpos": [float(v) for v in data.qpos],
            "free_bodies": _free_bodies(model),
            "tracked_bodies": list(config.scene.tracked_bodies),
            "config_sha256": config_hash,
            "station_sha256": station_hash,
            "model_sha256": sha256(scene_dir / "model.xml"),
            "mujoco_version": mujoco.__version__,
        }
        write_json(meta_path, meta)
    return load_scene(scene_dir)


def load_scene(scene_dir):
    scene_dir = Path(scene_dir)
    meta = read_json(scene_dir / "scene.json")
    with np.load(scene_dir / "demo.npz", allow_pickle=False) as raw:
        times, controls = raw["times"], raw["controls"]
    return Scene(directory=scene_dir, meta=meta, times=times, controls=controls)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Confirm the final config independently and keep delivery sampling off the physics clock."""

from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from ..grounding.scene import compile_initial
from ..replay import simulate
from ..storage import read_json, sha256, write_json


@dataclass
class Trace:
    model: mujoco.MjModel
    scene_id: str
    clock: np.ndarray
    commands: np.ndarray
    times: np.ndarray
    qpos: np.ndarray
    audit: dict


def _scene_id(folder):
    files = [folder / "model.xml", *sorted((folder / "assets").rglob("*"))]
    hashes = {str(f.relative_to(folder)): sha256(f) for f in files if f.is_file()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def confirm(twin, work, *, fresh=False):
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as temporary:
        scene = compile_initial(twin.config, temporary)
        cfg = scene.config
        observations = read_json(cfg.observations) if cfg.observations else {"samples": []}
        scene_id = _scene_id(scene.scene_xml.parent)
        # Rendering quality never changes the action clock or MuJoCo integration events.
        details = dict(
            scene=scene_id,
            action_hash=scene.inspection["trajectory_hash"],
            initial_pose=scene.data.qpos.tolist(),
            timestep=cfg.scene.timestep_s,
            mujoco=mujoco.__version__,
            code=sha256(simulate.__file__),
            interpolation=cfg.replay.interpolation,
            fps=cfg.render.fps,
            actuators=[scene.model.actuator(c.actuator).id for c in cfg.replay.channels],
            evidence=cfg.render.keyframe_fractions,
            observations=[s["time_s"] for s in observations["samples"]],
        )
        key = hashlib.sha256(json.dumps(details, sort_keys=True).encode()).hexdigest()
        out = work / "physics" / key
        audit_path = out / "audit.json"
        states_path = out / "event_states.npz"
        audit = read_json(audit_path) if audit_path.is_file() else {}
        if (
            fresh
            or not states_path.is_file()
            or audit.get("states") != sha256(states_path)
            or audit.get("inputs") != details
        ):
            out.mkdir(parents=True, exist_ok=True)
            result = simulate.replay(
                scene.model,
                cfg,
                scene.inspection,
                scene.inputs,
                observations,
                out,
                render_rgb=False,
            )
            if result["action_hash"] != details["action_hash"] or result["warnings"]:
                raise ValueError("The physical replay failed verification")
            audit = dict(
                inputs=details,
                steps=result["steps"],
                duration=result["duration_s"],
                states=sha256(states_path),
                commands=len(scene.times),
            )
            write_json(audit_path, audit)
        with np.load(states_path, allow_pickle=False) as states:
            times, qpos = states["times"], states["qpos"]
        if not np.isin(scene.times, times).all() or not np.isfinite(qpos).all():
            raise ValueError("Invalid replay states or missing command samples")
        return Trace(scene.model, scene_id, scene.times, scene.controls, times, qpos, audit)


def check_recovery(recovery, trace):
    """A prior sweep is usable only with its original scene, controls and integration settings."""
    folder = Path(recovery) / "scene"
    scene_json = folder / "scene.json"
    if not scene_json.is_file():
        if (folder.parent / "trials").is_dir():
            raise ValueError("Recovery trials have no matching scene. Use --force for a new sweep.")
        return
    meta = read_json(scene_json)
    expected = trace.audit["inputs"]
    with np.load(folder / "demo.npz", allow_pickle=False) as demo:
        aligned = np.array_equal(trace.clock, demo["times"]) and np.array_equal(
            trace.commands, demo["controls"]
        )
    if not (
        aligned
        and _scene_id(folder) == trace.scene_id
        and expected["interpolation"] == "hold"
        and meta["actuator_ids"] == expected["actuators"]
        and meta.get("observation_times", []) == expected["observations"]
        and meta["initial_qpos"] == expected["initial_pose"]
        and meta["timestep_s"] == expected["timestep"]
        and meta["render_fps"] == expected["fps"]
        and meta["mujoco_version"] == expected["mujoco"]
        and meta["keyframe_fractions"] == expected["evidence"]
    ):
        raise ValueError("The sweep belongs to a different replay. Use --force for a new sweep.")

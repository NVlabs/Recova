# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Inspect a recording and normalize it into an immutable control trajectory.

The recorded actions are copied unchanged into the run's inputs; their
normalized form (times and actuator controls) is saved once in
trajectory.npz and verified by hash before every replay.
"""

from __future__ import annotations

import hashlib
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from ..scene.hardware import gripper_scale
from ..storage import read_json, sha256, write_json

UNIT_SCALE = {
    "radian": 1.0,
    "degree": np.pi / 180,
    "m": 1.0,
    "mm": 0.001,
    "normalized": 1.0,
    "rad/s": 1.0,
    "m/s": 1.0,
    "control": 1.0,
}
TIMESTAMP_SCALE = {"s": 1, "ms": 0.001, "us": 0.000001}


def trajectory_hash(times, controls):
    return hashlib.sha256(
        np.asarray(times, dtype="<f8").tobytes() + np.asarray(controls, dtype="<f8").tobytes()
    ).hexdigest()


def inspect_actions(config, destination):
    """Copy the recording into `destination`, normalize it and write inspection.json."""
    replay = config.replay
    source = Path(replay.path)
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    copied = destination / "source"
    copied.mkdir()
    metadata = read_json(config.metadata) if config.metadata else {}
    initial = dict(replay.initial_qpos)
    assumptions = list(config.assumptions)
    provenance = {"available": False, "classification": "unavailable", "counts": {}}

    if replay.format == "yam":
        actions, timestamps, metadata, provenance = _read_yam(
            config, source, copied, metadata, initial, assumptions
        )
    else:
        shutil.copy2(source, copied / source.name)
        path = copied / source.name
        if replay.format == "json":
            raw = read_json(path)
            actions = np.asarray(raw["actions"], dtype=float)
            timestamps = raw.get("timestamps")
        else:
            with np.load(path, allow_pickle=False) as raw:
                actions = raw["actions"].copy()
                timestamps = raw["timestamps"].copy() if "timestamps" in raw else None

    actions = np.asarray(actions, dtype=float)
    if actions.ndim != 2 or len(actions) < 2 or not np.isfinite(actions).all():
        raise ValueError("Actions must be a finite T x C array with at least two samples")
    times = _sample_times(replay, actions, timestamps, assumptions)
    controls = _channel_controls(replay, actions)
    duration = float(times[-1] + replay.last_hold_s)
    if duration > replay.max_duration_s:
        raise ValueError("Recording exceeds configured max_duration_s; check timestamp units")
    for name, q in initial.items():
        if not np.isfinite(q).all():
            raise ValueError(f"Non-finite initial joint state: {name}")

    np.savez_compressed(destination / "trajectory.npz", times=times, controls=controls)
    report = {
        "format": replay.format,
        "recording_name": source.name,
        "action_provenance": provenance,
        "sample_count": len(times),
        "duration_s": duration,
        "time_origin": "first action sample",
        "timestamp_unit": replay.timestamp_unit,
        "timing_mode": replay.timing,
        "min_interval_s": float(np.diff(times).min()),
        "max_interval_s": float(np.diff(times).max()),
        "interpolation": replay.interpolation,
        "last_hold_s": replay.last_hold_s,
        "channels": [c.model_dump() for c in replay.channels],
        "initial_state": replay.initial_state,
        "initial_qpos": initial,
        "metadata": metadata,
        "observed_gripper_qpos_scale": gripper_scale(config),
        "assumptions": assumptions,
        "source_hashes": {p.name: sha256(p) for p in copied.iterdir()},
        "trajectory_hash": trajectory_hash(times, controls),
        "coordinate_convention": "MuJoCo right-handed model world; metres, radians, seconds, wxyz quaternions",
        "gripper_dimension_caveat": "Jaw opening only constrains projected contact width given orientation, pad geometry and compliance.",
    }
    write_json(destination / "inspection.json", report)
    return report


def _read_yam(config, source, copied, metadata, initial, assumptions):
    """Read a raw YAM episode folder (per-arm npy arrays + metadata.json).

    Fills `initial` with recorded joint/finger states when requested and
    appends to `assumptions`. Returns (actions, timestamps, metadata, provenance).
    """
    replay = config.replay
    provenance = {"available": False, "classification": "unavailable", "counts": {}}
    required = ["action-left-pos.npy", "action-right-pos.npy"]
    if replay.timing == "timestamps":
        required.append("timestamp.npy")
    if replay.initial_state == "recorded":
        required += [
            f"{side}-{part}.npy"
            for side in ("left", "right")
            for part in ("joint_pos", "gripper_pos")
        ]
    if (source / "metadata.json").is_file():
        metadata = {**read_json(source / "metadata.json"), **metadata}
        required.append("metadata.json")
    if (source / "action-source.json").is_file():
        required.append("action-source.json")
    if metadata.get("episode_type") == "sim_data_collection" and replay.timing == "timestamps":
        raise ValueError(
            "Simulated YAM timestamps are wall-clock time. Configure fixed_period with the recorded simulation tick duration."
        )
    for name in required:
        shutil.copy2(source / name, copied / name)

    left = np.load(copied / required[0], allow_pickle=False)
    right = np.load(copied / required[1], allow_pickle=False)
    if left.ndim != 2 or right.shape != left.shape or left.shape[1] != 7:
        raise ValueError("Raw YAM actions must be matching T x 7 arrays")
    actions = np.concatenate([left, right], axis=1)

    if (copied / "action-source.json").is_file():
        labels = read_json(copied / "action-source.json")
        if (
            not isinstance(labels, list)
            or len(labels) != len(actions)
            or not all(isinstance(v, str) and v for v in labels)
        ):
            raise ValueError(
                "Action-source labels must be nonempty strings, one per recorded action sample"
            )
        counts = dict(Counter(labels))
        if set(counts) == {"human"}:
            classification = "human"
        elif "policy" in counts and set(counts) <= {"policy", "hold"}:
            classification = "policy_rollout"
        else:
            classification = "mixed"
        provenance = {
            "available": True,
            "classification": classification,
            "counts": counts,
            "labels_file": "source/action-source.json",
            "sample_count": len(labels),
            "basis": "Per-sample recorded source labels; provenance is not a task-success measurement.",
        }

    timestamps = (
        np.load(copied / "timestamp.npy", allow_pickle=False)
        if replay.timing == "timestamps"
        else None
    )
    if replay.initial_state == "recorded":
        scale = gripper_scale(config)
        for side in ("left", "right"):
            joints = np.load(copied / f"{side}-joint_pos.npy", allow_pickle=False)
            gripper = np.load(copied / f"{side}-gripper_pos.npy", allow_pickle=False)
            if joints.shape != (len(actions), 6) or gripper.size != len(actions):
                raise ValueError("YAM observations must match the action frame count")
            for i, q in enumerate(joints[0]):
                initial[f"{side}_joint{i + 1}"] = [float(q)]
            grip = float(gripper.reshape(-1)[0]) * scale
            initial[f"{side}_left_finger"] = [grip]
            initial[f"{side}_right_finger"] = [-grip]
        assumptions.append(
            f"YAM observed normalized opening maps to signed finger displacements using {gripper_scale(config)} m for hardware profile {config.scene.robot_profile}; this is not a measured jaw gap."
        )
    return actions, timestamps, metadata, provenance


def _sample_times(replay, actions, timestamps, assumptions):
    """Sample times in seconds from the first action."""
    if replay.timing == "fixed_period":
        assumptions.append(
            f"Explicit fixed sample period {replay.sample_period_s} s replaces recording timestamps."
        )
        return np.arange(len(actions)) * replay.sample_period_s
    if timestamps is None:
        raise ValueError("timestamps timing requires timestamps in the recording")
    times = np.asarray(timestamps, dtype=float)
    if (
        times.shape != (len(actions),)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Timestamps must be finite, strictly increasing, and match actions")
    return (times - times[0]) * TIMESTAMP_SCALE[replay.timestamp_unit]


def _channel_controls(replay, actions):
    """Actuator controls (T x channels) from the recorded columns, without clipping."""
    controls = []
    for channel in replay.channels:
        if channel.column >= actions.shape[1]:
            raise ValueError(f"Missing action column for {channel.actuator}")
        if channel.scale == 0:
            raise ValueError("A zero action scale would discard the demonstrated action")
        values = actions[:, channel.column]
        if channel.unit == "normalized" and (values.min() < 0 or values.max() > 1):
            raise ValueError(
                "Normalized gripper commands must lie in [0, 1]; clipping is forbidden"
            )
        controls.append(values * UNIT_SCALE[channel.unit] * channel.scale + channel.offset)
    return np.column_stack(controls)


def load_trajectory(directory, expected_hash):
    """Saved (times, controls); raises if they no longer match the inspected hash."""
    with np.load(Path(directory) / "trajectory.npz", allow_pickle=False) as raw:
        times, controls = raw["times"], raw["controls"]
    if trajectory_hash(times, controls) != expected_hash:
        raise ValueError("Immutable normalized trajectory was changed")
    return times, controls


def inspect_observations(path, duration, tracked):
    """Validate optional measured object poses (world frame, metres, wxyz)."""
    if not path:
        return {
            "source": "unavailable",
            "samples": [],
            "limitations": ["No measured object poses were supplied."],
        }
    raw = read_json(path)
    if (
        raw.get("source") not in {"real", "synthetic"}
        or raw.get("frame") != "world"
        or raw.get("length_unit") != "m"
    ):
        raise ValueError(
            "Pose evidence must declare source real/synthetic, frame world, and length_unit m; transform external frames explicitly first"
        )
    for sample in raw.get("samples", []):
        t = sample["time_s"]
        if not isinstance(t, (int, float)) or not np.isfinite(t) or not 0 <= t <= duration:
            raise ValueError("Measured pose time is outside the replay")
        for body, pose in sample["bodies"].items():
            if body not in tracked:
                raise ValueError(f"Measured body {body} is not in tracked_bodies")
            if not any(key in pose for key in ("position", "quaternion")):
                raise ValueError("A pose measurement needs a position or quaternion")
            for key, count in [("position", 3), ("quaternion", 4)]:
                if key in pose:
                    vector = np.asarray(pose[key], float)
                    if vector.shape != (count,) or not np.isfinite(vector).all():
                        raise ValueError(f"Invalid measured {key}")
                    if key == "quaternion" and abs(np.linalg.norm(vector) - 1) > 1e-4:
                        raise ValueError("Measured quaternion must be normalized wxyz")
            for key in ("position_tolerance_m", "angle_tolerance_rad"):
                if key in pose and (not np.isfinite(pose[key]) or pose[key] <= 0):
                    raise ValueError("Measurement tolerance must be finite and positive")
    return {**raw, "limitations": raw.get("limitations", [])}

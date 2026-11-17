# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot-side diagnostics from the recorded joint observations of a YAM episode."""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from ..scene.hardware import LEGACY_OBSERVATION_SCALE

KINEMATIC_SAMPLES = 25
OPENING_THRESHOLD = 0.7  # normalized opening crossings are added as kinematic samples


def joint_tracking(
    model, states_path, input_dir, action_times, gripper_scale=LEGACY_OBSERVATION_SCALE
):
    """Error between recorded joint observations and simulated joints at saved frame times."""
    source = Path(input_dir) / "source"
    required = [source / f"{side}-joint_pos.npy" for side in ("left", "right")]
    if not all(p.is_file() for p in required):
        return {"available": False, "reason": "No recorded joint observations supplied."}
    with np.load(states_path, allow_pickle=False) as raw:
        time = raw["times"]
        qpos = raw["qpos"]
    valid = time <= action_times[-1]
    time, qpos = time[valid], qpos[valid]
    report = {
        "available": True,
        "sample_count": len(time),
        "sampling": "saved simulation video-state times",
        "method": "Linearly interpolate measured joint observations to saved simulation timestamps. No command modifications or fitted time offset.",
        "limitations": [
            "Unmeasured sensor/controller latency remains; these are observation tracking errors, not object pose errors."
        ],
        "joints": {},
        "grippers": {},
    }
    for side, path in zip(("left", "right"), required, strict=True):
        observed = np.load(path, allow_pickle=False)
        if observed.shape != (len(action_times), 6):
            raise ValueError("Observed joint arrays do not match action sample count")
        for j in range(6):
            name = f"{side}_joint{j + 1}"
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if joint_id < 0:
                continue
            expected = np.interp(time, action_times, observed[:, j])
            error = qpos[:, model.jnt_qposadr[joint_id]] - expected
            report["joints"][name] = {
                "rmse_rad": float(np.sqrt(np.mean(error**2))),
                "max_abs_error_rad": float(np.abs(error).max()),
            }
        gripper_path = source / f"{side}-gripper_pos.npy"
        if gripper_path.is_file():
            observed = np.load(gripper_path, allow_pickle=False).reshape(-1)
            if len(observed) != len(action_times):
                raise ValueError("Gripper observation count mismatch")
            addresses = [
                model.joint(f"{side}_{finger}_finger").qposadr[0] for finger in ("left", "right")
            ]
            simulated = np.abs(qpos[:, addresses]).mean(axis=1) / gripper_scale
            error = simulated - np.interp(time, action_times, observed)
            report["grippers"][side] = {
                "rmse_normalized_opening": float(np.sqrt(np.mean(error**2))),
                "mapping": f"Mean absolute finger qpos / {gripper_scale}; not a physical jaw-gap measurement.",
            }
    return report


def recorded_kinematics(model, input_dir, action_times, gripper_scale=LEGACY_OBSERVATION_SCALE):
    """Gripper-site poses from recorded joints (forward kinematics); never object ground truth."""
    source = Path(input_dir) / "source"
    if not all((source / f"{side}-joint_pos.npy").exists() for side in ("left", "right")):
        return {
            "available": False,
            "reason": "No raw YAM observations available for diagnostic forward kinematics.",
        }
    arrays = {
        side: np.load(source / f"{side}-joint_pos.npy", allow_pickle=False)
        for side in ("left", "right")
    }
    grips = {
        side: np.load(source / f"{side}-gripper_pos.npy", allow_pickle=False).reshape(-1)
        for side in ("left", "right")
    }
    indices = set(
        np.linspace(0, len(action_times) - 1, KINEMATIC_SAMPLES).round().astype(int).tolist()
    )
    for opening in grips.values():
        crossings = (opening[1:] < OPENING_THRESHOLD) != (opening[:-1] < OPENING_THRESHOLD)
        indices.update((np.where(crossings)[0] + 1).tolist())
    sites = [
        name
        for name in ("left_grasp_site", "right_grasp_site")
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) >= 0
    ]
    result = {
        "available": True,
        "basis": "Recorded joint observations mapped through the current robot model; site poses are estimates, not measured object poses.",
        "selection": "25 uniform samples plus crossings of normalized opening 0.7; crossings are not proof of contact.",
        "samples": [],
    }
    data = mujoco.MjData(model)
    for index in sorted(indices):
        for side in ("left", "right"):
            for j in range(6):
                data.qpos[model.joint(f"{side}_joint{j + 1}").qposadr[0]] = arrays[side][index, j]
            for finger, sign in (("left", 1), ("right", -1)):
                address = model.joint(f"{side}_{finger}_finger").qposadr[0]
                data.qpos[address] = sign * grips[side][index] * gripper_scale
        mujoco.mj_forward(model, data)
        result["samples"].append(
            {
                "time_s": float(action_times[index]),
                "sample_index": index,
                "observed_normalized_opening": {side: float(grips[side][index]) for side in grips},
                "sites": {
                    name: {
                        "position": data.site(name).xpos.tolist(),
                        "rotation_matrix": data.site(name).xmat.reshape(3, 3).tolist(),
                    }
                    for name in sites
                },
            }
        )
    return result

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Helpers shared by the per-task twin builders."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import numpy as np

from ..storage import relative_path, sha256

TWIN_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = TWIN_ROOT / "runs"
CAMERA_VIEWS = ("top", "bottom", "left", "right")


def parameter(name, element, target, attribute, initial, lower, upper, units, evidence):
    """A scene parameter entry for a task configuration (see config.Parameter)."""
    return dict(
        name=name,
        element=element,
        target=target,
        attribute=attribute,
        initial=initial,
        lower=lower,
        upper=upper,
        units=units,
        evidence=evidence,
    )


def astra_agent():
    """Agent settings used by the paper configurations for the optional refinement mode.

    Local-replay twins never call the agent; the settings document what an
    `api_refinement` run of the same configuration would use. Prices are the
    published rates on the date given.
    """
    return {
        "model": "gpt-6-astra",
        "reasoning_effort": "max",
        "api_key_env": "TWIN_API_KEY",
        "max_output_tokens": 64000,
        "max_output_tokens_limit": 128000,
        "timeout_s": 3600,
        "retries": 1,
        "pricing": {
            "model": "gpt-6-astra",
            "input_per_million": 10.0,
            "cached_input_per_million": 1.0,
            "cache_write_per_million": 12.5,
            "output_per_million": 50.0,
            "long_context_threshold": 272000,
            "long_input_multiplier": 2.0,
            "long_output_multiplier": 1.5,
            "as_of": "2026-09-17",
            "source": "https://developers.openai.com/api/docs/models/gpt-6-astra",
        },
    }


def recording_video(episode, camera):
    """Path of one camera stream inside a raw YAM episode folder."""
    return Path(episode) / f"{camera}_camera-images-rgb.mp4"


def check_timestamps(times):
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError("Expected finite, increasing episode timestamps")


def check_same_hardware(template_metadata, metadata, episode):
    """A new recording may reuse an accepted workstation only on identical hardware.

    Arm/gripper type, i2rt revision, arm controller settings, gripper controller
    and all camera intrinsics must match. Per-session gripper motor endpoints
    may differ; they are returned as {side: {"before", "after"}}.
    """
    for field in ("arm_type", "gripper_type", "i2rt_revision"):
        if template_metadata[field] != metadata[field]:
            raise ValueError(f"Hardware differs from the template: {field}")
    endpoints = {}
    for side in ("left", "right"):
        before = copy.deepcopy(template_metadata["robot_info"][side])
        after = copy.deepcopy(metadata["robot_info"][side])
        endpoints[side] = {
            "before": before.pop("gripper_limits"),
            "after": after.pop("gripper_limits"),
        }
        if before != after:
            raise ValueError(f"Controller metadata differs from the template: {side}")
    if template_metadata["config"]["gripper"] != metadata["config"]["gripper"]:
        raise ValueError("Gripper controller differs from the template")
    for view in CAMERA_VIEWS:
        name = view + "_camera"
        if (
            template_metadata["camera_info"][name]["intrinsic_data"]
            != metadata["camera_info"][name]["intrinsic_data"]
        ):
            raise ValueError(f"Camera intrinsics differ from the template: {view}")
        if not recording_video(episode, view).is_file():
            raise FileNotFoundError(f"Missing {view} reference video")
    return endpoints


def check_separate(template, output):
    template, output = template.resolve(), output.resolve()
    # A fresh build can stage its own station separately from the final assets.
    if template.is_relative_to(output / "build/work"):
        return
    if output == template or template in output.parents or output in template.parents:
        raise ValueError("The new task folder must be separate from its template")


def point_inputs_at_recording(config, episode, output, times):
    """Point a raw template config at a new recording; paths are relative to `output`."""
    config["replay"]["path"] = relative_path(episode, output)
    config["replay"]["last_hold_s"] = float(np.median(np.diff(times)))
    config["video"]["path"] = relative_path(recording_video(episode, "top"), output)
    for view, settings in config["views"].items():
        settings["video"]["path"] = relative_path(recording_video(episode, view), output)


def copy_template_files(template, output):
    """Copy the template's assets and calibration; return their hashes in `output`."""
    for folder in ("assets", "calibration"):
        shutil.copytree(template / folder, output / folder, dirs_exist_ok=True)
    return {
        str(p.relative_to(output)): sha256(p)
        for folder in ("assets", "calibration")
        for p in (output / folder).rglob("*")
        if p.is_file()
    }

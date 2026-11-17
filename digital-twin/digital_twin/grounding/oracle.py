# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A diagnostic replay driven by the recorded observed joints instead of the commands.

    python -m digital_twin.autobuild oracle-replay --twin tasks/<task>/<episode>

The twin's rule is that recorded actions are replayed unmodified, so the real
arm's command-tracking error (compliance, sag, backlash) stays in the twin. An
oracle replay drives the servos with the joints the real robot actually
reached. If the objects then follow the video, the remaining gap is the arm,
not the objects or contacts. The run is marked diagnostic: it replays a derived
recording, so it can never be reported as the twin's run.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from ..autobuild.headless import run_headless, stderr_progress
from ..autobuild.twin import Twin, relative_to_root
from ..storage import now, read_json, write_json
from .hooks import score_run

SUFFIX = "__oracle_observed"


def oracle_recording(recording, destination):
    """A copy of `recording` whose actions are the observed joints and gripper openings."""
    recording, destination = Path(recording).resolve(), Path(destination)
    if destination.exists():
        for child in destination.iterdir():
            child.unlink()
    destination.mkdir(parents=True, exist_ok=True)
    clipped = {}
    for name in sorted(p.name for p in recording.iterdir() if p.is_file()):
        if name in ("action-left-pos.npy", "action-right-pos.npy"):
            continue
        os.symlink(recording / name, destination / name)
    for side in ("left", "right"):
        joints = np.load(recording / f"{side}-joint_pos.npy", allow_pickle=False)
        gripper = np.load(recording / f"{side}-gripper_pos.npy", allow_pickle=False).reshape(-1, 1)
        commands = np.load(recording / f"action-{side}-pos.npy", allow_pickle=False)
        if joints.shape != (len(commands), 6) or gripper.shape != (len(commands), 1):
            raise ValueError(
                f"{recording}: observations do not match the action count for the {side} arm"
            )
        opening = np.clip(gripper, 0.0, 1.0)
        clipped[side] = int((opening != gripper).sum())
        actions = np.column_stack([joints, opening]).astype(float)
        np.save(destination / f"action-{side}-pos.npy", actions)
    write_json(
        destination / "ORACLE.json",
        {
            "source": str(recording),
            "created_at": now(),
            "note": "Diagnostic recording: the commanded actions were replaced by the observed joint "
            "positions and gripper openings. Not evidence for a twin.",
            "gripper_samples_clipped_to_unit_range": clipped,
        },
    )
    return destination, clipped


def oracle_config(twin, recording_copy, workdir):
    """The twin's config pointing at the oracle recording, written next to it."""
    raw = read_json(twin.config)
    folder = twin.folder

    def rebase(value):
        return (
            os.path.relpath((folder / value).resolve(), workdir)
            if value and not os.path.isabs(value)
            else value
        )

    raw["scene"]["model"] = rebase(raw["scene"]["model"])
    raw["replay"]["path"] = os.path.relpath(recording_copy.resolve(), workdir)
    for key in ("metadata", "observations"):
        if raw.get(key):
            raw[key] = rebase(raw[key])
    if raw.get("video"):
        raw["video"]["path"] = rebase(raw["video"]["path"])
    for view in (raw.get("views") or {}).values():
        view["video"]["path"] = rebase(view["video"]["path"])
    for surface in (raw.get("scene", {}).get("surfaces") or {}).values():
        for texture in surface.get("textures", []):
            if texture.get("file"):
                texture["file"] = rebase(texture["file"])
    for obj in raw.get("scene", {}).get("objects", []):
        for key in ("visual_mesh", "visual_texture"):
            if obj.get(key):
                obj[key] = rebase(obj[key])
    raw["output_dir"] = rebase(raw.get("output_dir", "runs"))
    raw["task"] = raw["task"] + " (ORACLE: observed joints, diagnostic)"
    raw.setdefault("assumptions", []).append(
        "ORACLE DIAGNOSTIC: the servos follow the recorded observed joints instead of the commands; "
        "this run measures how much of the sim-real gap the arm's command tracking explains."
    )
    path = workdir / "config.json"
    write_json(path, raw)
    return path


def oracle_replay(twin_folder, progress=None, score=True):
    twin = Twin(Path(twin_folder))
    recording = twin.recording()
    if recording is None or not recording.is_dir():
        raise FileNotFoundError(f"{relative_to_root(twin.folder)} has no readable recording")
    workdir = twin.work_dir / "oracle"
    workdir.mkdir(parents=True, exist_ok=True)
    copy, clipped = oracle_recording(recording, workdir / f"{recording.name}{SUFFIX}")
    config = oracle_config(twin, copy, workdir)
    result = run_headless(config, progress=progress or stderr_progress)
    run = Path(result["run_directory"])
    write_json(
        run / "DIAGNOSTIC.json",
        {
            "kind": "oracle_observed_joints",
            "twin": relative_to_root(twin.folder),
            "source_recording": relative_to_root(recording),
            "created_at": now(),
            "note": "Replays observed joints, not the recorded commands. Never cite this run as the twin's replay.",
        },
    )
    summary = {
        "run_directory": relative_to_root(run),
        "completed": result["completed"],
        "status": result["status"],
        "error": result.get("error"),
        "gripper_samples_clipped": clipped,
        "diagnostic": True,
    }
    twin.append_history(
        {"kind": "oracle", "status": result["status"], "run_directory": summary["run_directory"]}
    )
    if result["completed"] and score:
        card = score_run(
            run,
            twin.folder,
            kind="oracle",
            label=f"oracle (observed joints): {run.name}",
            progress=progress,
        )
        summary["primary"] = card.get("primary")
        summary["scorecard"] = relative_to_root(
            twin.build_dir / "alignment" / run.name / "scorecard.json"
        )
    return summary

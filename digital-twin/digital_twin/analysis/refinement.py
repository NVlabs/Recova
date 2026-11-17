# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Row diagnostics and feedback bookkeeping for refinement rounds."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

# Files copied from a selected trial replay into its round folder. API
# requests, responses and history files of the round itself are kept.
PROMOTED_REPLAY_FILES = {
    "assets", "frames", "views", "model.xml", "model.mjb", "hardware.json", "joint_limits.json",
    "surface_appearance.json", "parameters.json", "simulation_config.json", "observations.json",
    "replay_config.json", "trajectory.npz", "states.npz", "replay.mp4", "replay_result.json",
    "joint_tracking.json", "grasp_diagnostics.json", "grasp_trace.json", "video_comparison.json",
    "additional_views.json", "evaluation.json",
}  # fmt: skip


def _row_metrics(poses, names, axis, normal):
    xy = np.array([poses[n]["position"][:2] for n in names])
    centered = xy - xy.mean(axis=0)
    _, _, v = np.linalg.svd(centered, full_matrices=False)
    residual = centered @ v[-1]
    return {
        "bodies": names,
        "positions_xy_m": xy.tolist(),
        "best_fit_line_rms_m": float(np.sqrt(np.mean(residual**2))),
        "cross_row_spread_m": float(np.ptp(xy @ normal)),
        "along_row_centers_m": (xy @ axis).tolist(),
    }


def row_diagnostics(result, spec):
    """Straightness of a configured row of bodies at the start and end of a replay."""
    if not spec:
        return {"available": False}
    axis = np.asarray(spec.direction_xy, dtype=float)
    axis /= np.linalg.norm(axis)
    normal = np.array([-axis[1], axis[0]])
    start, end = result["samples"][0]["bodies"], result["final_state"]
    contacts = [
        p
        for p in result.get("gripper_contacts", {}).get("pairs", [])
        if p["object"] in spec.initial_members
    ]
    return {
        "available": True,
        "source": "simulation; qualitative row constraint from review, not measured real pose errors",
        "evidence": spec.evidence,
        "initial_row": _row_metrics(start, spec.initial_members, axis, normal),
        "final_row": _row_metrics(end, spec.bodies, axis, normal),
        "existing_tile_displacement_m": {
            n: float(np.linalg.norm(np.array(end[n]["position"]) - start[n]["position"]))
            for n in spec.initial_members
        },
        "finger_contacts_with_existing_tiles": contacts,
        "limitations": [
            "Line metrics alone do not prove initial-pose correctness or a real-world match.",
            "Contact absence is not a measured positive clearance; camera and object dimensions remain uncertain.",
        ],
    }


def feedback_report(plan, assessment, changes):
    """Per-request feedback outcome; nothing counts as addressed without a scene change."""
    results = []
    remaining = list(assessment.feedback_results)
    for item in plan.feedback_plan:
        match = next((r for r in remaining if r.request == item.request), None)
        if match:
            remaining.remove(match)
            row = match.model_dump()
        else:
            row = {
                "request": item.request,
                "status": "unresolved",
                "evidence": "Assessment did not resolve this planned feedback item.",
                "remaining": item.limitation or item.approach,
            }
        if not changes and row["status"] in {"addressed", "partial"}:
            row.update(
                status="unresolved",
                evidence=row["evidence"] + " No simulation edits were selected in this round.",
            )
        results.append(row)
    for item in remaining:
        row = item.model_dump()
        if not changes and row["status"] in {"addressed", "partial"}:
            row["status"] = "unresolved"
        results.append(row)
    return {
        "scene_changed": bool(changes),
        "outcome": "changes_applied" if changes else "no_scene_changes",
        "items": results,
        "all_addressed": bool(results) and all(r["status"] == "addressed" for r in results),
        "note": "Addressed is a qualitative agent assessment; it does not certify measured real-world agreement.",
    }


def promote_replay(source, destination):
    """Copy a selected trial replay into its round folder."""
    for path in Path(source).iterdir():
        if path.name not in PROMOTED_REPLAY_FILES:
            continue
        target = Path(destination) / path.name
        if path.is_dir():
            shutil.copytree(path, target, dirs_exist_ok=True)
        else:
            shutil.copy2(path, target)

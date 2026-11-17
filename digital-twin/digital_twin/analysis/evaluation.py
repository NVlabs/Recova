# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a replay with measured poses and reference video frames.

Pose agreement is only claimed against supplied measurements with declared
tolerances. Video comparisons are side-by-side images for qualitative review.
"""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

SAME_TIME_TOLERANCE_S = 1e-7
PANEL_HEADER_PX = 30


def evaluate(result, observations, tracked):
    """Pose errors at measured times and the resulting real-world milestone."""
    comparisons, final_coverage = [], set()
    duration = result["duration_s"]
    for expected in observations["samples"]:
        actual = min(result["samples"], key=lambda item: abs(item["time_s"] - expected["time_s"]))
        if abs(actual["time_s"] - expected["time_s"]) > SAME_TIME_TOLERANCE_S:
            raise ValueError("No replay state at the measured timestamp")
        for name, target in expected["bodies"].items():
            pose = actual["bodies"][name]
            row = {"body": name, "time_s": expected["time_s"], "source": observations["source"]}
            passed = []
            if "position" in target:
                error = np.linalg.norm(np.asarray(pose["position"]) - target["position"])
                row["position_error_m"] = float(error)
                row["position_tolerance_m"] = target.get("position_tolerance_m")
                if row["position_tolerance_m"] is not None:
                    passed.append(row["position_error_m"] <= row["position_tolerance_m"])
            if "quaternion" in target:
                dot = abs(float(np.dot(pose["quaternion"], target["quaternion"])))
                row["angle_error_rad"] = float(2 * np.arccos(np.clip(dot, 0, 1)))
                row["angle_tolerance_rad"] = target.get("angle_tolerance_rad")
                if row["angle_tolerance_rad"] is not None:
                    passed.append(row["angle_error_rad"] <= row["angle_tolerance_rad"])
            row["within_declared_tolerances"] = all(passed) if passed else None
            if abs(expected["time_s"] - duration) < SAME_TIME_TOLERANCE_S:
                row["final"] = True
                if all(
                    key in row and row[key] is not None
                    for key in ("position_tolerance_m", "angle_tolerance_rad")
                ):
                    final_coverage.add(name)
            comparisons.append(row)

    final = [c for c in comparisons if c.get("final")]
    covered = set(tracked) <= final_coverage
    match = covered and all(c["within_declared_tolerances"] is True for c in final)
    if observations["source"] != "real":
        milestone = "unvalidated"
        reason = "No real-world pose measurements were supplied; synthetic reference agreement is not real-world validation."
    elif not covered:
        milestone = "partially_measured"
        reason = "Final position and orientation with tolerances are not available for every tracked body."
    else:
        milestone = "met_for_measured_objects" if match else "not_met"
        reason = "Compared final positions and orientations of every tracked body against declared tolerances."
    return {
        "real_world_milestone": milestone,
        "reason": reason,
        "comparisons": comparisons,
        "reference_source": observations["source"],
        "reference_match": match if covered else None,
        "complete_final_pose_coverage": covered,
        "final_state": result["final_state"],
        "limitations": observations.get("limitations", [])
        + [
            "Unmeasured scene details, material properties and forces are not validated by pose agreement.",
            "Visual judgments are qualitative; image similarity is not a calibrated pose measurement.",
        ],
        "physics": {
            "gravity_m_per_s2": result.get("gravity_m_per_s2"),
            "integrator": result.get("integrator"),
            "contact_cone": result.get("contact_cone"),
            "max_contact_penetration_m": result["max_contact_penetration_m"],
            "warnings": result["warnings"],
        },
    }


def _reference_time(video, t, duration, count, fps, action_times):
    """Reference-video time for simulation time `t`; returns (time, aligned)."""
    if video.timing == "action_samples":
        if action_times is None or len(action_times) != count:
            raise ValueError("Video/action sample alignment requires one video frame per action")
        return int(np.argmin(np.abs(action_times - t))) / fps, True
    if video.time_offset_s is not None:
        return video.time_offset_s + t * video.time_scale, True
    # No alignment information: compare by normalized progress.
    return (t / max(duration, 1e-9)) * ((count - 1) / fps), False


def _comparison_panel(real, sim, label, frame_time, sim_time):
    real = real.copy()
    real.thumbnail(sim.size)
    panel = Image.new("RGB", (sim.width * 2, sim.height + PANEL_HEADER_PX), "#101827")
    panel.paste(real, (0, PANEL_HEADER_PX))
    panel.paste(sim, (sim.width, PANEL_HEADER_PX))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 8), f"{label} reference | {frame_time:.3f}s", fill="white")
    draw.text((sim.width + 8, 8), f"Simulation | {sim_time:.3f}s", fill="white")
    return panel


def prepare_video_evidence(video, keyframes, duration, output, action_times=None):
    """Save reference frames and side-by-side panels for each simulation keyframe."""
    output = Path(output)
    if video is None:
        return {"available": False, "pairs": [], "reason": "No reference video supplied."}
    reader = imageio.get_reader(video.path)
    try:
        fps = float(reader.get_meta_data()["fps"])
        count = reader.count_frames()
        if count < 1:
            raise ValueError("Reference video is empty")
        pairs = []
        for index, item in enumerate(keyframes):
            t = item["time_s"]
            video_t, aligned = _reference_time(video, t, duration, count, fps, action_times)
            if video_t < -1 / fps or video_t > count / fps:
                pairs.append(
                    {
                        "time_s": t,
                        "available": False,
                        "reason": "Reference video does not cover this moment.",
                    }
                )
                continue
            frame_index = int(np.clip(round(video_t * fps), 0, count - 1))
            frame = reader.get_data(frame_index)
            name = f"frames/reference_{index:03d}.png"
            Image.fromarray(frame).save(output / name)
            sim = Image.open(output / item["image"]).convert("RGB")
            real = Image.fromarray(frame).convert("RGB")
            comparison = f"frames/comparison_{index:03d}.png"
            _comparison_panel(real, sim, video.source.upper(), frame_index / fps, t).save(
                output / comparison
            )
            pairs.append(
                {
                    "time_s": t,
                    "available": True,
                    "reference_time_s": frame_index / fps,
                    "reference": name,
                    "simulation": item["image"],
                    "comparison": comparison,
                    "alignment": "configured time mapping"
                    if aligned
                    else "normalized progress; timing uncertain",
                }
            )
        return {
            "available": True,
            "source": video.source,
            "fps": fps,
            "frame_count": count,
            "duration_s": count / fps,
            "alignment_evidence": video.alignment_evidence,
            "time_offset_s": video.time_offset_s,
            "time_scale": video.time_scale,
            "timing": video.timing,
            "pairs": pairs,
        }
    finally:
        reader.close()

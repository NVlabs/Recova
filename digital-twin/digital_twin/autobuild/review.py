# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A compact review digest of one run: what happened, where the evidence is.

The monitor shows the same artifacts interactively. The digest condenses the
JSON reports of a round into one page so an agent (or a person at a terminal)
can see the outcome and the paths of the comparison images to open next.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..storage import read_json

TIME_MATCH_S = 0.05


def _optional(path):
    return read_json(path) if Path(path).is_file() else None


def _pairs_by_time(report):
    return [
        (float(pair["time_s"]), pair["comparison"])
        for pair in (report or {}).get("pairs", [])
        if pair.get("available")
    ]


def _keyframes(round_dir, evaluation):
    """One row per keyframe time: the main comparison image and every view's."""
    main = _pairs_by_time(evaluation.get("video_comparison"))
    views = {
        name: _pairs_by_time(report)
        for name, report in (evaluation.get("additional_views") or {}).items()
    }
    times = []
    for t in sorted({t for t, _ in main} | {t for pairs in views.values() for t, _ in pairs}):
        if not times or t - times[-1] > TIME_MATCH_S:
            times.append(t)
    rows = []
    for t in times:
        row = {"time_s": round(t, 3), "images": {}}
        for t_main, path in main:
            if abs(t_main - t) <= TIME_MATCH_S:
                row["images"]["main"] = str(round_dir / path)
        for name, pairs in views.items():
            for t_view, path in pairs:
                if abs(t_view - t) <= TIME_MATCH_S:
                    row["images"][name] = str(round_dir / path)
        rows.append(row)
    return rows


def digest(run_dir, round_number=None):
    """Collect the review facts of one round of `run_dir` into a dictionary."""
    run_dir = Path(run_dir).resolve()
    state = read_json(run_dir / "state.json")
    rounds = state.get("rounds", [])
    if round_number is None:
        completed = [r for r in rounds if r["status"] == "completed"]
        entry = (completed or rounds or [None])[-1]
    else:
        entry = next((r for r in rounds if r["number"] == round_number), None)
    result = {
        "run": {
            "directory": str(run_dir),
            "id": state.get("id"),
            "task": state.get("task"),
            "status": state.get("status"),
            "phase": state.get("phase"),
            "error": state.get("error"),
            "rounds": [
                {"number": r["number"], "status": r["status"], "outcome": r.get("outcome")}
                for r in rounds
            ],
        },
        "round": None,
    }
    if entry is None:
        return result
    round_dir = run_dir / entry["directory"]
    evaluation = _optional(round_dir / "evaluation.json") or {}
    replay = _optional(round_dir / "replay_result.json") or {}
    grasp = (
        _optional(round_dir / "grasp_diagnostics.json") or evaluation.get("grasp_diagnostics") or {}
    )
    tracking = (
        evaluation.get("joint_tracking") or _optional(round_dir / "joint_tracking.json") or {}
    )
    error = _optional(round_dir / "error.json")
    physics = evaluation.get("physics") or {}
    deepest = replay.get("deepest_contact") or {}
    samples = replay.get("samples") or []
    bodies = {}
    if samples:
        first, last = samples[0]["bodies"], samples[-1]["bodies"]
        for name, pose in first.items():
            start = np.asarray(pose["position"])
            end = np.asarray(last[name]["position"])
            bodies[name] = {
                "initial_position": start.round(4).tolist(),
                "final_position": end.round(4).tolist(),
                "displacement_m": round(float(np.linalg.norm(end - start)), 4),
                "height_change_m": round(float(end[2] - start[2]), 4),
            }
    joints = {}
    for name, row in (tracking.get("joints") or {}).items():
        joints[name] = {
            "rmse_deg": round(float(np.degrees(row["rmse_rad"])), 2),
            "max_abs_error_deg": round(float(np.degrees(row["max_abs_error_rad"])), 2),
        }
    grippers = {
        side: round(float(row["rmse_normalized_opening"]), 3)
        for side, row in (tracking.get("grippers") or {}).items()
    }
    objects = {}
    for name, row in (grasp.get("objects") or {}).items():
        objects[name] = {
            key: (round(float(row[key]), 4) if row.get(key) is not None else None)
            for key in (
                "initial_height_m",
                "max_height_m",
                "peak_lift_m",
                "final_height_m",
                "peak_normal_force_sum_N",
                "first_contact_s",
                "last_contact_s",
            )
        }
    contacts = [
        {
            "finger": pair["finger_body"],
            "object": pair["object"],
            "first_s": round(float(pair["first_time_s"]), 3),
            "last_s": round(float(pair["last_time_s"]), 3),
            "duration_s": round(float(pair["contact_duration_s"]), 3),
            "max_normal_force_N": round(float(pair["max_normal_force_N"]), 3),
        }
        for pair in (replay.get("gripper_contacts") or {}).get("pairs", [])
    ]
    summary_md = round_dir / "summary.md"
    result["round"] = {
        "number": entry["number"],
        "directory": str(round_dir),
        "status": entry["status"],
        "summary": entry.get("summary"),
        "outcome": entry.get("outcome"),
        "error": (error or {}).get("error") or entry.get("error"),
        "replay": {
            "duration_s": replay.get("duration_s"),
            "steps": replay.get("steps"),
            "max_contact_penetration_mm": (
                round(1000 * replay["max_contact_penetration_m"], 3)
                if "max_contact_penetration_m" in replay
                else None
            ),
            "deepest_contact": deepest,
            "warnings": physics.get("warnings", replay.get("warnings")),
            "peak_generalized_speed": replay.get("peak_generalized_speed"),
            "video": str(round_dir / "replay.mp4")
            if (round_dir / "replay.mp4").is_file()
            else None,
        },
        "milestone": evaluation.get("real_world_milestone"),
        "milestone_reason": evaluation.get("reason"),
        "joint_tracking": {"joints": joints, "grippers_rmse_opening": grippers},
        "grasp": objects,
        "finger_contacts": contacts,
        "tracked_bodies": bodies,
        "keyframes": _keyframes(round_dir, evaluation),
        "summary_md": summary_md.read_text() if summary_md.is_file() else None,
        "limitations": evaluation.get("limitations", []),
    }
    return result


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return str(value)


def render_markdown(info):
    """Human-readable digest (also the agent's view of a finished replay)."""
    run = info["run"]
    lines = [
        f"# Run {run['id']} — {run['task']}",
        f"- directory: {run['directory']}",
        f"- status: {run['status']} (phase {run['phase']})"
        + (f" — error: {run['error']}" if run["error"] else ""),
        "- rounds: " + ", ".join(f"{r['number']}:{r['status']}" for r in run["rounds"]),
    ]
    rnd = info.get("round")
    if not rnd:
        lines.append("\nNo round available yet.")
        return "\n".join(lines) + "\n"
    replay = rnd["replay"]
    lines += [
        "",
        f"## Round {rnd['number']} — {rnd['status']}"
        + (f": {rnd['summary']}" if rnd["summary"] else ""),
        f"- directory: {rnd['directory']}",
    ]
    if rnd["error"]:
        lines.append(f"- ERROR: {rnd['error']}")
    lines += [
        f"- replay: {_fmt(replay['duration_s'], 3)} s, {_fmt(replay['steps'])} physics steps, "
        f"peak generalized speed {_fmt(replay['peak_generalized_speed'], 2)}",
        f"- max contact penetration: {_fmt(replay['max_contact_penetration_mm'], 3)} mm"
        + (
            f" (deepest: {' / '.join(replay['deepest_contact'].get('geoms', []))} at {_fmt(replay['deepest_contact'].get('time_s'), 2)} s)"
            if replay["deepest_contact"]
            else ""
        ),
        f"- MuJoCo warnings: {replay['warnings'] or 'none'}",
        f"- milestone: {rnd['milestone']} — {rnd['milestone_reason']}",
    ]
    if replay["video"]:
        lines.append(f"- replay video: {replay['video']}")
    if rnd["tracked_bodies"]:
        lines += ["", "### Tracked bodies (world frame, m)"]
        for name, row in rnd["tracked_bodies"].items():
            lines.append(
                f"- {name}: start {row['initial_position']} → end {row['final_position']} "
                f"(moved {row['displacement_m']} m, Δz {row['height_change_m']} m)"
            )
    if rnd["grasp"]:
        lines += ["", "### Finger contact per object (simulation)"]
        for name, row in rnd["grasp"].items():
            lines.append(
                f"- {name}: first/last finger contact {_fmt(row['first_contact_s'], 2)}/{_fmt(row['last_contact_s'], 2)} s, "
                f"peak lift {_fmt(row['peak_lift_m'], 4)} m, peak normal force {_fmt(row['peak_normal_force_sum_N'], 2)} N, "
                f"height {_fmt(row['initial_height_m'])} → {_fmt(row['final_height_m'])} m"
            )
    if rnd["finger_contacts"]:
        lines += ["", "### Finger/object contact intervals"]
        for row in rnd["finger_contacts"]:
            lines.append(
                f"- {row['finger']} ↔ {row['object']}: {row['first_s']}–{row['last_s']} s "
                f"(in contact {row['duration_s']} s, max {row['max_normal_force_N']} N)"
            )
    tracking = rnd["joint_tracking"]
    if tracking["joints"]:
        worst = sorted(tracking["joints"].items(), key=lambda kv: -kv[1]["rmse_deg"])[:4]
        lines += [
            "",
            "### Joint tracking (simulated vs recorded joints)",
            "- worst RMSE: "
            + ", ".join(f"{n} {r['rmse_deg']}° (max {r['max_abs_error_deg']}°)" for n, r in worst),
            "- gripper opening RMSE: "
            + ", ".join(f"{s} {v}" for s, v in tracking["grippers_rmse_opening"].items()),
        ]
    if rnd["keyframes"]:
        lines += ["", "### Keyframe comparisons (reference | simulation)"]
        for row in rnd["keyframes"]:
            images = ", ".join(f"{name}: {path}" for name, path in row["images"].items())
            lines.append(f"- t={row['time_s']:.2f} s → {images}")
    if rnd["limitations"]:
        lines += ["", "### Limits", *["- " + s for s in rnd["limitations"]]]
    return "\n".join(lines) + "\n"

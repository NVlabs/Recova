# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish the shared Cycles gallery from saved recoveries.

The older developer report remains available as build_diagnostic_report.

For every failure mode one example case is chosen (a recovered one when there
is one) and two clips are rendered from its saved states: the failed grasp,
and the recovery attempt on that same case. `collect` then gathers the numbers
and texts that `page.render` lays out.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..autobuild.twin import relative_to_root
from ..storage import now, read_json
from . import MEDIA_DIRNAME, PLAN_FILENAME, RECOVERY_DIRNAME, REPORT_DIRNAME, SCENE_DIRNAME
from .catalog import build_catalog
from .page import write_report
from .render import ClipRenderer
from .scene import load_scene
from .trials import load_task, read_trials, trial_dir

__all__ = ["build_diagnostic_report", "build_report"]

LEAD_S = 4.0  # seconds shown before the gripper closes

LIMITS = [
    "Everything here happens in simulation. The recoveries read exact object poses from the simulator; on a real robot they would need state estimation.",
    "The twin is an estimate from one recording, and some of its grasps only work in a narrow range of conditions. A failure found here says how the recorded actions behave in this twin, not how often the real robot fails.",
    "A recovery counts as successful when the object ends where the original replay puts it, within the tolerances in recovery/task.json, and nothing placed earlier was disturbed.",
    "Each layout was tried once. The counts are small-sample results, not success rates.",
]


def _load_log(path):
    with np.load(path, allow_pickle=False) as raw:
        return {key: raw[key] for key in ("times", "qpos", "demo_times")}


def _example(mode, trials):
    """The case to show for a mode: a recovered one if there is one, the smallest layout change first."""
    cases = sorted(
        mode["cases"], key=lambda c: (not c["resolved"], c["shift_mm"] or 0.0, c["trial"])
    )
    chosen = cases[0]
    record = trials[chosen["trial"]]
    return next(c for c in record["cases"] if c["id"] == chosen["id"]), record


def _render_mode(renderer, recovery, task, mode, trials, media_dir, logs):
    case, record = _example(mode, trials)
    phase = task.phases[case["phase"]]
    directory = trial_dir(recovery, record["index"])

    def log_of(name):
        key = (record["index"], name)
        if key not in logs:
            logs[key] = _load_log(directory / name)
        return logs[key]

    out = {"example_case": case["id"], "example_trial": record["index"]}
    layout = record["perturbation"]["label"]
    found = case.get("found_at_s")
    if found is not None and (directory / case["log"]).is_file():
        start = found - (phase.check_s - (phase.close_s - LEAD_S))
        name = f"{mode['slug']}_failure"
        info = renderer.clip(
            log_of(case["log"]),
            start,
            found,
            media_dir / f"{name}.mp4",
            caption=f"recorded actions, trial {record['index']}: {mode['title'].lower()}",
            poster=media_dir / f"{name}.jpg",
            poster_at=found - 0.5 * (phase.check_s - phase.open_s),
        )
        if info:
            out["failure_clip"] = f"{MEDIA_DIRNAME}/{name}.mp4"
            out["failure_poster"] = f"{MEDIA_DIRNAME}/{name}.jpg"
    out["failure_caption"] = (
        f"Trial {record['index']} ({layout}). The recorded actions are replayed unchanged; "
        f"{mode['what_happens']}."
    )
    attempts = case["attempts"]
    shown = next((a for a in reversed(attempts) if a["ok"]), attempts[-1] if attempts else None)
    if shown is not None:
        segment_log = directory / f"rollout_{shown['segment']:02d}.npz"
        if segment_log.is_file():
            name = f"{mode['slug']}_recovery"
            info = renderer.clip(
                log_of(segment_log.name),
                shown["start_s"] - 0.5,
                shown["end_s"],
                media_dir / f"{name}.mp4",
                caption=f"{'recovery' if shown['ok'] else 'attempt that did not work'}, trial {record['index']}: {shown['solution']}",
                poster=media_dir / f"{name}.jpg",
                poster_at=shown["end_s"],
            )
            if info:
                out["recovery_clip"] = f"{MEDIA_DIRNAME}/{name}.mp4"
                out["recovery_poster"] = f"{MEDIA_DIRNAME}/{name}.jpg"
        if shown["ok"]:
            out["recovery_caption"] = (
                f"The same trial, continued from the failed state with the saved solution "
                f"({shown['end_s'] - shown['start_s']:.0f} s of robot motion). The {mode['object'].replace('_', ' ')} "
                f"ends {shown['goal']['distance_mm']:.0f} mm from its place."
            )
        else:
            out["recovery_caption"] = (
                f"The saved solution was tried on this case and did not recover it: {shown['reason']}."
            )
    return out


def _detection(mode, total_layouts):
    seen = len(mode["trials"])
    text = f"What happens: {mode['what_happens']}. Seen in {seen} of {total_layouts} layouts"
    if mode.get("first_seen"):
        text += f"; the smallest change that caused it was “{mode['first_seen']}”"
    return text + "."


def collect(twin_folder, catalog, media):
    """The dictionary `page.render` needs."""
    twin_folder = Path(twin_folder)
    recovery = twin_folder / RECOVERY_DIRNAME
    task = load_task(recovery)
    scene = load_scene(recovery / SCENE_DIRNAME)
    records = [t for t in read_trials(recovery) if t.get("status") == "done"]
    plan = read_json(recovery / PLAN_FILENAME)
    trials = []
    for record in records:
        rollout = record.get("rollout")
        trials.append(
            {
                "index": record["index"],
                "perturbation": record["perturbation"],
                "open_loop": {
                    "success": record["open_loop"]["success"],
                    "phases": [
                        {
                            "label": o["label"],
                            "mode": o["mode"],
                            "secondary": o.get("secondary", False),
                        }
                        for o in record["open_loop"]["phases"]
                    ],
                },
                "recovered": {"success": bool(rollout.get("success")), "phases": rollout["phases"]}
                if rollout
                else None,
            }
        )
    modes = []
    for mode in catalog["modes"]:
        entry = {
            "id": mode["id"],
            "anchor": "mode-" + mode["slug"],
            "title": mode["title"],
            "count": mode["count"],
            "trials": mode["trials"],
            "first_seen": mode.get("first_seen") or "",
            "detection": _detection(mode, len(records)),
            "cases": [
                {
                    "trial": c["trial"],
                    "perturbation": c["perturbation"],
                    "result": "recovered"
                    if c["resolved"]
                    else "failed"
                    if c["attempts"]
                    else "not_run",
                    "reason": ""
                    if c["resolved"] or not c["last_attempt"]
                    else (c["last_attempt"]["reason"] or ""),
                }
                for c in mode["cases"]
            ],
            **media.get(mode["id"], {}),
        }
        solution = mode.get("solution")
        if solution:
            path = recovery / solution["file"]
            entry["solution"] = {
                "file": relative_to_root(path),
                "source": "the built-in recovery"
                if solution["source"] == "baseline"
                else "the solving session",
                "description": solution["description"],
                "passed": mode["recovered"],
                "total": mode["attempted"],
                "code": path.read_text() if path.is_file() else "",
            }
        else:
            tried = [c for c in mode["cases"] if c["last_attempt"]]
            entry["unsolved_reason"] = (
                f"The built-in recovery was tried and did not work ({tried[0]['last_attempt']['reason']}), and no other solution was written."
                if tried
                else "The built-in recovery does not apply (the object was already carried away from its place), and no other solution was written."
            )
        modes.append(entry)
    cases = [c for r in records for c in r["cases"]]
    settings = plan["settings"]
    levels = ", ".join(
        f"{1000 * shift:.0f} mm / {yaw:.0f}\N{DEGREE SIGN}"
        for shift, yaw in settings["group_levels"]
    )
    invalid = catalog["trials_invalid"]
    plan_note = (
        f"{len(records)} layouts were tried. The first is the original layout. In {settings['per_level'] * len(settings['group_levels'])} "
        f"the whole rack with everything on it was moved and turned on the table, {settings['per_level']} layouts at each of the levels {levels} "
        f"(largest shift / largest turn). In the others one object was nudged in its place by up to 8 mm and 15\N{DEGREE SIGN} and left to settle."
    )
    if invalid:
        plan_note += (
            f" {len(invalid)} nudged {'layout was' if len(invalid) == 1 else 'layouts were'} dropped because "
            "the object did not stay in its place."
        )
    session_path = recovery / "report.json"
    agent = None
    if session_path.is_file():
        session = read_json(session_path)
        agent = {"summary": session.get("summary", "")}
    return {
        "title": f"{twin_folder.parent.name.replace('_', ' ').title()} Recoveries",
        "headline": f"{scene.meta['task'].rstrip('.')}: failures and recoveries",
        "twin": relative_to_root(twin_folder),
        "generated_at": now()[:16].replace("T", " ") + " UTC",
        "lede": (
            "The recorded demonstration was replayed in the twin with the objects moved. "
            "Each grasp that no longer reached its goal was stored with its exact state, sorted into a failure mode, "
            "and given a recovery that runs from that state. This page shows the failures, the recoveries and how the task fares with them."
        ),
        "phases": [
            {"object": p.object, "arm": p.arm, "close_s": p.close_s, "open_s": p.open_s}
            for p in task.phases
        ],
        "trials": trials,
        "plan_note": plan_note,
        "modes": modes,
        "summary": {
            "open_loop_success": (catalog["open_loop_success"], len(records)),
            "recovered_success": (catalog["rollout_success"], len(records)),
            "modes_total": len(modes),
            "modes_solved": sum(1 for m in catalog["modes"] if m["status"] == "solved"),
            "phase_failures_total": len(cases),
            "phase_failures_recovered": sum(1 for c in cases if c["resolved"]),
        },
        "limits": LIMITS,
        "agent": agent,
    }


def build_report(twin_folder, say=print, **settings):
    """Rebuild the unified gallery from saved successes. Return its index and catalog."""
    from ..workflow import run

    result = run(twin=twin_folder, report_only=True, **settings)
    say(f"[gallery] {result.url or result.index}")
    return result.index, read_json(result.index.parent / "gallery.json")


def build_diagnostic_report(twin_folder, say=print):
    """Render the clips and write ``recovery/report/index.html``; returns its path."""
    twin_folder = Path(twin_folder)
    recovery = twin_folder / RECOVERY_DIRNAME
    catalog = build_catalog(recovery)
    task = load_task(recovery)
    scene = load_scene(recovery / SCENE_DIRNAME)
    trials = {t["index"]: t for t in read_trials(recovery)}
    out = recovery / REPORT_DIRNAME
    media_dir = out / MEDIA_DIRNAME
    media_dir.mkdir(parents=True, exist_ok=True)
    for stale in media_dir.glob("*"):
        stale.unlink()
    media, logs = {}, {}
    focus = np.mean(
        [np.asarray(p.grasp_pose[:3]) for p in task.phases]
        + [np.asarray(p.goal["pos"]) for p in task.phases],
        axis=0,
    )
    renderer = ClipRenderer(scene, focus=[focus[0], focus[1], focus[2] - 0.02])
    try:
        for number, mode in enumerate(catalog["modes"], start=1):
            say(f"[report] clips {number}/{len(catalog['modes'])}: {mode['id']}")
            media[mode["id"]] = _render_mode(
                renderer, recovery, task, mode, trials, media_dir, logs
            )
            if len(logs) > 6:
                logs.clear()
    finally:
        renderer.close()
    data = collect(twin_folder, catalog, media)
    index = write_report(data, out)
    return index, data

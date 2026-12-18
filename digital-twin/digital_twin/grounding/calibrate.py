# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure the scorecard on accepted twins and derive thresholds from them.

    python -m digital_twin.autobuild calibrate-thresholds [TWIN ...] [--replay]

An accepted twin defines what "good enough" looks like for its family. Each
twin's latest finished run (or a fresh replay with --replay) is scored against
its recording; the thresholds become the worst accepted values with a margin,
never below the defaults. The per-twin numbers are kept next to the thresholds
so the choice stays visible.
"""

from __future__ import annotations

from pathlib import Path

from ..autobuild import TASKS_DIR
from ..autobuild.headless import run_headless, stderr_progress
from ..autobuild.twin import Twin, relative_to_root
from ..storage import now, write_json
from . import DEFAULT_THRESHOLDS
from .hooks import ensure_masks
from .scorecard import THRESHOLDS_FILE, dynamic_scorecard

MARGIN = 1.25
CALIBRATED_KEYS = ("static_position_mm", "phase_displacement_mm", "end_position_mm", "ee_mm")


def _accepted_folders():
    for config in sorted(TASKS_DIR.glob("*/*/config.json")):
        twin = Twin(config.parent)
        if (twin.report() or {}).get("status") == "accepted":
            yield config.parent


def calibrate_thresholds(twins=None, replay=False, output=None, progress=None):
    progress = progress or (lambda _m: None)
    folders = [Path(t) for t in twins] if twins else _accepted_folders()
    measured = {}
    for folder in folders:
        twin = Twin(folder)
        if not twin.exists():
            measured[relative_to_root(folder)] = {"skipped": "no config.json"}
            continue
        recording = twin.recording()
        if recording is None or not recording.is_dir():
            measured[relative_to_root(folder)] = {"skipped": "recording not available"}
            continue
        run = twin.latest_run()
        if run is None and replay:
            progress(f"{relative_to_root(folder)}: replaying")
            result = run_headless(twin.config, progress=stderr_progress)
            run = Path(result["run_directory"]) if result["completed"] else None
        if run is None:
            measured[relative_to_root(folder)] = {"skipped": "no finished run (use --replay)"}
            continue
        progress(f"{relative_to_root(folder)}: grounding and scoring {run.name}")
        masks = ensure_masks(twin.config, folder, first_frame_only=False, progress=progress)
        rounds = sorted(run.glob("round_*"))
        card = dynamic_scorecard(
            rounds[-1], masks, limits=dict(DEFAULT_THRESHOLDS), progress=progress
        )
        primary = card["primary"]
        ends = [
            (o.get("end") or {}).get("position_error_mm")
            for o in (card.get("dynamic") or {}).get("objects", {}).values()
        ]
        measured[relative_to_root(folder)] = {
            "run": relative_to_root(run),
            "static_position_mm": primary.get("static_position_mm"),
            "phase_displacement_mm": primary.get("phase_displacement_mm"),
            "end_position_mm": max((e for e in ends if e is not None), default=None),
            "ee_mm": primary.get("ee_rms_mm"),
            "flags": primary.get("flags"),
        }
    if not any("run" in result for result in measured.values()):
        raise ValueError(
            "No accepted twin with a recording and a finished run. Supply a twin or use --replay."
        )
    thresholds = dict(DEFAULT_THRESHOLDS)
    for key in CALIBRATED_KEYS:
        values = [m[key] for m in measured.values() if isinstance(m.get(key), (int, float))]
        if values:
            thresholds[key] = round(max(DEFAULT_THRESHOLDS[key], MARGIN * max(values)), 2)
    record = {
        "created_at": now(),
        "margin": MARGIN,
        "measured": measured,
        "thresholds": thresholds,
        "note": "Thresholds are the worst accepted value times the margin, never below the defaults.",
    }
    output = Path(output) if output else THRESHOLDS_FILE
    write_json(output, thresholds)
    write_json(output.with_name("calibration.json"), record)
    record["file"] = str(output)
    return record

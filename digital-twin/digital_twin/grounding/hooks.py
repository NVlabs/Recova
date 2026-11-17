# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where the scorecard plugs into the build loop: after previews, after replays and
when a session finishes. Records live under `<twin>/build/alignment/`; real masks
under `<twin>/build/work/grounding/`. Every hook is best-effort: a grounding or
scoring failure is reported, never raised into the replay or the session."""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

from ..autobuild import WORK_DIRNAME
from ..autobuild.twin import relative_to_root
from ..storage import write_json
from . import GROUNDING_DIRNAME
from .curve import alignment_dir, history, plot, record, summary, update_report, write_history_json
from .ground import ground, grounding_record, mask_sets
from .masks import available_backend
from .scorecard import dynamic_scorecard, static_scorecard, thresholds


def twin_folder_of(config_path):
    return Path(config_path).resolve().parent


def masks_dir(twin_folder):
    return Path(twin_folder) / "build" / WORK_DIRNAME / GROUNDING_DIRNAME


def records_enabled(twin_folder):
    """Alignment records are kept only for twins with a build/ folder (agent-built twins)."""
    return (Path(twin_folder) / "build").is_dir()


def _say(progress, message):
    if progress:
        progress(message)


def ensure_masks(config_path, twin_folder=None, first_frame_only=False, progress=None, force=False):
    """Make sure real masks exist for the twin; returns the masks folder or None.

    Masks for the first frame are enough for a static score; a dynamic score needs
    the whole video, which is segmented on first need and then cached.
    """
    twin_folder = Path(twin_folder or twin_folder_of(config_path))
    folder = masks_dir(twin_folder)
    existing = grounding_record(folder) or {}
    complete = existing.get("views") and all(
        v.get("complete") and (first_frame_only or not v.get("first_frame_only"))
        for v in existing["views"].values()
    )
    # First-frame masks are prompted by the current layout; while only those exist and a
    # check failed, segment the first frame again (cheap) so a better layout gets better masks.
    suspect = existing.get("first_frame_only") and any(
        problems
        for v in existing.get("views", {}).values()
        for problems in (v.get("checks") or {}).values()
    )
    if complete and not force and not (first_frame_only and suspect):
        return folder
    if suspect and first_frame_only:
        force = True
    if available_backend() is None:
        _say(progress, "grounding skipped: no segmentation backend (uv sync --extra grounding)")
        return folder if mask_sets(folder) else None
    _say(
        progress,
        f"grounding the real video ({'first frame' if first_frame_only else 'all frames'})",
    )
    ground(config_path, folder, first_frame_only=first_frame_only, progress=progress, force=force)
    return folder


def _next_label(twin_folder, prefix):
    existing = [e for e in history(twin_folder) if e.get("kind") == prefix]
    return f"{prefix}_{len(existing) + 1:02d}"


def score_preview(config_path, label=None, progress=None, record_history=True, ground_first=True):
    """Static scorecard of a configuration's initial scene; recorded as one iteration."""
    config_path = Path(config_path).resolve()
    twin_folder = twin_folder_of(config_path)
    folder = (
        ensure_masks(config_path, twin_folder, first_frame_only=True, progress=progress)
        if ground_first
        else masks_dir(twin_folder)
    )
    if folder is None or not mask_sets(folder):
        return None
    label = label or _next_label(twin_folder, "preview")
    output = alignment_dir(twin_folder) / label if records_enabled(twin_folder) else None
    card = static_scorecard(config_path, folder, output=output, limits=thresholds(twin_folder))
    if output and record_history:
        record(twin_folder, "preview", card, label=label, scorecard_path=output / "scorecard.json")
    return card


def score_run(
    run_dir,
    twin_folder=None,
    label=None,
    kind="replay",
    progress=None,
    record_history=True,
    round_number=None,
):
    """Dynamic scorecard of a finished run; recorded as one iteration of the twin."""
    run_dir = Path(run_dir).resolve()
    from ..config import load_config

    config_path = run_dir / "config.json"
    if twin_folder is None:
        twin_folder = _twin_of_run(run_dir)
    twin_folder = Path(twin_folder)
    if (run_dir / "DIAGNOSTIC.json").is_file() and kind in {"replay", "confirm"}:
        kind = "oracle"  # a diagnostic run is never a replay of the twin, whatever the caller says
    rounds = sorted(run_dir.glob("round_*"))
    if round_number is not None:
        rounds = [run_dir / f"round_{round_number:03d}"]
    rounds = [r for r in rounds if (r / "replay_result.json").is_file()]
    if not rounds:
        raise FileNotFoundError(f"{relative_to_root(run_dir)} has no completed replay round")
    round_dir = rounds[-1]
    folder = (
        ensure_masks(
            twin_folder / "config.json", twin_folder, first_frame_only=False, progress=progress
        )
        if (twin_folder / "config.json").is_file()
        else masks_dir(twin_folder)
    )
    output = alignment_dir(twin_folder) / run_dir.name if records_enabled(twin_folder) else None
    card = dynamic_scorecard(
        round_dir,
        folder or masks_dir(twin_folder),
        output=output,
        limits=thresholds(twin_folder),
        progress=progress,
    )
    load_config(config_path)  # the run config must still validate (cheap sanity check)
    if output and record_history:
        record(
            twin_folder,
            kind,
            card,
            label=label or relative_to_root(run_dir),
            run_directory=relative_to_root(run_dir),
            scorecard_path=output / "scorecard.json",
        )
    return card


def _twin_of_run(run_dir):
    """The twin folder a run belongs to: the config's output_dir points at runs/, so use
    the recording name to find the task folder under tasks/ (fallback: the run's parent)."""
    from ..autobuild import TASKS_DIR
    from ..autobuild.twin import Twin, run_recording_name

    name = run_recording_name(run_dir)
    if name and TASKS_DIR.is_dir():
        candidates = [
            folder
            for folder in TASKS_DIR.glob("*/*")
            if (folder / "config.json").is_file() and Twin(folder).recording_name() == name
        ]
        with_build = [c for c in candidates if (c / "build").is_dir()]
        if with_build:
            return sorted(with_build)[-1]
        if candidates:
            return sorted(candidates)[-1]
    raise FileNotFoundError(
        f"cannot tell which twin {relative_to_root(run_dir)} belongs to; pass --twin"
    )


def finalize(twin, run_directory=None, kind="build", progress=None):
    """After a session: score the final run if needed, plot the curve, update REPORT.md.

    Returns the curve summary (or None) and never raises.
    """
    try:
        folder = Path(twin.folder)
        if not records_enabled(folder):
            return None
        if run_directory:
            from ..autobuild.twin import from_root

            run = from_root(run_directory)
            scored = {e.get("run_directory") for e in history(folder)}
            if (
                relative_to_root(run) not in scored
                and (run / "round_001" / "replay_result.json").is_file()
            ):
                score_run(run, folder, kind="replay", label=f"{kind}: final run", progress=progress)
        limits = thresholds(folder)
        if history(folder):
            plot(folder, thresholds=limits)
            write_history_json(folder)
            update_report(twin.report_markdown, folder, limits)
        facts = summary(folder)
        if facts:
            write_json(alignment_dir(folder) / "summary.json", facts)
        return facts
    except Exception as error:  # noqa: BLE001 - never break the session outcome
        print(
            f"[alignment] could not finalize the curve: {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        return None

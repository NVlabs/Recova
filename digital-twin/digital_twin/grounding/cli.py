# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command handlers of the alignment tools (dispatched from digital_twin.autobuild)."""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

from ..autobuild.twin import from_root, relative_to_root, resolve_twin
from .curve import alignment_dir, history, plot, render_markdown
from .hooks import masks_dir, records_enabled, score_preview, score_run, twin_folder_of
from .scorecard import render_markdown as render_scorecard
from .scorecard import thresholds


def _progress(message):
    print(f"[alignment] {message}", file=sys.stderr, flush=True)


def _primary_line(card):
    primary = card.get("primary") or {}

    def fmt(value, digits=1):
        return "n/a" if value is None else f"{value:.{digits}f}"

    return (
        f"static position {fmt(primary.get('static_position_mm'))} mm, "
        f"phase displacement {fmt(primary.get('phase_displacement_mm'), 0)} mm, "
        f"EE RMS {fmt(primary.get('ee_rms_mm'))} mm; flags: {len(primary.get('flags', []))}"
    )


def after_preview(config):
    """Best-effort static score after `preview` (writes nothing for twins without build/)."""
    try:
        card = score_preview(config, progress=_progress)
    except Exception as error:  # noqa: BLE001 - the preview itself succeeded
        print(f"[alignment] static score skipped: {type(error).__name__}: {error}", file=sys.stderr)
        return None
    if card is None:
        print("[alignment] static score skipped: no real masks (run `ground`)", file=sys.stderr)
        return None
    folder = twin_folder_of(config)
    where = alignment_dir(folder) if records_enabled(folder) else None
    print(
        f"[alignment] {_primary_line(card)}" + (f" -> {relative_to_root(where)}" if where else ""),
        file=sys.stderr,
    )
    return card


def after_replay(run_directory, config):
    try:
        card = score_run(run_directory, twin_folder_of(config), progress=_progress)
    except Exception as error:  # noqa: BLE001
        print(
            f"[alignment] dynamic score skipped: {type(error).__name__}: {error}", file=sys.stderr
        )
        traceback.print_exc(file=sys.stderr)
        return None
    folder = twin_folder_of(config)
    where = alignment_dir(folder) / Path(run_directory).name if records_enabled(folder) else None
    print(
        f"[alignment] {_primary_line(card)}" + (f" -> {relative_to_root(where)}" if where else ""),
        file=sys.stderr,
    )
    return card


def execute(args):
    if args.func == "ground":
        from .ground import DEFAULT_VIEWS, ground

        config = from_root(args.config)
        output = from_root(args.output) if args.output else masks_dir(twin_folder_of(config))
        record = ground(
            config,
            output,
            views=tuple(args.views) if args.views else DEFAULT_VIEWS,
            first_frame_only=args.first_frame_only,
            force=args.force,
            reference=args.reference,
            progress=_progress,
        )
        shown = {
            view: {
                k: v
                for k, v in entry.items()
                if k
                in (
                    "camera",
                    "frames_tracked",
                    "frame_count",
                    "checks",
                    "skipped",
                    "coverage",
                    "overlays",
                    "elapsed_s",
                    "reused",
                )
            }
            for view, entry in record["views"].items()
        }
        print(
            json.dumps(
                {"backend": record["backend"], "output": str(output), "views": shown}, indent=1
            )
        )
        return 0
    if args.func == "score":
        if bool(args.config) == bool(args.run):
            raise ValueError("score takes exactly one of --config (static) or --run (dynamic)")
        if args.config:
            card = score_preview(
                from_root(args.config), label=args.label, progress=_progress,
                record_history=not args.no_record,
            )  # fmt: skip
            if card is None:
                raise RuntimeError(
                    "no real masks for this twin yet; run `ground --config ...` first"
                )
        else:
            twin = from_root(args.twin) if args.twin else None
            card = score_run(
                from_root(args.run), twin, label=args.label, kind=args.kind or "replay",
                progress=_progress, record_history=not args.no_record, round_number=args.round,
            )  # fmt: skip
        print(json.dumps(card, indent=1) if args.json else render_scorecard(card))
        return 0
    if args.func == "curve":
        twin = resolve_twin(args.twin)
        entries = history(twin.folder)
        if args.json:
            print(json.dumps(entries, indent=1))
        else:
            print(render_markdown(entries, thresholds(twin.folder)))
        if entries:
            image = plot(twin.folder, thresholds=thresholds(twin.folder))
            print(f"curve: {image}")
        return 0
    if args.func == "fit-layout":
        from .fit_layout import fit_layout

        config = from_root(args.config)
        result = fit_layout(
            config,
            layout_path=from_root(args.layout) if args.layout else None,
            output=from_root(args.output) if args.output else None,
            write=args.write,
            views=tuple(args.views) if args.views else ("main",),
            objects=args.objects,
            progress=_progress,
            allow_flip=args.allow_flip,
        )
        print(json.dumps(result, indent=1))
        return 0
    if args.func == "divergence":
        from .divergence import divergence

        result = divergence(
            from_root(args.run),
            twin_folder=from_root(args.twin) if args.twin else None,
            round_number=args.round,
            threshold_mm=args.threshold_mm,
            progress=_progress,
        )
        print(json.dumps(result, indent=1))
        return 0
    if args.func == "window":
        from .window import parse_knobs, window_score

        result = window_score(
            from_root(args.round),
            start_s=args.start,
            duration_s=args.duration,
            knobs=parse_knobs(args.knobs or []),
            twin_folder=from_root(args.twin) if args.twin else None,
            output=from_root(args.output) if args.output else None,
            render=args.render,
            progress=_progress,
        )
        print(json.dumps(result, indent=1))
        return 0
    if args.func == "search":
        from .search import search_knob

        result = search_knob(
            from_root(args.round),
            knob=args.knob,
            bounds=tuple(args.bounds) if args.bounds else None,
            start_s=args.start,
            duration_s=args.duration,
            objects=args.objects,
            points=args.points,
            rounds=args.rounds,
            twin_folder=from_root(args.twin) if args.twin else None,
            output=from_root(args.output) if args.output else None,
            progress=_progress,
        )
        print(json.dumps(result, indent=1))
        return 0
    if args.func == "oracle-replay":
        from .oracle import oracle_replay

        result = oracle_replay(resolve_twin(args.twin).folder, progress=_progress)
        print(json.dumps(result, indent=1))
        return 0 if result.get("completed") else 1
    if args.func == "calibrate-thresholds":
        from .calibrate import calibrate_thresholds

        result = calibrate_thresholds(
            [from_root(t) for t in args.twins] or None,
            replay=args.replay,
            output=from_root(args.output) if args.output else None,
            progress=_progress,
        )
        print(json.dumps(result, indent=1))
        return 0
    raise ValueError(f"unknown alignment command {args.func}")

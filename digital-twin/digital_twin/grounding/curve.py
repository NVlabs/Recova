# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The alignment curve: one scorecard per iteration of a build, recorded and plotted.

Every preview, fit, replay, window test, search or oracle run appends a line to
`<twin>/build/alignment/history.jsonl` with the scorecard's headline numbers.
`plot` draws the three primary metrics over the iterations (PNG, no plotting
library needed) and `report_section` renders the table that the orchestrator
appends to build/REPORT.md after a session.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw

from ..storage import now, write_json
from . import ALIGNMENT_DIRNAME, HISTORY_FILENAME

SECTION_START = "<!-- alignment-curve:start -->"
SECTION_END = "<!-- alignment-curve:end -->"
KIND_MARKS = {
    "preview": "o",
    "fit": "o",
    "replay": "R",
    "window": "w",
    "search": "s",
    "oracle": "x",
    "confirm": "R",
}


def _portable(path):
    """Paths in records are spelled relative to the component root (portable task folders)."""
    from ..autobuild.twin import relative_to_root

    return relative_to_root(path)


def alignment_dir(twin_folder):
    return Path(twin_folder) / "build" / ALIGNMENT_DIRNAME


def history_path(twin_folder):
    return alignment_dir(twin_folder) / HISTORY_FILENAME


def history(twin_folder):
    path = history_path(twin_folder)
    if not path.is_file():
        return []
    entries = []
    for line in path.read_text().splitlines():
        if line.strip():
            try:
                entries.append(json.loads(line))
            except ValueError:
                continue
    return entries


def record(
    twin_folder, kind, card, label=None, run_directory=None, scorecard_path=None, extra=None
):
    """Append one iteration to the history; returns the entry."""
    primary = card.get("primary") or {}
    entries = history(twin_folder)
    entry = {
        "at": now(),
        "iteration": len(entries) + 1,
        "kind": kind,
        "label": label,
        "run_directory": run_directory,
        "scorecard": _portable(scorecard_path) if scorecard_path else None,
        "static_position_mm": primary.get("static_position_mm"),
        "phase_displacement_mm": primary.get("phase_displacement_mm"),
        "ee_rms_mm": primary.get("ee_rms_mm"),
        "static_passed": primary.get("static_passed"),
        "dynamic_passed": primary.get("dynamic_passed"),
        "robot_passed": primary.get("robot_passed"),
        "flags": primary.get("flags", [])[:12],
    }
    if extra:
        entry.update(extra)
    path = history_path(twin_folder)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(entry, allow_nan=False) + "\n")
    return entry


def best_replay(entries):
    """The replay iteration with the smallest phase displacement error (ties: latest)."""
    replays = [
        e
        for e in entries
        if e.get("kind") in {"replay", "confirm"} and e.get("phase_displacement_mm") is not None
    ]
    if not replays:
        return None
    return min(reversed(replays), key=lambda e: e["phase_displacement_mm"])


# ------------------------------------------------------------------- plotting

WIDTH, HEIGHT = 900, 720
MARGIN_LEFT, MARGIN_RIGHT, MARGIN_TOP, MARGIN_BOTTOM = 70, 20, 30, 40
PANELS = (
    ("static_position_mm", "static: worst object position error (mm)", "static_position_mm"),
    (
        "phase_displacement_mm",
        "dynamic: worst per-phase displacement error (mm)",
        "phase_displacement_mm",
    ),
    ("ee_rms_mm", "robot: end-effector RMS error (mm)", "ee_mm"),
)


def _axis(draw, x0, y0, x1, y1, title):
    draw.rectangle([x0, y0, x1, y1], outline=(90, 90, 90))
    draw.text((x0 + 6, y0 + 4), title, fill=(20, 20, 20))


def plot(twin_folder, output=None, thresholds=None):
    """Draw the three primary metrics over the iterations; returns the PNG path."""
    entries = history(twin_folder)
    output = Path(output or alignment_dir(twin_folder) / "alignment_curve.png")
    output.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    draw.text(
        (MARGIN_LEFT, 8),
        f"Alignment curve: {Path(twin_folder).name} ({len(entries)} iterations)",
        fill=(0, 0, 0),
    )
    panel_height = (HEIGHT - MARGIN_TOP - MARGIN_BOTTOM) // len(PANELS)
    xs = list(range(1, len(entries) + 1))
    for row, (key, title, limit_key) in enumerate(PANELS):
        y0 = MARGIN_TOP + row * panel_height + 10
        y1 = y0 + panel_height - 30
        x0, x1 = MARGIN_LEFT, WIDTH - MARGIN_RIGHT
        _axis(draw, x0, y0, x1, y1, title)
        values = [e.get(key) for e in entries]
        finite = [v for v in values if isinstance(v, (int, float))]
        limit = (thresholds or {}).get(limit_key)
        top = max([*(finite or [1.0]), limit or 0.0]) * 1.15 or 1.0

        def to_xy(index, value, x0=x0, x1=x1, y0=y0, y1=y1, top=top):
            x = x0 + 20 + (x1 - x0 - 40) * ((index - 1) / max(len(xs) - 1, 1))
            y = y1 - (y1 - y0 - 24) * (min(value, top) / top)
            return x, y

        if limit is not None:
            _, ly = to_xy(1, limit)
            draw.line([(x0, ly), (x1, ly)], fill=(200, 60, 60), width=1)
            draw.text((x1 - 120, ly - 12), f"threshold {limit:g}", fill=(200, 60, 60))
        previous = None
        for index, (entry, value) in enumerate(zip(entries, values, strict=True), start=1):
            if not isinstance(value, (int, float)):
                continue
            x, y = to_xy(index, value)
            if previous:
                draw.line([previous, (x, y)], fill=(40, 90, 200), width=2)
            previous = (x, y)
            kind = entry.get("kind", "")
            color = {
                "replay": (40, 90, 200),
                "confirm": (40, 90, 200),
                "oracle": (120, 120, 120),
                "window": (220, 150, 40),
                "search": (220, 150, 40),
            }.get(kind, (60, 170, 90))
            draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=color)
            draw.text((x - 3, y - 18), KIND_MARKS.get(kind, "?"), fill=color)
            draw.text((x - 8, y1 + 4), str(index), fill=(80, 80, 80))
        draw.text((x0 - 62, y0 + 6), f"{top:.0f}", fill=(80, 80, 80))
        draw.text((x0 - 62, y1 - 12), "0", fill=(80, 80, 80))
    draw.text(
        (MARGIN_LEFT, HEIGHT - 26),
        "iterations in order; o preview/fit, R replay, w window test, s search, x oracle replay (diagnostic)",
        fill=(60, 60, 60),
    )
    image.save(output)
    return output


# -------------------------------------------------------------------- report


def _fmt(value, digits=1):
    return "n/a" if not isinstance(value, (int, float)) else f"{value:.{digits}f}"


def render_markdown(entries, thresholds=None):
    """A table of the iterations with the three primary metrics."""
    if not entries:
        return "No alignment scorecard was recorded during this build.\n"
    limits = thresholds or {}
    lines = [
        "| # | kind | label | static position mm | phase displacement mm | EE RMS mm | flags |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for entry in entries:
        label = entry.get("label") or entry.get("run_directory") or ""
        flags = entry.get("flags") or []
        shown = "; ".join(flags[:2]) + (f" (+{len(flags) - 2})" if len(flags) > 2 else "")
        lines.append(
            f"| {entry['iteration']} | {entry['kind']} | {label} | {_fmt(entry.get('static_position_mm'))} | "
            f"{_fmt(entry.get('phase_displacement_mm'), 0)} | {_fmt(entry.get('ee_rms_mm'))} | {shown or 'none'} |"
        )
    best = best_replay(entries)
    if best:
        lines.append("")
        lines.append(
            f"Best replay by phase displacement error: iteration {best['iteration']} "
            f"({best.get('run_directory') or best.get('label')}), {_fmt(best['phase_displacement_mm'], 0)} mm."
        )
    if limits:
        lines.append(
            f"Thresholds: static position {limits.get('static_position_mm')} mm, phase displacement "
            f"{limits.get('phase_displacement_mm')} mm, end-effector RMS {limits.get('ee_mm')} mm."
        )
    return "\n".join(lines) + "\n"


def report_section(twin_folder, thresholds=None, image=None):
    entries = history(twin_folder)
    image = image or (alignment_dir(twin_folder) / "alignment_curve.png")
    text = [
        SECTION_START,
        "## Alignment curve (computed by the harness)",
        "",
        "Sim-vs-real metrics recorded after every preview, fit and replay of this build "
        "(README.md, Sim-vs-real alignment). The numbers come from the scorecard, not from the agent.",
        "",
        render_markdown(entries, thresholds).rstrip(),
        "",
    ]
    if Path(image).is_file():
        text.append(
            f"![alignment curve]({Path(image).name if Path(image).parent == alignment_dir(twin_folder) else image})"
        )
        text.append("")
        text.append(
            f"Curve image: `{_portable(image)}`; history: `{_portable(history_path(twin_folder))}`."
        )
    text.append(SECTION_END)
    return "\n".join(text) + "\n"


def update_report(report_markdown, twin_folder, thresholds=None):
    """Append or replace the harness's alignment section in a REPORT.md file."""
    report_markdown = Path(report_markdown)
    section = report_section(twin_folder, thresholds)
    existing = report_markdown.read_text() if report_markdown.is_file() else ""
    if SECTION_START in existing and SECTION_END in existing:
        head = existing[: existing.index(SECTION_START)]
        tail = existing[existing.index(SECTION_END) + len(SECTION_END) :]
        text = head + section + tail.lstrip("\n")
    else:
        text = existing.rstrip("\n") + ("\n\n" if existing.strip() else "") + section
    report_markdown.parent.mkdir(parents=True, exist_ok=True)
    report_markdown.write_text(text)
    return section


def summary(twin_folder):
    """Compact facts for session.json and the terminal summary."""
    entries = history(twin_folder)
    if not entries:
        return None
    best = best_replay(entries)
    last = entries[-1]
    return {
        "iterations": len(entries),
        "replays": sum(e.get("kind") in {"replay", "confirm"} for e in entries),
        "last": {
            k: last.get(k)
            for k in (
                "iteration",
                "kind",
                "static_position_mm",
                "phase_displacement_mm",
                "ee_rms_mm",
            )
        },
        "best_replay": {
            k: best.get(k) for k in ("iteration", "run_directory", "phase_displacement_mm")
        }
        if best
        else None,
        "history": _portable(history_path(twin_folder)),
    }


def write_history_json(twin_folder):
    """A JSON copy of the history next to the curve (for the monitor and for sharing)."""
    entries = history(twin_folder)
    path = alignment_dir(twin_folder) / "history.json"
    write_json(path, entries)
    return path

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Raw YAM episode folders: validation, integrity hashes, canonical links and inspection.

A recording is read-only evidence. Every build hashes its files before the
agent session starts and verifies them afterwards; the agent inspects it
through `summarize` (metadata, timing, gripper events) and `extract_frames`
(camera frames and contact sheets at chosen moments).
"""

from __future__ import annotations

import os
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from ..storage import read_json, sha256, write_json
from . import RECORDINGS_DIR

CAMERAS = ("top", "bottom", "left", "right")
REQUIRED_FILES = ("metadata.json", "timestamp.npy", "action-left-pos.npy", "action-right-pos.npy")
OBSERVATION_FILES = (
    "left-joint_pos.npy",
    "right-joint_pos.npy",
    "left-gripper_pos.npy",
    "right-gripper_pos.npy",
)
GRIPPER_CLOSE_BELOW = 0.4  # normalized opening; 1 = open
GRIPPER_OPEN_ABOVE = 0.6
MOTION_SPEED_RAD_S = 0.05
MAX_SHEET_FRAMES = 16
THUMBNAIL = (320, 240)

# The eight source recordings of the paper twins (data/README.md), by canonical name.
KNOWN_RECORDINGS = {
    "insert_circle_green/20260919T015403324436-d892565f": "tasks/rings/insert_green",
    "push_circle/20260919T053152690821-5dcc2290": "tasks/rings/push",
    "take_circle/20260919T054409872680-13c32842": "tasks/rings/take",
    "assemble_pen/20260919T230634188063-068ea0e8": "tasks/pencil_box/assemble_pen",
    "reinsert_pen/20260920T050746052644-6d5f32ed": "tasks/pencil_box/reinsert_pen",
    "reinsert_box/20260920T055511029667-b1f16059": "tasks/pencil_box/reinsert_box",
    "mahjong_draw/20260831T004152106739": "tasks/mahjong/draw",
    "mahjong_discard/20260911T001515216149": "tasks/mahjong/discard",
}


def video_path(episode, camera):
    return Path(episode) / f"{camera}_camera-images-rgb.mp4"


def check_episode(path, require_observations=True):
    """Resolve a raw episode folder and check that the twin builders can read it.

    The template builders replay from the recorded initial joint state, so the
    observation arrays are required unless `require_observations` is False.
    """
    episode = Path(path).expanduser().resolve()
    if not episode.is_dir():
        raise FileNotFoundError(f"Recording folder not found: {episode}")
    required = list(REQUIRED_FILES) + (list(OBSERVATION_FILES) if require_observations else [])
    missing = [name for name in required if not (episode / name).is_file()]
    missing += [
        video_path(episode, camera).name
        for camera in CAMERAS
        if not video_path(episode, camera).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"{episode} is not a complete YAM episode; missing: {', '.join(missing)}"
        )
    try:
        metadata = read_json(episode / "metadata.json")
    except ValueError as error:
        raise ValueError(f"{episode}/metadata.json is not valid JSON: {error}") from None
    for key in ("task_name", "camera_info"):
        if not metadata.get(key):
            raise ValueError(f"{episode}/metadata.json has no {key}; the builders need it")
    times = np.load(episode / "timestamp.npy", allow_pickle=False)
    if (
        times.ndim != 1
        or len(times) < 2
        or not np.isfinite(times).all()
        or np.any(np.diff(times) <= 0)
    ):
        raise ValueError(f"{episode}/timestamp.npy must hold finite, increasing sample times")
    return episode


def manifest(episode):
    """sha256 of every file in the (flat) episode folder."""
    episode = Path(episode)
    return {p.name: sha256(p) for p in sorted(episode.iterdir()) if p.is_file()}


def changed_files(episode, expected):
    """Names whose content no longer matches `expected` (added or removed files included)."""
    current = manifest(episode)
    return sorted(
        name for name in set(current) | set(expected) if current.get(name) != expected.get(name)
    )


def canonical_name(episode):
    """`<task>/<episode-id>`: the layout data/README.md asks for."""
    episode = Path(episode).resolve()
    return f"{episode.parent.name}/{episode.name}"


def link_into_data(episode, recordings_dir=RECORDINGS_DIR):
    """Make `episode` reachable as data/recordings/<task>/<episode-id>; return that path.

    Task configurations store recording paths relative to their folder, and
    the shipped twins expect the data/README.md layout. A recording that
    already lives there is returned unchanged; otherwise a symlink is created.
    """
    episode = Path(episode).resolve()
    recordings_dir = Path(recordings_dir)
    if recordings_dir.exists() and episode.is_relative_to(recordings_dir.resolve()):
        canonical = recordings_dir / canonical_name(episode)
        return canonical if canonical.exists() else episode
    target = recordings_dir / canonical_name(episode)
    if target.is_symlink() or target.exists():
        if target.resolve() == episode:
            return target
        raise FileExistsError(
            f"{target} already exists and points elsewhere; pass --output/--no-link or move it"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(episode, target)
    return target


def link_known_recordings(root, recordings_dir=RECORDINGS_DIR):
    """Link every paper recording found under `root` (`<task>/<episode-id>`); report each."""
    root = Path(root).expanduser().resolve()
    report = []
    for name in KNOWN_RECORDINGS:
        source = root / name
        target = Path(recordings_dir) / name
        if target.is_symlink() or target.exists():
            status = "present" if target.exists() else "broken_link"
        elif source.is_dir():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(source, target)
            status = "linked"
        else:
            status = "missing"
        report.append({"recording": name, "status": status, "source": str(source)})
    return report


# ----------------------------------------------------------------- inspection


def _transitions(opening, times):
    """Gripper close/open events from a normalized opening trace (with hysteresis)."""
    events = []
    closed = bool(opening[0] < GRIPPER_CLOSE_BELOW)
    for index in range(1, len(opening)):
        value = float(opening[index])
        if not closed and value < GRIPPER_CLOSE_BELOW:
            closed = True
            events.append({"time_s": float(times[index]), "sample": index, "event": "close"})
        elif closed and value > GRIPPER_OPEN_ABOVE:
            closed = False
            events.append({"time_s": float(times[index]), "sample": index, "event": "open"})
    return events


def _motion_window(joints, times):
    """First and last time an arm's commanded joints move faster than a small threshold."""
    if len(times) < 2:
        return None
    speed = np.abs(np.diff(joints, axis=0)).max(axis=1) / np.maximum(np.diff(times), 1e-6)
    moving = np.flatnonzero(speed > MOTION_SPEED_RAD_S)
    if not len(moving):
        return None
    return {"start_s": float(times[moving[0]]), "end_s": float(times[moving[-1] + 1])}


def summarize(episode):
    """Metadata digest, timing, gripper events and motion windows of one recording."""
    episode = check_episode(episode)
    metadata = read_json(episode / "metadata.json")
    times = np.load(episode / "timestamp.npy", allow_pickle=False).astype(float)
    times = times - times[0]
    actions = {
        side: np.load(episode / f"action-{side}-pos.npy", allow_pickle=False)
        for side in ("left", "right")
    }
    cameras = {}
    for camera in CAMERAS:
        info = (metadata.get("camera_info") or {}).get(camera + "_camera", {}) or {}
        cameras[camera] = {
            "video": video_path(episode, camera).name,
            "intrinsic_data": info.get("intrinsic_data"),
        }
    summary = {
        "episode": episode.name,
        "canonical_name": canonical_name(episode),
        "path": str(episode),
        "task_name": metadata.get("task_name"),
        "episode_type": metadata.get("episode_type"),
        "hardware": {
            key: metadata.get(key) for key in ("arm_type", "gripper_type", "i2rt_revision")
        },
        "gripper_controller": (metadata.get("config") or {}).get("gripper"),
        "sample_count": int(len(times)),
        "duration_s": float(times[-1]),
        "median_period_s": float(np.median(np.diff(times))) if len(times) > 1 else None,
        "action_layout": metadata.get("action_layout"),
        "action_units": metadata.get("action_units"),
        "cameras": cameras,
        "video_frame_counts": metadata.get("video_frame_counts"),
        "observations_present": [n for n in OBSERVATION_FILES if (episode / n).is_file()],
        "arms": {},
    }
    for side, array in actions.items():
        summary["arms"][side] = {
            "initial_joints_rad": array[0, :6].round(4).tolist(),
            "final_joints_rad": array[-1, :6].round(4).tolist(),
            "initial_gripper_opening": float(array[0, 6]),
            "final_gripper_opening": float(array[-1, 6]),
            "gripper_events": _transitions(array[:, 6], times),
            "motion_window": _motion_window(array[:, :6], times),
        }
    sources = episode / "action-source.json"
    if sources.is_file():
        labels = read_json(sources)
        if isinstance(labels, list):
            counts = {}
            for label in labels:
                counts[label] = counts.get(label, 0) + 1
            summary["action_sources"] = counts
    qc = episode / "qc_report.json"
    if qc.is_file():
        report = read_json(qc)
        checks = report.get("checks", []) if isinstance(report, dict) else []
        summary["qc"] = {
            "checks": len(checks),
            "failed": [
                {"id": c.get("id"), "severity": c.get("severity"), "detail": c.get("detail")}
                for c in checks
                if isinstance(c, dict) and c.get("passed") is False
            ],
        }
    return summary


def suggested_times(summary, uniform=8, margin_s=1.0):
    """Moments worth looking at: start, end, every gripper event, and uniform samples.

    When the sheet is full, uniform samples and the before/after margins are
    thinned first; the start, the end and the gripper events are always kept.
    """
    duration = summary["duration_s"]
    protected = {0.0, round(duration, 2)}
    margins, uniform_times = set(), set()
    for arm in summary["arms"].values():
        for event in arm["gripper_events"]:
            t = min(max(event["time_s"], 0.0), duration)
            protected.add(round(t, 2))
            for offset in (-margin_s, margin_s):
                margins.add(round(min(max(t + offset, 0.0), duration), 2))
    uniform_times.update(round(t, 2) for t in np.linspace(0, duration, uniform + 1).tolist())
    times = sorted(protected | margins | uniform_times)
    optional = sorted((uniform_times | margins) - protected)
    while len(times) > MAX_SHEET_FRAMES and optional:
        # Drop the optional time closest to another kept time.
        gaps = {t: min(abs(t - other) for other in times if other != t) for t in optional}
        drop = min(optional, key=lambda t: gaps[t])
        optional.remove(drop)
        times.remove(drop)
    return times[:MAX_SHEET_FRAMES]


def _nearest_indices(times_s, sample_times):
    return [int(np.argmin(np.abs(sample_times - t))) for t in times_s]


def extract_frames(episode, times_s, output, cameras=CAMERAS, sheet=True):
    """Save each camera's frame nearest to every requested time, plus a contact sheet.

    The recordings have one video frame per action sample, so frames are
    addressed by sample index. Returns {camera: {"frames": [...], "sheet": path}}.
    """
    episode = check_episode(episode)
    output = Path(output)
    sample_times = np.load(episode / "timestamp.npy", allow_pickle=False).astype(float)
    sample_times = sample_times - sample_times[0]
    indices = _nearest_indices(times_s, sample_times)
    wanted = {}
    for index, t in zip(indices, times_s, strict=True):
        wanted.setdefault(index, float(t))
    result = {}
    for camera in cameras:
        folder = output / camera
        folder.mkdir(parents=True, exist_ok=True)
        frames, saved = {}, []
        reader = imageio.get_reader(str(video_path(episode, camera)))
        try:
            count = reader.count_frames()
            last = max(i for i in wanted if i < count) if any(i < count for i in wanted) else -1
            for index, frame in enumerate(reader):
                if index in wanted:
                    frames[index] = np.asarray(frame)
                if index >= last:
                    break
        finally:
            reader.close()
        for index in sorted(frames):
            t = sample_times[index]
            path = folder / f"{camera}_t{t:07.2f}_s{index:05d}.png"
            Image.fromarray(frames[index]).save(path)
            saved.append({"time_s": float(t), "sample": index, "image": str(path)})
        entry = {"frames": saved, "frame_count": count}
        if sheet and saved:
            entry["sheet"] = str(
                _contact_sheet(frames, sample_times, output / f"{camera}_sheet.png", camera)
            )
        result[camera] = entry
    return result


def _contact_sheet(frames, sample_times, path, camera):
    indices = sorted(frames)[:MAX_SHEET_FRAMES]
    columns = 4 if len(indices) > 4 else len(indices)
    rows = int(np.ceil(len(indices) / columns))
    width, height = THUMBNAIL
    sheet = Image.new("RGB", (columns * width, rows * (height + 18)), "#101827")
    draw = ImageDraw.Draw(sheet)
    for slot, index in enumerate(indices):
        thumb = Image.fromarray(frames[index]).convert("RGB")
        thumb.thumbnail((width, height))
        x, y = (slot % columns) * width, (slot // columns) * (height + 18)
        sheet.paste(thumb, (x, y + 18))
        draw.text((x + 6, y + 3), f"{camera} t={sample_times[index]:.2f}s #{index}", fill="white")
    sheet.save(path)
    return path


def inspect(episode, output, times_s=None, frames=True):
    """Write summary.json (and frames) for an episode into `output`; return the summary."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(episode)
    if times_s is None:
        times_s = suggested_times(summary)
    summary["frame_times_s"] = [float(t) for t in times_s]
    if frames:
        summary["frames"] = extract_frames(episode, times_s, output)
    write_json(output / "summary.json", summary)
    return summary

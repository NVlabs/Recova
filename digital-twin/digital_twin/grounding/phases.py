# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task phases of a recording: the intervals between gripper close/open events."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..autobuild.recordings import _transitions


def gripper_events(actions, times):
    """Close/open events of both arms from the recorded normalized gripper commands."""
    events = []
    for side, array in actions.items():
        for event in _transitions(array[:, 6], times):
            events.append({"time_s": event["time_s"], "arm": side, "event": event["event"]})
    return sorted(events, key=lambda e: e["time_s"])


def phases_from_events(events, duration, minimum_s=0.5):
    """Consecutive intervals [start, end) between events (short gaps are merged)."""
    boundaries = [0.0]
    labels = ["start"]
    for event in events:
        t = float(min(max(event["time_s"], 0.0), duration))
        if t - boundaries[-1] < minimum_s:
            labels[-1] = f"{labels[-1]}+{event['arm']} {event['event']}"
            continue
        boundaries.append(t)
        labels.append(f"{event['arm']} {event['event']}")
    if duration - boundaries[-1] < minimum_s and len(boundaries) > 1:
        boundaries.pop()
        labels.pop()
    boundaries.append(float(duration))
    phases = []
    for index in range(len(boundaries) - 1):
        start, end = boundaries[index], boundaries[index + 1]
        phases.append(
            {
                "index": index + 1,
                "start_s": round(start, 3),
                "end_s": round(end, 3),
                "label": f"p{index + 1} {start:.1f}-{end:.1f} s ({labels[index]} -> "
                + (labels[index + 1] if index + 1 < len(labels) else "end")
                + ")",
                "after": labels[index],
            }
        )
    return phases


def recording_actions(folder):
    """{side: T x 7 actions} and normalized sample times (s) of a raw YAM episode or run inputs."""
    folder = Path(folder)
    if not all((folder / f"action-{side}-pos.npy").is_file() for side in ("left", "right")):
        return None, None  # not a YAM episode: no gripper events, one phase
    actions = {
        side: np.load(folder / f"action-{side}-pos.npy", allow_pickle=False)
        for side in ("left", "right")
    }
    if (folder / "timestamp.npy").is_file():
        times = np.load(folder / "timestamp.npy", allow_pickle=False).astype(float)
        times = times - times[0]
    else:
        times = None
    return actions, times


def run_phases(run_dir):
    """Phases of the recording a run replays, from its immutable inputs."""
    run_dir = Path(run_dir)
    actions, _ = recording_actions(run_dir / "inputs" / "source")
    with np.load(run_dir / "inputs" / "trajectory.npz", allow_pickle=False) as trajectory:
        times = trajectory["times"].astype(float)
    duration = float(times[-1])
    events = gripper_events(actions, times) if actions else []
    return phases_from_events(events, duration), times


def recording_phases(recording, duration=None):
    """Phases of a raw YAM episode folder (one phase for other recording formats)."""
    recording = Path(recording)
    actions, times = recording_actions(recording) if recording.is_dir() else (None, None)
    if times is None:
        if duration is None:
            raise FileNotFoundError(f"{recording} has no timestamp.npy and no duration was given")
        return phases_from_events([], float(duration)), None
    duration = float(times[-1]) if duration is None else float(duration)
    return phases_from_events(gripper_events(actions, times), duration), times

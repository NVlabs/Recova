# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Where a replay first departs from the video, with the simulated context at that moment.

    python -m digital_twin.autobuild divergence runs/<id> [--twin <folder>] [--threshold-mm 10]

The scorecard's per-phase displacement errors (computed from clean frames
where possible) say which phase diverges first; inside that phase the scan
finds the first frame from which the real and simulated displacements differ
by more than the threshold, which bounds the divergence interval. The packet carries that interval,
the phase, the simulated finger contacts and penetration inside it, the
gripper commands at its start, the end-effector error, comparison images at
its start, middle and end, and a one-line reading. The agent's hypothesis
starts there instead of at eight keyframes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..autobuild.preview import compare_saved
from ..autobuild.twin import relative_to_root
from ..storage import read_json, write_json
from .curve import alignment_dir
from .hooks import _twin_of_run, score_run
from .scorecard import load_scorecard, thresholds

CONSECUTIVE_FRAMES = 3
STRONG_FACTOR = 2.0


def pick_phase(phases, threshold_mm):
    """The earliest clearly divergent phase (twice the threshold), else the earliest divergent one."""
    divergent = [
        p
        for p in phases
        if p.get("displacement_error_mm") is not None and p["displacement_error_mm"] > threshold_mm
    ]
    if not divergent:
        return None
    strong = [p for p in divergent if p["displacement_error_mm"] > STRONG_FACTOR * threshold_mm]
    return min(strong or divergent, key=lambda p: p["start_s"])


def first_divergence(series, phases, threshold_mm, consecutive=CONSECUTIVE_FRAMES, phase=None):
    """(index_anchor, index_after) bounding the first divergence, or None.

    Phases whose displacement error (scorecard, clean frames preferred) exceeds
    the threshold are the candidates; within the chosen one the scan starts at
    its first scored frame and stops at the first frame from which the real and
    simulated displacements differ by more than the threshold for `consecutive`
    scored frames. Partially occluded frames take part in the scan: the phase
    level test already established that the motions differ.
    """
    times = np.asarray(series.get("times_s") or [], float)
    real_xy, sim_xy = series.get("real_xy_mm"), series.get("sim_xy_mm")
    if not real_xy or not sim_xy or not len(times):
        return None
    scored = [i for i in range(len(times)) if real_xy[i] is not None and sim_xy[i] is not None]
    if len(scored) < 2:
        return None
    phase = phase or pick_phase(phases, threshold_mm)
    if phase is None:
        return None
    inside = [i for i in scored if phase["start_s"] - 1e-9 <= times[i] < phase["end_s"] + 1e-9]
    if len(inside) < 2:
        return None
    anchor = inside[0]
    run = 0
    for index in inside[1:]:
        real_move = np.subtract(real_xy[index], real_xy[anchor])
        sim_move = np.subtract(sim_xy[index], sim_xy[anchor])
        if np.linalg.norm(real_move - sim_move) > threshold_mm:
            run += 1
            if run >= consecutive:
                return anchor, index
        else:
            run = 0
    return anchor, inside[-1]


def _portable_text(text):
    from ..autobuild import TWIN_ROOT

    return text.replace(str(TWIN_ROOT.resolve()) + "/", "")


def _phases_in(phases, start, end):
    return [p for p in phases if p["end_s"] > start and p["start_s"] < end]


def divergence(run_dir, twin_folder=None, round_number=None, threshold_mm=None, progress=None):
    run_dir = Path(run_dir).resolve()
    twin_folder = Path(twin_folder) if twin_folder else _twin_of_run(run_dir)
    where = alignment_dir(twin_folder) / run_dir.name
    if (where / "scorecard.json").is_file():
        card = load_scorecard(where)
    else:
        card = score_run(run_dir, twin_folder, progress=progress, round_number=round_number)
    limits = thresholds(twin_folder)
    threshold_mm = threshold_mm or limits["phase_displacement_mm"]
    dynamic = card.get("dynamic") or {}
    objects = dynamic.get("objects") or {}
    packet = {
        "run_directory": relative_to_root(run_dir),
        "threshold_mm": threshold_mm,
        "divergence": None,
        "objects_scored": sorted(objects),
    }
    if not objects:
        packet["note"] = dynamic.get("note", "no object could be scored")
        return packet
    bounds = {p["index"]: p for p in (card.get("phases") or [])}
    # Candidates across all objects: the clearly divergent phase that starts first wins, so a
    # borderline phase of a thin object (its mask cut by the arm) does not hide a tray that
    # never came out.
    candidates = []
    for name, entry in objects.items():
        if not entry.get("series"):
            continue
        for p in entry.get("phases") or []:
            if p["phase"] in bounds and p.get("displacement_error_mm") is not None:
                candidates.append(
                    {
                        **bounds[p["phase"]],
                        "displacement_error_mm": p["displacement_error_mm"],
                        "object": name,
                    }
                )
    chosen = pick_phase(candidates, threshold_mm)
    found = []
    if chosen is not None:
        name = chosen["object"]
        series = objects[name]["series"]
        pair = first_divergence(series, [chosen], threshold_mm, phase=chosen)
        if pair is not None:
            found.append((series["times_s"][pair[1]], name, pair, series))
    if not found:
        packet["note"] = (
            f"no phase shows real and simulated displacements differing by more than "
            f"{threshold_mm:g} mm for any scored object"
        )
        write_json(where / "divergence.json", packet)
        return packet
    found.sort(key=lambda item: item[0])
    _t_after, name, (before, after), series = found[0]
    times = np.asarray(series["times_s"], float)
    t0, t1 = float(times[before]), float(times[after])
    real_move = np.subtract(series["real_xy_mm"][after], series["real_xy_mm"][before])
    sim_move = np.subtract(series["sim_xy_mm"][after], series["sim_xy_mm"][before])
    phases = card.get("phases") or []
    round_dir = run_dir / (card.get("round_directory", "").split("/")[-1] or "round_001")
    replay = (
        read_json(round_dir / "replay_result.json")
        if (round_dir / "replay_result.json").is_file()
        else {}
    )
    pairs = (replay.get("gripper_contacts") or {}).get("pairs", [])
    contacts = [p for p in pairs if p["first_time_s"] <= t1 and p["last_time_s"] >= t0]
    diagnostics = (replay.get("grasp_diagnostics") or {}).get("objects") or {}
    touched = {
        obj: row["first_contact_s"]
        for obj, row in diagnostics.items()
        if row.get("first_contact_s") is not None and t0 <= row["first_contact_s"] <= t1
    }
    deepest = replay.get("deepest_contact") or {}
    robot = card.get("robot") or {}
    ee = {}
    inside = (times >= t0) & (times <= t1)
    for side, arm in robot.get("arms", {}).items():
        arm_series = np.asarray(arm.get("series_mm") or [], float)
        if len(arm_series) == len(times) and inside.any():
            ee[side] = {
                "mean_mm": float(arm_series[inside].mean()),
                "max_mm": float(arm_series[inside].max()),
            }
    gripper = {}
    try:
        with np.load(round_dir / "trajectory.npz", allow_pickle=False) as raw:
            action_times, controls = raw["times"], raw["controls"]
        config = read_json(run_dir / "config.json")
        for column, channel in enumerate(config["replay"]["channels"]):
            actuator = channel["actuator"]
            if "gripper" in actuator or "finger" in actuator:
                k0, k1 = (int(np.argmin(np.abs(action_times - t))) for t in (t0, t1))
                gripper[actuator] = {
                    "at_start": float(controls[k0, column]),
                    "at_end": float(controls[k1, column]),
                }
    except (OSError, ValueError, KeyError):
        pass
    images = {}
    try:
        folder = where / "divergence"
        if folder.is_dir():
            for stale in folder.iterdir():
                stale.unlink()
        comparison = compare_saved(round_dir, sorted({t0, (t0 + t1) / 2, t1}), folder)
        for sample in comparison["samples"]:
            images[f"{sample['state_time_s']:.2f}"] = {
                view: relative_to_root(paths["side_by_side"])
                for view, paths in sample["images"].items()
            }
        # Keep the side-by-side panels only; the blends and grids are the agent's `compare` job.
        for path in folder.glob("*.png"):
            if not path.name.endswith("_sidebyside.png"):
                path.unlink()
        # compare.json spells absolute paths; the record must stay portable.
        record = folder / "compare.json"
        if record.is_file():
            record.write_text(_portable_text(record.read_text()))
    except Exception as error:  # noqa: BLE001 - images are a convenience
        images = {"error": f"{type(error).__name__}: {error}"}
    others = {}
    for other, entry in objects.items():
        if other == name or not entry.get("series"):
            continue
        o_series = entry["series"]
        o_real, o_sim = o_series.get("real_xy_mm"), o_series.get("sim_xy_mm")
        if o_real and o_sim and o_real[before] and o_real[after] and o_sim[before] and o_sim[after]:
            others[other] = {
                "real_moved_mm": float(np.linalg.norm(np.subtract(o_real[after], o_real[before]))),
                "sim_moved_mm": float(np.linalg.norm(np.subtract(o_sim[after], o_sim[before]))),
            }
    packet["divergence"] = {
        "object": name,
        "from_s": t0,
        "to_s": t1,
        "clean_frames_before_after": [int(before), int(after)],
        "real_moved_mm": float(np.linalg.norm(real_move)),
        "sim_moved_mm": float(np.linalg.norm(sim_move)),
        "difference_mm": float(np.linalg.norm(real_move - sim_move)),
        "real_move_xy_mm": [float(v) for v in real_move],
        "sim_move_xy_mm": [float(v) for v in sim_move],
        "phases": _phases_in(phases, t0, t1),
        "finger_contacts_inside": contacts,
        "first_contacts_inside": touched,
        "deepest_contact": deepest
        if t0 - 1 <= float(deepest.get("time_s", -99)) <= t1 + 1
        else None,
        "end_effector_error_mm": ee,
        "gripper_commands": gripper,
        "other_objects": others,
        "images": images,
    }
    packet["hint"] = _hint(packet["divergence"], limits)
    write_json(where / "divergence.json", packet)
    return packet


def _hint(div, limits):
    """A one-line reading of the packet (the agent still decides)."""
    ee = div.get("end_effector_error_mm") or {}
    worst = max((arm["mean_mm"] for arm in ee.values()), default=0.0)
    span = f"between {div['from_s']:.1f} s and {div['to_s']:.1f} s"
    if worst > limits["ee_mm"]:
        side = max(ee, key=lambda k: ee[k]["mean_mm"])
        return (
            f"{span} the {side} grasp site is on average {worst:.0f} mm from where the recorded "
            "joints put it: the real arm did not follow its commands here; a layout change "
            "cannot fix this (compare with an oracle replay)"
        )
    contacts = div.get("finger_contacts_inside") or []
    touched = div.get("first_contacts_inside") or {}
    real, sim = div["real_moved_mm"], div["sim_moved_mm"]
    if (contacts or touched) and real > 5 and sim < 0.3 * real:
        what = ", ".join(sorted({c["object"] for c in contacts} | set(touched)))
        return (
            f"{span} the fingers touch {what} but {div['object']} moves {real:.0f} mm in the video "
            f"and {sim:.0f} mm in the simulation: the grasp does not take hold (grasp height, "
            "friction, tab geometry) or the contact is with the wrong part"
        )
    if not contacts and not touched and real > 5:
        return (
            f"{span} {div['object']} moves {real:.0f} mm in the video with no simulated finger "
            "contact: the gripper misses it (object pose, reach or timing)"
        )
    if sim > 5 and real < 0.3 * sim:
        return (
            f"{span} {div['object']} moves {sim:.0f} mm in the simulation but {real:.0f} mm in the "
            "video: unintended contact, or an object that should be heavier or held"
        )
    return f"{span} the motions differ by {div['difference_mm']:.0f} mm; compare the images at its start, middle and end"

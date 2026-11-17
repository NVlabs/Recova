# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The alignment scorecard: static, dynamic and robot metrics of a twin against its recording.

`static_scorecard` scores the initial scene of a configuration (a preview) against
the real first frame; `dynamic_scorecard` scores a finished replay round frame by
frame. Both need cached real masks (see `ground`); the robot group needs only the
recorded joint observations and is always computed.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from ..autobuild import TWIN_ROOT
from ..storage import now, read_json, write_json
from . import DEFAULT_THRESHOLDS
from .ground import mask_sets
from .metrics import (
    axis_difference_deg,
    cross_correlation_lag,
    iou,
    mask_stats,
    motion_onset,
    motion_stop,
    phase_slice,
    plane_offset,
    size_ratio,
    summarize,
)
from .phases import recording_phases, run_phases
from .scene import compile_initial, projections, round_scene, video_frame_index
from .sim import SimScene

THRESHOLDS_FILE = Path(__file__).with_name("thresholds.json")
MOTION_THRESHOLD_M = 0.005
MAX_LAG_S = 2.0
SITES = {"left": "left_grasp_site", "right": "right_grasp_site"}


def thresholds(twin_folder=None):
    """Thresholds: the twin's own file, else the calibrated package file, else the defaults."""
    values = dict(DEFAULT_THRESHOLDS)
    for path in [THRESHOLDS_FILE] + (
        [Path(twin_folder) / "build" / "alignment" / "thresholds.json"] if twin_folder else []
    ):
        if path.is_file():
            try:
                loaded = read_json(path)
            except (OSError, ValueError):
                continue
            values.update({k: v for k, v in loaded.items() if k in DEFAULT_THRESHOLDS})
    return values


def _portable(path):
    try:
        return str(Path(path).resolve().relative_to(TWIN_ROOT.resolve()))
    except ValueError:
        return str(path)


def _usable(real, sim_entry, limits):
    """Why a frame cannot be scored for an object (None when it can)."""
    if real is None:
        return "no real mask"
    if int(real.sum()) < limits["min_mask_pixels"]:
        return "real mask too small"
    if int(sim_entry["visible"].sum()) < limits["min_mask_pixels"]:
        return "simulated object too small or hidden"
    exposed = sim_entry.get("exposed_fraction", sim_entry["visible_fraction"])
    if exposed < limits["min_visible_fraction"]:
        return f"simulated object {exposed:.0%} visible (occluded or inside another object)"
    return None


def dilate(mask, radius, step=4):
    """Approximate binary dilation by `radius` pixels: max filter on a `step`-times
    smaller image, scaled back (a 30 px margin does not need pixel accuracy)."""
    from PIL import Image, ImageFilter

    if radius <= 0:
        return mask
    height, width = mask.shape
    small = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (max(1, width // step), max(1, height // step)), Image.NEAREST
    )
    size = 2 * max(1, int(round(radius / step))) + 1
    grown = small.filter(ImageFilter.MaxFilter(size)).resize((width, height), Image.NEAREST)
    return np.asarray(grown) > 0


def _gate_partial(row, name, baseline_ratio, limits, real=None, near_robot=None):
    """Mark frames where the real mask shows a different share of the object than at the start.

    The real arm occludes the real object at slightly different moments than the
    simulated arm occludes the simulated one; a mask cut by an arm moves its
    centroid without the object moving. The real/simulated area ratio of the
    first scored frame is the reference; frames that depart from it by more than
    `partial_ratio_tolerance` are marked partial: they still count for the phase
    displacements (a pencil placed inside a tray looks different from above, and
    that motion must not be lost), but the divergence search ignores them and the
    phase endpoints prefer clean frames.
    """
    if "skipped" in row:
        return row
    ratio = row["real_area_px"] / max(row["sim_area_px"], 1)
    reference = baseline_ratio.setdefault(name, ratio)
    tolerance = limits.get("partial_ratio_tolerance", 0.4)
    row["area_ratio_vs_initial"] = ratio / reference
    row["partial"] = not (1 - tolerance) <= ratio / reference <= (1 + tolerance)
    # The real arm is near the simulated arm; a real mask that reaches into the arm's
    # neighbourhood may be cut by it, whatever the area ratio says.
    if real is not None and near_robot is not None:
        touching = float(np.logical_and(real, near_robot).sum()) / max(int(real.sum()), 1)
        row["near_arm_fraction"] = touching
        if touching > limits.get("near_arm_fraction", 0.1):
            row["partial"] = True
    return row


def _compare(real, sim_entry, P, z, limits):
    """Per-frame mask comparison; None when unusable."""
    reason = _usable(real, sim_entry, limits)
    if reason:
        return {"skipped": reason}
    stats_real, stats_sim = mask_stats(real), mask_stats(sim_entry["visible"])
    offset = plane_offset(P, stats_real["centroid_px"], stats_sim["centroid_px"], z)
    row = {
        "centroid_error_px": float(
            np.linalg.norm(np.subtract(stats_real["centroid_px"], stats_sim["centroid_px"]))
        ),
        "position_error_mm": float(np.linalg.norm(offset) * 1000),
        "offset_xy_mm": [float(offset[0] * 1000), float(offset[1] * 1000)],
        "iou": iou(real, sim_entry["visible"]),
        "size_ratio": size_ratio(stats_real, stats_sim),
        "visible_fraction": sim_entry.get("exposed_fraction", sim_entry["visible_fraction"]),
        "real_centroid_px": stats_real["centroid_px"],
        "sim_centroid_px": stats_sim["centroid_px"],
        "real_area_px": stats_real["area_px"],
        "sim_area_px": stats_sim["area_px"],
        "real_extent_px": stats_real["extent_px"],
    }
    if (
        stats_real["elongation"] >= limits["min_elongation_for_yaw"]
        and stats_sim["elongation"] >= limits["min_elongation_for_yaw"]
    ):
        row["yaw_error_deg"] = axis_difference_deg(stats_real["axis_deg"], stats_sim["axis_deg"])
    return row


# ---------------------------------------------------------------------- static


def _static_rows(sim, data, stores, P_by_camera, limits, frame=0):
    """{view: {object: comparison}} of the initial scene against real frame 0."""
    result = {}
    for view, store in stores.items():
        camera = store.camera
        if camera not in P_by_camera:
            continue
        P, _ = P_by_camera[camera]
        sim_masks = sim.masks(data, camera)
        poses = sim.poses(data)
        rows = {}
        for name in sim.tracked:
            real = store.get(name, frame)
            rows[name] = _compare(
                real, sim_masks[name], P, float(poses[name]["position"][2]), limits
            )
            check = (store.meta.get("checks") or {}).get(name)
            if check:
                rows[name]["mask_check"] = check
        for name in ("left_arm", "right_arm"):
            real = store.get(name, frame)
            if real is None:
                continue
            arm = sim.robot_mask(data, camera, name.split("_")[0])
            stats_real, stats_sim = mask_stats(real), mask_stats(arm)
            if stats_real and stats_sim:
                rows[name] = {
                    "reference": True,
                    "centroid_error_px": float(
                        np.linalg.norm(
                            np.subtract(stats_real["centroid_px"], stats_sim["centroid_px"])
                        )
                    ),
                    "iou": iou(real, arm),
                }
        result[view] = rows
    return result


VIEW_ORDER = ("main", "bottom")  # the top camera measures table-plane positions best
UNRELIABLE_IOU = 0.05  # a real mask that does not overlap its prompt at frame 0 is not that object
HARD_CHECKS = (
    "empty mask",
    "area ratio",
    "centroid lies outside",
)  # grounding checks that disqualify


def ordered_views(views):
    return sorted(views, key=lambda v: (VIEW_ORDER.index(v) if v in VIEW_ORDER else 99, v))


def unreliable_tracks(rows_by_view):
    """{(view, object)} whose real mask at the prompt frame does not overlap the simulated one."""
    bad = set()
    for view, rows in rows_by_view.items():
        for name, row in rows.items():
            if row.get("reference") or "skipped" in row:
                continue
            failed = any(
                problem.startswith(HARD_CHECKS) for problem in (row.get("mask_check") or [])
            )
            if failed or row["iou"] < UNRELIABLE_IOU:
                bad.add((view, name))
    return bad


def _wide_enough(row, limits):
    """Silhouette shape metrics mean little for objects a few pixels wide (a pencil)."""
    extent = row.get("real_extent_px") or [0, 0]
    return min(extent) >= limits.get("min_extent_for_shape_px", 15)


def _static_summary(rows_by_view, limits):
    """Per-object headline numbers (top camera first) and pass flags."""
    objects, flags = {}, []
    bad = unreliable_tracks(rows_by_view)
    for view in ordered_views(rows_by_view):
        for name, row in rows_by_view[view].items():
            if row.get("reference") or "skipped" in row or name in objects:
                continue
            if (view, name) in bad:
                continue
            objects[name] = {**row, "view": view}
    for view, name in sorted(bad):
        row = rows_by_view[view][name]
        why = "; ".join(row.get("mask_check") or []) or f"IoU {row['iou']:.2f}"
        flags.append(
            f"{name} ({view}): real mask unreliable at the prompt frame ({why}); "
            "re-run `ground --force` after fixing the layout, or prompt it by hand"
        )
    for name, row in objects.items():
        if row["position_error_mm"] > limits["static_position_mm"]:
            flags.append(f"{name}: position error {row['position_error_mm']:.1f} mm")
        if abs(row.get("yaw_error_deg", 0.0)) > limits["static_yaw_deg"]:
            flags.append(f"{name}: yaw error {row['yaw_error_deg']:.1f} deg")
        if row["iou"] < limits["static_iou"] and _wide_enough(row, limits):
            flags.append(f"{name}: IoU {row['iou']:.2f}")
        if abs(row["size_ratio"] - 1) > limits["static_size_ratio"] and _wide_enough(row, limits):
            flags.append(f"{name}: size ratio {row['size_ratio']:.2f}")
    references = {
        name: row
        for rows in rows_by_view.values()
        for name, row in rows.items()
        if row.get("reference")
    }
    for name, row in references.items():
        if row["centroid_error_px"] > limits["reference_px"]:
            flags.append(f"{name}: static reference offset {row['centroid_error_px']:.1f} px")
    worst = max((row["position_error_mm"] for row in objects.values()), default=None)
    return {
        "objects": objects,
        "references": references,
        "flags": flags,
        "position_error_mm": worst,
        "passed": not flags and bool(objects),
    }


def static_scorecard(config_path, masks_dir, output=None, limits=None, workdir=None):
    """Score the initial scene of `config_path` against the real first frame."""
    config_path = Path(config_path).resolve()
    limits = limits or thresholds(config_path.parent)
    stores = mask_sets(masks_dir)
    with tempfile.TemporaryDirectory(prefix="twin-score-") as temporary:
        work = Path(workdir or temporary)
        scene = compile_initial(config_path, work / "compile")
        config = scene.config
        cameras = {store.camera for store in stores.values()}
        P_by_camera = (
            projections(scene.scene_xml, scene.data, config.render, cameras, work)
            if cameras
            else {}
        )
        with SimScene(
            scene.model, config.scene.tracked_bodies, config.render.width, config.render.height
        ) as sim:
            rows = _static_rows(sim, scene.data, stores, P_by_camera, limits)
        phases, _ = recording_phases(config.replay.path, scene.inspection["duration_s"])
    card = {
        "kind": "static",
        "created_at": now(),
        "config": _portable(config_path),
        "masks": _portable(masks_dir) if stores else None,
        "views": sorted(stores),
        "calibration_px": {camera: round(res, 3) for camera, (_, res) in P_by_camera.items()},
        "thresholds": limits,
        "phases": phases,
        "static": {**_static_summary(rows, limits), "by_view": rows},
    }
    if not stores:
        card["static"]["note"] = "no real masks: run `ground` first"
    card["primary"] = primary(card)
    if output:
        write_json(Path(output) / "scorecard.json", card)
        (Path(output) / "scorecard.md").write_text(render_markdown(card))
    return card


# --------------------------------------------------------------------- dynamic


def _series_xy(rows, P, z_series):
    """Real and simulated table-plane XY (m) from the mask centroids of scored frames."""
    from ..autobuild.cameras import unproject

    real, sim = [], []
    for row, z in zip(rows, z_series, strict=True):
        if row is None or "skipped" in row:
            real.append([np.nan, np.nan])
            sim.append([np.nan, np.nan])
            continue
        real.append(unproject(P, row["real_centroid_px"], z)[:2])
        sim.append(unproject(P, row["sim_centroid_px"], z)[:2])
    return np.asarray(real, float), np.asarray(sim, float)


def _displacement(xy):
    valid = np.flatnonzero(np.isfinite(xy[:, 0]))
    if len(valid) == 0:
        return np.full(len(xy), np.nan)
    origin = xy[valid[0]]
    return np.linalg.norm(xy - origin, axis=1)


def _object_dynamics(times, rows, P, z_series, phases, limits):
    """Per-object dynamic metrics from per-frame comparisons in one view."""
    real_xy, sim_xy = _series_xy(rows, P, z_series)
    valid = np.isfinite(real_xy[:, 0])
    coverage = float(valid.mean()) if len(valid) else 0.0
    result = {"coverage": coverage, "frames_scored": int(valid.sum()), "phases": []}
    if valid.sum() < 2:
        result["note"] = "fewer than two frames could be scored (occlusion or missing masks)"
        return result
    errors = np.array(
        [row["position_error_mm"] if row and "skipped" not in row else np.nan for row in rows]
    )
    partial = np.array(
        [bool(row.get("partial")) if row and "skipped" not in row else False for row in rows]
    )
    clean = valid & ~partial
    for phase in phases:
        inside = phase_slice(times, phase["start_s"], phase["end_s"]) & valid
        indices = np.flatnonzero(inside)
        preferred = np.flatnonzero(inside & clean)
        entry = {
            "phase": phase["index"],
            "label": phase["label"],
            "frames_scored": int(len(indices)),
            "frames_partial": int((inside & partial).sum()),
            "position_error_mm": summarize(
                errors[inside & clean] if len(preferred) >= 2 else errors[inside]
            ),
        }
        if len(preferred) >= 2:
            indices = preferred
        if len(indices) >= 2:
            first, last = indices[0], indices[-1]
            real_move = real_xy[last] - real_xy[first]
            sim_move = sim_xy[last] - sim_xy[first]
            entry["real_displacement_mm"] = float(np.linalg.norm(real_move) * 1000)
            entry["sim_displacement_mm"] = float(np.linalg.norm(sim_move) * 1000)
            entry["displacement_error_mm"] = float(np.linalg.norm(real_move - sim_move) * 1000)
        result["phases"].append(entry)
    last = int(np.flatnonzero(valid)[-1])
    result["end"] = {
        "time_s": float(times[last]),
        "position_error_mm": float(errors[last]),
        "yaw_error_deg": rows[last].get("yaw_error_deg"),
        "real_total_displacement_mm": float(
            np.linalg.norm(real_xy[last] - real_xy[valid][0]) * 1000
        ),
        "sim_total_displacement_mm": float(np.linalg.norm(sim_xy[last] - sim_xy[valid][0]) * 1000),
    }
    dt = float(np.median(np.diff(times))) if len(times) > 1 else None
    real_d, sim_d = _displacement(real_xy), _displacement(sim_xy)
    both = valid
    if dt and both.sum() >= 3:
        result["lag_s"] = cross_correlation_lag(real_d[both], sim_d[both], dt, MAX_LAG_S)
    for label, series in (("real", real_d), ("sim", sim_d)):
        result[f"{label}_onset_s"] = motion_onset(times[both], series[both], MOTION_THRESHOLD_M)
        result[f"{label}_stop_s"] = motion_stop(times[both], series[both], MOTION_THRESHOLD_M)
    if result["real_onset_s"] is not None and result["sim_onset_s"] is not None:
        result["onset_offset_s"] = result["sim_onset_s"] - result["real_onset_s"]
    if result["real_stop_s"] is not None and result["sim_stop_s"] is not None:
        result["stop_offset_s"] = result["sim_stop_s"] - result["real_stop_s"]
    result["position_error_mm"] = summarize(errors[valid])
    result["frames_partial"] = int(partial.sum())
    origin = real_xy[valid][0] if valid.any() else np.zeros(2)
    sim_origin = sim_xy[valid][0] if valid.any() else np.zeros(2)
    result["series"] = {
        "times_s": times.tolist(),
        "partial": partial.tolist(),
        "real_xy_mm": [
            None if not np.isfinite(p[0]) else [float(v * 1000) for v in p - origin]
            for p in real_xy
        ],
        "sim_xy_mm": [
            None if not np.isfinite(p[0]) else [float(v * 1000) for v in p - sim_origin]
            for p in sim_xy
        ],
        "position_error_mm": [None if not np.isfinite(e) else float(e) for e in errors],
        "real_displacement_mm": [None if not np.isfinite(d) else float(d * 1000) for d in real_d],
        "sim_displacement_mm": [None if not np.isfinite(d) else float(d * 1000) for d in sim_d],
    }
    return result


def _robot_metrics(scene, phases, times, limits):
    """End-effector error (recorded joints through forward kinematics vs the simulated site)."""
    source = scene.run_dir / "inputs" / "source"
    model, states, action_times = scene.model, scene.states, scene.action_times
    result = {"available": False, "arms": {}}
    sites = {
        side: name
        for side, name in SITES.items()
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name) >= 0
        and all(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_joint{k}") >= 0
            for k in range(1, 7)
        )
    }
    if not sites:
        result["reason"] = "no YAM arm sites in the model"
        return result
    data = mujoco.MjData(model)
    probe = mujoco.MjData(model)
    for side, site in sites.items():
        path = source / f"{side}-joint_pos.npy"
        if not path.is_file():
            continue
        observed = np.load(path, allow_pickle=False)
        if observed.shape != (len(action_times), 6):
            continue
        addresses = [model.joint(f"{side}_joint{k}").qposadr[0] for k in range(1, 7)]
        errors = np.zeros(len(times))
        for index, t in enumerate(times):
            data.qpos[:] = states["qpos"][index]
            mujoco.mj_forward(model, data)
            probe.qpos[:] = states["qpos"][index]
            for j, address in enumerate(addresses):
                probe.qpos[address] = np.interp(t, action_times, observed[:, j])
            mujoco.mj_forward(model, probe)
            errors[index] = np.linalg.norm(data.site(site).xpos - probe.site(site).xpos) * 1000
        per_phase = []
        for phase in phases:
            inside = phase_slice(times, phase["start_s"], phase["end_s"])
            if inside.any():
                per_phase.append(
                    {
                        "phase": phase["index"],
                        "label": phase["label"],
                        "rms_mm": float(np.sqrt(np.mean(errors[inside] ** 2))),
                        "max_mm": float(errors[inside].max()),
                    }
                )
        result["arms"][side] = {
            "rms_mm": float(np.sqrt(np.mean(errors**2))),
            "max_mm": float(errors.max()),
            "max_at_s": float(times[int(np.argmax(errors))]),
            "phases": per_phase,
            "series_mm": errors.round(2).tolist(),
        }
        result["available"] = True
    result["note"] = (
        "Forward kinematics of the recorded joint observations versus the simulated grasp site "
        "at the saved frame times; the simulation follows the commands, so this is the real arm's "
        "command-tracking error seen at the gripper, not an object error."
    )
    return result


def _gripper_timing(scene, phases, limits):
    """Recorded gripper close/open events against simulated finger/object contact onsets."""
    replay = read_json(scene.round_dir / "replay_result.json")
    pairs = (replay.get("gripper_contacts") or {}).get("pairs", [])
    rows = []
    for phase in phases:
        after = phase.get("after", "")
        if "close" not in after:
            continue
        arm = "left" if after.startswith("left") else "right" if after.startswith("right") else None
        if arm is None:
            continue
        t_close = phase["start_s"]
        onsets = [
            pair
            for pair in pairs
            if pair["finger_body"].startswith(arm) and abs(pair["first_time_s"] - t_close) <= 3.0
        ]
        if onsets:
            first = min(onsets, key=lambda pair: abs(pair["first_time_s"] - t_close))
            rows.append(
                {
                    "arm": arm,
                    "recorded_close_s": t_close,
                    "sim_contact_s": first["first_time_s"],
                    "object": first["object"],
                    "offset_s": first["first_time_s"] - t_close,
                    "max_normal_force_N": first["max_normal_force_N"],
                }
            )
        else:
            # Older rounds attribute contacts to tracked bodies only; the grasp diagnostics
            # also list child bodies (a tray's tab) but not which arm touched them.
            objects = (replay.get("grasp_diagnostics") or {}).get("objects") or {}
            near = [
                (name, row["first_contact_s"])
                for name, row in objects.items()
                if row.get("first_contact_s") is not None
                and 0 <= row["first_contact_s"] - t_close <= 3.0
            ]
            if near:
                name, first = min(near, key=lambda item: item[1])
                rows.append(
                    {"arm": arm, "recorded_close_s": t_close, "sim_contact_s": first, "object": name,
                     "offset_s": first - t_close, "max_normal_force_N": None,
                     "note": "contact from the grasp diagnostics (arm not attributed)"}
                )  # fmt: skip
                continue
            rows.append(
                {"arm": arm, "recorded_close_s": t_close, "sim_contact_s": None, "object": None,
                 "offset_s": None, "note": "no finger/object contact within 3 s of the recorded close"}
            )  # fmt: skip
    return rows


def dynamic_scorecard(round_dir, masks_dir, output=None, limits=None, workdir=None, progress=None):
    """Score a finished replay round frame by frame against the real masks."""
    scene = round_scene(round_dir)
    config = scene.config
    limits = limits or thresholds()
    stores = mask_sets(masks_dir)
    progress = progress or (lambda _message: None)
    phases, _ = run_phases(scene.run_dir)
    times = scene.states["times"].astype(float)
    with tempfile.TemporaryDirectory(prefix="twin-score-") as temporary:
        work = Path(workdir or temporary)
        cameras = {store.camera for store in stores.values()}
        data0 = mujoco.MjData(scene.model)
        data0.qpos[:] = scene.states["qpos"][0]
        mujoco.mj_forward(scene.model, data0)
        P_by_camera = (
            projections(scene.scene_xml, data0, scene.render, cameras, work) if cameras else {}
        )
        dynamic = {"objects": {}, "by_view": {}}
        static_rows = {}
        with SimScene(
            scene.model, config.scene.tracked_bodies, scene.render.width, scene.render.height
        ) as sim:
            static_rows = _static_rows(sim, data0, stores, P_by_camera, limits)
            videos = {name: video for name, _camera, video in scene.views}
            duration = float(times[-1]) if len(times) else None
            for view, store in stores.items():
                if store.camera not in P_by_camera:
                    continue
                P, _ = P_by_camera[store.camera]
                video = videos.get(view)
                rows = {name: [] for name in sim.tracked}
                z_series = {name: [] for name in sim.tracked}
                baseline_ratio = {}
                data = mujoco.MjData(scene.model)
                for index, t in enumerate(times):
                    data.qpos[:] = scene.states["qpos"][index]
                    mujoco.mj_forward(scene.model, data)
                    frame = video_frame_index(scene.action_times, t, store, video, duration)
                    sim_masks = sim.masks(data, store.camera)
                    poses = sim.poses(data)
                    near_robot = dilate(sim.last_robot_mask, limits.get("arm_margin_px", 30))
                    for name in sim.tracked:
                        z = float(poses[name]["position"][2])
                        z_series[name].append(z)
                        real = store.get(name, frame)
                        row = _compare(real, sim_masks[name], P, z, limits)
                        rows[name].append(
                            _gate_partial(row, name, baseline_ratio, limits, real, near_robot)
                        )
                    if progress and index % 100 == 0:
                        progress(f"{view}: frame {index}/{len(times)}")
                dynamic["by_view"][view] = {
                    name: _object_dynamics(times, rows[name], P, z_series[name], phases, limits)
                    for name in sim.tracked
                }
        robot = _robot_metrics(scene, phases, times, limits)
    robot["gripper_timing"] = _gripper_timing(scene, phases, limits)
    # Headline per object: the top camera when it scored the object, else the next view;
    # a view whose real mask did not overlap the simulated object at frame 0 is left out.
    bad = unreliable_tracks(static_rows)
    for view in ordered_views(dynamic["by_view"]):
        for name, entry in dynamic["by_view"][view].items():
            if (view, name) in bad:
                entry["unreliable"] = True
                continue
            if name not in dynamic["objects"] and entry.get("frames_scored", 0) >= 2:
                dynamic["objects"][name] = {**entry, "view": view}
    flags = []
    for name, entry in dynamic["objects"].items():
        for phase in entry["phases"]:
            error = phase.get("displacement_error_mm")
            if error is not None and error > limits["phase_displacement_mm"]:
                flags.append(f"{name} {phase['label']}: displacement error {error:.0f} mm")
        end = entry.get("end") or {}
        if end.get("position_error_mm", 0) > limits["end_position_mm"]:
            flags.append(f"{name}: end position error {end['position_error_mm']:.0f} mm")
        if (
            end.get("yaw_error_deg") is not None
            and abs(end["yaw_error_deg"]) > limits["end_yaw_deg"]
        ):
            flags.append(f"{name}: end yaw error {end['yaw_error_deg']:.0f} deg")
        lag = entry.get("lag_s")
        if (
            lag is not None
            and abs(lag) > limits["lag_s"]
            and entry["end"]["real_total_displacement_mm"] > 1000 * MOTION_THRESHOLD_M
        ):
            flags.append(f"{name}: motion lag {lag:+.2f} s")
    for side, arm in robot.get("arms", {}).items():
        if arm["rms_mm"] > limits["ee_mm"]:
            flags.append(
                f"{side} arm: end-effector RMS error {arm['rms_mm']:.1f} mm (max {arm['max_mm']:.1f})"
            )
    for row in robot["gripper_timing"]:
        if row.get("offset_s") is None:
            flags.append(
                f"{row['arm']} gripper close at {row['recorded_close_s']:.1f} s: no simulated contact"
            )
        elif abs(row["offset_s"]) > limits["gripper_timing_s"]:
            flags.append(
                f"{row['arm']} gripper close at {row['recorded_close_s']:.1f} s: contact offset {row['offset_s']:+.2f} s"
            )
    worst_phase = max(
        (
            phase["displacement_error_mm"]
            for entry in dynamic["objects"].values()
            for phase in entry["phases"]
            if phase.get("displacement_error_mm") is not None
        ),
        default=None,
    )
    dynamic.update(
        flags=flags,
        displacement_error_mm=worst_phase,
        passed=not flags and bool(dynamic["objects"]),
    )
    if not stores:
        dynamic["note"] = "no real masks: run `ground` first"
    card = {
        "kind": "dynamic",
        "created_at": now(),
        "run_directory": _portable(scene.run_dir),
        "round_directory": _portable(scene.round_dir),
        "masks": _portable(masks_dir) if stores else None,
        "views": sorted(stores),
        "calibration_px": {camera: round(res, 3) for camera, (_, res) in P_by_camera.items()},
        "thresholds": limits,
        "phases": phases,
        "static": {**_static_summary(static_rows, limits), "by_view": static_rows},
        "dynamic": dynamic,
        "robot": robot,
    }
    card["primary"] = primary(card)
    if output:
        output = Path(output)
        write_json(output / "scorecard.json", card)
        (output / "scorecard.md").write_text(render_markdown(card))
    return card


# -------------------------------------------------------------------- summary


def primary(card):
    """The headline numbers and pass flags of a scorecard."""
    static = card.get("static") or {}
    dynamic = card.get("dynamic") or {}
    robot = card.get("robot") or {}
    ee = max((arm["rms_mm"] for arm in robot.get("arms", {}).values()), default=None)
    limits = card.get("thresholds", DEFAULT_THRESHOLDS)
    return {
        "static_position_mm": static.get("position_error_mm"),
        "static_passed": static.get("passed"),
        "phase_displacement_mm": dynamic.get("displacement_error_mm"),
        "dynamic_passed": dynamic.get("passed") if dynamic else None,
        "ee_rms_mm": ee,
        "robot_passed": (ee <= limits["ee_mm"]) if ee is not None else None,
        "flags": list(static.get("flags", [])) + list(dynamic.get("flags", [])),
    }


def _fmt(value, digits=1):
    if value is None:
        return "n/a"
    if isinstance(value, dict):
        return f"{value['median']:.{digits}f} (max {value['max']:.{digits}f}, n={value['count']})"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(card):
    lines = [f"# Alignment scorecard ({card['kind']})"]
    if card.get("run_directory"):
        lines.append(f"- run: {card['run_directory']}")
    if card.get("config"):
        lines.append(f"- config: {card['config']}")
    lines.append(f"- views with real masks: {', '.join(card.get('views') or []) or 'none'}")
    if card.get("calibration_px"):
        lines.append(
            "- camera calibration residual: "
            + ", ".join(f"{c} {r} px" for c, r in card["calibration_px"].items())
        )
    static = card.get("static") or {}
    lines += ["", "## Static (initial scene vs real first frame)"]
    if static.get("objects"):
        lines.append(
            "| object | view | position error mm | yaw error deg | IoU | size ratio | visible |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for name, row in static["objects"].items():
            lines.append(
                f"| {name} | {row['view']} | {row['position_error_mm']:.1f} | "
                f"{_fmt(row.get('yaw_error_deg'))} | {row['iou']:.2f} | {row['size_ratio']:.2f} | "
                f"{row['visible_fraction']:.0%} |"
            )
    else:
        lines.append("- " + static.get("note", "no object could be scored"))
    skipped = [
        f"{name} ({row['skipped']})"
        for rows in (static.get("by_view") or {}).values()
        for name, row in rows.items()
        if "skipped" in row
    ]
    if skipped:
        lines.append("- skipped: " + "; ".join(sorted(set(skipped))))
    for name, row in (static.get("references") or {}).items():
        lines.append(
            f"- reference {name}: offset {row['centroid_error_px']:.1f} px, IoU {row['iou']:.2f}"
        )
    dynamic = card.get("dynamic")
    if dynamic is not None:
        lines += ["", "## Dynamic (replay vs real video, per phase)"]
        if dynamic.get("objects"):
            lines.append(
                "| object | phase | frames | position error mm | real move mm | sim move mm | displacement error mm |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | --- |")
            for name, entry in dynamic["objects"].items():
                for phase in entry["phases"]:
                    lines.append(
                        f"| {name} | {phase['label']} | {phase['frames_scored']} | "
                        f"{_fmt(phase.get('position_error_mm'))} | {_fmt(phase.get('real_displacement_mm'), 0)} | "
                        f"{_fmt(phase.get('sim_displacement_mm'), 0)} | {_fmt(phase.get('displacement_error_mm'), 0)} |"
                    )
            for name, entry in dynamic["objects"].items():
                end = entry.get("end") or {}
                lines.append(
                    f"- {name}: coverage {entry['coverage']:.0%}; end position error {_fmt(end.get('position_error_mm'))} mm, "
                    f"end yaw error {_fmt(end.get('yaw_error_deg'))} deg; real moved {_fmt(end.get('real_total_displacement_mm'), 0)} mm, "
                    f"sim moved {_fmt(end.get('sim_total_displacement_mm'), 0)} mm; lag {_fmt(entry.get('lag_s'), 2)} s; "
                    f"onset real/sim {_fmt(entry.get('real_onset_s'))}/{_fmt(entry.get('sim_onset_s'))} s; "
                    f"stop real/sim {_fmt(entry.get('real_stop_s'))}/{_fmt(entry.get('sim_stop_s'))} s"
                )
        else:
            lines.append("- " + dynamic.get("note", "no object could be scored"))
    robot = card.get("robot")
    if robot is not None:
        lines += ["", "## Robot (recorded joints vs simulation)"]
        if robot.get("available"):
            for side, arm in robot["arms"].items():
                lines.append(
                    f"- {side} grasp site: RMS {arm['rms_mm']:.1f} mm, max {arm['max_mm']:.1f} mm at {arm['max_at_s']:.1f} s; per phase "
                    + ", ".join(f"p{p['phase']} {p['rms_mm']:.1f}" for p in arm["phases"])
                )
        else:
            lines.append(
                f"- end-effector error unavailable: {robot.get('reason', 'no observations')}"
            )
        for row in robot.get("gripper_timing", []):
            if row.get("offset_s") is None:
                lines.append(
                    f"- {row['arm']} close at {row['recorded_close_s']:.1f} s: {row.get('note')}"
                )
            else:
                lines.append(
                    f"- {row['arm']} close at {row['recorded_close_s']:.1f} s: first simulated contact "
                    f"{row['sim_contact_s']:.2f} s with {row['object']} ({row['offset_s']:+.2f} s"
                    + (
                        f", {row['max_normal_force_N']:.1f} N)"
                        if row.get("max_normal_force_N") is not None
                        else ")"
                    )
                )
    flags = card.get("primary", {}).get("flags", [])
    lines += [
        "",
        "## Flags",
        *(["- " + f for f in flags] or ["- none: every scored metric is within its threshold"]),
    ]
    return "\n".join(lines) + "\n"


def load_scorecard(path):
    path = Path(path)
    if path.is_dir():
        path = path / "scorecard.json"
    return json.loads(path.read_text())

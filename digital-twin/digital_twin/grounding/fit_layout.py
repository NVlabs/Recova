# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fit the initial object poses of a twin to the real first frame, numerically.

    python -m digital_twin.autobuild fit-layout --config <twin>/config.json [--write]

Each tracked object (or group of touching objects, moved as one unit) gets a
planar correction (dx, dy, dyaw) that maximises the silhouette IoU between the
twin's rendered mask and the real mask in the selected views. The fit starts
from the closed-form centroid and principal-axis offsets and refines them with
a pattern search of a few dozen renders. The result is a fitted layout.json
(positions keep their z, quaternions turn about z) plus the residuals before
and after, so the agent can rebuild the folder and read numbers instead of
pixels.
"""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from ..autobuild.twin import relative_to_root
from ..storage import now, read_json, write_json
from . import DEFAULT_THRESHOLDS
from .hooks import ensure_masks, twin_folder_of
from .metrics import axis_difference_deg, iou, mask_stats, plane_offset
from .scene import compile_initial, projections
from .sim import SimScene, quaternion_multiply, yaw_quaternion

STEPS_M = (0.008, 0.004, 0.002, 0.001)
STEPS_DEG = (8.0, 4.0, 2.0, 1.0)
TOUCH_DISTANCE_M = 0.003
MAX_SWEEPS = 6


def touching_groups(model, data, names):
    """Objects whose geoms are within TOUCH_DISTANCE_M of each other form one rigid group."""
    scene = SimScene(model, names, 16, 16)  # only the geom bookkeeping is used
    parent = {name: name for name in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    fromto = np.zeros(6)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            close = False
            for ga in scene.object_geoms[a]:
                for gb in scene.object_geoms[b]:
                    if (
                        mujoco.mj_geomDistance(
                            model, data, int(ga), int(gb), TOUCH_DISTANCE_M, fromto
                        )
                        < TOUCH_DISTANCE_M
                    ):
                        close = True
                        break
                if close:
                    break
            if close:
                parent[find(a)] = find(b)
    groups = {}
    for name in names:
        groups.setdefault(find(name), []).append(name)
    return list(groups.values())


def _apply(sim, data, base, members, leader, dxy, dyaw):
    """Move `members` rigidly: rotate about the leader's base position by dyaw, shift by dxy."""
    rotation = yaw_quaternion(dyaw)
    cos, sin = np.cos(dyaw), np.sin(dyaw)
    pivot = base[leader]["position"][:2]
    for name in members:
        position = base[name]["position"].copy()
        offset = position[:2] - pivot
        position[:2] = (
            pivot
            + np.array([cos * offset[0] - sin * offset[1], sin * offset[0] + cos * offset[1]])
            + dxy
        )
        quaternion = quaternion_multiply(rotation, base[name]["quaternion"])
        sim.set_pose(data, name, position=position, quaternion=quaternion)
    mujoco.mj_forward(sim.model, data)


CENTROID_WEIGHT = 1 / 50  # 5 px of centroid offset cost as much as 0.1 of IoU
MAX_TURN_DEG = 45.0  # larger turns (a flipped box) are the agent's decision, not the fitter's


def _score(sim, data, leader, targets):
    """Mean of (1 - IoU) plus a centroid-offset term, over the views."""
    total = 0.0
    for camera, real in targets:
        rendered = sim.masks(data, camera, with_full=False, names=[leader])[leader]["visible"]
        stats_real, stats_sim = mask_stats(real), mask_stats(rendered)
        offset = (
            float(np.linalg.norm(np.subtract(stats_real["centroid_px"], stats_sim["centroid_px"])))
            if stats_real and stats_sim
            else 1e3
        )
        total += 1.0 - iou(real, rendered) + CENTROID_WEIGHT * offset
    return total / len(targets)


def _residual(sim, data, leader, targets, P_by_camera, limits):
    camera, real = targets[0]
    rendered = sim.masks(data, camera, with_full=False, names=[leader])[leader]["visible"]
    stats_real, stats_sim = mask_stats(real), mask_stats(rendered)
    if stats_real is None or stats_sim is None:
        return {"iou": 0.0}
    z = float(data.body(leader).xpos[2])
    offset = plane_offset(
        P_by_camera[camera][0], stats_real["centroid_px"], stats_sim["centroid_px"], z
    )
    row = {
        "iou": iou(real, rendered),
        "centroid_error_px": float(
            np.linalg.norm(np.subtract(stats_real["centroid_px"], stats_sim["centroid_px"]))
        ),
        "position_error_mm": float(np.linalg.norm(offset) * 1000),
    }
    if (
        stats_real["elongation"] >= limits["min_elongation_for_yaw"]
        and stats_sim["elongation"] >= limits["min_elongation_for_yaw"]
    ):
        row["yaw_error_deg"] = axis_difference_deg(stats_real["axis_deg"], stats_sim["axis_deg"])
    return row


def fit_layout(config_path, layout_path=None, output=None, write=False, views=("main",), objects=None,
               progress=None, masks=None, limits=None, allow_flip=False, max_turn_deg=MAX_TURN_DEG):  # fmt: skip
    config_path = Path(config_path).resolve()
    twin = twin_folder_of(config_path)
    layout_path = Path(layout_path) if layout_path else twin / "layout.json"
    if not layout_path.is_file():
        raise FileNotFoundError(
            f"{layout_path} not found; the fit updates a layout.json with an `objects` block"
        )
    layout = read_json(layout_path)
    if not isinstance(layout.get("objects"), dict):
        raise ValueError(f"{layout_path} has no `objects` block")
    limits = limits or dict(DEFAULT_THRESHOLDS)
    progress = progress or (lambda _m: None)
    folder = (
        Path(masks)
        if masks
        else ensure_masks(config_path, twin, first_frame_only=True, progress=progress)
    )
    from .ground import mask_sets

    stores = {v: s for v, s in mask_sets(folder).items() if v in views} if folder else {}
    if not stores:
        raise RuntimeError(
            "no real masks for the requested views; run `ground --first-frame-only` first"
        )
    result = {
        "config": str(config_path),
        "layout": str(layout_path),
        "views": sorted(stores),
        "groups": [],
        "objects": {},
    }
    with tempfile.TemporaryDirectory(prefix="twin-fit-") as temporary:
        scene = compile_initial(config_path, temporary)
        config = scene.config
        names = [n for n in config.scene.tracked_bodies if n in layout["objects"]]
        if objects:
            names = [n for n in names if n in objects]
        cameras = {store.camera for store in stores.values()}
        P_by_camera = projections(
            scene.scene_xml, scene.data, config.render, cameras, Path(temporary) / "cams"
        )
        with SimScene(
            scene.model, config.scene.tracked_bodies, config.render.width, config.render.height
        ) as sim:
            data = mujoco.MjData(sim.model)
            data.qpos[:] = scene.data.qpos
            mujoco.mj_forward(sim.model, data)
            base = {
                name: {
                    "position": data.body(name).xpos.copy(),
                    "quaternion": data.body(name).xquat.copy(),
                }
                for name in config.scene.tracked_bodies
            }
            movable = [n for n in names if sim.free_joint_address(n) is not None]
            groups = [g for g in touching_groups(sim.model, data, movable) if g]
            for members in groups:
                targets_by = {}
                for name in members:
                    targets = []
                    for store in stores.values():
                        real = store.get(name, 0)
                        full = sim.masks(data, store.camera, names=[name])[name]
                        if (
                            real is not None
                            and int(real.sum()) >= limits["min_mask_pixels"]
                            and full.get("exposed_fraction", full["visible_fraction"])
                            >= limits["min_visible_fraction"]
                            and int(full["visible"].sum()) >= limits["min_mask_pixels"]
                        ):
                            targets.append((store.camera, real))
                    if targets:
                        targets_by[name] = targets
                if not targets_by:
                    result["groups"].append({"members": members, "skipped": "no usable real mask"})
                    continue
                leader = max(targets_by, key=lambda n: int(targets_by[n][0][1].sum()))
                targets = targets_by[leader]
                before = _residual(sim, data, leader, targets, P_by_camera, limits)
                camera, real = targets[0]
                rendered = sim.masks(data, camera, with_full=False, names=[leader])[leader][
                    "visible"
                ]
                stats_real, stats_sim = mask_stats(real), mask_stats(rendered)
                z = float(data.body(leader).xpos[2])
                dxy0 = plane_offset(
                    P_by_camera[camera][0], stats_real["centroid_px"], stats_sim["centroid_px"], z
                )
                candidates = [0.0]
                if "yaw_error_deg" in before:
                    # The image angle maps to a world yaw with a camera-dependent sign, and
                    # the principal axis is ambiguous by 180 degrees: try all four starts.
                    axis = np.radians(before["yaw_error_deg"])
                    candidates = [axis, -axis, axis + np.pi, -axis + np.pi]
                    if not allow_flip:
                        candidates = [
                            c
                            for c in candidates
                            if abs((c + np.pi) % (2 * np.pi) - np.pi) <= np.radians(max_turn_deg)
                        ] or [0.0]
                best = None
                for yaw0 in candidates:
                    dxy, dyaw = np.array(dxy0, float), float(yaw0)
                    _apply(sim, data, base, members, leader, dxy, dyaw)
                    score = _score(sim, data, leader, targets)
                    for step_m, step_deg in zip(STEPS_M, STEPS_DEG, strict=True):
                        for _sweep in range(MAX_SWEEPS):
                            improved = False
                            moves = [(np.array([step_m, 0.0]), 0.0), (np.array([-step_m, 0.0]), 0.0),
                                     (np.array([0.0, step_m]), 0.0), (np.array([0.0, -step_m]), 0.0)]  # fmt: skip
                            if "yaw_error_deg" in before:
                                moves += [
                                    (np.zeros(2), np.radians(step_deg)),
                                    (np.zeros(2), -np.radians(step_deg)),
                                ]
                            for move_xy, move_yaw in moves:
                                _apply(
                                    sim, data, base, members, leader, dxy + move_xy, dyaw + move_yaw
                                )
                                trial = _score(sim, data, leader, targets)
                                if trial < score - 1e-6:
                                    score, dxy, dyaw, improved = (
                                        trial,
                                        dxy + move_xy,
                                        dyaw + move_yaw,
                                        True,
                                    )
                            if not improved:
                                break
                    if best is None or score < best[0]:
                        best = (score, dxy.copy(), dyaw)
                score, dxy, dyaw = best
                _apply(sim, data, base, members, leader, dxy, dyaw)
                after = _residual(sim, data, leader, targets, P_by_camera, limits)
                # Keep the group where it was fitted for the next groups (they may touch it).
                for name in members:
                    base[name] = {
                        "position": data.body(name).xpos.copy(),
                        "quaternion": data.body(name).xquat.copy(),
                    }
                    result["objects"][name] = {
                        "group_leader": leader,
                        "delta_xy_mm": [float(dxy[0] * 1000), float(dxy[1] * 1000)],
                        "delta_yaw_deg": float(np.degrees(dyaw)),
                        "position": base[name]["position"].round(5).tolist(),
                        "quaternion": base[name]["quaternion"].round(6).tolist(),
                    }
                result["groups"].append(
                    {"members": members, "leader": leader, "before": before, "after": after,
                     "delta_xy_mm": [float(dxy[0] * 1000), float(dxy[1] * 1000)], "delta_yaw_deg": float(np.degrees(dyaw)),
                     "views": [c for c, _ in targets]}
                )  # fmt: skip
                progress(
                    f"{leader} (+{len(members) - 1}): shift {dxy[0] * 1000:+.1f}, {dxy[1] * 1000:+.1f} mm, "
                    f"turn {np.degrees(dyaw):+.1f} deg; IoU {before['iou']:.2f} -> {after['iou']:.2f}, "
                    f"position error {before.get('position_error_mm', float('nan')):.1f} -> {after.get('position_error_mm', float('nan')):.1f} mm"
                )
    fitted = copy.deepcopy(layout)
    changed = []
    for name, entry in result["objects"].items():
        if name not in fitted["objects"]:
            continue
        original = fitted["objects"][name]
        position = list(original["position"])
        position[0], position[1] = entry["position"][0], entry["position"][1]
        quaternion = quaternion_multiply(
            yaw_quaternion(np.radians(entry["delta_yaw_deg"])),
            np.asarray(original["quaternion"], float),
        )
        fitted["objects"][name] = {**original, "position": [round(v, 5) for v in position],
                                   "quaternion": [round(float(v), 6) for v in quaternion]}  # fmt: skip
        changed.append(
            f"{name} {entry['delta_xy_mm'][0]:+.1f}/{entry['delta_xy_mm'][1]:+.1f} mm, {entry['delta_yaw_deg']:+.1f} deg"
        )
    note = (
        f"Initial poses fitted numerically to the real first frame on {now()[:10]} (fit-layout, "
        f"views {', '.join(sorted(stores))}): " + "; ".join(changed) + "."
    )
    if changed:
        fitted["evidence"] = (str(fitted.get("evidence", "")).rstrip() + " " + note).strip()
    fitted["fit"] = {
        "created_at": now(),
        "groups": result["groups"],
        "masks": relative_to_root(folder),
    }
    output = Path(output) if output else twin / "build" / "work" / "fit" / "layout_fitted.json"
    write_json(output, fitted)
    result["fitted_layout"] = str(output)
    if write:
        write_json(layout_path, fitted)
        result["layout_written"] = str(layout_path)
    result["note"] = (
        "Rebuild the task folder with its builder (the layout file only holds the poses); "
        "then `preview` and `score --config` to confirm the residuals."
    )
    return result

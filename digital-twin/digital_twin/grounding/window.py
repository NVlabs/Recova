# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Re-simulate a window of a finished round from its saved state, with knob changes.

    python -m digital_twin.autobuild window runs/<id>/round_001 --start 14 --duration 5 \
        --set sleeve_table_friction=0.4

The saved states of a round hold the full physics state at every video frame,
so a hypothesis can be tested on the seconds around a divergence in a few
seconds of compute instead of a full replay. The baseline window (no change)
is re-simulated too: its deviation from the saved states shows how exactly
the window reproduces the round, and the candidate is scored against the real
masks in the same way as a full scorecard.
"""

from __future__ import annotations

import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from ..autobuild.twin import relative_to_root
from ..replay.simulate import TIME_EPSILON, control_at
from ..scene.mjcf import format_vector
from ..storage import read_json, write_json
from .curve import alignment_dir
from .ground import mask_sets
from .hooks import _twin_of_run, masks_dir
from .metrics import summarize
from .scene import projections, round_scene, video_frame_index
from .scorecard import _compare, _series_xy, thresholds
from .sim import SimScene

KNOB_BOUNDS = {
    "sleeve_table_friction": (0.05, 1.5),
    "paper_fold_height_m": (0.010, 0.030),
    "geom_friction": (0.05, 2.0),
    "pair_friction": (0.05, 2.0),
    "body_mass_scale": (0.2, 5.0),
}
KNOB_LAYOUT_FIELDS = {
    "sleeve_table_friction": "packaging_revision.sleeve_table_sliding_friction",
    "paper_fold_height_m": "packaging_revision.paper_fold_height_m",
}


def parse_knobs(items):
    """{knob: value} from "name=value" strings."""
    knobs = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"knob {item!r} must look like name=value")
        name, value = item.split("=", 1)
        knobs[name.strip()] = float(value)
    return knobs


def knob_bounds(name):
    base = name.split(":")[0]
    if base not in KNOB_BOUNDS:
        raise ValueError(f"unknown knob {name!r}; known: {sorted(KNOB_BOUNDS)}")
    return KNOB_BOUNDS[base]


def apply_knobs(root, knobs):
    """Apply knob values to an MJCF tree; returns a list of change descriptions."""
    changes = []
    for name, value in knobs.items():
        low, high = knob_bounds(name)
        if not low <= value <= high:
            raise ValueError(f"{name}={value} outside its bounds {low}-{high}")
        base, _, target = name.partition(":")
        if base == "sleeve_table_friction":
            contact = root.find("contact")
            if contact is None:
                contact = ET.SubElement(root, "contact")
            pair = contact.find("pair[@name='sleeve_on_worktop']")
            if pair is None:
                if (
                    root.find(".//geom[@name='worktop']") is None
                    or root.find(".//geom[@name='sleeve_bottom']") is None
                ):
                    raise ValueError(
                        "sleeve_table_friction needs the pencil-box worktop and sleeve_bottom geoms"
                    )
                pair = ET.SubElement(contact, "pair", name="sleeve_on_worktop", geom1="worktop", geom2="sleeve_bottom",
                                     condim="4", solref=".004 1", solimp=".95 .99 .001")  # fmt: skip
            pair.set("friction", f"{value} {value} .002 .00005 .00005")
            changes.append(f"contact pair sleeve_on_worktop sliding friction = {value}")
        elif base == "paper_fold_height_m":
            fold = root.find(".//geom[@name='tray_tab_fold']")
            if fold is None:
                raise ValueError("paper_fold_height_m needs the pencil-box tray_tab_fold geom")
            size, pos = (np.fromstring(fold.get(attr), sep=" ") for attr in ("size", "pos"))
            mass_per_height = float(fold.get("mass")) / (2 * size[2])
            size[2] = pos[2] = value / 2
            fold.set("size", format_vector(size))
            fold.set("pos", format_vector(pos))
            fold.set("mass", str(mass_per_height * value))
            changes.append(f"paper fold height = {value * 1000:g} mm")
        elif base in {"geom_friction", "pair_friction"}:
            element = "geom" if base == "geom_friction" else "pair"
            node = root.find(f".//{element}[@name='{target}']")
            if node is None:
                raise ValueError(f"no {element} named {target!r}")
            current = np.fromstring(node.get("friction", "1 0.005 0.0001"), sep=" ")
            if element == "pair":
                current = current if len(current) == 5 else np.array([1, 1, 0.005, 0.0001, 0.0001])
                current[0] = current[1] = value
            else:
                current[0] = value
            node.set("friction", format_vector(current))
            changes.append(f"{element} {target} sliding friction = {value}")
        elif base == "body_mass_scale":
            body = root.find(f".//body[@name='{target}']")
            if body is None:
                raise ValueError(f"no body named {target!r}")
            scaled = 0
            for geom in body.findall("geom"):
                if geom.get("mass") is not None:
                    geom.set("mass", str(float(geom.get("mass")) * value))
                    scaled += 1
            inertial = body.find("inertial")
            if inertial is not None and inertial.get("mass") is not None:
                inertial.set("mass", str(float(inertial.get("mass")) * value))
                scaled += 1
            if not scaled:
                raise ValueError(f"body {target!r} has no explicit masses to scale")
            changes.append(f"body {target} mass x {value}")
    return changes


def modified_model(round_dir, knobs, workdir):
    """Compile the round's model with `knobs` applied into `workdir`; returns (model, xml path)."""
    round_dir = Path(round_dir)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    assets = workdir / "assets"
    if not assets.exists() and (round_dir / "assets").is_dir():
        assets.symlink_to((round_dir / "assets").resolve(), target_is_directory=True)
    root = ET.parse(round_dir / "model.xml").getroot()
    changes = apply_knobs(root, knobs)
    path = workdir / "model.xml"
    ET.ElementTree(root).write(path, encoding="unicode")
    return mujoco.MjModel.from_xml_path(str(path)), path, changes


def resimulate(scene, model, start_s, duration_s, interpolation=None):
    """Step `model` from the saved state nearest `start_s` for `duration_s`; returns saved-cadence states.

    The step schedule repeats the replay's (every action sample and video frame
    is hit exactly), so an unchanged model reproduces the round up to solver
    warm-start differences.
    """
    states = scene.states
    times = states["times"].astype(float)
    start_index = int(np.argmin(np.abs(times - start_s)))
    end_s = min(float(times[-1]), float(times[start_index]) + duration_s)
    recorded = read_json(scene.round_dir / "replay_config.json")
    interpolation = interpolation or recorded["replay"].get("interpolation", "hold")
    base_dt = float(recorded.get("physics_timestep_s") or model.opt.timestep)
    data = mujoco.MjData(model)
    data.qpos[:] = states["qpos"][start_index]
    data.qvel[:] = states["qvel"][start_index]
    data.time = float(times[start_index])
    actuator_ids = np.arange(model.nu)
    action_times, controls = scene.action_times, scene.controls
    frame_times = times[(times > data.time + TIME_EPSILON) & (times <= end_s + TIME_EPSILON)]
    events = sorted(
        set(
            action_times[(action_times > data.time) & (action_times <= end_s)].tolist()
            + frame_times.tolist()
        )
    )
    frame_set = set(frame_times.tolist())
    data.ctrl[actuator_ids] = control_at(action_times, controls, data.time, interpolation)
    mujoco.mj_forward(model, data)
    out_times, out_qpos, out_qvel = [data.time], [data.qpos.copy()], [data.qvel.copy()]
    for target in events:
        while data.time < target - TIME_EPSILON:
            data.ctrl[actuator_ids] = control_at(action_times, controls, data.time, interpolation)
            model.opt.timestep = min(base_dt, target - data.time)
            mujoco.mj_step(model, data)
            if not np.isfinite(data.qpos).all():
                raise RuntimeError("the window became unstable")
        data.ctrl[actuator_ids] = control_at(action_times, controls, target, interpolation)
        mujoco.mj_forward(model, data)
        if target in frame_set:
            out_times.append(float(data.time))
            out_qpos.append(data.qpos.copy())
            out_qvel.append(data.qvel.copy())
    model.opt.timestep = base_dt
    return {"times": np.asarray(out_times), "qpos": np.asarray(out_qpos), "qvel": np.asarray(out_qvel),
            "start_index": start_index}  # fmt: skip


def _object_window_metrics(sim, model, states, stores, P_by_camera, scene, limits, names):
    """Per-object displacement error and mean position error over a window, per view."""
    videos = {name: video for name, _camera, video in scene.views}
    duration = float(scene.states["times"][-1])
    times = states["times"]
    from .scorecard import ordered_views

    result = {}
    data = mujoco.MjData(model)
    for view in ordered_views(stores):
        store = stores[view]
        if store.camera not in P_by_camera:
            continue
        P, _ = P_by_camera[store.camera]
        rows = {name: [] for name in names}
        z_series = {name: [] for name in names}
        for index, t in enumerate(times):
            data.qpos[:] = states["qpos"][index]
            mujoco.mj_forward(model, data)
            frame = video_frame_index(scene.action_times, t, store, videos.get(view), duration)
            masks = sim.masks(data, store.camera)
            poses = sim.poses(data)
            for name in names:
                z = float(poses[name]["position"][2])
                z_series[name].append(z)
                rows[name].append(_compare(store.get(name, frame), masks[name], P, z, limits))
        for name in names:
            real_xy, sim_xy = _series_xy(rows[name], P, z_series[name])
            valid = np.isfinite(real_xy[:, 0])
            entry = {"frames_scored": int(valid.sum()), "view": view}
            if valid.sum() >= 2:
                first, last = np.flatnonzero(valid)[[0, -1]]
                real_move, sim_move = real_xy[last] - real_xy[first], sim_xy[last] - sim_xy[first]
                errors = [
                    row["position_error_mm"] for row in rows[name] if row and "skipped" not in row
                ]
                entry.update(
                    real_displacement_mm=float(np.linalg.norm(real_move) * 1000),
                    sim_displacement_mm=float(np.linalg.norm(sim_move) * 1000),
                    displacement_error_mm=float(np.linalg.norm(real_move - sim_move) * 1000),
                    position_error_mm=summarize(errors),
                    end_position_error_mm=float(errors[-1]),
                )
            if name not in result:
                result[name] = entry
    return result


def window_score(round_dir, start_s, duration_s, knobs=None, twin_folder=None, output=None, render=False,
                 progress=None, objects=None, scene=None, stores=None, P_by_camera=None):  # fmt: skip
    """Score a window of `round_dir` with and without `knobs`; returns the comparison."""
    round_dir = Path(round_dir).resolve()
    run_dir = round_dir.parent
    twin_folder = Path(twin_folder) if twin_folder else _twin_of_run(run_dir)
    knobs = dict(knobs or {})
    limits = thresholds(twin_folder)
    progress = progress or (lambda _m: None)
    scene = scene or round_scene(round_dir)
    names = list(objects or scene.config.scene.tracked_bodies)
    stores = stores if stores is not None else mask_sets(masks_dir(twin_folder))
    with tempfile.TemporaryDirectory(prefix="twin-window-") as temporary:
        work = Path(temporary)
        if P_by_camera is None:
            data0 = mujoco.MjData(scene.model)
            data0.qpos[:] = scene.states["qpos"][0]
            mujoco.mj_forward(scene.model, data0)
            cameras = {store.camera for store in stores.values()}
            P_by_camera = (
                projections(scene.scene_xml, data0, scene.render, cameras, work / "cams")
                if cameras
                else {}
            )
        baseline_model = mujoco.MjModel.from_xml_path(str(round_dir / "model.xml"))
        baseline = resimulate(scene, baseline_model, start_s, duration_s)
        # Reproduction check: the baseline window against the saved states it should repeat.
        k = baseline["start_index"]
        n = len(baseline["times"])
        saved = scene.states["qpos"][k : k + n]
        with SimScene(
            baseline_model,
            scene.config.scene.tracked_bodies,
            scene.render.width,
            scene.render.height,
        ) as sim:
            deviations = []
            for name in names:
                address = sim.free_joint_address(name)
                if address is not None and len(saved) == n:
                    deviations.append(
                        float(
                            np.abs(
                                saved[:, address : address + 3]
                                - baseline["qpos"][:, address : address + 3]
                            ).max()
                            * 1000
                        )
                    )
            reproduction_mm = max(deviations) if deviations else None
            baseline_metrics = (
                _object_window_metrics(
                    sim, baseline_model, baseline, stores, P_by_camera, scene, limits, names
                )
                if stores
                else {}
            )
        candidate_metrics, changes, candidate = {}, [], None
        if knobs:
            model, _xml, changes = modified_model(round_dir, knobs, work / "candidate")
            candidate = resimulate(scene, model, start_s, duration_s)
            with SimScene(
                model, scene.config.scene.tracked_bodies, scene.render.width, scene.render.height
            ) as sim:
                candidate_metrics = (
                    _object_window_metrics(
                        sim, model, candidate, stores, P_by_camera, scene, limits, names
                    )
                    if stores
                    else {}
                )

        # Object motion inside the window regardless of masks (always available).
        def moved(states_):
            out = {}
            with SimScene(baseline_model, scene.config.scene.tracked_bodies, 16, 16) as sim:
                for name in names:
                    address = sim.free_joint_address(name)
                    if address is not None:
                        out[name] = float(
                            np.linalg.norm(
                                states_["qpos"][-1, address : address + 2]
                                - states_["qpos"][0, address : address + 2]
                            )
                            * 1000
                        )
            return out

        result = {
            "round_directory": relative_to_root(round_dir),
            "window": {
                "start_s": float(baseline["times"][0]),
                "end_s": float(baseline["times"][-1]),
                "frames": n,
            },
            "knobs": knobs,
            "changes": changes,
            "reproduction_error_mm": reproduction_mm,
            "baseline": {"objects": baseline_metrics, "sim_moved_mm": moved(baseline)},
            "candidate": {"objects": candidate_metrics, "sim_moved_mm": moved(candidate)}
            if candidate is not None
            else None,
            "views": sorted(stores),
        }
        if candidate_metrics:
            deltas = {}
            for name in names:
                b, c = baseline_metrics.get(name, {}), candidate_metrics.get(name, {})
                if "displacement_error_mm" in b and "displacement_error_mm" in c:
                    deltas[name] = {
                        "displacement_error_mm": [
                            b["displacement_error_mm"],
                            c["displacement_error_mm"],
                        ],
                        "improvement_mm": b["displacement_error_mm"] - c["displacement_error_mm"],
                    }
            result["delta"] = deltas
            result["objective"] = {
                "baseline_mm": max(
                    (v["displacement_error_mm"][0] for v in deltas.values()), default=None
                ),
                "candidate_mm": max(
                    (v["displacement_error_mm"][1] for v in deltas.values()), default=None
                ),
            }
        if not stores:
            result["note"] = (
                "no real masks: only the simulated motion is reported (run `ground` first)"
            )
        if output is None and twin_folder:
            output = alignment_dir(twin_folder) / run_dir.name / "windows"
        if output:
            output = Path(output)
            output.mkdir(parents=True, exist_ok=True)
            existing = sorted(output.glob("window_*.json"))
            path = output / f"window_{len(existing) + 1:03d}.json"
            write_json(path, result)
            result["file"] = relative_to_root(path)
    return result

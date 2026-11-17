# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded search of one knob on a window's displacement error.

    python -m digital_twin.autobuild search runs/<id>/round_001 --knob sleeve_table_friction \
        --start 14 --duration 6 [--bounds 0.1 1.0] [--objects pencil_tray]

A coarse grid over the bounds, then a finer grid around the best value: about
a dozen windows of a few seconds each. The objective is the worst per-object
displacement error against the real masks inside the window (the same number
the scorecard reports per phase). The result names the best value, the whole
table, and the layout field the value maps to when there is one, so the change
stays traceable.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from ..autobuild.twin import relative_to_root
from ..storage import write_json
from .curve import alignment_dir
from .ground import mask_sets
from .hooks import _twin_of_run, masks_dir
from .scene import projections, round_scene
from .window import KNOB_LAYOUT_FIELDS, knob_bounds, window_score


def search_knob(round_dir, knob, start_s, duration_s, bounds=None, objects=None, points=7, rounds=2,
                twin_folder=None, output=None, progress=None):  # fmt: skip
    round_dir = Path(round_dir).resolve()
    run_dir = round_dir.parent
    twin_folder = Path(twin_folder) if twin_folder else _twin_of_run(run_dir)
    low, high = bounds or knob_bounds(knob)
    progress = progress or (lambda _m: None)
    scene = round_scene(round_dir)
    stores = mask_sets(masks_dir(twin_folder))
    if not stores:
        raise RuntimeError("no real masks for this twin; run `ground` first")
    data0 = mujoco.MjData(scene.model)
    data0.qpos[:] = scene.states["qpos"][0]
    mujoco.mj_forward(scene.model, data0)
    import tempfile

    with tempfile.TemporaryDirectory(prefix="twin-search-") as temporary:
        P_by_camera = projections(
            scene.scene_xml,
            data0,
            scene.render,
            {s.camera for s in stores.values()},
            Path(temporary) / "cams",
        )
        table = []
        evaluated = {}

        def objective(value):
            value = float(np.clip(value, low, high))
            key = round(value, 6)
            if key in evaluated:
                return evaluated[key]
            result = window_score(
                round_dir, start_s, duration_s, knobs={knob: value}, twin_folder=twin_folder, output=False,
                objects=objects, scene=scene, stores=stores, P_by_camera=P_by_camera,
            )  # fmt: skip
            score = (result.get("objective") or {}).get("candidate_mm")
            row = {
                "value": value,
                "objective_mm": score,
                "sim_moved_mm": (result.get("candidate") or {}).get("sim_moved_mm"),
                "changes": result.get("changes"),
            }
            table.append(row)
            evaluated[key] = score if score is not None else np.inf
            progress(f"{knob}={value:.4g}: {score if score is None else round(score, 1)} mm")
            return evaluated[key]

        grid = np.linspace(low, high, points)
        scores = [objective(v) for v in grid]
        best = float(grid[int(np.argmin(scores))])
        span = (high - low) / (points - 1)
        for _ in range(max(rounds - 1, 0)):
            lo, hi = max(low, best - span), min(high, best + span)
            grid = np.linspace(lo, hi, points)
            scores = [objective(v) for v in grid]
            best = float(grid[int(np.argmin(scores))])
            span = (hi - lo) / (points - 1)
        baseline = window_score(round_dir, start_s, duration_s, knobs={}, twin_folder=twin_folder, output=False,
                                objects=objects, scene=scene, stores=stores, P_by_camera=P_by_camera)  # fmt: skip
    baseline_mm = max(
        (
            o.get("displacement_error_mm")
            for o in (baseline.get("baseline") or {}).get("objects", {}).values()
            if o.get("displacement_error_mm") is not None
        ),
        default=None,
    )
    result = {
        "round_directory": relative_to_root(round_dir),
        "knob": knob,
        "bounds": [low, high],
        "window": baseline.get("window"),
        "objects": objects or scene.config.scene.tracked_bodies,
        "baseline_objective_mm": baseline_mm,
        "best_value": best,
        "best_objective_mm": float(evaluated[round(best, 6)])
        if np.isfinite(evaluated[round(best, 6)])
        else None,
        "table": sorted(table, key=lambda r: r["value"]),
        "layout_field": KNOB_LAYOUT_FIELDS.get(knob.split(":")[0]),
        "evaluations": len(evaluated),
        "note": "A value is evidence only together with the window it was fitted on; confirm with a full replay "
        "and check that the other phases do not regress (the scorecard flags them).",
    }
    output = Path(output) if output else alignment_dir(twin_folder) / run_dir.name / "searches"
    output.mkdir(parents=True, exist_ok=True)
    path = (
        output
        / f"search_{knob.replace(':', '_')}_{len(list(output.glob('search_*.json'))) + 1:02d}.json"
    )
    write_json(path, result)
    result["file"] = relative_to_root(path)
    return result

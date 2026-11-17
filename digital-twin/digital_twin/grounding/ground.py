# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Segment the tracked objects in the real videos, prompted by the twin's own masks.

    python -m digital_twin.autobuild ground --config tasks/<task>/<episode>/config.json \
        --output tasks/<task>/<episode>/build/work/grounding [--views main bottom] [--first-frame-only]

The twin's initial scene is rendered from each selected camera; every object's
simulated silhouette becomes a box-and-point prompt for the segmentation model
on the recording's first frame, and the masks are then propagated through the
whole video. Masks are cached per view (`<view>.npz`) with a `grounding.json`
record of prompts, checks and the model used.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from ..storage import now, read_json, write_json
from .labels import labels_for
from .masks import MaskSet, add_negative_points, box_prompt, check_mask, make_segmenter, overlay
from .scene import compile_initial
from .sim import SimScene

# The top camera by default: it measures table-plane positions and is the primary view of the
# scorecard. Add "bottom" (the front camera) with --views for objects it sees better.
DEFAULT_VIEWS = ("main",)
MIN_PROMPT_PIXELS = 60
# An object mostly hidden at the first frame (a tray inside its sleeve) has no silhouette to
# prompt with; its box would cover whatever hides it and the tracker would follow that instead.
MIN_PROMPT_VISIBLE_FRACTION = 0.5
OVERLAY_FRACTIONS = (0.0, 0.5, 1.0)


def _frames(reader, count):
    for index in range(count):
        yield np.asarray(reader.get_data(index))


def grounding_record(output):
    path = Path(output) / "grounding.json"
    return read_json(path) if path.is_file() else None


def mask_sets(output):
    """{view: MaskSet} of every cached view under `output`."""
    output = Path(output)
    result = {}
    if not output.is_dir():
        return result
    record = grounding_record(output)
    listed = set((record or {}).get("views") or {}) if record else None
    for path in sorted(output.glob("*.npz")):
        if listed is not None and path.stem not in listed:
            continue  # a view segmented by an earlier run and not refreshed since
        try:
            store = MaskSet.load(path)
        except (OSError, ValueError, KeyError):
            continue
        result[store.view] = store
    return result


def ground(config_path, output, views=DEFAULT_VIEWS, first_frame_only=False, backend=None,
           segmenter=None, progress=None, force=False, reference=False):  # fmt: skip
    """Write real-side masks for the selected views; return the grounding record."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    progress = progress or (lambda _message: None)
    record = {
        "config": str(Path(config_path).resolve()),
        "created_at": now(),
        "backend": None,
        "views": {},
        "first_frame_only": bool(first_frame_only),
    }
    previous = grounding_record(output) or {}
    with tempfile.TemporaryDirectory(prefix="twin-ground-") as temporary:
        scene = compile_initial(config_path, temporary)
        config = scene.config
        width, height = config.render.width, config.render.height
        selected = [(name, camera, video) for name, camera, video in scene.views if name in views]
        if not selected:
            raise ValueError(f"none of the views {list(views)} exists in {config_path}")
        with SimScene(scene.model, config.scene.tracked_bodies, width, height) as sim:
            if segmenter is None:
                segmenter = make_segmenter(backend)
            record["backend"] = getattr(segmenter, "name", str(type(segmenter).__name__))
            for name, camera, video in selected:
                target = output / f"{name}.npz"
                done = previous.get("views", {}).get(name, {})
                if (
                    target.is_file()
                    and not force
                    and done.get("complete")
                    and (first_frame_only or not done.get("first_frame_only"))
                ):
                    progress(f"{name}: masks already cached ({target.name})")
                    record["views"][name] = {**done, "reused": True}
                    continue
                started = time.monotonic()
                reader = imageio.get_reader(str(video.path))
                try:
                    count = reader.count_frames()
                    fps = float(reader.get_meta_data().get("fps") or 30.0)
                    frame0 = np.asarray(reader.get_data(0))
                    if frame0.shape[:2] != (height, width):
                        raise ValueError(
                            f"{name}: video frames are {frame0.shape[1]}x{frame0.shape[0]} but the "
                            f"twin renders {width}x{height}; masks must share the render size"
                        )
                    sim_masks = sim.masks(scene.data, camera)
                    prompts, skipped = {}, {}
                    for obj, entry in sim_masks.items():
                        visible = entry["visible"]
                        prompt = box_prompt(visible, width, height)
                        if prompt is None or prompt["area_px"] < MIN_PROMPT_PIXELS:
                            skipped[obj] = (
                                "hidden in the initial simulated view"
                                if prompt is None
                                else f"only {prompt['area_px']} simulated pixels visible"
                            )
                            continue
                        if entry["exposed_fraction"] < MIN_PROMPT_VISIBLE_FRACTION:
                            skipped[obj] = (
                                f"only {entry['exposed_fraction']:.0%} of the simulated object is "
                                "visible at the first frame (inside or under another object); "
                                "not trackable from a first-frame prompt"
                            )
                            continue
                        prompt["full_area_px"] = int(entry["full"].sum())
                        prompt["visible_fraction"] = entry["visible_fraction"]
                        prompt["exposed_fraction"] = entry["exposed_fraction"]
                        prompts[obj] = prompt
                    if reference:
                        for side in ("left", "right"):
                            arm = sim.robot_mask(scene.data, camera, side)
                            prompt = box_prompt(arm, width, height, dilation=0.1)
                            if prompt is not None and prompt["area_px"] >= 400:
                                prompt["full_area_px"] = prompt["area_px"]
                                prompts[f"{side}_arm"] = prompt
                    add_negative_points(prompts)
                    store = MaskSet(
                        name, camera, count, height, width,
                        meta={"backend": record["backend"], "prompts": prompts, "created_at": now(),
                              "fps": fps, "timing": video.timing, "time_offset_s": video.time_offset_s,
                              "time_scale": video.time_scale},
                    )  # fmt: skip
                    progress(f"{name}: segmenting frame 0 for {sorted(prompts)}")
                    masks0 = segmenter.segment(frame0, prompts) if prompts else {}
                    checks = {}
                    for obj, prompt in prompts.items():
                        mask = masks0.get(obj)
                        if mask is None:
                            checks[obj] = ["no mask returned"]
                            continue
                        checks[obj] = check_mask(mask, prompt, prompt["full_area_px"])
                        store.set(obj, 0, mask)
                    overlays = {}
                    Image.fromarray(overlay(frame0, {o: store.get(o, 0) for o in prompts})).save(
                        output / f"{name}_overlay_f00000.png"
                    )
                    overlays[0] = str(output / f"{name}_overlay_f00000.png")
                    tracked_frames = 1
                    reprompts = []
                    labels = labels_for(Path(config_path).resolve().parent, list(prompts))
                    if not first_frame_only and prompts:
                        progress(f"{name}: propagating masks through {count} frames")
                        wanted = {int(round(f * (count - 1))) for f in OVERLAY_FRACTIONS}
                        for index, masks in segmenter.track(
                            _frames(reader, count), prompts, progress,
                            **({"labels": labels, "reprompts": reprompts} if hasattr(segmenter, "text_boxes") else {}),
                        ):  # fmt: skip
                            for obj, mask in masks.items():
                                if mask is not None:
                                    store.set(obj, index, mask)
                            tracked_frames = index + 1
                            if index in wanted and index != 0:
                                frame = np.asarray(reader.get_data(index))
                                path = output / f"{name}_overlay_f{index:05d}.png"
                                Image.fromarray(overlay(frame, masks)).save(path)
                                overlays[index] = str(path)
                    store.meta.update(
                        checks=checks,
                        skipped=skipped,
                        frames_tracked=tracked_frames,
                        reprompts=reprompts,
                    )
                    store.save(target)
                finally:
                    reader.close()
                record["views"][name] = {
                    "camera": camera,
                    "file": str(target),
                    "frame_count": count,
                    "fps": fps,
                    "frames_tracked": tracked_frames,
                    "first_frame_only": bool(first_frame_only),
                    "complete": bool(first_frame_only or tracked_frames >= count),
                    "prompts": prompts,
                    "checks": checks,
                    "skipped": skipped,
                    "coverage": {obj: store.coverage(obj) for obj in store.objects},
                    "labels": labels,
                    "reprompts": reprompts,
                    "overlays": overlays,
                    "elapsed_s": round(time.monotonic() - started, 1),
                }
                suspect = [obj for obj, problems in checks.items() if problems]
                progress(
                    f"{name}: done in {record['views'][name]['elapsed_s']} s"
                    + (f"; suspect masks: {suspect}" if suspect else "")
                )
    write_json(output / "grounding.json", record)
    return record

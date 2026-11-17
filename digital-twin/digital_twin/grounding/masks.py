# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real-side object masks: storage, prompts derived from the simulation, sanity checks
and the segmentation backends (SAM 2 through `transformers`, or a synthetic one for tests)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

BOX_DILATION = 0.3  # fraction of the box size added on each side of a simulated box prompt
BOX_MARGIN_PX = 8
BOX_DILATION_MAX_PX = 20  # a long box must not swallow its neighbour (a tray next to its sleeve)
AREA_RATIO_RANGE = (0.3, 3.0)  # real / simulated full-mask area accepted for a prompt result


class MaskSet:
    """Masks of several objects in one camera view, one slot per video frame.

    Masks are kept bit-packed along the image width; frames that were never
    segmented read back as None.
    """

    def __init__(self, view, camera, frame_count, height, width, meta=None):
        self.view, self.camera = view, camera
        self.frame_count, self.height, self.width = int(frame_count), int(height), int(width)
        self.meta = dict(meta or {})
        self._packed = {}
        self._present = {}

    @property
    def objects(self):
        return sorted(self._packed)

    def _ensure(self, name):
        if name not in self._packed:
            packed_width = (self.width + 7) // 8
            self._packed[name] = np.zeros(
                (self.frame_count, self.height, packed_width), dtype=np.uint8
            )
            self._present[name] = np.zeros(self.frame_count, dtype=bool)

    def set(self, name, frame, mask):
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (self.height, self.width):
            raise ValueError(
                f"mask of {name} has shape {mask.shape}, expected {(self.height, self.width)}"
            )
        self._ensure(name)
        self._packed[name][frame] = np.packbits(mask, axis=-1)
        self._present[name][frame] = True

    def has(self, name, frame):
        return (
            name in self._present
            and 0 <= frame < self.frame_count
            and bool(self._present[name][frame])
        )

    def get(self, name, frame):
        if not self.has(name, frame):
            return None
        return np.unpackbits(self._packed[name][frame], axis=-1, count=self.width).astype(bool)

    def frames_present(self, name):
        return np.flatnonzero(self._present[name]) if name in self._present else np.array([], int)

    def coverage(self, name):
        return float(self._present[name].mean()) if name in self._present else 0.0

    # ------------------------------------------------------------- storage

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for name in self._packed:
            arrays[f"packed__{name}"] = self._packed[name]
            arrays[f"present__{name}"] = self._present[name]
        header = json.dumps(
            {
                "view": self.view,
                "camera": self.camera,
                "frame_count": self.frame_count,
                "height": self.height,
                "width": self.width,
                "meta": self.meta,
            }
        )
        np.savez_compressed(path, header=np.array(header), **arrays)
        return path

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as raw:
            header = json.loads(str(raw["header"]))
            result = cls(
                header["view"],
                header["camera"],
                header["frame_count"],
                header["height"],
                header["width"],
                header.get("meta"),
            )
            for key in raw.files:
                if key.startswith("packed__"):
                    name = key[len("packed__") :]
                    result._packed[name] = raw[key]
                    result._present[name] = raw[f"present__{name}"].astype(bool)
        return result


# --------------------------------------------------------------------- prompts


def box_prompt(mask, width, height, dilation=BOX_DILATION, margin=BOX_MARGIN_PX):
    """A dilated bounding box [u0, v0, u1, v1] and the centroid of a simulated mask."""
    rows, cols = np.nonzero(mask)
    if len(rows) == 0:
        return None
    u0, u1 = int(cols.min()), int(cols.max()) + 1
    v0, v1 = int(rows.min()), int(rows.max()) + 1
    du = min(BOX_DILATION_MAX_PX, max(margin, int(round(dilation * (u1 - u0)))))
    dv = min(BOX_DILATION_MAX_PX, max(margin, int(round(dilation * (v1 - v0)))))
    return {
        "box": [max(0, u0 - du), max(0, v0 - dv), min(width, u1 + du), min(height, v1 + dv)],
        "point": [float(cols.mean()), float(rows.mean())],
        "area_px": int(len(rows)),
    }


def add_negative_points(prompts):
    """Give every prompt the centroids of the other objects whose boxes overlap its own as
    negative points, so the segmenter separates neighbours (a tray beside its sleeve)."""
    for name, prompt in prompts.items():
        if not prompt:
            continue
        u0, v0, u1, v1 = prompt["box"]
        negatives = []
        for other, candidate in prompts.items():
            if other == name or not candidate:
                continue
            pu, pv = candidate["point"]
            if u0 <= pu <= u1 and v0 <= pv <= v1:
                negatives.append([float(pu), float(pv)])
        prompt["negative_points"] = negatives
    return prompts


def check_mask(real, prompt, sim_area):
    """Sanity problems of a real mask produced from a simulated prompt (empty when fine)."""
    problems = []
    area = int(real.sum())
    if area == 0:
        return ["empty mask"]
    ratio = area / max(sim_area, 1)
    if not AREA_RATIO_RANGE[0] <= ratio <= AREA_RATIO_RANGE[1]:
        problems.append(f"area ratio real/sim {ratio:.2f} outside {AREA_RATIO_RANGE}")
    rows, cols = np.nonzero(real)
    cu, cv = float(cols.mean()), float(rows.mean())
    u0, v0, u1, v1 = prompt["box"]
    if not (u0 <= cu <= u1 and v0 <= cv <= v1):
        problems.append("real centroid lies outside the prompt box")
    inside = ((cols >= u0) & (cols < u1) & (rows >= v0) & (rows < v1)).mean()
    if inside < 0.8:
        problems.append(f"only {inside:.0%} of the real mask lies inside the prompt box")
    return problems


def overlay(image, masks, colors=None):
    """RGB image with each mask tinted (for a quick visual check of the grounding)."""
    palette = colors or [
        (255, 80, 80),
        (80, 200, 80),
        (80, 120, 255),
        (255, 200, 60),
        (200, 80, 255),
        (60, 220, 220),
    ]
    out = np.asarray(image).astype(float).copy()
    for index, (_name, mask) in enumerate(sorted(masks.items())):
        if mask is None:
            continue
        color = np.asarray(palette[index % len(palette)], float)
        out[mask] = 0.45 * out[mask] + 0.55 * color
    return out.clip(0, 255).astype(np.uint8)


# -------------------------------------------------------------------- backends


class Segmenter:
    """Interface of a segmentation backend.

    `segment(image, prompts)` returns {object: bool mask} for one RGB frame given
    {object: {"box": [u0, v0, u1, v1], "point": [u, v]}}. `track(frames, prompts)`
    yields (frame_index, {object: mask}) over an iterable of RGB frames, with the
    prompts referring to the first frame.
    """

    name = "abstract"

    def segment(self, image, prompts):  # pragma: no cover - interface
        raise NotImplementedError

    def track(self, frames, prompts, progress=None):  # pragma: no cover - interface
        raise NotImplementedError


class SyntheticSegmenter(Segmenter):
    """Returns masks from a callable `provider(frame_index, object) -> mask` (tests, replays)."""

    name = "synthetic"

    def __init__(self, provider):
        self.provider = provider

    def segment(self, image, prompts, frame_index=0):
        return {name: self.provider(frame_index, name) for name in prompts}

    def track(self, frames, prompts, progress=None):
        for index, _frame in enumerate(frames):
            yield index, {name: self.provider(index, name) for name in prompts}
            if progress and index % 200 == 0:
                progress(f"frame {index}")


def available_backend():
    """'sam2' when torch and transformers are importable, else None."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return None
    return "sam2"


def make_segmenter(backend=None, **options):
    backend = backend or available_backend()
    if backend == "sam2":
        from .sam2_backend import Sam2Segmenter

        return Sam2Segmenter(**options)
    if backend is None:
        raise RuntimeError(
            "No segmentation backend: install the `grounding` extra "
            "(uv sync --extra grounding) for SAM 2 through transformers"
        )
    raise ValueError(f"Unknown segmentation backend {backend!r}")

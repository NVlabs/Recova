# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Object-pose augmentations of a twin's initial layout.

Two kinds of perturbation are sampled around the layout the twin was built with:

* ``group``: everything that rests on one support (the dish rack with its plates,
  cup, utensils and mug) is moved as one rigid assembly on the table by a shift
  (dx, dy) and a yaw about the assembly's pivot. A resting arrangement stays at
  rest, so no settling is needed.
* ``object``: one object is nudged inside the arrangement (shift and yaw about its
  own origin) and the scene is then settled, so the object comes to rest where
  the contacts allow. The sampler only proposes the nudge; the simulator decides
  whether the settled result is usable.

The plan is deterministic for a given seed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from .geometry import Transform, quat_from_yaw, quat_mul, quat_normalize

__all__ = [
    "DEFAULT_GROUP_LEVELS",
    "Perturbation",
    "apply_to_poses",
    "parse_levels",
    "sample_plan",
]

# (shift radius in metres, yaw range in degrees): small to large.
DEFAULT_GROUP_LEVELS = ((0.005, 2.0), (0.010, 4.0), (0.020, 6.0), (0.040, 10.0))
OBJECT_LIFT_M = (
    0.002  # raise a nudged object slightly so it settles instead of starting inside a neighbour
)


@dataclass(frozen=True)
class Perturbation:
    index: int
    kind: str  # "nominal", "group" or "object"
    target: str  # group pivot body, or the nudged object's body name
    dx: float = 0.0  # metres, world x
    dy: float = 0.0  # metres, world y
    dyaw: float = 0.0  # radians about world z
    level: str = ""
    seed: int = 0

    @property
    def shift_mm(self):
        return 1000.0 * math.hypot(self.dx, self.dy)

    @property
    def yaw_deg(self):
        return math.degrees(self.dyaw)

    @property
    def label(self):
        if self.kind == "nominal":
            return "original layout"
        what = "whole rack" if self.kind == "group" else self.target.replace("_", " ")
        return f"{what}: {1000 * self.dx:+.0f} / {1000 * self.dy:+.0f} mm, {self.yaw_deg:+.1f}\N{DEGREE SIGN}"

    def as_dict(self):
        data = asdict(self)
        data["shift_mm"] = round(self.shift_mm, 2)
        data["yaw_deg"] = round(self.yaw_deg, 3)
        data["label"] = self.label
        return data

    @classmethod
    def from_dict(cls, data):
        keys = ("index", "kind", "target", "dx", "dy", "dyaw", "level", "seed")
        return cls(**{k: data[k] for k in keys if k in data})


def parse_levels(text):
    """``"5:2,10:4"`` -> ((0.005, 2.0), (0.010, 4.0)): shift radius in mm, yaw range in degrees."""
    levels = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        shift, _, yaw = part.partition(":")
        levels.append((float(shift) / 1000.0, float(yaw or 0.0)))
    if not levels:
        raise ValueError(f"no perturbation levels in {text!r}")
    return tuple(levels)


def sample_plan(
    objects,
    group_target,
    *,
    group_levels=DEFAULT_GROUP_LEVELS,
    per_level=6,
    object_trials=3,
    object_shift_m=0.008,
    object_yaw_deg=15.0,
    seed=0,
):
    """The list of perturbations of one sweep; index 0 is always the unperturbed layout."""
    plan = [Perturbation(index=0, kind="nominal", target=group_target, seed=seed)]
    for radius, yaw_range in group_levels:
        level = f"{1000 * radius:.0f} mm / {yaw_range:.0f}\N{DEGREE SIGN}"
        for _ in range(per_level):
            index = len(plan)
            rng = np.random.default_rng([seed, index])
            direction = rng.uniform(0.0, 2.0 * math.pi)
            magnitude = rng.uniform(0.5 * radius, radius)
            plan.append(
                Perturbation(
                    index=index,
                    kind="group",
                    target=group_target,
                    dx=float(magnitude * math.cos(direction)),
                    dy=float(magnitude * math.sin(direction)),
                    dyaw=float(math.radians(rng.uniform(-yaw_range, yaw_range))),
                    level=level,
                    seed=seed,
                )
            )
    level = f"one object, {1000 * object_shift_m:.0f} mm / {object_yaw_deg:.0f}\N{DEGREE SIGN}"
    for name in objects:
        for _ in range(object_trials):
            index = len(plan)
            rng = np.random.default_rng([seed, index])
            plan.append(
                Perturbation(
                    index=index,
                    kind="object",
                    target=name,
                    dx=float(rng.uniform(-object_shift_m, object_shift_m)),
                    dy=float(rng.uniform(-object_shift_m, object_shift_m)),
                    dyaw=float(math.radians(rng.uniform(-object_yaw_deg, object_yaw_deg))),
                    level=level,
                    seed=seed,
                )
            )
    return plan


def group_transform(perturbation, pivot):
    """The rigid transform a group perturbation applies to every member of the assembly."""
    pivot = np.asarray(pivot, dtype=float)
    return Transform.about_point(
        quat_from_yaw(perturbation.dyaw), pivot, (perturbation.dx, perturbation.dy, 0.0)
    )


def apply_to_poses(perturbation, poses, group_members, pivot):
    """New ``{body: (pos, quat)}`` for the bodies a perturbation moves.

    `poses` holds the unperturbed world poses of the free bodies, `group_members`
    the bodies that move together under a group perturbation and `pivot` the point
    the group yaws about. Bodies that do not move are left out of the result.
    """
    if perturbation.kind == "nominal":
        return {}
    if perturbation.kind == "group":
        transform = group_transform(perturbation, pivot)
        return {name: transform.apply_pose(*poses[name]) for name in group_members}
    if perturbation.kind == "object":
        pos, quat = poses[perturbation.target]
        pos = np.asarray(pos, dtype=float) + np.array(
            [perturbation.dx, perturbation.dy, OBJECT_LIFT_M]
        )
        quat = quat_normalize(quat_mul(quat_from_yaw(perturbation.dyaw), quat))
        return {perturbation.target: (pos, quat)}
    raise ValueError(f"unknown perturbation kind {perturbation.kind!r}")

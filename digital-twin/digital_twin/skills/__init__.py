# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recovery skills developed in the four digital twins (paper App. D, Figs. 8-9).

Every skill is a code-as-policy program: it reads simulator state (body
poses, contacts, contact forces), detects its failure, and acts only
through the twin's arm and gripper position actuators. Nothing is learned
and no camera image is used. Each family also has the task policy the
skills recover.

    pencil_box  Pack the Pencil Box   scenes/pencil_box
    rings       Stack the Rings       scenes/rings
    mahjong     Draw / Discard a Tile scenes/mahjong_draw, scenes/mahjong_discard

`SKILLS` lists the 24 skills of the paper plus one extra pencil-box skill
(relay_pen) that is not in the paper. Run and render evaluations with
`python -m digital_twin.skills.evaluate` and `python -m digital_twin.skills.render`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from . import mahjong, pencil_box, rings

SCENES_DIR = Path(__file__).resolve().parents[2] / "scenes"


def scene_model(name):
    """Path of an accepted twin scene, e.g. scene_model("rings")."""
    path = SCENES_DIR / name / "model.xml"
    if not path.is_file():
        raise FileNotFoundError(f"Scene {name!r} not found at {path}")
    return path


@dataclass(frozen=True)
class Skill:
    family: str  # pencil_box, rings, mahjong_draw or mahjong_discard
    code: str  # identifier used in events and result.json
    paper_name: str | None  # name in the paper's App. D; None if not in the paper
    entry: Callable  # the recovery function, recover_<code> in the family package


# Paper App. D names, in the order of Figs. 8-9.
PAPER_NAMES = {
    "pencil_box": [
        ("reacquire_pickup", "Re-grasp a missed pencil"),
        ("funnel_rim", "Nudge a misplaced pencil in"),
        ("grasp_rebalance", "Rebalance an off-center grasp"),
        ("clear_sleeve", "Withdraw a blocking sleeve"),
        ("relocate_tray", "Bring an unreachable tray in"),
        ("rock_tray", "Tilt the tray to free a jammed pencil"),
        ("relay_pen", None),  # retrieve an unreachable pencil with the other arm
    ],
    "rings": [
        ("reacquire_ring", "Re-grasp a missed ring"),
        ("recenter_ring", "Realign a ring on the peg rim"),
        ("yield_workspace", "Move the idle arm clear"),
        ("level_released_ring", "Level a ring stuck on the tip"),
        ("relay_unreachable_ring", "Retrieve with the other arm"),
        ("clear_neighbor_ring", "Move a blocking ring aside"),
    ],
    "mahjong_draw": [
        ("lower_wall_regrasp", "Lower a missed wall grasp"),
        ("restore_wrong_wall_pick", "Undo a wrong wall pick"),
        ("retrieve_table_spill", "Retrieve a dropped wall tile"),
        ("complete_supported_pivot", "Complete a failed stand-up"),
        ("regrasp_and_square", "Correct a rotated insertion"),
        ("slide_end_to_contact", "Close the final row gap"),
    ],
    "mahjong_discard": [
        ("lower_regrasp", "Lower a missed grasp"),
        ("return_wrong_tile", "Return the wrong tile"),
        ("retrieve_early_release", "Retrieve an early release"),
        ("lever_top_edge", "Finish an incomplete tip"),
        ("repack_two_tiles", "Rebuild a split hand row"),
        ("restore_toppled_neighbor", "Restore a toppled neighbor"),
    ],
}
_PACKAGES = {
    "pencil_box": pencil_box,
    "rings": rings,
    "mahjong_draw": mahjong,
    "mahjong_discard": mahjong,
}
SKILLS = tuple(
    Skill(family, code, name, getattr(_PACKAGES[family], "recover_" + code))
    for family, entries in PAPER_NAMES.items()
    for code, name in entries
)


def find_skill(code, family=None):
    """Look up a skill by its code name (and family, for codes shared by tasks)."""
    matches = [s for s in SKILLS if s.code == code and family in (None, s.family)]
    if len(matches) != 1:
        raise KeyError(code)
    return matches[0]


__all__ = ["SCENES_DIR", "SKILLS", "Skill", "find_skill", "scene_model"]

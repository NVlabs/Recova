# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reuse the accepted pencil workstation for the detached-tray recording (reinsert box).

    python -m digital_twin.builders.box_replay \
        --episode data/recordings/reinsert_box/<episode-id> \
        --template tasks/pencil_box/reinsert_pen \
        --output tasks/pencil_box/reinsert_box --layout tasks/pencil_box/reinsert_box/layout.json

Runs the pencil replay builder, then applies the layout's `box_fit`: a wider
outer tray and sleeve (the pencil recess keeps its dimensions), beveled sleeve
entrance panels so the detached tray can feed in, and an effective finger
friction for this packaging contact.
"""

from __future__ import annotations

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..config import load_config
from ..scene.mjcf import format_vector
from ..storage import read_json, write_json
from .common import RUNS_DIR
from .pencil_replay import prepare as prepare_workstation

BOX_FIT_FIELDS = {"outer_width_increase_m", "entrance_bevel_m", "gripper_friction", "evidence"}
MAX_WIDTH_INCREASE_M = 0.012
BEVEL_RANGE_M = (0.001, 0.015)
INHERITED_NOTE = (
    "Cameras, robot registration, YAM/D405 meshes and visual materials, table, controllers, global "
    "solver and passive paper mechanics are copied from the accepted reinsert-pen twin. The "
    "detached packaging has the explicit fit documented in box_fit."
)


def validate_fit(revision):
    """Return (width increase, bevel, finger friction) of a checked box fit."""
    if (
        set(revision) != BOX_FIT_FIELDS
        or not isinstance(revision["evidence"], str)
        or not revision["evidence"].strip()
    ):
        raise ValueError("A box fit needs dimensions, contact properties and evidence")
    delta, bevel = float(revision["outer_width_increase_m"]), float(revision["entrance_bevel_m"])
    friction = np.asarray(revision["gripper_friction"], dtype=float)
    if not np.isfinite(delta) or not 0 <= delta <= MAX_WIDTH_INCREASE_M:
        raise ValueError("Outer-width increase must be between 0 and 12 mm")
    if not np.isfinite(bevel) or not BEVEL_RANGE_M[0] <= bevel <= BEVEL_RANGE_M[1]:
        raise ValueError("Sleeve entrance bevel must be between 1 and 15 mm")
    if (
        friction.shape != (3,)
        or not np.isfinite(friction).all()
        or np.any(friction < 0)
        or friction[0] == 0
    ):
        raise ValueError(
            "Supply three finite nonnegative friction coefficients with positive sliding friction"
        )
    return delta, bevel, friction.tolist()


def _vector(node, attribute):
    return np.fromstring(node.get(attribute), sep=" ")


def apply_box_fit(root, revision):
    """Widen the outer tray/sleeve shell; keep the pencil recess and paper model."""
    delta, bevel, _ = validate_fit(revision)
    if root.find(".//mesh[@name='sleeve_bottom_entrance_bevel']") is not None:
        raise ValueError("Apply the box fit to the accepted unmodified template only")
    tray_floor = root.find(".//geom[@name='tray_floor']")
    sleeve_floor = root.find(".//geom[@name='sleeve_bottom']")
    old_tray_half_width = _vector(tray_floor, "size")[1]
    dimensions = {}
    for name, floor, top in [
        ("pencil_tray", tray_floor, "tray_rim_+1"),
        ("pencil_sleeve", sleeve_floor, "sleeve_top"),
    ]:
        half = _vector(floor, "size")
        upper = root.find(f".//geom[@name='{top}']")
        height = _vector(upper, "pos")[2] + _vector(upper, "size")[2]
        dimensions[name] = (2 * half[0], 2 * half[1] + delta, height)

    for name in ("tray_floor", "sleeve_bottom", "sleeve_top", "sleeve_end"):
        geom = root.find(f".//geom[@name='{name}']")
        size = _vector(geom, "size")
        size[1] += delta / 2
        geom.set("size", format_vector(size))
    for stem in ("tray_rim_", "sleeve_side_"):
        for sign in (-1, 1):
            geom = root.find(f".//geom[@name='{stem}{sign:+d}']")
            pos = _vector(geom, "pos")
            pos[1] += sign * delta / 2
            geom.set("pos", format_vector(pos))
    # Only the outer shoulder/end boundaries move; the moulded pencil channel
    # and its rounded entrances keep their accepted dimensions.
    for stem in ("tray_shoulder_", "tray_end_"):
        for sign in (-1, 1):
            mesh = root.find(f".//mesh[@name='{stem}{sign:+d}']")
            vertices = _vector(mesh, "vertex").reshape(-1, 3)
            outer = np.isclose(abs(vertices[:, 1]), old_tray_half_width, atol=1e-9, rtol=0)
            vertices[outer, 1] += np.sign(vertices[outer, 1]) * delta / 2
            mesh.set("vertex", format_vector(vertices.ravel()))
    for name, (length, width, height) in dimensions.items():
        inertia = root.find(f".//body[@name='{name}']/inertial")
        mass = float(inertia.get("mass"))
        inertia.set(
            "diaginertia",
            format_vector(
                [
                    mass * (width**2 + height**2) / 12,
                    mass * (length**2 + height**2) / 12,
                    mass * (length**2 + width**2) / 12,
                ]
            ),
        )
    _bevel_sleeve_entrance(root, sleeve_floor, bevel, dimensions["pencil_sleeve"][2])


def _bevel_sleeve_entrance(root, sleeve_floor, bevel, height):
    """Replace the four sleeve panels by convex meshes tapered at the open end.

    Separate panels keep the sleeve hollow; the inner face tapers through the
    existing wall thickness over `bevel` metres.
    """
    asset = root.find("asset")
    sx, sy, sz = _vector(sleeve_floor, "size")
    thickness = 2 * sz

    def panel(name, vertices):
        mesh_name = name + "_entrance_bevel"
        ET.SubElement(
            asset, "mesh", name=mesh_name, vertex=format_vector(np.asarray(vertices).ravel())
        )
        geom = root.find(f".//geom[@name='{name}']")
        geom.set("type", "mesh")
        geom.set("mesh", mesh_name)
        for attribute in ("size", "pos", "quat"):
            geom.attrib.pop(attribute, None)

    bottom = [[-sx, 0], [sx, 0], [sx, thickness], [-sx + bevel, thickness]]
    top = [[-sx, height], [sx, height], [sx, height - thickness], [-sx + bevel, height - thickness]]
    for name, polygon in [("sleeve_bottom", bottom), ("sleeve_top", top)]:
        panel(name, [[x, y, z] for y in (-sy, sy) for x, z in polygon])
    for sign in (-1, 1):
        polygon = [
            [-sx, sign * sy],
            [sx, sign * sy],
            [sx, sign * (sy - thickness)],
            [-sx + bevel, sign * (sy - thickness)],
        ]
        panel(
            f"sleeve_side_{sign:+d}",
            [[x, y, z] for z in (thickness, height - thickness) for x, y in polygon],
        )


def prepare(episode, template, output, layout, runs_dir=RUNS_DIR):
    """Pencil replay of the recording, then the box fit; returns the config path."""
    revision = layout["box_fit"]
    _, _, friction = validate_fit(revision)
    config_path = prepare_workstation(episode, template, output, layout, runs_dir)
    output = config_path.parent
    root = ET.parse(output / "station.xml").getroot()
    apply_box_fit(root, revision)
    ET.indent(root)
    ET.ElementTree(root).write(output / "station.xml", encoding="unicode")
    config = read_json(config_path)
    config["scene"]["gripper_physics"]["friction"] = friction
    config["assumptions"] = [
        INHERITED_NOTE if text.startswith("Geometry, cameras, robot base registration") else text
        for text in config["assumptions"]
    ]
    config["assumptions"].append(revision["evidence"])
    write_json(config_path, config)
    evidence = read_json(output / "scene_evidence.json")
    evidence.update(box_fit=revision, assumptions=config["assumptions"])
    write_json(output / "scene_evidence.json", evidence)
    load_config(config_path)  # the written configuration must validate
    return config_path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--episode", required=True, type=Path, help="raw YAM Ultra episode folder")
    parser.add_argument(
        "--template", type=Path, required=True, help="accepted reinsert-pen task folder"
    )
    parser.add_argument("--output", required=True, type=Path, help="task folder to write")
    parser.add_argument(
        "--layout", required=True, type=Path, help="initial poses, evidence and box_fit"
    )
    parser.add_argument(
        "--runs", type=Path, default=RUNS_DIR, help="where replays of this task are written"
    )
    args = parser.parse_args()
    print(prepare(args.episode, args.template, args.output, read_json(args.layout), args.runs))


if __name__ == "__main__":
    main()

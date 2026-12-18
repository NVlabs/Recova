# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the pencil-box packaging task on the accepted YAM Ultra workstation (no replay).

    python -m digital_twin.builders.pencil_box \
        --episode "$EPISODE" \
        --output "$TWIN" --layout scenes/pencil_box/layout.json

The ring task's objects are removed and three free bodies are added: an Apple
Pencil Pro (manufacturer dimensions), a hollow cardboard sleeve and a tray
with a rounded recess and a passive folding paper tab. Packaging dimensions,
masses, friction and initial poses are estimates from the recording's RGB
views. See scenes/pencil_box/layout.json for the reference layout.

A layout may carry an optional, evidence-backed `packaging` block that
overrides the sleeve and tray outer dimensions and masses for a new recording
(e.g. a different box). Without it the reference dimensions are used.
"""

from __future__ import annotations

import argparse
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..config import load_config
from ..scene.mjcf import format_vector
from ..storage import read_json, relative_path, sha256, write_json
from . import rings
from .common import (
    RUNS_DIR,
    TWIN_ROOT,
    check_same_hardware,
    check_separate,
    check_timestamps,
    copy_template_files,
    point_inputs_at_recording,
)

PENCIL_SPEC_URL = "https://support.apple.com/en-us/120123"
OBJECTS = ["apple_pencil", "pencil_sleeve", "pencil_tray"]
PAPER_TAB_BODIES = ["pencil_tab_attachment", "pencil_tab_foot", "pencil_pull_tab"]
# Moments (s) of the recording shown as review keyframes, besides start and end.
REVIEW_TIMES_S = [0, 8, 18, 24, 28, 32, 34, 38, 40, 48, 52]
CIRCLE_SEGMENTS = 64

# Accepted packaging estimates (metres, kilograms); a layout's `packaging`
# block may override them with evidence. Bounds keep the tray inside the
# sleeve and the dimensions within what the recordings could show.
PACKAGING_DEFAULTS = {
    "sleeve": {"length": 0.210, "width": 0.050, "height": 0.020, "wall": 0.0012, "mass": 0.032},
    "tray": {"length": 0.207, "width": 0.047, "height": 0.014, "mass": 0.016},
}
PACKAGING_BOUNDS = {
    "sleeve": {
        "length": (0.150, 0.300),
        "width": (0.030, 0.090),
        "height": (0.012, 0.040),
        "wall": (0.0005, 0.004),
        "mass": (0.005, 0.200),
    },
    "tray": {
        "length": (0.150, 0.300),
        "width": (0.025, 0.085),
        "height": (0.008, 0.030),
        "mass": (0.005, 0.100),
    },
}
TRAY_RECESS_HALF_WIDTH = 0.012  # the sloped shoulders need this much tray half-width
TRAY_END_BLOCK_X = 0.0944  # the rounded entrance geometry needs this much half-length


def packaging_from(layout):
    """Effective packaging dimensions: accepted values with the layout's overrides applied."""
    overrides = layout.get("packaging") or {}
    if overrides and not str(overrides.get("evidence", "")).strip():
        raise ValueError("A packaging override needs evidence")
    unknown = set(overrides) - {"sleeve", "tray", "evidence"}
    if unknown:
        raise ValueError(f"Unknown packaging fields: {sorted(unknown)}")
    result = {}
    for part, defaults in PACKAGING_DEFAULTS.items():
        values = dict(defaults)
        given = overrides.get(part) or {}
        if set(given) - set(defaults):
            raise ValueError(f"Unknown {part} fields: {sorted(set(given) - set(defaults))}")
        for key, value in given.items():
            value = float(value)
            low, high = PACKAGING_BOUNDS[part][key]
            if not np.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{part}.{key} must lie between {low} and {high} m or kg")
            values[key] = value
        result[part] = values
    sleeve, tray = result["sleeve"], result["tray"]
    if tray["width"] >= sleeve["width"] - 2 * sleeve["wall"]:
        raise ValueError("The tray must be narrower than the sleeve cavity")
    if tray["height"] >= sleeve["height"] - 2 * sleeve["wall"]:
        raise ValueError("The tray must be lower than the sleeve cavity")
    if tray["width"] / 2 <= TRAY_RECESS_HALF_WIDTH or tray["length"] / 2 <= TRAY_END_BLOCK_X:
        raise ValueError("The tray must be wide and long enough to hold the pencil recess")
    result["overridden"] = any(overrides.get(part) for part in PACKAGING_DEFAULTS)
    result["evidence"] = overrides.get("evidence")
    return result


MATERIALS = [
    # name, rgba, specular, shininess, roughness
    ("pencil_ceramic", "0.93 0.935 0.94 1", ".4", ".6", ".22"),
    ("pencil_nib", "0.84 0.845 0.85 1", ".25", ".35", ".4"),
    ("pencil_seam", "0.58 0.59 0.60 1", ".25", ".3", ".45"),
    ("packaging_card", "0.92 0.925 0.93 1", ".12", ".15", ".75"),
    ("tray_moulding", "0.865 0.885 0.89 1", ".35", ".45", ".32"),
    ("paper_tab", "0.91 0.92 0.925 1", ".1", ".1", ".8"),
]


def yaw_quat(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def box(body, name, size, pos, material, **attrs):
    return ET.SubElement(
        body, "geom", name=name, type="box", size=format_vector(size), pos=format_vector(pos),
        material=material, **attrs,
    )  # fmt: skip


def convex(asset, body, name, vertices, material, **attrs):
    """A convex mesh geom from explicit vertices (MuJoCo takes their hull)."""
    ET.SubElement(asset, "mesh", name=name, vertex=format_vector(np.asarray(vertices).ravel()))
    return ET.SubElement(
        body, "geom", name=name, type="mesh", mesh=name, material=material, **attrs
    )


def lathe(asset, body, name, sections, material, flat=None, **attrs):
    """Convex solid of revolution about x through (x, radius) sections; `flat` clips z below."""
    vertices = []
    for x, radius in sections:
        for angle in np.arange(CIRCLE_SEGMENTS) * (2 * np.pi / CIRCLE_SEGMENTS):
            y, z = radius * np.cos(angle), radius * np.sin(angle)
            vertices.append([x, y, max(z, flat) if flat is not None else z])
    return convex(asset, body, name, vertices, material, **attrs)


def _free_body(world, layout, name, mass, inertia, com=(0, 0, 0)):
    pose = layout["objects"][name]
    body = ET.SubElement(
        world,
        "body",
        name=name,
        pos=format_vector(pose["position"]),
        quat=format_vector(pose["quaternion"]),
    )
    ET.SubElement(body, "freejoint", name=name + "_free")
    ET.SubElement(
        body, "inertial", pos=format_vector(com), mass=str(mass), diaginertia=format_vector(inertia)
    )
    return body


def _add_pencil(asset, world, layout):
    # Apple specification: 166 mm long, 8.9 mm diameter, 19.15 g.
    mass, radius, length = 0.01915, 0.00445, 0.166
    inertia = [mass * radius**2 / 2] + [mass * (length**2 + 3 * radius**2) / 12] * 2
    pencil = _free_body(world, layout, "apple_pencil", mass, inertia)
    contact = {"friction": "0.65 0.003 0.00005", "condim": "4"}
    lathe(
        asset, pencil, "pencil_barrel",
        [(-0.083, 0.0033), (-0.0818, radius), (0.062, radius), (0.069, 0.0034)],
        "pencil_ceramic", flat=-0.0038, **contact,
    )  # fmt: skip
    lathe(
        asset, pencil, "pencil_tip",
        [(0.069, 0.00335), (0.078, 0.0018), (0.0827, 0.0005), (0.083, 0.00015)],
        "pencil_nib", **contact,
    )  # fmt: skip
    lathe(
        asset, pencil, "pencil_tip_seam", [(0.0687, 0.00343), (0.069, 0.00343)], "pencil_seam",
        contype="0", conaffinity="0", mass="0",
    )  # fmt: skip


def _add_sleeve(world, layout, packaging=None):
    # Exterior dimensions and wall thickness are estimated from the RGB footage.
    sleeve = (packaging or packaging_from(layout))["sleeve"]
    L, W, H, wall = sleeve["length"], sleeve["width"], sleeve["height"], sleeve["wall"]
    mass = sleeve["mass"]
    inertia = [
        mass * (W * W + H * H) / 12,
        mass * (L * L + H * H) / 12,
        mass * (L * L + W * W) / 12,
    ]
    sleeve = _free_body(world, layout, "pencil_sleeve", mass, inertia, com=(0, 0, H / 2))
    card = {"friction": "0.22 0.002 0.00005", "condim": "4"}
    for label, z in [("bottom", wall / 2), ("top", H - wall / 2)]:
        box(
            sleeve, f"sleeve_{label}", [L / 2, W / 2, wall / 2], [0, 0, z], "packaging_card", **card
        )
    for sign in (-1, 1):
        box(
            sleeve, f"sleeve_side_{sign:+}", [L / 2, wall / 2, (H - 2 * wall) / 2],
            [0, sign * (W - wall) / 2, H / 2], "packaging_card", **card,
        )  # fmt: skip
    box(
        sleeve, "sleeve_end", [wall / 2, (W - 2 * wall) / 2, (H - 2 * wall) / 2],
        [(L - wall) / 2, 0, H / 2], "packaging_card", **card,
    )  # fmt: skip


def _add_tray(asset, world, layout, packaging=None):
    """Tray with a flared, rounded-ended recess (no convex hull spans the cavity)."""
    tray = (packaging or packaging_from(layout))["tray"]
    length, width, height = tray["length"], tray["width"], tray["height"]
    mass = tray["mass"]
    inertia = [
        mass * (width**2 + height**2) / 12,
        mass * (length**2 + height**2) / 12,
        mass * (length**2 + width**2) / 12,
    ]
    tray = _free_body(world, layout, "pencil_tray", mass, inertia, com=(0, 0, 0.005))
    plastic = {"friction": "0.18 0.001 0.00003", "condim": "4"}
    box(
        tray,
        "tray_floor",
        [length / 2, width / 2, 0.0008],
        [0, 0, 0.0008],
        "tray_moulding",
        **plastic,
    )
    for sign in (-1, 1):
        # Sloped shoulders lead down to the 11.2 mm wide channel.
        yz = [
            (sign * 0.0056, 0.0016), (sign * 0.0070, 0.006), (sign * 0.012, 0.012),
            (sign * (width / 2), 0.012), (sign * (width / 2), 0.0016),
        ]  # fmt: skip
        convex(
            asset, tray, f"tray_shoulder_{sign:+}",
            [[x, y, z] for x in (-length / 2, length / 2) for y, z in yz], "tray_moulding", **plastic,
        )  # fmt: skip
        box(
            tray, f"tray_rim_{sign:+}", [length / 2, 0.0006, height / 2],
            [0, sign * (width / 2 - 0.0006), height / 2], "tray_moulding", **plastic,
        )  # fmt: skip
        # End blocks follow the rounded entrance at every height; a plain
        # rectangular block from x = 88 mm would leave a false ledge.
        xz = [(0.088, 0.0016), (0.0944, 0.012), (length / 2, 0.012), (length / 2, 0.0016)]
        convex(
            asset, tray, f"tray_end_{sign:+}",
            [[sign * x, y, z] for y in (-width / 2, width / 2) for x, z in xz], "tray_moulding", **plastic,
        )  # fmt: skip
    # Rounded cavity ends: convex sectors outside the pencil's footprint.
    for sign in (-1, 1):
        for i, a in enumerate(np.linspace(-np.pi / 2, np.pi / 2, 17)[:-1]):
            angles = [a, a + np.pi / 16]
            points = []
            for z, r in [(0.0016, 0.0056), (0.012, 0.012)]:
                for theta in angles:
                    points.append([sign * (0.0824 + r * np.cos(theta)), r * np.sin(theta), z])
                    points.append([sign * (0.0824 + r), r * np.sin(theta), z])
            convex(
                asset, tray, f"tray_recess_end_{sign:+}_{i:02}", points, "tray_moulding", **plastic
            )
    _add_paper_tab(tray, length)


def _add_paper_tab(tray, length):
    """Folding paper pull tab with passive bends at its attachment, foot and outer fold.

    A rigid protruding foot would hook a fingertip during pickup, so the paper
    bends through small passive joints; no joint is actuated.
    """
    tab = {"friction": "0.3 0.001 0.00002", "condim": "4", "priority": "1"}
    attachment = ET.SubElement(
        tray, "body", name="pencil_tab_attachment", pos=format_vector([-length / 2, -0.005, 0.001])
    )
    ET.SubElement(
        attachment, "joint", name="paper_attachment_bend", type="ball", range="0 1.5",
        stiffness="0.04", damping="0.0001", armature="0.0000001",
    )  # fmt: skip
    box(
        attachment,
        "tray_tab_foot_inner",
        [0.0035, 0.013, 0.0004],
        [-0.0035, 0, 0],
        "paper_tab",
        mass="0.000075",
        **tab,
    )
    foot = ET.SubElement(attachment, "body", name="pencil_tab_foot", pos="-.007 0 0")
    ET.SubElement(
        foot, "joint", name="paper_foot_bend", type="ball", range="0 1.5", stiffness="0.02",
        damping="0.0001", armature="0.0000001",
    )  # fmt: skip
    box(
        foot,
        "tray_tab_foot_outer",
        [0.0035, 0.013, 0.0004],
        [-0.0035, 0, 0],
        "paper_tab",
        mass="0.000075",
        **tab,
    )
    fold = ET.SubElement(foot, "body", name="pencil_pull_tab", pos="-.007 0 0")
    ET.SubElement(
        fold, "joint", name="paper_fold", type="hinge", axis="0 1 0", range="-1.45 1.45",
        stiffness="0.03", damping="0.00015", armature="0.0000001",
    )  # fmt: skip
    box(
        fold,
        "tray_tab_fold",
        [0.0007, 0.013, 0.007],
        [0, 0, 0.007],
        "paper_tab",
        mass="0.0003",
        **tab,
    )


def add_objects(root, layout):
    """Add the pencil, sleeve and tray as independent free bodies; return their names."""
    asset, world = root.find("asset"), root.find("worldbody")
    for name, rgba, specular, shine, roughness in MATERIALS:
        ET.SubElement(
            asset, "material", name=name, rgba=rgba, specular=specular, shininess=shine,
            roughness=roughness, metallic="0",
        )  # fmt: skip
    packaging = packaging_from(layout)
    _add_pencil(asset, world, layout)
    _add_sleeve(world, layout, packaging)
    _add_tray(asset, world, layout, packaging)
    return list(OBJECTS)


def _packaging_assumption(layout):
    packaging = packaging_from(layout)
    if not packaging["overridden"]:
        return []
    sleeve, tray = packaging["sleeve"], packaging["tray"]
    return [
        "Packaging dimensions override the accepted estimates: sleeve "
        f"{sleeve['length'] * 1000:g} x {sleeve['width'] * 1000:g} x {sleeve['height'] * 1000:g} mm "
        f"({sleeve['wall'] * 1000:g} mm walls, {sleeve['mass'] * 1000:g} g), tray "
        f"{tray['length'] * 1000:g} x {tray['width'] * 1000:g} x {tray['height'] * 1000:g} mm "
        f"({tray['mass'] * 1000:g} g). The pencil recess keeps its accepted profile. "
        + packaging["evidence"]
    ]


def _assumptions(times, layout):
    return (
        [
            f"All {len(times):,} human action samples are replayed once using their original timestamps, with no smoothing, clipping or retiming.",
            "The task is packaging a Pencil Pro: open the sliding tray, place the pencil in its recess, and close it. This is visible in all four source views.",
            "Cameras, table/background, YAM CAD, D405 meshes, materials, controller gains and gripper contacts are inherited from the approved workstation.",
            f"Apple Pencil Pro dimensions and mass (166 mm, 8.9 mm, 19.15 g) use {PENCIL_SPEC_URL}. Packaging dimensions, mass, friction and initial poses are RGB-derived estimates.",
            "The pencil, hollow sleeve and recessed tray are independent free bodies. The paper tab has passive bends at its attachment, across its foot, and at its outer fold. Their stiffness, damping and paper-specific friction are estimates. All movement is caused by gravity and contacts; no scripted object trajectory, grasp weld or sliding constraint is used.",
            "The inherited wrist mount and camera extrinsics are estimates. Lens distortion and exposure are not simulated. The hardware torque gripper uses the inherited bounded effective position servo.",
            "Session gripper motor endpoints differ slightly; normalized commands retain the inherited 47.5 mm finger-travel mapping.",
            "Local replay uses zero API calls and waits for human review after one complete episode.",
            layout["evidence"],
        ]
        + _packaging_assumption(layout)
        + [r["evidence"] for r in layout.get("base_registration", {}).values()]
    )


def prepare(episode, template, output, layout, runs_dir=RUNS_DIR):
    """Write station.xml, config.json, layout.json and evidence for the packaging task."""
    if template is None:
        template = Path(output) / "build/work/station"
        reconstruction = read_json(TWIN_ROOT / "scenes/rings/reconstruction.json")
        rings.prepare(episode, template / "calibration", template, reconstruction, runs_dir)
    episode, template, output = (Path(p).absolute() for p in (episode, template, output))
    check_separate(template, output)
    config = read_json(template / "config.json")
    template_episode = Path(load_config(template / "config.json").replay.path)
    endpoints = check_same_hardware(
        read_json(template_episode / "metadata.json"), read_json(episode / "metadata.json"), episode
    )
    times = np.load(episode / "timestamp.npy", allow_pickle=False)
    check_timestamps(times)

    root = ET.parse(template / config["scene"]["model"]).getroot()
    root.set("model", "yam_ultra_apple_pencil_packaging")
    world, asset = root.find("worldbody"), root.find("asset")
    template_objects = set(config["scene"]["tracked_bodies"])
    for body in list(world.findall("body")):
        if body.get("name") in template_objects:
            world.remove(body)
    used_meshes = {node.get("mesh") for node in root.iter("geom")}
    for mesh in list(asset.findall("mesh")):
        if mesh.get("name") not in used_meshes:
            asset.remove(mesh)
    for side, registration in layout.get("base_registration", {}).items():
        if side not in ("left", "right") or not registration.get("evidence"):
            raise ValueError("Base registration needs an arm and evidence")
        root.find(f".//body[@name='{side}_base']").set(
            "pos", format_vector(registration["position"])
        )
    names = add_objects(root, layout)

    config.update(
        task="Pack the Apple Pencil into its sliding tray — YAM Ultra workstation",
        execution_mode="local_replay",
        initial_rounds=1,
        refinement={"max_trials": 0},
        output_dir=relative_path(runs_dir, output),
    )
    config["scene"].update(
        model="station.xml",
        tracked_bodies=names,
        diagnostic_bodies=names + PAPER_TAB_BODIES,
        parameters=[],
        objects=[],
    )
    point_inputs_at_recording(config, episode, output, times)
    duration = float(times[-1] - times[0] + config["replay"]["last_hold_s"])
    if duration > REVIEW_TIMES_S[-1]:
        config["render"]["keyframe_fractions"] = [t / duration for t in REVIEW_TIMES_S] + [1]
    config["assumptions"] = _assumptions(times, layout)

    output.mkdir(parents=True, exist_ok=True)
    inherited = copy_template_files(template, output)
    ET.indent(root)
    ET.ElementTree(root).write(output / "station.xml", encoding="unicode")
    write_json(output / "config.json", config)
    write_json(output / "layout.json", layout)
    shutil.copy2(template / "scene_evidence.json", output / "template_scene_evidence.json")
    write_json(
        output / "scene_evidence.json",
        {
            "recording": relative_path(episode, output),
            "template": relative_path(template, output),
            "template_station_sha256": sha256(template / "station.xml"),
            "template_config_sha256": sha256(template / "config.json"),
            "inherited_file_hashes": inherited,
            "gripper_motor_endpoint_changes": endpoints,
            "sample_count": len(times),
            "dimensions_source": PENCIL_SPEC_URL,
            "layout": layout,
            "assumptions": config["assumptions"],
        },
    )
    load_config(output / "config.json")  # the written configuration must validate
    return output / "config.json"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--episode", required=True, type=Path, help="raw YAM Ultra episode folder")
    parser.add_argument(
        "--template",
        type=Path,
        help="compatible workstation folder (default: build from this episode)",
    )
    parser.add_argument("--output", required=True, type=Path, help="task folder to write")
    parser.add_argument(
        "--layout", required=True, type=Path, help="initial poses and their evidence"
    )
    parser.add_argument(
        "--runs", type=Path, default=RUNS_DIR, help="where replays of this task are written"
    )
    args = parser.parse_args()
    print(prepare(args.episode, args.template, args.output, read_json(args.layout), args.runs))


if __name__ == "__main__":
    main()

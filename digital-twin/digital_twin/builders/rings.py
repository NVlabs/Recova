# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the YAM Ultra ring-stacking workstation from one recording (no replay).

    python -m digital_twin.builders.rings \
        --episode data/recordings/insert_circle_green/<episode-id> \
        --output tasks/rings/insert_green \
        --reconstruction tasks/rings/insert_green/reconstruction.json

The arm chain comes from the vendored i2rt YAM Ultra model at the revision
named in the episode metadata; the recorded joint PD gains become the actuator
gains. Rings are hollow (48 convex sectors around an open hole) and the peg
stand is a free body, so all object motion comes from contact. Ring, peg and
table geometry are estimates from the first top-camera frame unless the
reconstruction file provides them; source calibration is kept as evidence.
"""

from __future__ import annotations

import argparse
import copy
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

from ..scene.hardware import FLANGE_QUAT, ULTRA_ARM_ROOT
from ..scene.mjcf import format_vector
from ..storage import read_json, relative_path, sha256, write_json
from .common import RUNS_DIR, astra_agent, parameter, recording_video

WRIST_CAMERA = Path(__file__).resolve().parents[1] / "scene/assets/wrist_d405"
IMAGE_SIZE = (640, 480)
TABLE_TEXTURE_CROP = (15, 105, 625, 195)  # pixels of the first top-camera frame
TABLE_TEXTURE_SIZE = (1024, 512)
DEFAULT_TABLE_HEIGHT_M = 0.735
DEFAULT_CONTACT_TIME_CONSTANT_S = 0.008
RING_FRICTION = "0.65 0.005 0.0001"

# name, initial top-camera pixel, outer radius, inner radius, thickness (m), mass (kg), RGBA
RING_PRIORS = [
    ("purple_ring", [452, 309], 0.042, 0.008, 0.015, 0.045, [0.24, 0.12, 0.43, 1]),
    ("blue_ring", [244, 238], 0.033, 0.008, 0.015, 0.035, [0.015, 0.48, 0.64, 1]),
    ("orange_ring", [231, 277], 0.023, 0.008, 0.015, 0.025, [0.80, 0.15, 0.055, 1]),
    ("green_ring", [204, 318], 0.029, 0.008, 0.015, 0.030, [0.29, 0.52, 0.32, 1]),
]
PEG_PIXEL_PRIOR = [331, 301]
PEG_BASE_HALF_HEIGHT = 0.009


# ----------------------------------------------------------------- geometry


def quat_from_matrix(rotation):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.asarray(rotation).ravel())
    return q


def optical_camera(transform, intrinsics):
    """MuJoCo camera attributes for an OpenCV optical frame (+X right, +Y down, +Z forward)."""
    transform = np.asarray(transform, dtype=float)
    return {
        "pos": transform[:3, 3].tolist(),
        "quat": quat_from_matrix(transform[:3, :3] @ np.diag([1.0, -1.0, -1.0])).tolist(),
        "resolution": list(IMAGE_SIZE),
        "sensorsize": [640.0, 480.0],
        "focalpixel": [intrinsics["fx"], intrinsics["fy"]],
        # MuJoCo expects the principal point as an offset from the image centre, +Y up.
        "principalpixel": [320 - intrinsics["ppx"], 240 - intrinsics["ppy"]],
        "evidence": "Intrinsics from episode metadata. Extrinsic provenance and fitting limits are saved in scene_evidence.json.",
    }


def plane_point(pixel, height, transform, intrinsics):
    """Intersection of a pixel's camera ray with the horizontal plane z = height."""
    ray = np.array(
        [
            (pixel[0] - intrinsics["ppx"]) / intrinsics["fx"],
            (pixel[1] - intrinsics["ppy"]) / intrinsics["fy"],
            1.0,
        ]
    )
    direction = transform[:3, :3] @ ray
    origin = transform[:3, 3]
    return origin + direction * ((height - origin[2]) / direction[2])


def annulus(
    root, name, position, outer, inner, thickness, mass, color, count=48, bevel=0.0,
    contact_time_constant=DEFAULT_CONTACT_TIME_CONSTANT_S,
):  # fmt: skip
    """A free rigid ring made of `count` convex sectors, leaving the hole open."""
    world, asset = root.find("worldbody"), root.find("asset")
    body = ET.SubElement(world, "body", name=name, pos=format_vector(position))
    ET.SubElement(body, "freejoint", name=name + "_free")
    if not (
        0 < inner < outer and thickness > 0 and 0 <= bevel < min(thickness / 2, (outer - inner) / 2)
    ):
        raise ValueError("Invalid annulus dimensions or bevel")
    half = thickness / 2
    profile = [(inner, -half), (outer, -half), (outer, half), (inner, half)]
    if bevel:
        profile = [
            (inner + bevel, -half), (outer - bevel, -half),
            (outer, -half + bevel), (outer, half - bevel),
            (outer - bevel, half), (inner + bevel, half),
            (inner, half - bevel), (inner, -half + bevel),
        ]  # fmt: skip
    for i in range(count):
        a, b = 2 * np.pi * np.array([i, i + 1]) / count
        points = [[r * np.cos(t), r * np.sin(t), z] for t in [a, b] for r, z in profile]
        mesh = name + f"_sector_{i:02d}"
        ET.SubElement(asset, "mesh", name=mesh, vertex=format_vector(np.ravel(points)))
        ET.SubElement(
            body, "geom", name=mesh, type="mesh", mesh=mesh, mass=str(mass / count),
            rgba=format_vector(color), friction=RING_FRICTION, condim="4",
            solref=format_vector([contact_time_constant, 1]), solimp="0.95 0.99 0.001",
        )  # fmt: skip
    return body


def peg_shaft(root, body, radius, length, rounding=0.0):
    """Solid wooden shaft with an optional rounded upper rim and a flat cap."""
    if radius <= 0 or length <= 0 or not 0 <= rounding < min(radius, length):
        raise ValueError("Invalid peg dimensions or tip rounding")
    attributes = dict(
        name="peg_shaft", mass="0.03", rgba="0.82 0.77 0.65 1", friction="0.4 0.003 0.0001"
    )
    if not rounding:
        return ET.SubElement(
            body, "geom", type="cylinder", size=format_vector([radius, length / 2]),
            pos=format_vector([0, 0, 0.009 + length / 2]), **attributes,
        )  # fmt: skip
    profile = [(radius, 0.0), (radius, length - rounding)]
    profile += [
        (radius - rounding + rounding * np.cos(a), length - rounding + rounding * np.sin(a))
        for a in np.linspace(0, np.pi / 2, 7)[1:]
    ]
    vertices = [
        [r * np.cos(a), r * np.sin(a), z]
        for r, z in profile
        for a in np.linspace(0, 2 * np.pi, 64, endpoint=False)
    ]
    ET.SubElement(
        root.find("asset"),
        "mesh",
        name="rounded_peg_shaft",
        vertex=format_vector(np.ravel(vertices)),
    )
    return ET.SubElement(
        body, "geom", type="mesh", mesh="rounded_peg_shaft", pos="0 0 0.009", **attributes
    )


def add_wrist_camera(terminal, side, mounting):
    """Wrist D405 at the legacy station's camera-to-gripper pose, in the native Ultra frame."""
    inverse = FLANGE_QUAT * np.array([1.0, -1.0, -1.0, -1.0])
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, inverse)
    quat = np.empty(4)
    mujoco.mju_mulQuat(quat, inverse, np.asarray(mounting["quat"]))
    wrist = ET.SubElement(
        terminal, "body", name=side + "_wrist_camera_mount",
        pos=format_vector(rotation.reshape(3, 3) @ mounting["pos"]), quat=format_vector(quat),
        gravcomp="1",
    )  # fmt: skip
    ET.SubElement(
        wrist, "geom", name=side + "_d405_visual", type="mesh", mesh="camera_d405",
        material="d405_finish", mass="0.045", contype="0", conaffinity="0", group="2",
    )  # fmt: skip
    frame = ET.SubElement(
        wrist, "body", name=side + "_camera_frame", pos=format_vector(mounting["frame_pos"]),
        quat=format_vector(mounting["frame_quat"]),
    )  # fmt: skip
    ET.SubElement(
        frame,
        "camera",
        name=side + "_camera",
        quat=format_vector(mounting["camera_quat"]),
        fovy="62",
    )


# ------------------------------------------------------------------ station


def _station_assets(root, source, output, camera):
    """Arm meshes, the D405 mesh and the workstation materials."""
    asset = ET.SubElement(root, "asset")
    assets = output / "assets"
    assets.mkdir(exist_ok=True)
    for original in source.find("asset"):
        node = copy.deepcopy(original)
        path = ULTRA_ARM_ROOT / "assets" / node.get("file")
        shutil.copy2(path, assets / path.name)
        node.set("file", "assets/" + path.name)
        asset.append(node)
    if sha256(WRIST_CAMERA / "d405.stl") != camera["mesh_sha256"]:
        raise ValueError("Reused D405 camera mesh changed")
    shutil.copy2(WRIST_CAMERA / "d405.stl", assets / "d405.stl")
    ET.SubElement(asset, "mesh", name="camera_d405", file="assets/d405.stl")
    ET.SubElement(
        asset, "material", name="d405_finish", rgba="0.792157 0.819608 0.933333 1",
        specular="0.45", shininess="0.4", metallic="0.35", roughness="0.4",
    )  # fmt: skip
    # Both PBR and classic OpenGL properties are set; the monitor renders with the latter.
    ET.SubElement(
        asset, "material", name="yam_anodized_metal", rgba="0.17 0.185 0.205 1",
        specular="0.65", shininess="0.5", metallic="0.65", roughness="0.32",
    )  # fmt: skip
    ET.SubElement(
        asset, "material", name="yam_motor_finish", rgba="0.095 0.105 0.12 1",
        specular="0.5", shininess="0.4", metallic="0.35", roughness="0.42",
    )  # fmt: skip
    ET.SubElement(asset, "texture", name="table_wood", type="2d", file="assets/table_wood.png")
    ET.SubElement(
        asset, "material", name="table_wood", texture="table_wood", texrepeat="1 1",
        rgba="0.92 0.92 0.92 1", specular="0.2", shininess="0.25",
    )  # fmt: skip


def _station_world(world):
    """Lights, floor, tables, frame posts and backdrop."""
    ET.SubElement(
        world,
        "light",
        pos="0.25 0 2.3",
        dir="0 0 -1",
        diffuse="0.5 0.5 0.5",
        specular="0.35 0.35 0.35",
    )
    ET.SubElement(
        world, "geom", name="floor", type="plane", size="3 3 0.02", rgba="0.25 0.25 0.27 1"
    )
    ET.SubElement(
        world, "geom", name="support_table", type="box", size="0.2 0.75 0.025", pos="-0.2 0 0.725",
        rgba="0.86 0.85 0.82 1",
    )  # fmt: skip
    ET.SubElement(
        world, "geom", name="worktop", type="box", size="0.385 0.78 0.016", pos="0.455 0 0.719",
        material="table_wood", friction="0.65 0.005 0.0001",
    )  # fmt: skip
    for x in [0.16, 0.9]:
        for y in [-0.69, 0.69]:
            ET.SubElement(
                world, "geom", type="box", size="0.025 0.025 0.35", pos=format_vector([x, y, 0.35]),
                rgba="0.08 0.08 0.09 1",
            )  # fmt: skip
    ET.SubElement(
        world, "geom", name="backdrop", type="box", size="0.01 1.4 1", pos="1.16 0 1",
        rgba="0.025 0.03 0.035 1", contype="0", conaffinity="0",
    )  # fmt: skip


def _add_arm(world, source, side, y, camera, info, actuator, equality, contact):
    """One YAM Ultra arm with visual CAD, convex collision copies and recorded gains."""
    base = ET.SubElement(world, "body", name=side + "_base", pos=format_vector([0, y, 0.75]))
    for original in source.find("worldbody"):
        node = copy.deepcopy(original)
        for part in node.iter():
            if part.get("name"):
                name = part.get("name")
                renamed = name.replace("link", "link_") if part.tag == "body" else name
                part.set("name", side + "_" + renamed)
            if part.tag == "body":
                part.set("gravcomp", "1")
            if part.tag == "joint":
                part.set("damping", "0.1")
                part.set("armature", "0.01")
            if part.tag == "geom":
                part.attrib.pop("rgba", None)
                anodized = part.get("mesh") in {"link2", "link3", "link4"}
                part.set("material", "yam_anodized_metal" if anodized else "yam_motor_finish")
                part.set("contype", "0")
                part.set("conaffinity", "0")
                part.set("group", "2")
        # Visual CAD plus conservative rigid convex collision copies.
        for parent in list(node.iter()):
            for geom in list(parent.findall("geom")):
                collision = copy.deepcopy(geom)
                collision.set("contype", "1")
                collision.set("conaffinity", "1")
                collision.set("group", "3")
                parent.append(collision)
        base.append(node)
    terminal = base.find(f".//body[@name='{side}_link_6']")
    terminal.set("pos", "2.39858e-07 -0.0419481 0.0404996")
    terminal.set("quat", "0.499998 -0.5 -0.5 -0.500002")
    terminal.find("joint").set("axis", "0 0 -1")
    # Placeholder fingers keep the base bundle valid; the yam_ultra_linear_4310
    # robot profile replaces them with the official gripper.
    for finger_name, sign in [("left", 1), ("right", -1)]:
        body = ET.SubElement(terminal, "body", name=f"{side}_{finger_name}_link_finger")
        ET.SubElement(
            body, "joint", name=f"{side}_{finger_name}_finger", type="slide", axis="0 0 1",
            range="0 0.0475" if sign == 1 else "-0.0475 0",
        )  # fmt: skip
        ET.SubElement(
            body, "geom", type="sphere", size="0.001", mass="0.01", contype="0", conaffinity="0"
        )
    add_wrist_camera(terminal, side, camera["mounting"])
    for i in range(1, 7):
        ET.SubElement(
            actuator, "general", name=f"{side}_joint{i}", joint=f"{side}_joint{i}", biastype="affine",
            gainprm=str(info["kp"][i - 1]),
            biasprm=format_vector([0, -info["kp"][i - 1], -info["kd"][i - 1]]),
            ctrlrange=format_vector(info["joint_limits"][i - 1]), forcerange="-10 10",
        )  # fmt: skip
    ET.SubElement(
        actuator, "general", name=side + "_gripper", joint=side + "_left_finger", biastype="affine",
        gainprm="300", biasprm="0 -300 -10", ctrlrange="0 0.0475",
    )  # fmt: skip
    ET.SubElement(
        equality,
        "joint",
        joint1=side + "_left_finger",
        joint2=side + "_right_finger",
        polycoef="0 -1 0 0 0",
    )
    ET.SubElement(contact, "exclude", body1=side + "_base", body2=side + "_link_2")


def make_station(metadata, output):
    """The two-arm YAM Ultra workstation (native joint chain, recorded servo gains)."""
    source = ET.parse(ULTRA_ARM_ROOT / "yam_ultra.xml").getroot()
    root = ET.Element("mujoco", model="yam_ultra_ring_insertion_workstation")
    ET.SubElement(root, "compiler", angle="radian")
    ET.SubElement(root, "option", integrator="implicitfast", cone="elliptic", timestep="0.002")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="480")
    ET.SubElement(
        visual, "headlight", ambient="0.5 0.5 0.5", diffuse="0.5 0.5 0.5", specular="0.25 0.25 0.25"
    )
    default = ET.SubElement(root, "default")
    ET.SubElement(default, "geom", solref="0.008 1", solimp="0.95 0.99 0.001")
    finger = ET.SubElement(default, "default", {"class": "finger"})
    ET.SubElement(finger, "joint", type="slide", armature="0.01", damping="0.2")
    camera = read_json(WRIST_CAMERA / "provenance.json")
    _station_assets(root, source, output, camera)
    world = ET.SubElement(root, "worldbody")
    _station_world(world)
    actuator, equality, contact = (
        ET.SubElement(root, n) for n in ["actuator", "equality", "contact"]
    )
    for side, y in [("left", 0.30), ("right", -0.30)]:
        info = metadata["robot_info"][side]
        _add_arm(world, source, side, y, camera, info, actuator, equality, contact)
    for name in ["top", "bottom"]:
        ET.SubElement(world, "camera", name=name + "_camera", pos="0 0 2", fovy="50")
    return root


# ----------------------------------------------------------------- objects


def _add_rings_and_peg(root, measured, height, top, intrinsics, contact_time):
    """Free rings and peg stand at reconstructed (or RGB-projected) initial poses."""
    geometry = measured.get("rings", {})
    positions, params = {}, []
    for name, pixel, outer, inner, thickness, mass, color in RING_PRIORS:
        spec = geometry.get(name, {})
        pixel = spec.get("pixel", pixel)
        thickness = spec.get("thickness", thickness)
        position = np.array(
            spec.get("position", plane_point(pixel, height + thickness, top, intrinsics))
        )
        if "position" not in spec:
            position[2] = height + thickness / 2 + 0.0002
        outer = spec.get("outer_radius", outer)
        inner = spec.get("inner_radius", inner)
        bevel = spec.get("bevel", 0.0)
        annulus(
            root,
            name,
            position,
            outer,
            inner,
            thickness,
            mass,
            color,
            bevel=bevel,
            contact_time_constant=contact_time,
        )
        positions[name] = {
            "position": position.tolist(),
            "outer_radius": outer,
            "inner_radius": inner,
            "thickness": thickness,
            "mass": mass,
            "bevel": bevel,
        }
        params.append(
            parameter(
                name + "_position",
                "body",
                name,
                "pos",
                position.tolist(),
                (position - [0.035, 0.035, 0]).tolist(),
                (position + [0.035, 0.035, 0.015]).tolist(),
                "m",
                "Initial RGB silhouette projected onto estimated tabletop plane; not a measured 3D pose.",
            )  # fmt: skip
        )

    peg_spec = measured.get("peg", {})
    peg_pixel = peg_spec.get("pixel", PEG_PIXEL_PRIOR)
    peg_pos = np.array(
        peg_spec.get("position", plane_point(peg_pixel, height + 0.018, top, intrinsics))
    )
    if "position" not in peg_spec:
        peg_pos[2] = height + PEG_BASE_HALF_HEIGHT + 0.0002
    peg = ET.SubElement(
        root.find("worldbody"), "body", name="peg_stand", pos=format_vector(peg_pos),
        euler=format_vector([0, 0, peg_spec.get("yaw", 0.3)]),
    )  # fmt: skip
    ET.SubElement(peg, "freejoint", name="peg_stand_free")
    ET.SubElement(
        peg, "geom", name="peg_base", type="box", size="0.045 0.045 0.009", mass="0.12",
        rgba="0.79 0.71 0.58 1", friction="0.7 0.005 0.0001",
    )  # fmt: skip
    length, radius = peg_spec.get("length", 0.19), peg_spec.get("radius", 0.006)
    peg_shaft(root, peg, radius, length, peg_spec.get("tip_rounding", 0.0))
    params.append(
        parameter(
            "peg_stand_position",
            "body",
            "peg_stand",
            "pos",
            peg_pos.tolist(),
            (peg_pos - [0.035, 0.035, 0]).tolist(),
            (peg_pos + [0.035, 0.035, 0.015]).tolist(),
            "m",
            "Initial stand base observed in video; free rigid body allows contact-induced movement.",
        )  # fmt: skip
    )
    peg_record = {
        "position": peg_pos.tolist(),
        "radius": radius,
        "length": length,
        "tip_rounding": peg_spec.get("tip_rounding", 0.0),
    }
    return positions, params, peg_record


# ------------------------------------------------------------------ config


ASSUMPTIONS = [
    "Arm CAD and flange mounting use the episode's exact i2rt revision. Wrist cameras reuse the previous Mahjong D405 CAD and mount, transformed into the native Ultra frame; this is not a measured new wrist calibration.",
    "Episode intrinsics supersede older cached intrinsics. Stored July extrinsics are priors and their camera mapping/current poses need verification against this September recording.",
    "Ring and peg dimensions, masses, friction and tabletop height are RGB-derived estimates. Ring collisions consist of 48 convex sectors with a genuinely open hole.",
    "Objects move only through MuJoCo contacts and gravity. No scripted insertion, weld or object teleport is used. Reconstruction revisions and their evidence are recorded alongside the scene.",
    "Arm PD gains come from metadata with model gravity compensation. Torque-mode hardware gripper is approximated by a bounded effective position servo; compliance and force response are uncalibrated.",
    "The tabletop texture is a crop of the actual first reference frame; lighting and unobserved background geometry are approximate.",
    "Wrist lens distortion and exposure differences are not simulated. Local replay has no API assessment; human review determines the next correction.",
]
GRIPPER_APPEARANCE = dict(
    rgba=[0.17, 0.185, 0.205, 1],
    specular=0.65,
    shininess=0.5,
    metallic=0.65,
    roughness=0.32,
    evidence="Review: match the gripper to the YAM arm's charcoal metal color and highlights.",
)
ARM_APPEARANCE = {
    "finish": "yam_anodized_metal",
    "rgba": [0.17, 0.185, 0.205, 1],
    "metallic": 0.65,
    "roughness": 0.32,
    "specular": 0.65,
    "shininess": 0.5,
    "evidence": "Review: brighten the black metal links and preserve darker motor housings. Native renderer uses specular/shininess; PBR values are retained in MJCF.",
}


def _replay_channels():
    channels = []
    for side, offset in [("left", 0), ("right", 7)]:
        channels.extend(
            dict(
                actuator=f"{side}_joint{i + 1}",
                column=offset + i,
                semantics="position",
                unit="radian",
                mapping_evidence="Episode metadata: absolute six-joint targets in radians.",
            )
            for i in range(6)
        )
        channels.append(
            dict(
                actuator=side + "_gripper",
                column=offset + 6,
                semantics="position",
                unit="normalized",
                scale=0.0475,
                mapping_evidence="Recorded normalized Linear 4310 opening, 1=open; official finger travel 47.5 mm.",
            )
        )
    return channels


def _task_config(
    episode, output, metadata, measured, times, params, positions, target, cameras, runs_dir
):
    task_name = metadata.get("task_name", "Insert the purple circle.").rstrip(".")

    def video(camera):
        return dict(
            path=relative_path(recording_video(episode, camera), output),
            source="real",
            timing="action_samples",
            alignment_evidence="One video frame per action sample at 30 fps. Original timestamps drive physics; video correspondence uses sample indices.",
        )

    def view_evidence(camera):
        if camera in {"left", "right"}:
            return f"Recorded {camera} view; saved-state comparisons with exact sample correspondence. Wrist poses estimated."
        return "Recorded bottom view. Extrinsics are reconstructed estimates; source calibration is retained."

    gripper_physics = dict(
        stiffness_N_per_m=700,
        damping_Ns_per_m=10,
        force_limit_N=8,
        friction=[0.8, 0.005, 0.0001],
        collision_mode="decomposed",
        evidence="Initial effective servo prior for recorded torque-mode grip; not transferred as a calibrated Mahjong fit.",
    )
    gripper_physics.update(measured.get("gripper_physics", {}))
    assumptions = [
        f"The entire {len(times):,}-sample episode is replayed once. No actions are smoothed, clipped or retimed.",
        *ASSUMPTIONS,
    ]
    config = dict(
        task=task_name + " — YAM Ultra workstation",
        execution_mode="local_replay",
        initial_rounds=1,
        refinement={"max_trials": 0},
        output_dir=relative_path(runs_dir, output),
        agent=astra_agent(),
        replay=dict(
            format="yam",
            path=relative_path(episode, output),
            timing="timestamps",
            last_hold_s=float(np.median(np.diff(times))),
            interpolation="hold",
            initial_state="recorded",
            channels=_replay_channels(),
        ),
        scene=dict(
            model="station.xml",
            robot_profile="yam_ultra_linear_4310",
            objects=[],
            parameters=params,
            timestep_s=measured.get("timestep_s", 0.002),
            tracked_bodies=[*positions, "peg_stand"],
            diagnostic_bodies=[target],
            camera_calibration=cameras,
            gripper_physics=gripper_physics,
            gripper_appearance=GRIPPER_APPEARANCE,
            solver=dict(
                integrator="implicitfast",
                cone="elliptic",
                iterations=100,
                tolerance=1e-9,
                evidence="Stable rigid contact solver; no hidden settling or action changes.",
            ),
        ),
        render=dict(
            width=640,
            height=480,
            fps=12,
            camera="top_camera",
            azimuth=35,
            elevation=-30,
            distance=1.8,
            lookat=[0.3, 0, 0.92],
            keyframe_fractions=[0, 0.1, 0.155, 0.2, 0.3, 0.4, 0.6, 0.66, 0.8, 0.9, 1],
        ),  # fmt: skip
        video=video("top"),
        views={
            camera: dict(
                camera=camera + "_camera", video=video(camera), evidence=view_evidence(camera)
            )
            for camera in ["bottom", "left", "right"]
        },
        assumptions=assumptions,
    )
    return config, gripper_physics


def prepare(episode, calibration, output, reconstruction=None, runs_dir=RUNS_DIR):
    """Write station.xml, assets/, calibration/, config.json and scene_evidence.json."""
    episode, calibration, output = (Path(p).absolute() for p in (episode, calibration, output))
    output.mkdir(parents=True, exist_ok=True)
    metadata = read_json(episode / "metadata.json")
    if metadata.get("arm_type") != "YAM_ULTRA" or metadata.get("gripper_type") != "LINEAR_4310":
        raise ValueError("This builder requires the recorded YAM Ultra / Linear 4310 hardware")
    provenance = read_json(ULTRA_ARM_ROOT / "provenance.json")
    if metadata["i2rt_revision"] != provenance["commit"]:
        raise ValueError("Arm CAD revision does not match recording")
    for relative, expected in provenance["files_sha256"].items():
        if sha256(ULTRA_ARM_ROOT / relative) != expected:
            raise ValueError("Vendored Ultra asset changed: " + relative)

    calibration_out = output / "calibration"
    calibration_out.mkdir(exist_ok=True)
    if calibration.resolve() != calibration_out.resolve():
        for path in sorted(calibration.glob("*.json")):
            if "intrinsics" in path.name or "extrinsics" in path.name:
                shutil.copy2(path, calibration_out / path.name)
    root = make_station(metadata, output)
    reader = imageio.get_reader(recording_video(episode, "top"))
    try:
        first = Image.fromarray(reader.get_data(0))
        first.crop(TABLE_TEXTURE_CROP).resize(TABLE_TEXTURE_SIZE).save(
            output / "assets/table_wood.png"
        )
    finally:
        reader.close()

    measured = reconstruction or {}
    contact_time = measured.get("contact_time_constant_s", DEFAULT_CONTACT_TIME_CONSTANT_S)
    root.find("default/geom").set("solref", format_vector([contact_time, 1]))
    task_name = metadata.get("task_name", "Insert the purple circle.").rstrip(".")
    colors = ["purple", "blue", "orange", "green"]
    default_target = next((c + "_ring" for c in colors if c in task_name.lower()), "purple_ring")
    target = measured.get("target_ring", default_target)
    top = np.array(
        measured.get("top_T_world_optical", read_json(calibration / "cam3_cam_extrinsics_R.json"))
    )
    bottom = np.array(
        measured.get(
            "bottom_T_world_optical", read_json(calibration / "front_cam_extrinsics_R.json")
        )
    )
    if not reconstruction:
        # Stored extrinsics use the planner frame, 0.75 m below the station world.
        top[2, 3] += 0.75
        bottom[2, 3] += 0.75
    height = measured.get("table_height_m", DEFAULT_TABLE_HEIGHT_M)
    root.find(".//geom[@name='worktop']").set("pos", format_vector([0.455, 0, height - 0.016]))
    for side in ["left", "right"]:
        if side + "_base_position" in measured:
            root.find(f".//body[@name='{side}_base']").set(
                "pos", format_vector(measured[side + "_base_position"])
            )
    intrinsics = {
        cam: metadata["camera_info"][cam + "_camera"]["intrinsic_data"]
        for cam in ["top", "bottom", "left", "right"]
    }
    cameras = {
        "top_camera": optical_camera(top, intrinsics["top"]),
        "bottom_camera": optical_camera(bottom, intrinsics["bottom"]),
    }
    for side in ["left", "right"]:
        wrist = optical_camera(np.eye(4), intrinsics[side])
        cameras[side + "_camera"] = {k: v for k, v in wrist.items() if k not in {"pos", "quat"}}
    positions, params, peg_record = _add_rings_and_peg(
        root, measured, height, top, intrinsics["top"], contact_time
    )
    ET.indent(root)
    ET.ElementTree(root).write(output / "station.xml", encoding="unicode")

    times = np.load(episode / "timestamp.npy")
    config, gripper_physics = _task_config(
        episode, output, metadata, measured, times, params, positions, target, cameras, runs_dir
    )
    write_json(output / "config.json", config)
    evidence = dict(
        recording=relative_path(episode, output),
        hardware=provenance,
        calibration_hashes={p.name: sha256(p) for p in calibration_out.iterdir()},
        reconstruction=measured,
        initial_geometry=positions,
        peg=peg_record,
        gripper_appearance=GRIPPER_APPEARANCE,
        gripper_physics=gripper_physics,
        wrist_camera=read_json(WRIST_CAMERA / "provenance.json"),
        arm_appearance=ARM_APPEARANCE,
        assumptions=config["assumptions"],
        table_texture=f"RGB crop {list(TABLE_TEXTURE_CROP)} from initial top camera frame.",
    )
    write_json(output / "scene_evidence.json", evidence)
    return output / "config.json"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--episode", type=Path, required=True, help="raw YAM Ultra episode folder")
    parser.add_argument(
        "--calibration", type=Path, help="camera calibration folder (default: <output>/calibration)"
    )
    parser.add_argument("--output", type=Path, required=True, help="task folder to write")
    parser.add_argument(
        "--reconstruction", type=Path, help="reconstruction.json with measured/fitted values"
    )
    parser.add_argument(
        "--runs", type=Path, default=RUNS_DIR, help="where replays of this task are written"
    )
    args = parser.parse_args()
    calibration = args.calibration or args.output / "calibration"
    reconstruction = read_json(args.reconstruction) if args.reconstruction else None
    print(prepare(args.episode, calibration, args.output, reconstruction, args.runs))


if __name__ == "__main__":
    main()

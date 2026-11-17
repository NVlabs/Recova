# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot hardware profiles: install the official i2rt Linear 4310 gripper on a YAM model.

A profile replaces the gripper bodies of a named YAM station (legacy YAM or YAM
Ultra) with the vendored i2rt Linear 4310 model, maps the recorded normalized
gripper opening onto the physical 47.5 mm finger travel through the actuator
gear, and documents every assumption in `hardware.json`. Recorded action arrays
are never edited.
"""

from __future__ import annotations

import copy
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from ..config import GripperPhysics
from ..storage import read_json, sha256, write_json
from .mjcf import format_vector

PROFILE = "yam_linear_4310"
ULTRA_PROFILE = "yam_ultra_linear_4310"
LINEAR_PROFILES = {PROFILE, ULTRA_PROFILE}

ASSET_ROOT = Path(__file__).parent / "assets/i2rt_linear_4310"
COLLISION_ROOT = Path(__file__).parent / "assets/linear4310_collision"
ULTRA_ARM_ROOT = Path(__file__).parent / "assets/i2rt_yam_ultra"

FINGER_TRAVEL = 0.0475  # m per finger, official Linear 4310 travel
LEGACY_OBSERVATION_SCALE = 0.0376  # m per unit opening in the legacy station convention

# Fixed flange-axis conversion from the legacy YAM terminal frame to the i2rt
# gripper frame, checked against both upstream and legacy forward kinematics.
FLANGE_QUAT = np.array([0.0, -np.sqrt(0.5), np.sqrt(0.5), 0.0])

# Defaults used when no explicit gripper_physics is configured.
DEFAULT_STIFFNESS_N_PER_M = 100.0
DEFAULT_DAMPING_NS_PER_M = 10.0

GRIPPER_PARAMETER_FIELDS = {
    "stiffness": "stiffness_N_per_m",
    "damping": "damping_Ns_per_m",
    "force_limit": "force_limit_N",
    "friction": "friction",
}


def gripper_scale(config):
    """Metres of finger travel per unit of recorded normalized opening."""
    if config.scene.robot_profile in LINEAR_PROFILES:
        return FINGER_TRAVEL
    return LEGACY_OBSERVATION_SCALE


def initial_qpos_for_profile(config, inspection):
    """Initial joint state for the selected hardware, from the inspected recording."""
    result = copy.deepcopy(inspection["initial_qpos"])
    recorded_yam = config.replay.format == "yam" and config.replay.initial_state == "recorded"
    if config.scene.robot_profile in LINEAR_PROFILES and recorded_yam:
        # The inspection keeps the recording's own opening convention; only the
        # physical finger initialization changes for the selected hardware.
        observed = inspection.get("observed_gripper_qpos_scale", LEGACY_OBSERVATION_SCALE)
        for side in ("left", "right"):
            for finger in ("left", "right"):
                name = f"{side}_{finger}_finger"
                result[name] = [result[name][0] * FINGER_TRAVEL / observed]
    return result


def apply_robot_profile(root, config, destination, values=None):
    """Install the configured gripper profile into the parsed station `root` in place."""
    if config.scene.robot_profile == "as_supplied":
        return
    if config.replay.format != "yam":
        raise ValueError("The YAM Linear 4310 adapter requires explicitly mapped YAM actions")
    destination = Path(destination)
    upstream = ET.parse(ASSET_ROOT / "linear_4310.xml").getroot()
    asset = root.find("asset")
    provenance = read_json(ASSET_ROOT / "provenance.json")
    for relative, expected in provenance["files_sha256"].items():
        if sha256(ASSET_ROOT / relative) != expected:
            raise ValueError(f"Vendored hardware asset changed: {relative}")

    _add_gripper_meshes(asset, upstream, destination)
    if config.scene.gripper_appearance:
        _add_gripper_material(asset, config.scene.gripper_appearance)
    collision_assets, collision_manifest = {}, None
    physics_settings = config.scene.gripper_physics
    if physics_settings and physics_settings.collision_mode == "decomposed":
        collision_assets, collision_manifest = _add_collision_meshes(asset, destination)

    ultra = config.scene.robot_profile == ULTRA_PROFILE
    flange_quat = np.array([1.0, 0.0, 0.0, 0.0]) if ultra else FLANGE_QUAT
    mappings = {}
    for side in ("left", "right"):
        physics = _side_physics(config, side, values)
        name_map = _install_gripper(
            root, upstream, config, side, physics, flange_quat, collision_assets
        )
        contact = root.find("contact")
        if contact is None:
            contact = ET.SubElement(root, "contact")
        for exclusion in upstream.find("contact"):
            renamed = {attr: name_map[value] for attr, value in exclusion.attrib.items()}
            ET.SubElement(contact, "exclude", **renamed)
        mappings[side] = _configure_gripper_actuator(root, config, side, physics)

    shutil.copy2(ASSET_ROOT / "LICENSE", destination / "assets/i2rt_LICENSE")
    write_json(
        destination / "hardware.json",
        _hardware_report(config, provenance, flange_quat, mappings, collision_manifest),
    )


def _add_gripper_meshes(asset, upstream, destination):
    for mesh in upstream.find("asset"):
        node = copy.deepcopy(mesh)
        source = ASSET_ROOT / "assets" / node.attrib["file"]
        filename = sha256(source)[:12] + "_" + source.name
        shutil.copy2(source, destination / "assets" / filename)
        node.set("name", "linear4310_" + node.attrib["name"])
        node.set("file", "assets/" + filename)
        asset.append(node)


def _add_gripper_material(asset, appearance):
    material = ET.SubElement(
        asset,
        "material",
        name="recorded_gripper_finish",
        rgba=" ".join(map(str, appearance.rgba)),
        specular=str(appearance.specular),
        shininess=str(appearance.shininess),
    )
    for attribute in ("metallic", "roughness"):
        value = getattr(appearance, attribute)
        if value is not None:
            material.set(attribute, str(value))


def _add_collision_meshes(asset, destination):
    """Register the precomputed convex decomposition of both finger tips."""
    manifest = read_json(COLLISION_ROOT / "manifest.json")
    for finger, expected in manifest["source_hashes"].items():
        if sha256(ASSET_ROOT / "assets" / (finger + ".stl")) != expected:
            raise ValueError("Collision decomposition source mesh differs from visual mesh")
    collision_assets = {}
    for finger, filenames in manifest["parts"].items():
        collision_assets["linear4310_" + finger] = []
        for filename in filenames:
            source = COLLISION_ROOT / filename
            digest = sha256(source)
            if digest != manifest["files_sha256"][filename]:
                raise ValueError("Collision asset hash mismatch")
            name = "linear4310_collision_" + source.stem
            target = digest[:12] + "_" + filename
            shutil.copy2(source, destination / "assets" / target)
            ET.SubElement(asset, "mesh", name=name, file="assets/" + target)
            collision_assets["linear4310_" + finger].append(name)
    return collision_assets, manifest


def _side_physics(config, side, values):
    """GripperPhysics for one side, with any `gripper` parameter values applied."""
    settings = config.scene.gripper_physics.model_dump() if config.scene.gripper_physics else None
    for parameter in config.scene.parameters:
        if parameter.element != "gripper":
            continue
        if parameter.target not in {"left", "right"} or not settings:
            raise ValueError(
                "Gripper edits require explicit gripper_physics and a left/right target"
            )
        if parameter.target != side:
            continue
        value = (values or {}).get(parameter.name, parameter.initial)
        if parameter.attribute != "friction" and len(value) != 1:
            raise ValueError("Gripper stiffness, damping and force_limit must be scalar vectors")
        field = GRIPPER_PARAMETER_FIELDS[parameter.attribute]
        settings[field] = value if parameter.attribute == "friction" else value[0]
    return GripperPhysics.model_validate(settings) if settings else None


def _collision_copy(geom, physics):
    """A colliding duplicate of a visual gripper geom."""
    collision = copy.deepcopy(geom)
    if "name" in collision.attrib:
        collision.set("name", collision.attrib["name"].replace("_visual", "_collision"))
    if physics:
        collision.set("friction", format_vector(physics.friction))
        collision.set("condim", str(physics.condim))
        collision.set("priority", "1")
    collision.set("group", "3")
    collision.set("contype", "1")
    collision.set("conaffinity", "1")
    return collision


def _install_gripper(root, upstream, config, side, physics, flange_quat, collision_assets):
    """Replace one side's gripper bodies with the upstream model; return the name map."""
    matches = [b for b in root.iter("body") if b.get("name") == side + "_link_6"]
    if len(matches) != 1:
        raise ValueError("Linear 4310 profile expects this repository's named YAM station model")
    terminal = matches[0]
    replaced_bodies = {f"{side}_tcp", f"{side}_left_link_finger", f"{side}_right_link_finger"}
    for child in list(terminal):
        if child.tag in {"inertial", "geom"} or (
            child.tag == "body" and child.get("name") in replaced_bodies
        ):
            terminal.remove(child)

    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, flange_quat)
    rotation = rotation.reshape(3, 3)
    source_body = upstream.find("worldbody/body")
    inertia = copy.deepcopy(source_body.find("inertial"))
    inertia.set("pos", format_vector(rotation @ np.fromstring(inertia.attrib["pos"], sep=" ")))
    quat = np.empty(4)
    mujoco.mju_mulQuat(quat, flange_quat, np.fromstring(inertia.attrib["quat"], sep=" "))
    inertia.set("quat", format_vector(quat))
    terminal.append(inertia)
    frame = ET.SubElement(terminal, "frame", quat=format_vector(flange_quat))

    name_map = {
        "gripper": f"{side}_link_6",
        "tip_left": f"{side}_left_link_finger",
        "tip_right": f"{side}_right_link_finger",
        "joint7": f"{side}_left_finger",
        "joint8": f"{side}_right_finger",
        "tcp_site": f"{side}_tcp_site",
        "grasp_site": f"{side}_grasp_site",
    }
    appearance = config.scene.gripper_appearance
    ultra = config.scene.robot_profile == ULTRA_PROFILE
    for child in source_body:
        if child.tag == "inertial":
            continue
        item = copy.deepcopy(child)
        for node in item.iter():
            if "name" in node.attrib:
                node.set("name", name_map[node.attrib["name"]])
            if node.tag == "body":
                node.set("gravcomp", "1")
            if node.tag == "joint":
                node.set("class", "finger")
                if node.attrib["name"] == f"{side}_right_finger":
                    # Reverse the right joint so the recording's signed
                    # observation convention is kept exactly.
                    node.set("axis", "0 0 1")
                    node.set("range", "-0.0475 0")
            if node.tag == "geom":
                if physics or appearance:
                    node.set("name", f"{side}_{node.attrib['mesh']}_visual")
                if appearance:
                    node.set("rgba", format_vector(appearance.rgba))
                    node.set("material", "recorded_gripper_finish")
                node.set("mesh", "linear4310_" + node.attrib["mesh"])
                node.set("group", "2")
                node.set("contype", "0")
                node.set("conaffinity", "0")
            if node.tag == "site" and ultra:
                node.set("rgba", "0 0 0 0")
        # Every visual geom inside the subtree gets colliding copies: one per
        # convex part when the decomposition is enabled.
        for parent in list(item.iter()):
            for node in list(parent):
                if node.tag != "geom":
                    continue
                collision = _collision_copy(node, physics)
                meshes = collision_assets.get(collision.get("mesh"), [collision.get("mesh")])
                for index, mesh in enumerate(meshes):
                    part = copy.deepcopy(collision)
                    part.set("mesh", mesh)
                    if len(meshes) > 1:
                        part.set("name", collision.attrib["name"] + f"_{index:03d}")
                    parent.append(part)
        frame.append(item)
        if item.tag == "geom":
            frame.append(_collision_copy(item, physics))
    return name_map


def _configure_gripper_actuator(root, config, side, physics):
    """Map normalized opening onto finger travel; return the documented mapping."""
    channel = next(c for c in config.replay.channels if c.actuator == f"{side}_gripper")
    if (
        channel.unit != "normalized"
        or channel.semantics != "position"
        or channel.offset != 0
        or channel.scale <= 0
    ):
        raise ValueError(
            "Linear 4310 requires normalized position opening with zero offset and positive scale"
        )
    gear = channel.scale / FINGER_TRAVEL
    stiffness = physics.stiffness_N_per_m if physics else DEFAULT_STIFFNESS_N_PER_M
    damping_physical = physics.damping_Ns_per_m if physics else DEFAULT_DAMPING_NS_PER_M
    gain, damping = stiffness / gear**2, damping_physical / gear**2
    actuator = next(n for n in root.find("actuator") if n.get("name") == channel.actuator)
    actuator.set("gear", format_vector([gear]))
    actuator.set("ctrlrange", format_vector([0, channel.scale]))
    actuator.set("gainprm", format_vector([gain]))
    actuator.set("biasprm", format_vector([0, -gain, -damping]))
    if physics:
        actuator.set("forcelimited", "true")
        limit = physics.force_limit_N / gear
        actuator.set("forcerange", format_vector([-limit, limit]))
    return {
        "recorded_opening": "0 closed, 1 open",
        "finger_travel_m": FINGER_TRAVEL,
        "saved_control_scale": channel.scale,
        "actuator_gear": gear,
        "physical_position_stiffness_N_per_m": stiffness,
        "physical_damping_N_s_per_m": damping_physical,
        "generalized_force_limit_N": physics.force_limit_N if physics else None,
        "force_limit_convention": "Generalized force of the actuated finger coordinate; approximately twice each jaw's force in symmetric static contact.",
        "contact_friction": physics.friction if physics else [1.0, 0.005, 0.0001],
        "contact_dimension": physics.condim if physics else 3,
        "contact_parameter_rule": (
            "Explicit gripper geometry priority makes the declared pad coefficients govern its contacts."
            if physics
            else "MuJoCo default combination rules"
        ),
        "collision_mode": physics.collision_mode if physics else "single_hull",
        "physics_evidence": physics.evidence if physics else "Uncalibrated original servo prior.",
        "right_joint_reparameterization": "axis reversed and qpos negative; identical physical motion",
    }


def _hardware_report(config, provenance, flange_quat, mappings, collision_manifest):
    ultra = config.scene.robot_profile == ULTRA_PROFILE
    appearance = config.scene.gripper_appearance
    if ultra:
        basis = "Episode metadata identifies YAM_ULTRA and LINEAR_4310; arm source matches recorded i2rt revision."
        limitations = [
            "YAM Ultra and Linear 4310 are explicitly named in episode metadata.",
            "The recorded torque-mode gripper controller is approximated by an effective position servo; its force response and pad compliance are not calibrated.",
        ]
    else:
        basis = "Linear 4310 identified visually from the recording; the official i2rt model provides geometry, inertias and travel."
        limitations = [
            "The hardware variant is a visual identification; episode metadata does not name the gripper.",
            "Finger PD gains are effective simulation settings; real motor force limits, observation latency and calibrated endpoints were not recorded.",
        ]
    limitations.append(
        "Collision is a recorded convex approximation of the supplied meshes; pad compliance remains unmeasured. Decomposition reduces filled concavities but is not an exact soft-body model."
    )
    limitations.append(
        "The Ultra chain and last-joint mount use the recorded i2rt revision. Wrist camera mounts and effective gripper servo remain estimates."
        if ultra
        else "The supplied legacy arm chain and wrist cameras are retained. Its joint-origin dimensions differ from the current upstream arm model by millimetres; camera and arm calibration remain unresolved."
    )
    limitations.append(
        "Observed opening constrains projected grasp width, not object dimensions alone."
    )
    return {
        "profile": config.scene.robot_profile,
        "basis": basis,
        "arm_source": read_json(ULTRA_ARM_ROOT / "provenance.json") if ultra else None,
        "upstream": provenance,
        "flange_rotation_wxyz": flange_quat.tolist(),
        "mapping": mappings,
        "collision_decomposition": collision_manifest,
        "appearance": appearance.model_dump() if appearance else {"source": "upstream CAD colors"},
        "limitations": limitations,
    }

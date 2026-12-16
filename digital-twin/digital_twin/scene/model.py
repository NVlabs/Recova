# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build the simulated scene: portable MJCF bundles, bounded edits and initial state.

`bundle_model` turns any MJCF file (with includes and external meshes) into a
self-contained folder. `build_scene` applies a task configuration to such a
bundle: robot profile, joint-limit corrections, task objects, camera
calibration, visual surfaces, the current parameter values and solver options.
"""

from __future__ import annotations

import copy
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

from ..storage import hashed_name, write_json
from .appearance import apply_surfaces
from .hardware import apply_robot_profile, initial_qpos_for_profile
from .mjcf import format_vector

ASSET_TAGS = {"mesh", "texture", "hfield", "skin"}
POSITIVE_ATTRIBUTES = {"size", "mass", "density", "scale", "fovy", "focal", "sensorsize"}
NONNEGATIVE_ATTRIBUTES = {"friction", "damping", "frictionloss", "armature", "kp", "kv"}
SHAPE_SIZE_LENGTH = {"box": 3, "sphere": 1, "capsule": 2, "cylinder": 2, "ellipsoid": 3}
CAMERA_CALIBRATION_ATTRIBUTES = (
    "resolution", "sensorsize", "focal", "focalpixel", "principalpixel", "pos", "quat",
)  # fmt: skip
QPOS_LENGTH = {0: 7, 1: 4, 2: 1, 3: 1}  # free, ball, slide, hinge
MIN_OFFSCREEN = (640, 480)


# -------------------------------------------------------------------- bundling


def bundle_model(source, destination):
    """Copy an MJCF model into `destination` with includes inlined and assets alongside.

    Asset files are renamed by content hash into `destination/assets`, so the
    bundle compiles from any location. Returns the path of the bundled model.xml.
    """
    source, destination = Path(source).resolve(), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() != ".xml":
        raise ValueError(
            "Provide an MJCF .xml scene; convert URDF/CAD to MJCF with explicit joints and units first"
        )
    root = ET.parse(source).getroot()
    if root.tag != "mujoco":
        raise ValueError("The input model must be MJCF")
    origins = _inline_includes(root, source)

    compiler = root.find("compiler")
    asset_dirs = {}
    if compiler is not None:
        assetdir = compiler.get("assetdir", "")
        asset_dirs = {
            "mesh": compiler.get("meshdir", assetdir),
            "texture": compiler.get("texturedir", assetdir),
        }
    assets = destination / "assets"
    assets.mkdir(exist_ok=True)
    # Retain the model's attribution alongside its redistributed meshes.
    notice = source.parent / "assets/i2rt_LICENSE"
    if notice.is_file():
        shutil.copy2(notice, assets / notice.name)
    for node in root.iter():
        if node.tag not in ASSET_TAGS:
            continue
        for attribute, filename in list(node.attrib.items()):
            if not attribute.startswith("file"):
                continue
            subdir = asset_dirs.get(node.tag, "")
            candidates = [
                source.parent / subdir / filename,
                origins.get(id(node), source.parent) / subdir / filename,
                source.parent / filename,
            ]
            actual = next((p.resolve() for p in candidates if p.is_file()), None)
            if actual is None:
                raise FileNotFoundError(f"Missing {node.tag} asset: {filename}")
            name = hashed_name(actual)
            shutil.copy2(actual, assets / name)
            node.set(attribute, "assets/" + name)
    if compiler is not None:
        for attribute in ("meshdir", "texturedir", "assetdir"):
            compiler.attrib.pop(attribute, None)
        compiler.set("strippath", "false")
    ET.indent(root)
    ET.ElementTree(root).write(destination / "model.xml", encoding="unicode")
    mujoco.MjModel.from_xml_path(str(destination / "model.xml"))  # must compile
    return destination / "model.xml"


def _inline_includes(root, source):
    """Replace <include> elements by their contents; return each node's source folder."""
    origins = {}

    def expand(node, directory, stack):
        for child in list(node):
            if child.tag == "include":
                included = (directory / child.attrib["file"]).resolve()
                if included in stack:
                    raise ValueError("Recursive MJCF include")
                subtree = ET.parse(included).getroot()
                expand(subtree, included.parent, stack | {included})
                index = list(node).index(child)
                node.remove(child)
                for item in list(subtree):
                    node.insert(index, item)
                    index += 1
            else:
                origins[id(child)] = directory
                expand(child, directory, stack)

    expand(root, source.parent, {source})
    return origins


# ---------------------------------------------------------------- parameters


def validated_values(parameter, values):
    """Check a parameter vector against its bounds and physical constraints."""
    values = np.asarray(values, dtype=float)
    if values.shape != (len(parameter.initial),) or not np.isfinite(values).all():
        raise ValueError(f"Invalid parameter vector: {parameter.name}")
    if np.any(values < parameter.lower) or np.any(values > parameter.upper):
        raise ValueError(f"Parameter outside evidence bounds: {parameter.name}")
    attribute = parameter.attribute
    if attribute in POSITIVE_ATTRIBUTES and np.any(values <= 0):
        raise ValueError(f"{attribute} must be positive")
    if attribute in NONNEGATIVE_ATTRIBUTES and np.any(values < 0):
        raise ValueError(f"{attribute} must be nonnegative")
    if attribute == "quat" and (len(values) != 4 or abs(np.linalg.norm(values) - 1) > 1e-4):
        raise ValueError("Quaternion must be normalized wxyz")
    if attribute == "rgba" and (len(values) != 4 or np.any(values < 0) or np.any(values > 1)):
        raise ValueError("RGBA values must lie in [0, 1]")
    return values.tolist()


def apply_proposal(config, previous, proposal):
    """Apply an agent proposal to parameter values; return (values, applied changes)."""
    catalog = {p.name: p for p in config.scene.parameters}
    values = copy.deepcopy(previous)
    applied, seen = [], set()
    for change in proposal.changes:
        if change.parameter not in catalog or change.parameter in seen:
            raise ValueError(f"Unknown or duplicate parameter: {change.parameter}")
        seen.add(change.parameter)
        value = validated_values(catalog[change.parameter], change.value)
        if values[change.parameter] == value:
            continue
        applied.append(
            {
                "parameter": change.parameter,
                "before": values[change.parameter],
                "after": value,
                "evidence": change.evidence,
                "basis": "agent inference within configured evidence bounds",
            }
        )
        values[change.parameter] = value
    return values, applied


# ------------------------------------------------------------------- building


def build_scene(base, config, values, destination):
    """Compile the configured scene from the bundle in `base` into `destination`.

    Writes model.xml, model.mjb and parameters.json (plus hardware/joint-limit/
    surface records when used) and returns the compiled MjModel.
    """
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(Path(base) / "assets", destination / "assets", dirs_exist_ok=True)
    root = ET.parse(Path(base) / "model.xml").getroot()
    for parameter in config.scene.parameters:
        validated_values(parameter, values[parameter.name])

    apply_robot_profile(root, config, destination, values)
    _apply_joint_limits(root, config, destination)
    world = root.find("worldbody")
    if world is None:
        raise ValueError("MJCF scene requires a worldbody")
    _add_object_bodies(root, world, config)
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    _add_object_visuals(root, asset, config, values, destination)
    _apply_camera_calibration(root, config)
    apply_surfaces(root, config, values, destination)
    _apply_parameters(root, config, values)
    _set_options(root, config)

    ET.indent(root)
    path = destination / "model.xml"
    ET.ElementTree(root).write(path, encoding="unicode")
    model = mujoco.MjModel.from_xml_path(str(path))
    for name in config.scene.tracked_bodies:
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) < 0:
            raise ValueError(f"Tracked object absent from scene: {name}")
    if not np.isfinite(model.body_mass).all() or np.any(model.body_mass < 0):
        raise ValueError("Invalid model mass")
    mujoco.mj_saveModel(model, str(destination / "model.mjb"), None)
    write_json(destination / "parameters.json", values)
    return model


def _apply_joint_limits(root, config, destination):
    """Evidence-backed joint and actuator range corrections; commands are never clipped."""
    changes = []
    compiler = root.find("compiler")
    angle = compiler.get("angle", "degree") if compiler is not None else "degree"
    for name, limits in config.scene.joint_limits.items():
        joints = [node for node in root.iter("joint") if node.get("name") == name]
        actuator_section = root.find("actuator")
        actuators = (
            [node for node in actuator_section if node.get("name") == limits.actuator]
            if actuator_section is not None
            else []
        )
        if len(joints) != 1 or len(actuators) != 1:
            raise ValueError(f"Joint-limit override must identify one joint and actuator: {name}")
        joint, actuator = joints[0], actuators[0]
        changes.append(
            {
                "joint": name,
                "before_joint_range": joint.get("range"),
                "before_control_range": actuator.get("ctrlrange"),
                **limits.model_dump(),
            }
        )
        in_degrees = limits.unit == "radian" and angle == "degree"
        joint.set("range", format_vector(np.rad2deg(limits.range) if in_degrees else limits.range))
        joint.set("limited", "true")
        actuator.set("ctrlrange", format_vector(limits.ctrlrange))
        actuator.set("ctrllimited", "true")
    if changes:
        write_json(
            destination / "joint_limits.json",
            {
                "changes": changes,
                "basis": "Explicit evidence-backed hardware limits; recorded commands are not clipped or changed.",
            },
        )


def _add_object_bodies(root, world, config):
    """One body (free unless configured static) with a collision geom per task object."""
    for obj in config.scene.objects:
        if any(n.get("name") == obj.name for n in root.iter("body")):
            raise ValueError(f"Object already exists: {obj.name}")
        if (
            len(obj.position) != 3
            or len(obj.quaternion) != 4
            or abs(np.linalg.norm(obj.quaternion) - 1) > 1e-4
        ):
            raise ValueError(f"Invalid object pose: {obj.name}")
        if len(obj.size) != SHAPE_SIZE_LENGTH[obj.shape] or min(obj.size) <= 0:
            raise ValueError("Object size uses MuJoCo radii/half-extents, in metres")
        body = ET.SubElement(
            world,
            "body",
            name=obj.name,
            pos=format_vector(obj.position),
            quat=format_vector(obj.quaternion),
        )
        if obj.free:
            ET.SubElement(body, "freejoint", name=obj.name + "_free")
        ET.SubElement(
            body,
            "geom",
            name=obj.name + "_collision",
            type=obj.shape,
            size=format_vector(obj.size),
            mass=str(obj.mass),
            friction=format_vector(obj.friction),
            rgba=format_vector(obj.rgba),
        )


def _add_object_visuals(root, asset, config, values, destination):
    """Textured visual meshes scaled to their (possibly edited) box collision size."""
    for obj in config.scene.objects:
        if not obj.visual_mesh:
            continue
        if (
            obj.shape != "box"
            or not obj.visual_half_size
            or len(obj.visual_half_size) != 3
            or min(obj.visual_half_size) <= 0
        ):
            raise ValueError("Mesh visuals require box collision and native visual_half_size")
        body = next(n for n in root.iter("body") if n.get("name") == obj.name)
        geom = next(n for n in body.iter("geom") if n.get("name") == obj.name + "_collision")
        geom.set("rgba", "1 1 1 0")
        geom.set("group", "3")
        mesh_path = Path(obj.visual_mesh)
        mesh_name = hashed_name(mesh_path)
        shutil.copy2(mesh_path, destination / "assets" / mesh_name)
        size = next(
            (
                values[p.name]
                for p in config.scene.parameters
                if p.element == "geom"
                and p.target == obj.name + "_collision"
                and p.attribute == "size"
            ),
            obj.size,
        )
        scale = np.asarray(size) / obj.visual_half_size
        ET.SubElement(
            asset, "mesh", name=obj.name + "_mesh", file="assets/" + mesh_name,
            scale=format_vector(scale),
        )  # fmt: skip
        attributes = {}
        if obj.visual_texture:
            texture = Path(obj.visual_texture)
            texture_name = hashed_name(texture)
            shutil.copy2(texture, destination / "assets" / texture_name)
            ET.SubElement(
                asset, "texture", name=obj.name + "_texture", type="2d",
                file="assets/" + texture_name,
            )  # fmt: skip
            ET.SubElement(
                asset, "material", name=obj.name + "_material", texture=obj.name + "_texture",
                specular="0.05",
            )  # fmt: skip
            attributes["material"] = obj.name + "_material"
        ET.SubElement(
            body, "geom", name=obj.name + "_visual", type="mesh", mesh=obj.name + "_mesh",
            contype="0", conaffinity="0", density="0", group="2", **attributes,
        )  # fmt: skip


def _apply_camera_calibration(root, config):
    for name, calibration in config.scene.camera_calibration.items():
        matches = [n for n in root.iter("camera") if n.get("name") == name]
        if len(matches) != 1 or not calibration.get("evidence"):
            raise ValueError("Camera calibration requires a known camera and evidence")
        camera = matches[0]
        if "focalpixel" in calibration:
            for attribute in ("fovy", "focal"):
                camera.attrib.pop(attribute, None)
        for attribute in CAMERA_CALIBRATION_ATTRIBUTES:
            if attribute in calibration:
                camera.set(attribute, format_vector(calibration[attribute]))


def _apply_parameters(root, config, values):
    """Write the current parameter values onto their named MJCF elements."""
    for parameter in config.scene.parameters:
        if parameter.element in {"gripper", "surface"}:
            continue  # applied by the hardware profile and the surface bindings
        matches = [n for n in root.iter(parameter.element) if n.get("name") == parameter.target]
        if len(matches) != 1:
            raise ValueError(
                f"Parameter {parameter.name} must target exactly one named {parameter.element}"
            )
        value = validated_values(parameter, values[parameter.name])
        matches[0].set(parameter.attribute, format_vector(value))


def _set_options(root, config):
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.set("timestep", str(config.scene.timestep_s))
    if config.scene.solver:
        for attribute, value in config.scene.solver.model_dump(exclude={"evidence"}).items():
            option.set(attribute, str(value))
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    global_ = visual.find("global")
    if global_ is None:
        global_ = ET.SubElement(visual, "global")
    global_.set("offwidth", str(max(MIN_OFFSCREEN[0], config.render.width)))
    global_.set("offheight", str(max(MIN_OFFSCREEN[1], config.render.height)))


# --------------------------------------------------------------- initial state


def initialize(model, config, inspection):
    """Initial MjData and the actuator id for every replay channel, in channel order."""
    data = mujoco.MjData(model)
    for name, value in initial_qpos_for_profile(config, inspection).items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id < 0:
            raise ValueError(f"Unknown initial-state joint: {name}")
        length = QPOS_LENGTH[int(model.jnt_type[joint_id])]
        if len(value) != length:
            raise ValueError(f"Wrong qpos dimension for {name}")
        start = model.jnt_qposadr[joint_id]
        data.qpos[start : start + length] = value
    actuator_ids = []
    for channel in config.replay.channels:
        actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, channel.actuator)
        if actuator_id < 0:
            raise ValueError(f"Unknown actuator: {channel.actuator}")
        actuator_ids.append(actuator_id)
        _check_servo(model, actuator_id, channel)
        if (
            config.replay.initial_state != "model_default"
            and model.actuator_trntype[actuator_id] == mujoco.mjtTrn.mjTRN_JOINT
        ):
            joint_id = int(model.actuator_trnid[actuator_id, 0])
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            if name not in inspection["initial_qpos"]:
                raise ValueError(f"Initial joint state missing for {name}")
    if len(actuator_ids) != model.nu:
        raise ValueError("Map every actuator explicitly, including idle actuators")
    mujoco.mj_forward(model, data)
    return data, np.asarray(actuator_ids, dtype=int)


def _check_servo(model, actuator_id, channel):
    """Position/velocity channels must drive affine servos of that kind."""
    gain, bias = model.actuator_gainprm[actuator_id], model.actuator_biasprm[actuator_id]
    affine = model.actuator_biastype[actuator_id] == mujoco.mjtBias.mjBIAS_AFFINE
    if channel.semantics == "position":
        if not affine or gain[0] <= 0 or not np.isclose(bias[1], -gain[0]) or bias[2] > 0:
            raise ValueError(f"{channel.actuator} is not a supported position servo")
    if channel.semantics == "velocity":
        if not affine or gain[0] <= 0 or not np.isclose(bias[2], -gain[0]):
            raise ValueError(f"{channel.actuator} is not a supported velocity servo")

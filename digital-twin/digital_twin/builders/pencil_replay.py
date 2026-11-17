# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reuse the accepted pencil-box workstation for another recording (reinsert pen).

    python -m digital_twin.builders.pencil_replay \
        --episode data/recordings/reinsert_pen/<episode-id> \
        --template tasks/pencil_box/assemble_pen \
        --output tasks/pencil_box/reinsert_pen --layout tasks/pencil_box/reinsert_pen/layout.json

Only the free objects' initial poses change, plus an optional packaging
revision (paper-fold height and bending, paper contact, sleeve/table friction)
when the layout supplies one with its evidence, and an optional `arm_servo`
estimate (dry friction of the six arm joints, shared or per arm, and optionally
the recorded controller's gravity-compensation factor) with its evidence.
Recorded actions, servo gains and actuator limits are never touched.
"""

from __future__ import annotations

import argparse
import copy
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from ..config import load_config
from ..scene.mjcf import format_vector
from ..storage import read_json, relative_path, sha256, write_json
from .common import (
    RUNS_DIR,
    check_same_hardware,
    check_separate,
    check_timestamps,
    copy_template_files,
    point_inputs_at_recording,
)

REVISION_FIELDS = {"paper_fold_height_m", "sleeve_table_sliding_friction", "evidence"}
OPTIONAL_REVISION_FIELDS = {"paper_upright_bending", "paper_surface_contact"}
FOLD_HEIGHT_RANGE_M = (0.010, 0.030)
SLEEVE_FRICTION_RANGE = (0.05, 1.5)
BENDING_SEGMENTS_RANGE = (2, 12)
PAPER_TIME_CONSTANT_RANGE_S = (0.002, 0.020)
SOLMIX_RANGE = (1, 10000)
ARM_SERVO_FIELDS = {"joint_friction_nm", "evidence"}
OPTIONAL_ARM_SERVO_FIELDS = {"gravity_comp_factor"}
JOINT_FRICTION_RANGE_NM = (0.0, 4.0)  # the arm actuators are limited to 10 Nm
GRAVITY_COMP_RANGE = (0.9, 1.3)
ARM_JOINTS = 6


def _validate_revision(root, revision):
    """Check a packaging revision; return (height, friction, bending, paper_contact)."""
    if (
        set(revision) - OPTIONAL_REVISION_FIELDS != REVISION_FIELDS
        or not isinstance(revision["evidence"], str)
        or not revision["evidence"].strip()
    ):
        raise ValueError("A packaging revision needs both estimates and their evidence")
    height = float(revision["paper_fold_height_m"])
    friction = float(revision["sleeve_table_sliding_friction"])
    if not np.isfinite(height) or not FOLD_HEIGHT_RANGE_M[0] <= height <= FOLD_HEIGHT_RANGE_M[1]:
        raise ValueError("Paper fold height must be between 10 and 30 mm")
    if (
        not np.isfinite(friction)
        or not SLEEVE_FRICTION_RANGE[0] <= friction <= SLEEVE_FRICTION_RANGE[1]
    ):
        raise ValueError("Sleeve/table sliding friction must be between 0.05 and 1.5")
    bending = revision.get("paper_upright_bending")
    if bending is not None:
        if not isinstance(bending, dict) or set(bending) != {"segments", "stiffness", "damping"}:
            raise ValueError("Paper bending needs segment count, stiffness and damping")
        segments = bending["segments"]
        stiffness, damping = float(bending["stiffness"]), float(bending["damping"])
        if (
            type(segments) is not int
            or not BENDING_SEGMENTS_RANGE[0] <= segments <= BENDING_SEGMENTS_RANGE[1]
        ):
            raise ValueError("Paper bending needs between 2 and 12 sections")
        if not all(np.isfinite(v) and v > 0 for v in (stiffness, damping)):
            raise ValueError("Paper bending properties must be positive and finite")
        if root.find(".//joint[@name='paper_upright_bend_1']") is not None:
            raise ValueError("Apply the packaging revision to the original template only")
    paper_contact = revision.get("paper_surface_contact")
    if paper_contact is not None:
        if not isinstance(paper_contact, dict) or set(paper_contact) != {
            "time_constant_s",
            "solmix",
        }:
            raise ValueError("Paper contact needs a time constant and solver mixing weight")
        time_constant = float(paper_contact["time_constant_s"])
        solmix = float(paper_contact["solmix"])
        low, high = PAPER_TIME_CONSTANT_RANGE_S
        if not np.isfinite(time_constant) or not low <= time_constant <= high:
            raise ValueError("Paper contact time constant must be between 2 and 20 ms")
        if not np.isfinite(solmix) or not SOLMIX_RANGE[0] <= solmix <= SOLMIX_RANGE[1]:
            raise ValueError("Paper contact mixing weight must be between 1 and 10000")
    return height, friction, bending, paper_contact


def apply_packaging_revision(root, revision):
    """Apply a documented passive paper-fold and sleeve/table material estimate."""
    height, friction, bending, paper_contact = _validate_revision(root, revision)
    fold = root.find(".//geom[@name='tray_tab_fold']")
    if fold is None or any(
        root.find(f".//geom[@name='{name}']") is None for name in ("worktop", "sleeve_bottom")
    ):
        raise ValueError("Packaging revision requires the accepted paper fold, sleeve and worktop")
    size, pos = (np.fromstring(fold.get(attr), sep=" ") for attr in ("size", "pos"))
    mass_per_height = float(fold.get("mass")) / (2 * size[2])
    size[2] = pos[2] = height / 2
    fold.set("size", format_vector(size))
    fold.set("pos", format_vector(pos))
    fold.set("mass", str(mass_per_height * height))
    if bending is not None:
        # A single tall rigid plate catches a withdrawing finger. Split the same
        # paper area and mass into sections joined by passive bends.
        parent = root.find(".//body[@name='pencil_pull_tab']")
        segments = bending["segments"]
        section_height = height / segments
        size[2] = pos[2] = section_height / 2
        fold.set("size", format_vector(size))
        fold.set("pos", format_vector(pos))
        fold.set("mass", str(mass_per_height * section_height))
        for index in range(1, segments):
            parent = ET.SubElement(
                parent, "body", name=f"paper_upright_{index}", pos=f"0 0 {section_height}"
            )
            ET.SubElement(
                parent, "joint", name=f"paper_upright_bend_{index}", type="ball", range="0 1.5",
                stiffness=str(float(bending["stiffness"])), damping=str(float(bending["damping"])),
                armature="0.0000001",
            )  # fmt: skip
            geom = copy.deepcopy(fold)
            geom.set("name", f"tray_tab_fold_{index}")
            parent.append(geom)
    if paper_contact is not None:
        for geom in root.findall(".//body[@name='pencil_tab_attachment']//geom"):
            geom.set("solref", f"{float(paper_contact['time_constant_s'])} 1")
            geom.set("solmix", str(float(paper_contact["solmix"])))
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    pair = contact.find("pair[@name='sleeve_on_worktop']")
    if pair is None:
        pair = ET.SubElement(contact, "pair", name="sleeve_on_worktop")
    pair.attrib.update(
        geom1="worktop",
        geom2="sleeve_bottom",
        condim="4",
        friction=f"{friction} {friction} .002 .00005 .00005",
        solref=".004 1",
        solimp=".95 .99 .001",
    )


def _gravity_comp_bodies(root, side):
    """The arm-chain bodies whose weight the model compensates (link 1 carries no gravity torque)."""
    names = [f"{side}_link_{index}" for index in range(2, ARM_JOINTS + 1)]
    names.append(f"{side}_wrist_camera_mount")
    bodies = [root.find(f".//body[@name='{name}']") for name in names]
    if any(body is None for body in bodies):
        raise ValueError(f"Arm servo estimate needs the {side} arm links and wrist camera mount")
    return bodies


def arm_friction(servo):
    """{side: six joint friction values in Nm}: one list applies to both arms, or {left, right}."""
    raw = servo["joint_friction_nm"]
    if isinstance(raw, dict):
        if set(raw) != {"left", "right"}:
            raise ValueError("Per-arm joint friction needs exactly left and right")
        return {side: [float(v) for v in raw[side]] for side in ("left", "right")}
    return {side: [float(v) for v in raw] for side in ("left", "right")}


def _validate_arm_servo(root, servo):
    """Check an arm servo estimate; return ({side: friction in Nm}, gravity-comp factor or None)."""
    if (
        not isinstance(servo, dict)
        or set(servo) - OPTIONAL_ARM_SERVO_FIELDS != ARM_SERVO_FIELDS
        or not isinstance(servo["evidence"], str)
        or not servo["evidence"].strip()
    ):
        raise ValueError("An arm servo estimate needs joint_friction_nm and its evidence")
    friction = arm_friction(servo)
    low, high = JOINT_FRICTION_RANGE_NM
    if any(
        len(values) != ARM_JOINTS or any(not np.isfinite(v) or not low <= v <= high for v in values)
        for values in friction.values()
    ):
        raise ValueError(f"Joint friction needs six values between {low} and {high} Nm per arm")
    factor = servo.get("gravity_comp_factor")
    if factor is not None:
        factor = float(factor)
        low, high = GRAVITY_COMP_RANGE
        if not np.isfinite(factor) or not low <= factor <= high:
            raise ValueError(f"Gravity compensation factor must be between {low} and {high}")
    for side in ("left", "right"):
        for index in range(1, ARM_JOINTS + 1):
            joint = root.find(f".//joint[@name='{side}_joint{index}']")
            if joint is None:
                raise ValueError(f"Arm servo estimate needs the arm joint {side}_joint{index}")
            if float(joint.get("frictionloss", 0)) != 0:
                raise ValueError("Apply the arm servo estimate to the original template only")
        if factor is not None and any(
            float(body.get("gravcomp", 1)) != 1 for body in _gravity_comp_bodies(root, side)
        ):
            raise ValueError("Apply the arm servo estimate to the original template only")
    return friction, factor


def apply_arm_servo(root, servo):
    """Add dry (Coulomb) friction to the arm joints and, optionally, scale gravity compensation.

    The real YAM joints stick: a command that moves by less than F / kp leaves the
    joint where it was, so the arm stops short of its target in the direction of
    travel. MuJoCo's `frictionloss` reproduces that stick-slip (one list of six values
    for both arms, or separate left and right lists). `gravity_comp_factor` scales the
    compensating weight (`gravcomp`) of links 2-6 and the wrist camera mounts: the
    recorded controller multiplies the model-based gravity torque of joints 2 and 3 by
    1.1 (metadata gravity_comp_factor), and those joints carry the weight of everything
    distal to them, so one factor on the chain gives about that factor at joints 2-3.
    Servo gains, actuator ranges and the recorded commands are unchanged.
    """
    friction, factor = _validate_arm_servo(root, servo)
    for side in ("left", "right"):
        for index, value in enumerate(friction[side], start=1):
            root.find(f".//joint[@name='{side}_joint{index}']").set("frictionloss", f"{value:g}")
        if factor is not None:
            for body in _gravity_comp_bodies(root, side):
                body.set("gravcomp", f"{factor:g}")
    return friction, factor


def _set_initial_poses(root, config, layout):
    if set(layout["objects"]) != set(config["scene"]["tracked_bodies"]) or not layout.get(
        "evidence"
    ):
        raise ValueError("Supply all tracked initial object poses and their evidence")
    if layout.get("base_registration"):
        raise ValueError("The accepted robot base registration must be retained")
    for name, pose in layout["objects"].items():
        body = root.find(f".//body[@name='{name}']")
        if body is None or body.find("freejoint") is None:
            raise ValueError(f"Expected a free body: {name}")
        position, quat = np.asarray(pose["position"]), np.asarray(pose["quaternion"])
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError(f"Invalid position: {name}")
        if (
            quat.shape != (4,)
            or not np.isfinite(quat).all()
            or abs(np.linalg.norm(quat) - 1) > 1e-6
        ):
            raise ValueError(f"Invalid quaternion: {name}")
        for attribute in ("euler", "axisangle", "xyaxes", "zaxis"):
            body.attrib.pop(attribute, None)
        body.set("pos", format_vector(position))
        body.set("quat", format_vector(quat))


def _assumptions(times, layout, template, revision):
    if revision is None:
        inherited = f"Geometry, cameras, robot base registration, D405 meshes, table, materials, solver, controllers and contact properties are copied from the accepted {template.name} twin."
    else:
        inherited = "The accepted cameras, robot base registration, YAM/D405 meshes, table, visual materials, solver and controllers are retained. The passive paper fold and sleeve/table contact have the explicit reconstruction revision described below."
    assumptions = [
        f"All {len(times):,} source actions are replayed once with their original timestamps; no smoothing, clipping or retiming.",
        layout["task_evidence"],
        inherited,
        "Pencil, sleeve and tray are independent free bodies. The inherited paper joints are passive. No grasp attachment, object trajectory or prescribed drawer motion is added.",
        "Packaging properties, camera extrinsics and wrist mounts retain the documented reconstruction estimates. Lens distortion and exposure are not simulated.",
        "Normalized gripper commands retain the accepted 47.5mm travel mapping and bounded effective servo; session motor endpoints are saved as provenance.",
        "One local replay, zero API calls, then wait for human review.",
        layout["evidence"],
    ]
    if layout.get("inherited_packaging_revision"):
        assumptions.append(layout["inherited_packaging_revision"])
    servo = layout.get("arm_servo")
    if servo is not None:
        factor = servo.get("gravity_comp_factor")
        friction = arm_friction(servo)
        shared = friction["left"] == friction["right"]
        assumptions.append(
            "Arm joint friction (dry, joints 1-6"
            + ("; same on both arms): " if shared else "): ")
            + "; ".join(
                (f"{side} " if not shared else "") + ", ".join(f"{v:g}" for v in friction[side])
                for side in (("left",) if shared else ("left", "right"))
            )
            + " Nm as MuJoCo frictionloss"
            + (
                f"; gravity compensation of links 2-6 and the wrist camera mounts scaled by {float(factor):g}"
                if factor is not None
                else ""
            )
            + ". Servo gains (kp/kd), actuator limits and the recorded commands are unchanged. "
            + servo["evidence"]
        )
    if revision is not None:
        assumptions.append(
            f"Paper-fold height is {revision['paper_fold_height_m'] * 1000:g} mm, retaining width, thickness, mass per area and the existing passive attachment joints. "
            f"The sleeve/worktop pair uses sliding friction {revision['sleeve_table_sliding_friction']:g}, torsion .002 and rolling .00005; other friction coefficients are retained. "
            + revision["evidence"]
        )
        bending = revision.get("paper_upright_bending")
        if bending is not None:
            assumptions.append(
                f"The upright paper is divided into {bending['segments']} sections with passive ball bends: "
                f"stiffness {bending['stiffness']:g} Nm/rad and damping {bending['damping']:g} Nms/rad. "
                "These effective compliance estimates let the tab yield during the closing push and finger withdrawal."
            )
        paper_contact = revision.get("paper_surface_contact")
        if paper_contact is not None:
            assumptions.append(
                f"Paper surface contact uses a {paper_contact['time_constant_s']:g} s time constant, "
                f"unit damping ratio and solver mixing weight {paper_contact['solmix']:g}. "
                "Bending occurs at the passive paper joints; the stiffer contact surface limits fingertip penetration. "
                "Friction, contact priorities and all non-paper contact settings are retained."
            )
    return assumptions


def prepare(episode, template, output, layout, runs_dir=RUNS_DIR):
    """Write station.xml, config.json, layout.json and evidence for the new recording."""
    episode, template, output = (Path(p).absolute() for p in (episode, template, output))
    check_separate(template, output)
    config = read_json(template / "config.json")
    template_episode = Path(load_config(template / "config.json").replay.path)
    metadata = read_json(episode / "metadata.json")
    endpoints = check_same_hardware(
        read_json(template_episode / "metadata.json"), metadata, episode
    )
    times = np.load(episode / "timestamp.npy", allow_pickle=False)
    check_timestamps(times)

    root = ET.parse(template / config["scene"]["model"]).getroot()
    _set_initial_poses(root, config, layout)
    root.set("model", "yam_ultra_" + output.name)
    revision = layout.get("packaging_revision")
    if revision is not None:
        apply_packaging_revision(root, revision)
    servo = layout.get("arm_servo")
    if servo is not None:
        apply_arm_servo(root, servo)

    config.update(
        task=metadata["task_name"].rstrip(".") + " — YAM Ultra workstation",
        execution_mode="local_replay",
        initial_rounds=1,
        refinement={"max_trials": 0},
        output_dir=relative_path(runs_dir, output),
    )
    config["scene"]["model"] = "station.xml"
    point_inputs_at_recording(config, episode, output, times)
    duration = float(times[-1] - times[0] + config["replay"]["last_hold_s"])
    keyframe_times = layout.get("keyframe_times_s", [0, duration])
    if any(not np.isfinite(t) or t < 0 or t > duration for t in keyframe_times):
        raise ValueError("Keyframe outside the recording")
    config["render"]["keyframe_fractions"] = sorted(
        set([t / duration for t in keyframe_times] + [0.0, 1.0])
    )
    config["assumptions"] = _assumptions(times, layout, template, revision)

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
            "sample_count": len(times),
            "duration_s": duration,
            "gripper_motor_endpoint_changes": endpoints,
            "packaging_revision": revision,
            **({"arm_servo": servo} if servo is not None else {}),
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
        "--template", type=Path, required=True, help="accepted pencil-box task folder"
    )
    parser.add_argument("--output", required=True, type=Path, help="task folder to write")
    parser.add_argument(
        "--layout", required=True, type=Path, help="initial poses, evidence and revisions"
    )
    parser.add_argument(
        "--runs", type=Path, default=RUNS_DIR, help="where replays of this task are written"
    )
    args = parser.parse_args()
    print(prepare(args.episode, args.template, args.output, read_json(args.layout), args.runs))


if __name__ == "__main__":
    main()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reuse the accepted ring workstation for another recording (push / take).

    python -m digital_twin.builders.ring_replay \
        --episode data/recordings/push_circle/<episode-id> \
        --template tasks/rings/insert_green \
        --output tasks/rings/push --layout tasks/rings/push/layout.json

Only the free objects' initial poses (and an optional, evidence-backed robot
base registration) change. Cameras, meshes, materials, dimensions, contacts
and controllers are copied from the template, after checking that the new
recording used identical hardware, controller settings and intrinsics.
"""

from __future__ import annotations

import argparse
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

INHERITED_SCENE_NOTE = (
    "The tabletop texture, cameras, geometry, materials and contact settings are copied from the "
    "approved green insertion workstation. Any explicit robot-base registration is documented in "
    "layout.json; this is not a measured calibration."
)
ENDPOINT_NOTE = (
    "Per-session gripper motor endpoints differ slightly. Recorded normalized opening remains the "
    "control input, with the inherited 47.5mm finger travel mapping."
)


def _set_initial_poses(root, config, layout):
    """Move each tracked free body; shift its parameter bounds by the same offset."""
    positions = layout["objects"]
    if set(positions) != set(config["scene"]["tracked_bodies"]):
        raise ValueError("Specify an initial pose for every tracked free object")
    if layout["target_body"] not in positions or not layout.get("evidence"):
        raise ValueError("Layout requires a tracked target and pose evidence")
    for name, pose in positions.items():
        node = root.find(f".//body[@name='{name}']")
        if node is None or node.find("freejoint") is None:
            raise ValueError(f"Only free-object initial poses can change: {name}")
        position = np.asarray(pose["position"], dtype=float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError(f"Invalid initial position: {name}")
        node.set("pos", format_vector(position))
        if "quaternion" in pose:
            quat = np.asarray(pose["quaternion"], dtype=float)
            if (
                quat.shape != (4,)
                or not np.isfinite(quat).all()
                or abs(np.linalg.norm(quat) - 1) > 1e-6
            ):
                raise ValueError(f"Invalid wxyz quaternion: {name}")
            for alternative in ("euler", "axisangle", "xyaxes", "zaxis"):
                node.attrib.pop(alternative, None)
            node.set("quat", format_vector(quat))
        parameter = next(
            p
            for p in config["scene"]["parameters"]
            if p["target"] == name and p["attribute"] == "pos"
        )
        shift = position - np.asarray(parameter["initial"])
        for bound in ("lower", "upper"):
            parameter[bound] = (np.asarray(parameter[bound]) + shift).tolist()
        parameter["initial"] = position.tolist()
        parameter["evidence"] = layout["evidence"]


def _register_bases(root, layout):
    """Translate robot bases by the layout's explicit registration offsets."""
    for side, registration in layout.get("base_registration", {}).items():
        if side not in ("left", "right") or not registration.get("evidence"):
            raise ValueError("Base registration requires an arm side and explicit evidence")
        translation = np.asarray(registration["translation"], dtype=float)
        if translation.shape != (3,) or not np.isfinite(translation).all():
            raise ValueError(f"Invalid base registration: {side}")
        body = root.find(f".//body[@name='{side}_base']")
        if body is None:
            raise ValueError(f"Missing registered robot base: {side}")
        body.set(
            "pos", format_vector(np.fromstring(body.get("pos", "0 0 0"), sep=" ") + translation)
        )


def prepare(episode, template, output, layout, runs_dir=RUNS_DIR):
    """Write station.xml, config.json, layout.json and evidence for the new recording."""
    episode, template, output = (Path(p).absolute() for p in (episode, template, output))
    check_separate(template, output)
    template_config_path = template / "config.json"
    config = read_json(template_config_path)
    template_episode = Path(load_config(template_config_path).replay.path)
    metadata = read_json(episode / "metadata.json")
    endpoints = check_same_hardware(
        read_json(template_episode / "metadata.json"), metadata, episode
    )
    times = np.load(episode / "timestamp.npy", allow_pickle=False)
    check_timestamps(times)

    root = ET.parse(template / config["scene"]["model"]).getroot()
    _set_initial_poses(root, config, layout)
    _register_bases(root, layout)

    config["task"] = metadata["task_name"].rstrip(".") + " — YAM Ultra workstation"
    config["execution_mode"] = "local_replay"
    config["initial_rounds"] = 1
    config["refinement"] = {"max_trials": 0}
    config["output_dir"] = relative_path(runs_dir, output)
    point_inputs_at_recording(config, episode, output, times)
    config["scene"]["model"] = "station.xml"
    config["scene"]["diagnostic_bodies"] = [layout["target_body"]]
    assumptions = config["assumptions"]
    assumptions[0] = (
        f"The entire {len(times):,}-sample episode is replayed once. No actions are smoothed, clipped or retimed."
    )
    assumptions = [
        INHERITED_SCENE_NOTE if a.startswith("The tabletop texture") else a for a in assumptions
    ]
    assumptions.append(layout["evidence"])
    assumptions.extend(r["evidence"] for r in layout.get("base_registration", {}).values())
    assumptions.append(ENDPOINT_NOTE)
    config["assumptions"] = assumptions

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
            "template_config_sha256": sha256(template_config_path),
            "template_station_sha256": sha256(
                template / read_json(template_config_path)["scene"]["model"]
            ),
            "inherited_evidence": "template_scene_evidence.json",
            "inherited_file_hashes": inherited,
            "layout": layout,
            "gripper_motor_endpoint_changes": endpoints,
            "sample_count": len(times),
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
    parser.add_argument("--template", type=Path, required=True, help="accepted ring task folder")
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

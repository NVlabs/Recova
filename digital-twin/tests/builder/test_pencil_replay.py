# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusing a pencil-box recording must keep the accepted scene and input mapping."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
from builder_helpers import TASKS, fake_recording, recording_metadata, resolved

from digital_twin.builders.pencil_replay import prepare
from digital_twin.storage import read_json, sha256, write_json


@pytest.fixture
def pen_scene(tmp_path):
    template, old, episode = [tmp_path / n for n in ("template", "old", "episode")]
    for folder in (template, old, episode, template / "assets", template / "calibration"):
        folder.mkdir()
    config = read_json(TASKS / "pencil_box/assemble_pen/config.json")
    config["replay"]["path"] = str(old)
    config["video"]["path"] = str(old / "top_camera-images-rgb.mp4")
    for view, settings in config["views"].items():
        settings["video"]["path"] = str(old / f"{view}_camera-images-rgb.mp4")
    for folder in (old, episode):
        fake_recording(folder, recording_metadata("Reinsert pen."))
    root = ET.fromstring(
        '<mujoco model="accepted"><worldbody><body name="left_base" pos="0 .23 .75"/><camera name="top_camera" pos="0 0 2"/></worldbody></mujoco>'
    )
    objects = {}
    for name in config["scene"]["tracked_bodies"]:
        body = ET.SubElement(root.find("worldbody"), "body", name=name, pos="0 0 .75")
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", type="sphere", size=".01")
        objects[name] = {"position": [0.01, 0.02, 0.76], "quaternion": [1, 0, 0, 0]}
    ET.ElementTree(root).write(template / "station.xml", encoding="unicode")
    write_json(template / "config.json", config)
    write_json(template / "scene_evidence.json", {"source": "accepted"})
    (template / "assets/table.png").write_bytes(b"accepted table texture")
    (template / "calibration/camera.json").write_text("{}")
    layout = dict(
        objects=objects,
        evidence="Estimated initial poses.",
        task_evidence="Regrasp and reseat.",
        keyframe_times_s=[0, 0.05],
    )
    return template, episode, layout


def test_pen_reuse_only_changes_initial_poses_and_recording(pen_scene, tmp_path):
    template, episode, layout = pen_scene
    hashes = {str(p.relative_to(template)): sha256(p) for p in template.rglob("*") if p.is_file()}
    path = prepare(episode, template, tmp_path / "new", layout)
    a = ET.parse(template / "station.xml").getroot()
    b = ET.parse(path.parent / "station.xml").getroot()
    b.set("model", a.get("model"))
    for name, pose in layout["objects"].items():
        node = b.find(f'.//body[@name="{name}"]')
        assert np.allclose(np.fromstring(node.get("pos"), sep=" "), pose["position"])
        node.attrib.clear()
        node.attrib.update(a.find(f'.//body[@name="{name}"]').attrib)
    for root in (a, b):
        ET.indent(root)
    assert ET.tostring(a) == ET.tostring(b)
    old, c = read_json(template / "config.json"), read_json(path)
    assert c["scene"] == old["scene"] and c["replay"]["channels"] == old["replay"]["channels"]
    assert (
        c["initial_rounds"] == 1
        and c["refinement"]["max_trials"] == 0
        and c["execution_mode"] == "local_replay"
    )
    assert resolved(c["replay"]["path"], path.parent) == episode.resolve()
    for video in [c["video"], *[v["video"] for v in c["views"].values()]]:
        assert resolved(video["path"], path.parent).parent == episode.resolve()
    assert hashes == {
        str(p.relative_to(template)): sha256(p) for p in template.rglob("*") if p.is_file()
    }
    for name, digest in read_json(path.parent / "scene_evidence.json")[
        "inherited_file_hashes"
    ].items():
        assert sha256(template / name) == digest == sha256(path.parent / name)


def test_pen_reuse_rejects_changed_hardware_before_writing(pen_scene, tmp_path):
    template, episode, layout = pen_scene
    meta = read_json(episode / "metadata.json")
    meta["config"]["gripper"]["pd_force_n"] = 20
    write_json(episode / "metadata.json", meta)
    with pytest.raises(ValueError, match="Gripper controller differs"):
        prepare(episode, template, tmp_path / "new", layout)
    assert not (tmp_path / "new").exists()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusing the accepted ring workstation must not silently rebuild it."""

import xml.etree.ElementTree as ET

import numpy as np
import pytest
from builder_helpers import TASKS, fake_recording, recording_metadata, resolved

from digital_twin.builders.ring_replay import prepare
from digital_twin.storage import read_json, sha256, write_json


@pytest.fixture
def workstation(tmp_path):
    template, old, episode = (tmp_path / name for name in ("template", "old", "new"))
    for p in (template, old, episode, template / "assets", template / "calibration"):
        p.mkdir()
    config = read_json(TASKS / "rings/insert_green/config.json")
    config["replay"]["path"] = str(old)
    config["video"]["path"] = str(old / "top_camera-images-rgb.mp4")
    for view, settings in config["views"].items():
        settings["video"]["path"] = str(old / f"{view}_camera-images-rgb.mp4")
    metadata = recording_metadata("Take the top circle out.")
    for folder in (old, episode):
        fake_recording(folder, metadata)
    write_json(template / "config.json", config)
    write_json(template / "scene_evidence.json", {"source": "approved workstation"})
    (template / "assets/table_wood.png").write_bytes(b"approved texture bytes")
    write_json(template / "calibration/camera.json", {"calibration": "prior"})
    root = ET.fromstring(
        '<mujoco><worldbody><body name="left_base" pos="0 .18 .75"/><camera name="top_camera" pos="0 0 2"/></worldbody></mujoco>'
    )
    for p in config["scene"]["parameters"]:
        body = ET.SubElement(
            root.find("worldbody"), "body", name=p["target"], pos=" ".join(map(str, p["initial"]))
        )
        ET.SubElement(body, "freejoint")
        ET.SubElement(body, "geom", type="sphere", size=".01", rgba=".2 .3 .4 1")
    ET.ElementTree(root).write(template / "station.xml", encoding="unicode")
    layout = {
        "target_body": "orange_ring",
        "evidence": "New episode initial RGB estimated layout.",
        "objects": {
            p["target"]: {"position": (np.array(p["initial"]) + [0.02, 0.01, 0]).tolist()}
            for p in config["scene"]["parameters"]
        },
    }
    layout["objects"]["orange_ring"]["quaternion"] = [0.8, 0, 0.6, 0]
    return template, episode, layout


def test_reuse_preserves_scene_and_switches_every_input(workstation, tmp_path):
    template, episode, layout = workstation
    original = {str(p.relative_to(template)): sha256(p) for p in template.rglob("*") if p.is_file()}
    path = prepare(episode, template, tmp_path / "prepared", layout)
    config, before = read_json(path), read_json(template / "config.json")
    assert resolved(config["replay"]["path"], path.parent) == episode.resolve()
    assert config["replay"]["channels"] == before["replay"]["channels"]
    assert config["replay"]["last_hold_s"] == pytest.approx(0.0335)
    assert config["initial_rounds"] == 1 and config["refinement"]["max_trials"] == 0
    assert config["execution_mode"] == "local_replay"
    assert config["scene"]["diagnostic_bodies"] == ["orange_ring"]
    for field in (
        "camera_calibration",
        "solver",
        "gripper_physics",
        "gripper_appearance",
        "timestep_s",
        "robot_profile",
    ):
        assert config["scene"][field] == before["scene"][field]
    for video in [config["video"], *[s["video"] for s in config["views"].values()]]:
        assert resolved(video["path"], path.parent).parent == episode.resolve()
    modified = ET.parse(path.parent / "station.xml").getroot()
    reference = ET.parse(template / "station.xml").getroot()
    for name, pose in layout["objects"].items():
        body = modified.find(f'.//body[@name="{name}"]')
        assert np.allclose(np.fromstring(body.get("pos"), sep=" "), pose["position"])
        assert (
            next(p for p in config["scene"]["parameters"] if p["target"] == name)["initial"]
            == pose["position"]
        )
        body.attrib.clear()
        body.attrib.update(reference.find(f'.//body[@name="{name}"]').attrib)
    for root in [modified, reference]:
        ET.indent(root)
    assert ET.tostring(modified) == ET.tostring(reference)
    evidence = read_json(path.parent / "scene_evidence.json")
    for name, digest in evidence["inherited_file_hashes"].items():
        assert sha256(template / name) == digest == sha256(path.parent / name)
    assert original == {
        str(p.relative_to(template)): sha256(p) for p in template.rglob("*") if p.is_file()
    }


def test_reuse_rejects_changed_calibration_before_writing(workstation, tmp_path):
    template, episode, layout = workstation
    metadata = read_json(episode / "metadata.json")
    metadata["camera_info"]["left_camera"]["intrinsic_data"]["fx"] = 590
    write_json(episode / "metadata.json", metadata)
    with pytest.raises(ValueError, match="Camera intrinsics differ"):
        prepare(episode, template, tmp_path / "prepared", layout)
    assert not (tmp_path / "prepared").exists()


def test_explicit_base_registration_preserves_camera_and_template(workstation, tmp_path):
    template, episode, layout = workstation
    layout["base_registration"] = {
        "left": {
            "translation": [-0.002, 0.052, -0.032],
            "evidence": "Estimated registration from source housing and finger landmarks.",
        }
    }
    path = prepare(episode, template, tmp_path / "registered", layout)
    source = ET.parse(template / "station.xml").getroot()
    result = ET.parse(path.parent / "station.xml").getroot()
    left_base = np.fromstring(result.find('.//body[@name="left_base"]').get("pos"), sep=" ")
    assert np.allclose(left_base, [-0.002, 0.232, 0.718])
    assert source.find('.//body[@name="left_base"]').get("pos") == "0 .18 .75"
    assert result.find(".//camera").attrib == source.find(".//camera").attrib
    template_config = read_json(template / "config.json")
    assert (
        read_json(path)["scene"]["camera_calibration"]
        == template_config["scene"]["camera_calibration"]
    )
    assert (
        read_json(path.parent / "layout.json")["base_registration"] == layout["base_registration"]
    )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The optional arm servo estimate of the pencil-box reuse builder: dry joint friction, nothing else."""

import xml.etree.ElementTree as ET

import pytest
from builder_helpers import TASKS, fake_recording, recording_metadata

from digital_twin.builders.pencil_replay import prepare
from digital_twin.storage import read_json, write_json

FRICTION = [1.3, 1.6, 2.7, 0.4, 0.19, 0.04]


@pytest.fixture
def arm_scene(tmp_path):
    template, old, episode = [tmp_path / n for n in ("template", "old", "episode")]
    for folder in (template, old, episode, template / "assets", template / "calibration"):
        folder.mkdir()
    config = read_json(TASKS / "pencil_box/assemble_pen/config.json")
    config["replay"]["path"] = str(old)
    config["video"]["path"] = str(old / "top_camera-images-rgb.mp4")
    for view, settings in config["views"].items():
        settings["video"]["path"] = str(old / f"{view}_camera-images-rgb.mp4")
    for folder in (old, episode):
        fake_recording(folder, recording_metadata("Assemble the apple pen."))
    root = ET.fromstring(
        '<mujoco model="accepted"><worldbody><body name="left_base" pos="0 .23 .75"/>'
        '<camera name="top_camera" pos="0 0 2"/></worldbody></mujoco>'
    )
    world = root.find("worldbody")
    for side in ("left", "right"):
        for index in range(1, 7):
            body = ET.SubElement(world, "body", name=f"{side}_link_{index}", gravcomp="1")
            ET.SubElement(body, "joint", name=f"{side}_joint{index}", damping="0.1", armature="0.01")
        ET.SubElement(world, "body", name=f"{side}_wrist_camera_mount", gravcomp="1")
    objects = {}
    for name in config["scene"]["tracked_bodies"]:
        body = ET.SubElement(world, "body", name=name, pos="0 0 .75")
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
        task_evidence="Pull out the tray, place the pencil, close the box.",
        keyframe_times_s=[0, 0.05],
    )
    return template, episode, layout


def test_arm_servo_sets_joint_friction_on_both_arms_only(arm_scene, tmp_path):
    template, episode, layout = arm_scene
    layout["arm_servo"] = {"joint_friction_nm": FRICTION, "evidence": "Fitted to observed joints."}
    path = prepare(episode, template, tmp_path / "new", layout)
    built = ET.parse(path.parent / "station.xml").getroot()
    accepted = ET.parse(template / "station.xml").getroot()
    for side in ("left", "right"):
        for index, value in enumerate(FRICTION, start=1):
            joint = built.find(f".//joint[@name='{side}_joint{index}']")
            assert float(joint.get("frictionloss")) == pytest.approx(value)
            # nothing else about the joint changes
            before = accepted.find(f".//joint[@name='{side}_joint{index}']").attrib
            assert {k: v for k, v in joint.attrib.items() if k != "frictionloss"} == before
    config = read_json(path)
    assert any("Fitted to observed joints." in text for text in config["assumptions"])
    assert any("frictionloss" in text and "unchanged" in text for text in config["assumptions"])
    assert read_json(path.parent / "scene_evidence.json")["arm_servo"]["joint_friction_nm"] == FRICTION
    # the replay mapping and the actuators are untouched
    assert config["replay"]["channels"] == read_json(template / "config.json")["replay"]["channels"]


def test_arm_servo_accepts_separate_friction_for_each_arm(arm_scene, tmp_path):
    template, episode, layout = arm_scene
    left, right = FRICTION, [1.0, 1.5, 2.5, 0.3, 0.4, 0.04]
    layout["arm_servo"] = {
        "joint_friction_nm": {"left": left, "right": right},
        "evidence": "Stick runs of each arm.",
    }
    path = prepare(episode, template, tmp_path / "new", layout)
    built = ET.parse(path.parent / "station.xml").getroot()
    for side, values in (("left", left), ("right", right)):
        for index, value in enumerate(values, start=1):
            joint = built.find(f".//joint[@name='{side}_joint{index}']")
            assert float(joint.get("frictionloss")) == pytest.approx(value)
    assumptions = " ".join(read_json(path)["assumptions"])
    assert "left 1.3, 1.6" in assumptions and "right 1, 1.5" in assumptions
    with pytest.raises(ValueError, match="exactly left and right"):
        prepare(
            episode,
            template,
            tmp_path / "other",
            {**layout, "arm_servo": {"joint_friction_nm": {"left": left}, "evidence": "x"}},
        )


def test_arm_servo_gravity_comp_factor_scales_the_arm_chain_only(arm_scene, tmp_path):
    template, episode, layout = arm_scene
    layout["arm_servo"] = {
        "joint_friction_nm": FRICTION,
        "gravity_comp_factor": 1.1,
        "evidence": "Recorded controller factor.",
    }
    path = prepare(episode, template, tmp_path / "new", layout)
    built = ET.parse(path.parent / "station.xml").getroot()
    for side in ("left", "right"):
        assert built.find(f".//body[@name='{side}_link_1']").get("gravcomp") == "1"
        for index in range(2, 7):
            assert built.find(f".//body[@name='{side}_link_{index}']").get("gravcomp") == "1.1"
        assert built.find(f".//body[@name='{side}_wrist_camera_mount']").get("gravcomp") == "1.1"
    config = read_json(path)
    assert any("scaled by 1.1" in text for text in config["assumptions"])


def test_arm_servo_needs_evidence_and_bounded_values(arm_scene, tmp_path):
    template, episode, layout = arm_scene
    for servo, message in [
        ({"joint_friction_nm": FRICTION}, "needs joint_friction_nm and its evidence"),
        ({"joint_friction_nm": FRICTION, "evidence": " "}, "needs joint_friction_nm and its evidence"),
        ({"joint_friction_nm": FRICTION, "evidence": "x", "kp": 1}, "needs joint_friction_nm"),
        ({"joint_friction_nm": FRICTION[:5], "evidence": "x"}, "six values"),
        ({"joint_friction_nm": [*FRICTION[:5], 5.0], "evidence": "x"}, "six values"),
        ({"joint_friction_nm": [*FRICTION[:5], -0.1], "evidence": "x"}, "six values"),
        ({"joint_friction_nm": FRICTION, "gravity_comp_factor": 1.6, "evidence": "x"}, "Gravity compensation"),
    ]:
        with pytest.raises(ValueError, match=message):
            prepare(episode, template, tmp_path / "new", {**layout, "arm_servo": servo})
        assert not (tmp_path / "new").exists()


def test_arm_servo_refuses_a_template_that_already_has_friction(arm_scene, tmp_path):
    template, episode, layout = arm_scene
    tree = ET.parse(template / "station.xml")
    tree.getroot().find(".//joint[@name='left_joint2']").set("frictionloss", "0.5")
    tree.write(template / "station.xml", encoding="unicode")
    layout["arm_servo"] = {"joint_friction_nm": FRICTION, "evidence": "Fitted."}
    with pytest.raises(ValueError, match="original template only"):
        prepare(episode, template, tmp_path / "new", layout)

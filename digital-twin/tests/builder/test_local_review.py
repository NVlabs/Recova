# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local review runs one replay, preserves inputs and never calls an agent."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import pytest
from builder_helpers import SYNTHETIC
from fastapi.testclient import TestClient

from digital_twin.builders.rings import annulus, optical_camera, peg_shaft
from digital_twin.config import Config, load_config
from digital_twin.monitor.server import create_app
from digital_twin.runner import Runner
from digital_twin.storage import read_json, sha256


def test_local_replay_once_and_feedback_saved_without_api(tmp_path, monkeypatch):
    c = load_config(SYNTHETIC)
    c.execution_mode = "local_replay"
    c.initial_rounds = 1
    c.output_dir = str(tmp_path / "runs")
    c.render.width, c.render.height, c.render.fps = 160, 120, 2

    def no_api(*args, **kwargs):
        pytest.fail("Local replay attempted to instantiate the API client")

    monkeypatch.setattr("digital_twin.runner.AgentClient", no_api)
    runner = Runner(c)
    runner.start()
    runner.thread.join(30)
    assert not runner.thread.is_alive()
    state = runner.snapshot()
    assert state["status"] == "waiting_for_feedback", state.get("error")
    assert state["initial_rounds_completed"] == 1
    assert len(state["rounds"]) == 1
    round_dir = runner.directory / "round_001"
    result = read_json(round_dir / "replay_result.json")
    assert result["action_hash"] == runner.inspection["trajectory_hash"]
    assert not (round_dir / "assessment.json").exists()
    before = sha256(round_dir / "states.npz")
    with TestClient(create_app(runner)) as client:
        payload = dict(text="The ring is too wide.", request_id="review-once", base_round=1)
        for _ in range(2):
            response = client.post("/api/feedback", json=payload)
            assert response.status_code == 202
            assert response.json()["replay_started"] is False
        assert len(read_json(runner.directory / "review_feedback.json")) == 1
        assert client.get("/api/rounds/1/view").status_code == 200
    assert sha256(round_dir / "states.npz") == before
    assert len(runner.snapshot()["rounds"]) == 1
    resumed = Runner(None, resume=runner.directory)
    assert resumed.config.execution_mode == "local_replay"
    assert resumed.snapshot()["status"] == "waiting_for_feedback"


def test_local_mode_rejects_multiple_replays():
    c = load_config(SYNTHETIC).model_dump()
    c["execution_mode"] = "local_replay"
    with pytest.raises(ValueError, match="exactly one replay"):
        Config.model_validate(c)
    c["initial_rounds"] = 1
    c["refinement"]["max_trials"] = 1
    with pytest.raises(ValueError, match="exactly one replay"):
        Config.model_validate(c)


def test_annulus_has_real_hole_and_collides_with_offset_peg():
    root = ET.fromstring(
        '<mujoco><asset/><worldbody><body name="peg"><geom type="cylinder" size="0.005 0.1"/></body></worldbody></mujoco>'
    )
    annulus(root, "ring", [0, 0, 0], 0.042, 0.008, 0.015, 0.045, [0.3, 0.1, 0.5, 1])
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    assert data.ncon == 0, "A centred peg must pass through the hole"
    data.qpos[0] = 0.012
    mujoco.mj_forward(model, data)
    assert data.ncon > 0, "The annulus must have real collision surfaces"


def test_optical_intrinsics_render_at_recorded_principal_point():
    transform = np.eye(4)
    transform[:3, :3] = np.diag([1, -1, -1])
    transform[2, 3] = 1
    attrs = optical_camera(transform, dict(fx=600, fy=605, ppx=337, ppy=258))
    root = ET.fromstring(
        '<mujoco><visual><global offwidth="640" offheight="480"/></visual>'
        '<worldbody><geom type="sphere" size="0.005" rgba="1 0 0 1"/></worldbody></mujoco>'
    )
    camera = {k: " ".join(map(str, v)) for k, v in attrs.items() if k != "evidence"}
    ET.SubElement(root.find("worldbody"), "camera", name="calibrated", **camera)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        renderer.update_scene(data, camera="calibrated")
        image = renderer.render()
    y, x = np.where(image[:, :, 0].astype(int) > image[:, :, 1].astype(int) + 30)
    assert abs(x.mean() - 337) < 1
    assert abs(y.mean() - 258) < 1


def test_beveled_ring_passively_seats_on_rounded_peg():
    root = ET.fromstring(
        '<mujoco><option timestep="0.001" integrator="implicitfast" cone="elliptic"/>'
        '<default><geom solref="0.004 1" solimp="0.95 0.99 0.001"/></default><asset/>'
        '<worldbody><geom name="table" type="plane" size="1 1 .01"/><body name="peg" pos="0 0 -.009"/></worldbody></mujoco>'
    )
    peg_shaft(root, root.find("worldbody/body"), 0.006, 0.17, rounding=0.002)
    annulus(
        root,
        "ring",
        [0.003, 0, 0.19],
        0.0275,
        0.008,
        0.015,
        0.030,
        [0.3, 0.5, 0.3, 1],
        bevel=0.002,
        contact_time_constant=0.004,
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    penetration, shaft_penetration = 0.0, 0.0
    for _ in range(2000):
        mujoco.mj_step(model, data)
        if data.ncon:
            penetration = max(penetration, float(-data.contact.dist.min()))
            for contact in data.contact:
                if model.geom("peg_shaft").id in [contact.geom1, contact.geom2]:
                    shaft_penetration = max(shaft_penetration, float(-contact.dist))
    mujoco.mj_forward(model, data)
    assert abs(data.body("ring").xpos[2] - 0.0075) < 0.001
    assert np.linalg.norm(data.body("ring").xpos[:2]) < 0.002
    # The final table impact follows a 17 cm fall; the shaft must guide the ring
    # with shallow contact rather than let it pass through the solid rim.
    assert penetration < 0.002
    assert shaft_penetration < 0.0005
    assert not any(w.number for w in data.warning)

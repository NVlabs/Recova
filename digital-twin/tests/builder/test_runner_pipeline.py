# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Faithful replay, agent orchestration over real HTTP, and artifact integrity."""

import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import pytest
from builder_helpers import STATION_CONFIG, TASKS, serve_agent, wait
from fastapi.testclient import TestClient

from digital_twin.agent import AgentClient, aggregate_usage, reported_usage
from digital_twin.analysis.grasp import GraspDiagnostics
from digital_twin.analysis.refinement import feedback_report
from digital_twin.config import (
    Agent,
    EvidenceView,
    ExperimentPlan,
    GripperAppearance,
    GripperPhysics,
    ObjectSpec,
    Parameter,
    Pricing,
    Proposal,
    RefinementAssessment,
    RowDiagnostics,
    Solver,
    SurfaceAppearance,
    load_config,
)
from digital_twin.monitor.server import create_app
from digital_twin.replay.inputs import inspect_actions, load_trajectory
from digital_twin.replay.saved import replay_saved
from digital_twin.replay.simulate import control_at
from digital_twin.runner import Runner
from digital_twin.scene.hardware import initial_qpos_for_profile
from digital_twin.scene.model import apply_proposal, build_scene, bundle_model, initialize
from digital_twin.storage import read_json, sha256


def synthetic_agent(context):
    if context["phase"] == "proposal":
        catalog = {p["name"] for p in context.get("parameter_catalog", [])}
        changes = (
            [
                {
                    "parameter": "block_size",
                    "value": [0.018, 0.022, 0.022],
                    "evidence": "Synthetic caliper measurement.",
                },
                {
                    "parameter": "block_initial_position",
                    "value": [0, 0, 0.022],
                    "evidence": "Synthetic initial reference pose.",
                },
            ]
            if "block_size" in catalog
            else []
        )
        return {
            "summary": "Use measured synthetic geometry and initial position.",
            "changes": changes,
            "assumptions": ["This is a test API, not an AI inference service."],
            "expected_effect": "Match the synthetic reference without changing controls.",
        }
    return {
        "summary": "Synthetic reference evaluated.",
        "visual_agreement": "consistent",
        "mismatches": [],
        "next_steps": ["Await feedback."],
        "uncertainties": ["No real-world validation."],
    }


@pytest.fixture
def agent_http():
    server, calls = serve_agent(synthetic_agent)
    yield server, calls
    server.shutdown()
    server.server_close()


def local_agent(server, **kwargs):
    return Agent(
        base_url=f"http://127.0.0.1:{server.server_port}",
        model="test-agent",
        require_api_key=False,
        retries=0,
        **kwargs,
    )


def yam_episode(folder, actions, joints, grips, times):
    folder.mkdir()
    for side in ("left", "right"):
        np.save(folder / f"action-{side}-pos.npy", np.asarray(actions))
        np.save(folder / f"{side}-joint_pos.npy", np.asarray(joints))
        np.save(folder / f"{side}-gripper_pos.npy", np.asarray(grips))
    np.save(folder / "timestamp.npy", np.asarray(times))
    return folder


def test_units_timestamps_no_clipping(config, tmp_path):
    path = tmp_path / "source.json"
    path.write_text(json.dumps({"timestamps": [1000, 1020, 1080], "actions": [[0], [90], [180]]}))
    config.replay.path = str(path)
    config.replay.timestamp_unit = "ms"
    config.replay.channels[0].unit = "degree"
    report = inspect_actions(config, tmp_path / "normalized")
    t, c = load_trajectory(tmp_path / "normalized", report["trajectory_hash"])
    np.testing.assert_allclose(t, [0, 0.02, 0.08])
    np.testing.assert_allclose(c[:, 0], [0, np.pi / 2, np.pi])
    assert control_at(t, c, 0.079, "hold")[0] == np.pi / 2
    assert control_at(t, c, 0.08, "hold")[0] == np.pi
    assert np.isclose(control_at(t, c, 0.05, "linear")[0], 0.75 * np.pi)
    np.savez(tmp_path / "normalized/trajectory.npz", times=t, controls=c + 1)
    with pytest.raises(ValueError, match="changed"):
        load_trajectory(tmp_path / "normalized", report["trajectory_hash"])


@pytest.mark.parametrize("timestamps", [[0, 0, 1], [0, -1, 1], [0, float("nan"), 1]])
def test_invalid_timing(config, tmp_path, timestamps):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"timestamps": timestamps, "actions": [[0], [0.1], [0.2]]}))
    config.replay.path = str(path)
    with pytest.raises(ValueError, match="Timestamps"):
        inspect_actions(config, tmp_path / "in")


def test_physical_bound_and_unknown_action_edit(config):
    values = {p.name: p.initial for p in config.scene.parameters}
    for name, value in [("block_size", [-1, 0.022, 0.022]), ("actions", [1])]:
        proposal = Proposal(
            summary="test",
            changes=[{"parameter": name, "value": value, "evidence": "test"}],
            assumptions=[],
            expected_effect="test",
        )
        with pytest.raises(ValueError):
            apply_proposal(config, values, proposal)
    assert values["block_size"] == [0.023, 0.022, 0.022]


def test_usage_unknown_partial_and_cache_writes():
    config = Agent(
        model="test-agent",
        pricing=Pricing(
            model="test-agent", input_per_million=10, cached_input_per_million=1, cache_write_per_million=12.5,
            output_per_million=50, source="test rates", as_of="2026-09-17",
        ),
    )  # fmt: skip
    usage = {
        "input_tokens": 1000,
        "output_tokens": 100,
        "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 200},
    }
    record = reported_usage({"model": "test-agent", "usage": usage}, config)
    assert record["estimated_cost_usd"] == pytest.approx(0.0146)
    total = aggregate_usage([record, {"total_tokens": None, "estimated_cost_usd": None}])
    assert total["total_tokens"] is None and total["estimated_cost_usd"] is None
    assert total["known_total_tokens"] == 1100 and total[
        "known_estimated_cost_usd"
    ] == pytest.approx(0.0146)
    other = reported_usage(
        {"model": "different", "usage": {"input_tokens": 10, "output_tokens": 2}}, config
    )
    assert other["estimated_cost_usd"] is None


def test_three_rounds_feedback_restore_and_monitor(config, agent_http):
    server, calls = agent_http
    config.agent = local_agent(
        server,
        reasoning_effort="max",
        pricing=Pricing(
            model="test-agent",
            input_per_million=1,
            output_per_million=2,
            source="test-only",
            as_of="2026-09-17",
        ),
    )
    runner = Runner(config)
    runner.start()
    wait(runner)
    assert len(calls) == 6
    assert all(payload["reasoning"]["effort"] == "max" for _, payload, _ in calls)
    assert [context["round"] for _, _, context in calls] == [1, 1, 2, 2, 3, 3]
    hashes = []
    for i in range(1, 4):
        directory = runner.directory / f"round_{i:03d}"
        for name in [
            "model.xml", "model.mjb", "replay.mp4", "states.npz", "trajectory.npz", "parameters.json",
            "replay_config.json", "evaluation.json", "summary.md", "usage.json",
        ]:  # fmt: skip
            assert (directory / name).is_file(), name
        result = read_json(directory / "replay_result.json")
        assert result["duration_s"] == pytest.approx(3.2)
        assert result["steps"] >= 1600
        evaluation = read_json(directory / "evaluation.json")
        assert evaluation["real_world_milestone"] == "unvalidated"
        assert evaluation["reference_match"] is True
        hashes.append(sha256(directory / "trajectory.npz"))
    assert len(set(hashes)) == 1
    baseline_hash = sha256(runner.directory / "round_001/model.xml")
    with TestClient(create_app(runner)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        state = client.get("/api/state").json()
        assert state["usage"]["total_tokens"] == 840
        assert client.get("/api/rounds/1/view").headers["content-type"] == "image/png"
        assert client.get("/api/rounds/1/download").content.startswith(b"PK")
        assert client.get("/files/../not-an-artifact").status_code == 404
        cross_origin = client.post(
            "/api/feedback",
            json={"text": "hello", "request_id": "cross-origin-test"},
            headers={"Origin": "http://example.com"},
        )
        assert cross_origin.status_code == 403
        body = {
            "text": "Retain the measurement-supported geometry.",
            "request_id": "repeatable-request",
            "base_round": 1,
        }
        assert client.post("/api/feedback", json=body).status_code == 202
        wait(runner)
        assert client.post("/api/feedback", json=body).json()["round"] == 4
    assert len(calls) == 8
    assert len(runner.snapshot()["rounds"]) == 4
    assert runner.snapshot()["rounds"][-1]["parent_round"] == 1
    assert sha256(runner.directory / "round_001/model.xml") == baseline_hash
    restored = Runner(None, resume=runner.directory)
    assert restored.snapshot()["status"] == "waiting_for_feedback"
    assert len(restored.snapshot()["rounds"]) == 4


def test_missing_key_is_visible_error(config):
    config.agent.api_key_env = "INTENTIONALLY_ABSENT_TWIN_KEY"
    config.agent.retries = 0
    runner = Runner(config)
    runner.start()
    runner.thread.join(20)
    assert runner.snapshot()["status"] == "error"
    assert "INTENTIONALLY_ABSENT_TWIN_KEY" in runner.snapshot()["error"]
    assert (runner.directory / "round_001/error.json").exists()
    assert runner.snapshot()["usage"]["calls"] == 0


def test_saved_revision_reproduces_without_api(config, agent_http, tmp_path):
    server, calls = agent_http
    config.initial_rounds = 1
    config.agent = local_agent(server)
    runner = Runner(config)
    runner.start()
    wait(runner)
    before = len(calls)
    result = replay_saved(runner.directory / "round_001", tmp_path / "independent")
    original = read_json(runner.directory / "round_001/replay_result.json")
    assert result["action_hash"] == original["action_hash"]
    np.testing.assert_allclose(
        result["final_state"]["block"]["position"],
        original["final_state"]["block"]["position"],
        atol=1e-10,
    )
    assert len(calls) == before


def test_linear4310_mapping_preserves_recorded_controls(tmp_path):
    cfg = load_config(STATION_CONFIG)
    source = yam_episode(
        tmp_path / "episode",
        [[0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.25], [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.8]],
        [[0.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]],
        [[0.25], [0.8]],
        [100.0, 100.04],
    )
    cfg.replay.path = str(source)
    cfg.metadata = None
    cfg.scene.robot_profile = "as_supplied"
    old = inspect_actions(cfg, tmp_path / "old")
    cfg.scene.robot_profile = "yam_linear_4310"
    new = inspect_actions(cfg, tmp_path / "new")
    assert old["trajectory_hash"] == new["trajectory_hash"]
    bundle_model(cfg.scene.model, tmp_path / "base")
    values = {p.name: p.initial for p in cfg.scene.parameters}
    model = build_scene(tmp_path / "base", cfg, values, tmp_path / "model")
    data, ids = initialize(model, cfg, new)
    assert data.joint("left_left_finger").qpos[0] == pytest.approx(0.25 * 0.0475)
    assert data.joint("left_right_finger").qpos[0] == pytest.approx(-0.25 * 0.0475)
    # Inspections saved under the legacy convention produce the same physical state.
    assert initial_qpos_for_profile(cfg, old) == pytest.approx(initial_qpos_for_profile(cfg, new))
    _, controls = load_trajectory(tmp_path / "new", new["trajectory_hash"])
    data.ctrl[ids] = controls[0]
    mujoco.mj_forward(model, data)
    assert abs(data.actuator("left_gripper").force[0]) < 1e-9
    positions = []
    for opening in (0.0, 1.0):
        for finger, sign in (("left", 1), ("right", -1)):
            data.joint(f"left_{finger}_finger").qpos[0] = sign * opening * 0.0475
        mujoco.mj_forward(model, data)
        positions.append(
            [data.body(f"left_{finger}_link_finger").xpos.copy() for finger in ("left", "right")]
        )
    np.testing.assert_allclose(
        np.linalg.norm(np.array(positions[1]) - positions[0], axis=1), [0.0475, 0.0475]
    )
    assert (tmp_path / "model/hardware.json").is_file()
    assert (tmp_path / "model/assets/i2rt_LICENSE").is_file()


def test_feedback_hardware_history_and_restore(tmp_path, agent_http):
    server, calls = agent_http
    cfg = load_config(STATION_CONFIG)
    joints = [[0.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]]
    source = yam_episode(
        tmp_path / "short-yam",
        np.column_stack([joints, [0.8, 0.8]]),
        joints,
        [[0.8], [0.8]],
        [100.0, 100.04],
    )
    cfg.replay.path = str(source)
    cfg.metadata = cfg.video = cfg.observations = None
    cfg.views = {}
    cfg.refinement.max_trials = 0
    cfg.output_dir = str(tmp_path / "runs")
    cfg.initial_rounds = 1
    cfg.scene.robot_profile = "as_supplied"
    cfg.render.width, cfg.render.height, cfg.render.fps = 160, 120, 5
    cfg.agent = local_agent(server)
    runner = Runner(cfg)
    runner.start()
    wait(runner)
    first = runner.directory / "round_001"
    first_hash = sha256(first / "model.xml")
    runner.feedback("The recorded gripper is Linear 4310.", "hardware-change", 1, "yam_linear_4310")
    wait(runner)
    second = runner.directory / "round_002"
    assert (
        read_json(second / "simulation_config.json")["scene"]["robot_profile"] == "yam_linear_4310"
    )
    assert read_json(second / "changes.json")[0]["parameter"] == "robot_profile"
    assert read_json(second / "hardware.json")["mapping"]["right"]["finger_travel_m"] == 0.0475
    runner.feedback("Restore the first saved hardware for comparison.", "hardware-restore", 1)
    wait(runner)
    third = runner.directory / "round_003"
    assert read_json(third / "simulation_config.json")["scene"]["robot_profile"] == "as_supplied"
    assert sha256(first / "model.xml") == first_hash
    assert sha256(third / "model.xml") == first_hash
    action_hashes = {
        read_json(runner.directory / f"round_{i:03d}/replay_result.json")["action_hash"]
        for i in (1, 2, 3)
    }
    assert len(action_hashes) == 1
    assert len(calls) == 6


def test_physics_controls_force_cap_and_contact_trace(tmp_path):
    cfg = load_config(STATION_CONFIG)
    cfg.scene.robot_profile = "yam_linear_4310"
    cfg.scene.gripper_physics = GripperPhysics(
        stiffness_N_per_m=300,
        damping_Ns_per_m=10,
        force_limit_N=3,
        evidence="Test effective force cap.",
    )
    cfg.scene.gripper_appearance = GripperAppearance(evidence="Recorded black hardware.")
    cfg.scene.solver = Solver(evidence="Implicit damping and elliptic contact.")
    cfg.scene.parameters = [p for p in cfg.scene.parameters if p.element != "gripper"]
    cfg.scene.parameters.append(
        Parameter(
            name="right_stiffness_test",
            element="gripper",
            target="right",
            attribute="stiffness",
            initial=[300],
            lower=[100],
            upper=[600],
            units="N/m",
            evidence="Measured transient.",
        )  # fmt: skip
    )
    bundle_model(cfg.scene.model, tmp_path / "base")
    values = {p.name: p.initial for p in cfg.scene.parameters}
    values["right_stiffness_test"] = [450]
    m = build_scene(tmp_path / "base", cfg, values, tmp_path / "scene")
    d = mujoco.MjData(m)
    aid = m.actuator("right_gripper").id
    gear = m.actuator_gear[aid, 0]
    d.joint("right_left_finger").qpos[0] = 0.0475
    d.joint("right_right_finger").qpos[0] = -0.0475
    d.ctrl[aid] = 0.0
    mujoco.mj_forward(m, d)
    assert m.actuator_gainprm[aid, 0] * gear**2 == pytest.approx(450)
    assert d.actuator_force[aid] * gear == pytest.approx(-3)
    assert m.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    assert m.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert max(m.geom("right_tip_left_visual").rgba[:3]) < 0.05
    with pytest.raises(ValueError):
        GripperPhysics(stiffness_N_per_m=-1, evidence="invalid")


def test_contact_force_direction_reports_support(config, tmp_path):
    m = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><body name="left_left_link_finger"><geom type="box" size="1 1 .05" pos="0 0 -.05"/></body>'
        '<body name="block" pos="0 0 .099"><freejoint/><geom type="box" size=".1 .1 .1" mass="1"/></body></worldbody></mujoco>'
    )
    d = mujoco.MjData(m)
    for _ in range(200):
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    config.scene.diagnostic_bodies = ["block"]
    probe = GraspDiagnostics(m, config, tmp_path, np.array([0.0]))
    probe.capture(d, 0)
    report = probe.save(tmp_path)
    row = probe.rows[0]["objects"]["block"]
    assert row["finger_vertical_force_N"] == pytest.approx(9.81, rel=0.01)
    assert row["weight_N"] == pytest.approx(9.81)
    assert report["available"] and (tmp_path / "grasp_trace.json").exists()


def test_continue_only_unfinished_initial_rounds_preserves_failures(
    config, agent_http, monkeypatch
):
    server, calls = agent_http
    config.agent = local_agent(server)
    original = AgentClient.call
    interrupted = False

    def call(self, phase, context, images, output_type, directory):
        nonlocal interrupted
        answer = original(self, phase, context, images, output_type, directory)
        if phase == "proposal" and context["round"] == 2 and not interrupted:
            interrupted = True
            raise ValueError("Simulated interruption after a reported API call")
        return answer

    monkeypatch.setattr(AgentClient, "call", call)
    runner = Runner(config)
    runner.start()
    runner.thread.join(30)
    assert runner.snapshot()["status"] == "error"
    assert runner.snapshot()["initial_rounds_completed"] == 1
    assert len(calls) == 3
    failed = runner.directory / "round_002"
    preserved = {
        str(p.relative_to(runner.directory)): sha256(p) for p in failed.rglob("*") if p.is_file()
    }
    preserved["round_001/model.xml"] = sha256(runner.directory / "round_001/model.xml")
    preserved["inputs/manifest.json"] = sha256(runner.directory / "inputs/manifest.json")
    restored = Runner(None, resume=runner.directory)
    with TestClient(create_app(restored, auto_start=True, continue_initial=True)) as browser:
        wait(restored)
        state = browser.get("/api/state").json()
        assert state["initial_rounds_completed"] == 3
        assert [r["status"] for r in state["rounds"]] == [
            "completed",
            "error",
            "completed",
            "completed",
        ]
        assert [r["initial_round"] for r in state["rounds"]] == [1, 2, 2, 3]
        assert state["rounds"][2]["parent_round"] == 1
        assert state["rounds"][3]["parent_round"] == 3
        assert state["usage"]["total_tokens"] == 980
        assert state["error"] is None
    assert len(calls) == 7
    for relative, digest in preserved.items():
        assert sha256(runner.directory / relative) == digest
    with pytest.raises(ValueError, match="already complete"):
        restored.start(continue_initial=True)
    assert len(calls) == 7
    restored.feedback("One further observation", "feedback-after-recovery")
    wait(restored)
    assert len(calls) == 9 and restored.snapshot()["initial_rounds_completed"] == 3


@pytest.mark.parametrize(
    "labels,classification", [(["human", "human"], "human"), (["policy", "hold"], "policy_rollout")]
)
def test_action_source_provenance_preserved_without_changing_controls(
    tmp_path, labels, classification
):
    cfg = load_config(STATION_CONFIG)
    source = yam_episode(
        tmp_path / "episode",
        [[0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.8], [0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.6]],
        [[0.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0, 0.0, 0.0]],
        [[0.8], [0.65]],
        [100.0, 100.035],
    )
    cfg.replay.path = str(source)
    cfg.metadata = None
    before = inspect_actions(cfg, tmp_path / "unlabelled")
    (source / "action-source.json").write_text(json.dumps(labels))
    after = inspect_actions(cfg, tmp_path / "labelled")
    assert before["trajectory_hash"] == after["trajectory_hash"]
    assert after["action_provenance"]["classification"] == classification
    assert sum(after["action_provenance"]["counts"].values()) == 2
    assert read_json(tmp_path / "labelled/source/action-source.json") == labels
    assert after["source_hashes"]["action-source.json"] == sha256(source / "action-source.json")
    (source / "action-source.json").write_text(json.dumps(labels + ["human"]))
    with pytest.raises(ValueError, match="one per recorded action sample"):
        inspect_actions(cfg, tmp_path / "mismatched-labels")


def trial_agent(calls):
    """Planning, selection and assessment answers for the bounded-trial test."""

    def answer(context):
        phase = context["phase"]
        calls.append((phase, context))
        if phase == "proposal":
            return {
                "summary": "Test geometry and appearance hypotheses.",
                "assumptions": ["Synthetic test."],
                "feedback_plan": [
                    {
                        "request": "Straighten row",
                        "approach": "Measured initial center",
                        "editable_parameters": ["block_initial_position"],
                        "limitation": "Synthetic only",
                    },
                    {
                        "request": "Change table texture",
                        "approach": "Configured option",
                        "editable_parameters": ["table_texture"],
                        "limitation": "Approximate appearance",
                    },
                ],
                "hypotheses": [
                    {
                        "label": "measured candidate",
                        "hypothesis": "Improve supplied reference agreement",
                        "initial_evidence": "Synthetic measured initial center and size",
                        "acceptance_criteria": "Check initial and final agreement",
                        "changes": [
                            {
                                "parameter": "block_initial_position",
                                "value": [0, 0, 0.022],
                                "evidence": "Synthetic initial measurement",
                            },
                            {
                                "parameter": "block_size",
                                "value": [0.018, 0.022, 0.022],
                                "evidence": "Synthetic caliper",
                            },
                            {
                                "parameter": "table_texture",
                                "value": [1],
                                "evidence": "Appearance request",
                            },
                        ],
                    },
                    {
                        "label": "invalid candidate",
                        "hypothesis": "Must be rejected",
                        "initial_evidence": "Test out-of-bound handling",
                        "acceptance_criteria": "Must not replay",
                        "changes": [
                            {
                                "parameter": "block_size",
                                "value": [99, 99, 99],
                                "evidence": "Invalid test",
                            }
                        ],
                    },
                ],
            }
        if phase == "trial_selection":
            assert context["valid_choices"] == ["baseline", "trial_01"]
            return {
                "selected": "trial_01",
                "reason": "Reference match improves",
                "initial_evidence_consistency": "Matches synthetic initial measurement",
                "tradeoffs": ["No real validation"],
            }
        return {
            "summary": "Selected replay assessed",
            "visual_agreement": "consistent",
            "mismatches": [],
            "next_steps": [],
            "uncertainties": ["Synthetic"],
            "feedback_results": [
                {
                    "request": "Straighten row",
                    "status": "addressed",
                    "evidence": "Selected replay improves row diagnostics",
                    "remaining": "",
                },
                {
                    "request": "Change table texture",
                    "status": "addressed",
                    "evidence": "Selected material choice changed",
                    "remaining": "Real reflectance unmeasured",
                },
            ],
        }

    return answer


@pytest.mark.parametrize("primary_video", [True, False])
def test_bounded_trials_extra_view_and_feedback(config, tmp_path, primary_video):
    """Real HTTP planning/selection + real MuJoCo trials; invalid edits never run."""
    tree = ET.parse(config.scene.model)
    ET.SubElement(
        tree.getroot().find("worldbody"), "camera", name="overhead", pos="0 0 1", quat="1 0 0 0"
    )
    station = tmp_path / "station.xml"
    tree.write(station)
    config.scene.model = str(station)
    config.initial_rounds = 1
    config.refinement.max_trials = 2
    config.views = {
        "top": EvidenceView(
            video=config.video.model_copy(),
            camera="overhead",
            evidence="Synthetic alternate-camera plumbing test; no real validation.",
        )  # fmt: skip
    }
    if not primary_video:
        config.video = None
    config.scene.surfaces = {
        "table": SurfaceAppearance(
            geoms=["table"],
            textures=[
                {"label": "old", "rgb1": [0.1, 0.2, 0.3], "evidence": "Test"},
                {
                    "label": "new",
                    "builtin": "checker",
                    "rgb1": [0.7, 0.7, 0.7],
                    "rgb2": [0.6, 0.6, 0.6],
                    "evidence": "Test",
                },
            ],
            evidence="Test",
        )
    }
    config.scene.parameters.append(
        Parameter(
            name="table_texture",
            element="surface",
            target="table",
            attribute="texture_index",
            initial=[0],
            lower=[0],
            upper=[1],
            units="index",
            evidence="Test",
        )  # fmt: skip
    )
    for i, x in enumerate([-0.35, -0.3]):
        name = f"guide_{i}"
        config.scene.objects.append(
            ObjectSpec(
                name=name,
                size=[0.01, 0.01, 0.02],
                position=[x, 0, 0.02],
                mass=0.01,
                free=False,
                evidence="Synthetic row metric fixture",
            )
        )
        config.scene.tracked_bodies.append(name)
    config.scene.row_diagnostics = RowDiagnostics(
        bodies=["guide_0", "guide_1", "block"], initial_members=["guide_0", "guide_1"],
        direction_xy=[1, 0], evidence="Synthetic row constraint",
    )  # fmt: skip
    calls = []
    server, _ = serve_agent(trial_agent(calls))
    try:
        config.agent = local_agent(server)
        runner = Runner(config)
        runner.start()
        wait(runner)
    finally:
        server.shutdown()
        server.server_close()
    assert [p for p, _ in calls] == ["proposal", "trial_selection", "assessment"]
    r = runner.directory / "round_001"
    trials = read_json(r / "experiments.json")
    assert trials["selected"] == "trial_01"
    assert trials["trials"][2]["status"] == "rejected"
    assert not (r / "trials/trial_02/replay.mp4").exists()
    assert sha256(r / "model.xml") == sha256(r / "trials/trial_01/model.xml")
    hashes = [
        read_json(p / "replay_result.json")["action_hash"]
        for p in [r, r / "trials/baseline", r / "trials/trial_01"]
    ]
    assert len(set(hashes)) == 1
    assert read_json(r / "surface_appearance.json")["table"]["selected_texture"] == "new"
    assert read_json(r / "feedback_resolution.json")["all_addressed"] is True
    assert read_json(r / "assessment.json")["visual_agreement"] == "consistent"
    assert (
        read_json(r / "evaluation.json")["row_diagnostics"]["final_row"]["cross_row_spread_m"]
        < 0.002
    )
    views = read_json(r / "additional_views.json")
    assert views["top"]["pairs"]
    assert all((r / p["comparison"]).is_file() for p in views["top"]["pairs"] if p["available"])
    assert calls[2][1]["evaluation"]["additional_views"]["top"]["camera"] == "overhead"
    with TestClient(create_app(runner)) as client:
        data = client.get("/api/rounds/1").json()
        assert data["experiments"]["selected"] == "trial_01"
        playback = client.get("/api/inspection").json()["views"]["top"]["playback"]
        assert client.get("/files/" + playback).status_code == 200


def test_feedback_no_change_cannot_claim_addressed():
    plan = ExperimentPlan(
        summary="No edit",
        hypotheses=[],
        assumptions=[],
        feedback_plan=[
            {
                "request": "Straight row",
                "approach": "Need more evidence",
                "editable_parameters": [],
                "limitation": "Uncertain",
            },
            {
                "request": "Texture",
                "approach": "Not assessed",
                "editable_parameters": [],
                "limitation": "Missing assessment",
            },
        ],
    )
    assessment = RefinementAssessment(
        summary="Test",
        visual_agreement="uncertain",
        mismatches=[],
        next_steps=[],
        uncertainties=[],
        feedback_results=[
            {
                "request": "Straight row",
                "status": "addressed",
                "evidence": "Unsubstantiated test claim",
                "remaining": "",
            }
        ],
    )
    report = feedback_report(plan, assessment, [])
    assert report["outcome"] == "no_scene_changes"
    assert [r["status"] for r in report["items"]] == ["unresolved", "unresolved"]
    assert report["all_addressed"] is False


def test_surface_asset_is_portable_and_does_not_change_dynamics(config, tmp_path):
    texture = tmp_path / "texture.png"
    shutil.copy2(TASKS / "mahjong/tiles/Haku.png", texture)
    base = tmp_path / "base"
    bundle_model(config.scene.model, base)
    values = {p.name: p.initial for p in config.scene.parameters}
    before = build_scene(base, config, values, tmp_path / "before")
    config.scene.surfaces = {
        "table": SurfaceAppearance(
            geoms=["table"],
            textures=[{"label": "file asset", "file": str(texture), "evidence": "Test"}],
            evidence="Test",
        )
    }
    build_scene(base, config, values, tmp_path / "after")
    texture.unlink()
    portable = mujoco.MjModel.from_xml_path(str(tmp_path / "after/model.xml"))
    for name in (
        "body_mass",
        "body_inertia",
        "geom_size",
        "geom_friction",
        "geom_contype",
        "actuator_gainprm",
    ):
        np.testing.assert_array_equal(getattr(before, name), getattr(portable, name))
    assert portable.ntex > before.ntex


def test_rebundling_keeps_asset_names(tmp_path):
    first = bundle_model(STATION_CONFIG.parent / "station.xml", tmp_path / "first")
    second = bundle_model(first, tmp_path / "second")
    names = sorted(p.name for p in (tmp_path / "first/assets").iterdir())
    assert names == sorted(p.name for p in (tmp_path / "second/assets").iterdir())
    assert Path(first).read_text() == Path(second).read_text()

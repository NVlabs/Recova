# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The alignment tools: metrics, real-mask storage, scorecards, layout fitting, windows, curve."""

import json
from pathlib import Path

import mujoco
import numpy as np
import pytest
from builder_helpers import SYNTHETIC

from digital_twin.autobuild import twin as twin_module
from digital_twin.autobuild.__main__ import dispatch
from digital_twin.autobuild.headless import run_headless
from digital_twin.grounding import DEFAULT_THRESHOLDS, curve, metrics, phases
from digital_twin.grounding.divergence import divergence, first_divergence
from digital_twin.grounding.fit_layout import fit_layout
from digital_twin.grounding.ground import ground, mask_sets
from digital_twin.grounding.hooks import finalize, score_preview, score_run
from digital_twin.grounding.masks import MaskSet, SyntheticSegmenter, box_prompt, check_mask
from digital_twin.grounding.scene import compile_initial, round_scene
from digital_twin.grounding.scorecard import dynamic_scorecard, static_scorecard, thresholds
from digital_twin.grounding.sim import SimScene, quaternion_yaw, yaw_quaternion
from digital_twin.grounding.window import knob_bounds, parse_knobs, window_score
from digital_twin.storage import read_json, write_json

WIDTH, HEIGHT = 480, 360
CAMERA = "top_cam"
SHIFT_M = 0.020
TURN_DEG = 20.0


def _twin_config(root, size=(0.045, 0.012, 0.022), position=(0.0, 0.012, 0.022), yaw_deg=0.0):
    raw = read_json(SYNTHETIC)
    raw.update(execution_mode="local_replay", initial_rounds=1, refinement={"max_trials": 0})
    raw["render"].update(camera=CAMERA, width=WIDTH, height=HEIGHT, fps=15)
    raw["output_dir"] = str(root / "runs")
    raw["replay"]["path"] = str(SYNTHETIC.parent / "actions.json")
    raw["video"]["path"] = str(SYNTHETIC.parent / "reference.mp4")
    raw["observations"] = str(SYNTHETIC.parent / "observations.json")
    block = raw["scene"]["objects"][0]
    block["size"] = list(size)
    block["position"] = list(position)
    block["quaternion"] = yaw_quaternion(np.radians(yaw_deg)).round(6).tolist()
    for parameter in raw["scene"]["parameters"]:
        if parameter["name"] == "block_size":
            parameter.update(
                initial=list(size), lower=[s * 0.5 for s in size], upper=[s * 1.5 for s in size]
            )
        if parameter["name"] == "block_initial_position":
            parameter.update(
                initial=list(position), lower=[-0.1, -0.1, 0.022], upper=[0.1, 0.1, 0.028]
            )
    return raw


@pytest.fixture
def synthetic_twin(tmp_path):
    """A synthetic task with a named top camera, as an agent-built twin folder (with build/)."""
    twin = tmp_path / "tasks" / "synthetic" / "episode"
    twin.mkdir(parents=True)
    (twin / "build").mkdir()
    xml = (SYNTHETIC.parent / "station.xml").read_text()
    xml = xml.replace(
        "</worldbody>", f'<camera name="{CAMERA}" pos="0.05 0 0.9" quat="1 0 0 0"/></worldbody>'
    )
    (twin / "station.xml").write_text(xml)
    raw = _twin_config(tmp_path)
    raw["scene"]["model"] = "station.xml"
    write_json(twin / "config.json", raw)
    write_json(
        twin / "layout.json",
        {"objects": {"block": {"position": raw["scene"]["objects"][0]["position"],
                               "quaternion": raw["scene"]["objects"][0]["quaternion"]}},
         "evidence": "test layout"},
    )  # fmt: skip
    return twin


def _perturbed_segmenter(tmp_path, twin):
    """Masks of the same scene with the block shifted and turned, as fake real masks."""
    raw = _twin_config(tmp_path, position=(0.0, 0.012 + SHIFT_M, 0.022), yaw_deg=TURN_DEG)
    raw["scene"]["model"] = str(twin / "station.xml")
    folder = tmp_path / "perturbed"
    folder.mkdir()
    write_json(folder / "config.json", raw)
    scene = compile_initial(folder / "config.json", folder / "compile")
    sim = SimScene(scene.model, ["block"], WIDTH, HEIGHT)

    def provider(_frame, name):
        return sim.masks(scene.data, CAMERA, with_full=False)[name]["visible"]

    return SyntheticSegmenter(provider)


def _run_segmenter(run_dir):
    """Masks rendered from a finished run's own saved states (a perfect replay)."""
    scene = round_scene(run_dir / "round_001")
    sim = SimScene(scene.model, ["block"], WIDTH, HEIGHT)

    def provider(frame, name):
        index = int(np.argmin(np.abs(scene.states["times"] - frame / 15.0)))
        data = mujoco.MjData(scene.model)
        data.qpos[:] = scene.states["qpos"][index]
        mujoco.mj_forward(scene.model, data)
        return sim.masks(data, CAMERA, with_full=False)[name]["visible"]

    return SyntheticSegmenter(provider)


# ------------------------------------------------------------------- metrics


def test_mask_statistics_and_axis_difference():
    a = np.zeros((60, 80), bool)
    a[20:30, 10:50] = True  # 40 x 10 rectangle
    b = np.zeros((60, 80), bool)
    b[22:32, 14:54] = True  # shifted by (4, 2)
    sa, sb = metrics.mask_stats(a), metrics.mask_stats(b)
    assert sa["area_px"] == 400 and sa["elongation"] > 3
    assert np.allclose(np.subtract(sb["centroid_px"], sa["centroid_px"]), [4, 2])
    assert (
        abs(sa["axis_deg"]) < 1e-6
        and abs(metrics.axis_difference_deg(sa["axis_deg"], sb["axis_deg"])) < 1e-6
    )
    assert metrics.axis_difference_deg(170, 10) == pytest.approx(-20)
    assert 0 < metrics.iou(a, b) < 1 and metrics.size_ratio(sa, sb) == pytest.approx(1.0)
    assert metrics.mask_stats(np.zeros((4, 4), bool)) is None


def test_lag_onset_and_stop_on_synthetic_series():
    dt = 0.1
    times = np.arange(0, 10, dt)
    real = np.clip(times - 2.0, 0, 3.0) * 0.01  # starts moving at 2 s, stops at 5 s
    sim = np.clip(times - 2.5, 0, 3.0) * 0.01  # half a second late
    assert metrics.cross_correlation_lag(real, sim, dt, 2.0) == pytest.approx(0.5, abs=dt)
    assert metrics.motion_onset(times, real, 0.005) == pytest.approx(2.5, abs=0.15)
    assert metrics.motion_stop(times, real, 0.005) == pytest.approx(4.5, abs=0.15)
    assert metrics.cross_correlation_lag(np.zeros(50), sim[:50], dt, 1.0) is None
    assert metrics.summarize([1.0, None, 3.0])["median"] == 2.0 and metrics.summarize([]) is None


def test_phases_from_gripper_events():
    events = [
        {"time_s": 12.0, "arm": "left", "event": "close"},
        {"time_s": 12.2, "arm": "right", "event": "close"},  # merged into the previous boundary
        {"time_s": 21.8, "arm": "left", "event": "open"},
    ]
    result = phases.phases_from_events(events, 60.0)
    assert [p["start_s"] for p in result] == [0.0, 12.0, 21.8]
    assert result[-1]["end_s"] == 60.0 and "right close" in result[1]["label"]
    assert phases.phases_from_events([], 5.0)[0]["label"].startswith("p1 0.0-5.0")


def test_mask_set_round_trip_and_prompts(tmp_path):
    store = MaskSet("main", "top_camera", 5, 12, 20, meta={"fps": 30})
    mask = np.zeros((12, 20), bool)
    mask[3:7, 4:14] = True
    store.set("pencil", 2, mask)
    assert store.has("pencil", 2) and not store.has("pencil", 1) and store.get("tray", 0) is None
    path = store.save(tmp_path / "main.npz")
    loaded = MaskSet.load(path)
    assert loaded.objects == ["pencil"] and loaded.meta["fps"] == 30
    assert np.array_equal(loaded.get("pencil", 2), mask) and loaded.coverage(
        "pencil"
    ) == pytest.approx(0.2)
    prompt = box_prompt(mask, 20, 12)
    assert prompt["box"][0] <= 4 and prompt["box"][2] >= 14 and prompt["area_px"] == 40
    assert check_mask(mask, prompt, 40) == []
    assert "empty mask" in check_mask(np.zeros((12, 20), bool), prompt, 40)
    far = np.zeros((12, 20), bool)
    far[0:2, 0:2] = True
    assert any("outside" in p or "ratio" in p for p in check_mask(far, prompt, 40))


def test_knob_parsing_bounds_and_dispatch():
    assert parse_knobs(["sleeve_table_friction=0.4", "geom_friction:sleeve_bottom=0.3"]) == {
        "sleeve_table_friction": 0.4,
        "geom_friction:sleeve_bottom": 0.3,
    }
    assert knob_bounds("geom_friction:anything") == (0.05, 2.0)
    with pytest.raises(ValueError):
        knob_bounds("no_such_knob")
    with pytest.raises(ValueError):
        parse_knobs(["friction 0.4"])
    assert dispatch(["--twin", "tasks/x", "--curve"]) == ["curve", "--twin", "tasks/x"]


def test_thresholds_prefer_the_twin_file(tmp_path):
    assert thresholds()["static_position_mm"] == DEFAULT_THRESHOLDS["static_position_mm"]
    write_json(
        tmp_path / "build" / "alignment" / "thresholds.json", {"static_position_mm": 9.5, "junk": 1}
    )
    limits = thresholds(tmp_path)
    assert limits["static_position_mm"] == 9.5 and "junk" not in limits


def test_first_divergence_starts_in_the_first_divergent_phase():
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
    real = [[0, 0], [0, 0], None, [0, 0], [30, 0], [31, 0], [31, 0], [31, 0]]
    sim = [[0, 0], [0, 0], [0, 0], [0, 0], [1, 0], [1, 0], [1, 0], [1, 0]]
    series = {"times_s": times, "real_xy_mm": real, "sim_xy_mm": sim, "partial": [False] * 8}
    phases = [
        {"start_s": 0.0, "end_s": 1.4, "displacement_error_mm": 0.0},
        {"start_s": 1.4, "end_s": 3.5, "displacement_error_mm": 30.0},
    ]
    assert first_divergence(series, phases, 10, consecutive=2) == (3, 5)
    assert first_divergence(series, phases[:1], 10) is None  # no divergent phase, no interval
    assert first_divergence({**series, "real_xy_mm": sim}, phases, 10) == (
        3,
        7,
    )  # phase says so, scan does not
    assert first_divergence({"times_s": times}, phases, 10) is None


# ------------------------------------------------------------------ scorecards


def test_static_scorecard_and_fit_recover_a_shift(synthetic_twin, tmp_path):
    segmenter = _perturbed_segmenter(tmp_path, synthetic_twin)
    masks = synthetic_twin / "build" / "work" / "grounding"
    record = ground(
        synthetic_twin / "config.json",
        masks,
        views=("main",),
        first_frame_only=True,
        segmenter=segmenter,
    )
    # The block moved 20 mm and turned 20 degrees: part of its real mask lies outside the
    # simulated prompt box, which the grounding reports as a warning but still keeps.
    assert set(record["views"]["main"]["checks"]) == {"block"}
    assert (masks / "main.npz").is_file() and record["views"]["main"]["overlays"]
    card = static_scorecard(synthetic_twin / "config.json", masks, output=tmp_path / "static")
    block = card["static"]["objects"]["block"]
    assert block["position_error_mm"] == pytest.approx(SHIFT_M * 1000, abs=3)
    assert abs(abs(block["yaw_error_deg"]) - TURN_DEG) < 3
    assert (
        card["primary"]["static_passed"] is False
        and (tmp_path / "static" / "scorecard.md").is_file()
    )

    result = fit_layout(synthetic_twin / "config.json", views=("main",), masks=masks)
    fitted = result["objects"]["block"]
    assert fitted["delta_xy_mm"][0] == pytest.approx(0.0, abs=3)
    assert fitted["delta_xy_mm"][1] == pytest.approx(SHIFT_M * 1000, abs=3)
    assert abs(abs(fitted["delta_yaw_deg"]) - TURN_DEG) < 3
    group = result["groups"][0]
    assert group["after"]["iou"] > 0.9 > group["before"]["iou"]
    layout = read_json(result["fitted_layout"])
    assert layout["objects"]["block"]["position"][1] == pytest.approx(0.012 + SHIFT_M, abs=0.003)
    assert "fitted numerically" in layout["evidence"]
    assert abs(
        np.degrees(quaternion_yaw(layout["objects"]["block"]["quaternion"]))
    ) == pytest.approx(TURN_DEG, abs=3)

    # The scored preview is one iteration of the curve.
    card = score_preview(synthetic_twin / "config.json", ground_first=False)
    history = curve.history(synthetic_twin)
    assert len(history) == 1 and history[0]["kind"] == "preview"
    assert history[0]["static_position_mm"] == pytest.approx(card["primary"]["static_position_mm"])


def test_dynamic_scorecard_window_divergence_and_curve(synthetic_twin, tmp_path):
    result = run_headless(synthetic_twin / "config.json")
    assert result["completed"], result
    run = Path(result["run_directory"])
    masks = synthetic_twin / "build" / "work" / "grounding"
    ground(synthetic_twin / "config.json", masks, views=("main",), segmenter=_run_segmenter(run))
    card = dynamic_scorecard(run / "round_001", masks, output=tmp_path / "dynamic")
    block = card["dynamic"]["objects"]["block"]
    assert block["coverage"] == 1.0 and block["lag_s"] == pytest.approx(0.0)
    assert all(p["displacement_error_mm"] == pytest.approx(0.0, abs=1e-6) for p in block["phases"])
    assert block["end"]["real_total_displacement_mm"] > 50  # the block was pushed
    assert card["dynamic"]["passed"] is True and card["robot"]["available"] is False
    assert "Dynamic" in (tmp_path / "dynamic" / "scorecard.md").read_text()

    # Scoring a run records an iteration; the twin folder is inferred from the run.
    scored = score_run(run, synthetic_twin, label="replay 1")
    assert scored["primary"]["phase_displacement_mm"] == pytest.approx(0.0, abs=1e-6)
    history = curve.history(synthetic_twin)
    assert history[-1]["kind"] == "replay" and history[-1]["run_directory"].endswith(run.name)

    # A window reproduces the round from its saved state and scores a knob change.
    window = window_score(
        run / "round_001", 0.4, 1.2, knobs={}, twin_folder=synthetic_twin, output=tmp_path / "w"
    )
    assert window["reproduction_error_mm"] is not None and window["reproduction_error_mm"] < 2.0
    assert window["baseline"]["objects"]["block"]["frames_scored"] >= 2
    candidate = window_score(
        run / "round_001", 0.4, 1.2, knobs={"geom_friction:block_collision": 1.5}, twin_folder=synthetic_twin,
        output=tmp_path / "w",
    )  # fmt: skip
    assert candidate["changes"] == ["geom block_collision sliding friction = 1.5"]
    assert "block" in candidate["candidate"]["objects"] and "objective" in candidate

    # No divergence on a perfect replay.
    packet = divergence(run, twin_folder=synthetic_twin)
    assert packet["divergence"] is None and "no phase shows" in packet["note"]

    # The curve: plot, markdown and the harness section of REPORT.md.
    image = curve.plot(synthetic_twin, thresholds=thresholds())
    assert image.is_file()
    text = curve.render_markdown(history, thresholds())
    assert "Best replay" in text and "| 1 | replay |" in text
    twin = twin_module.Twin(synthetic_twin)
    twin.report_markdown.write_text("# Report\n\nagent text\n")
    facts = finalize(twin, run_directory=str(run), kind="build")
    assert facts["replays"] == 1 and facts["best_replay"]["run_directory"].endswith(run.name)
    report = twin.report_markdown.read_text()
    assert (
        report.startswith("# Report")
        and "Alignment curve" in report
        and curve.SECTION_END in report
    )
    finalize(twin, run_directory=str(run), kind="improve")  # idempotent: one section
    assert twin.report_markdown.read_text().count(curve.SECTION_START) == 1
    assert (synthetic_twin / "build" / "alignment" / "history.json").is_file()


def test_run_scoring_hook_tolerates_missing_masks(synthetic_twin, monkeypatch):
    from digital_twin.grounding import hooks

    monkeypatch.setattr(hooks, "available_backend", lambda: None)
    result = run_headless(synthetic_twin / "config.json")
    run = Path(result["run_directory"])
    card = score_run(
        run, synthetic_twin, record_history=False
    )  # no masks, no backend: robot group only
    assert card["dynamic"]["objects"] == {} and card["primary"]["phase_displacement_mm"] is None
    assert card["dynamic"]["note"].startswith("no real masks")
    assert mask_sets(synthetic_twin / "build" / "work" / "grounding") == {}


def test_oracle_recording_uses_observed_joints(tmp_path):
    from test_autobuild import write_episode

    from digital_twin.grounding.oracle import oracle_recording

    episode = write_episode(tmp_path / "task" / "episode")
    joints = np.load(episode / "left-joint_pos.npy")
    joints[:, 0] += 0.1
    np.save(episode / "left-joint_pos.npy", joints)
    gripper = np.load(episode / "left-gripper_pos.npy")
    gripper[0] = 1.2  # one sample outside the unit range is clipped, and counted
    np.save(episode / "left-gripper_pos.npy", gripper)
    copy, clipped = oracle_recording(episode, tmp_path / "oracle" / "episode__oracle_observed")
    actions = np.load(copy / "action-left-pos.npy")
    assert (
        np.allclose(actions[:, :6], joints)
        and actions[0, 6] == 1.0
        and clipped == {"left": 1, "right": 0}
    )
    assert (copy / "metadata.json").is_symlink() and (copy / "ORACLE.json").is_file()
    assert (
        json.loads((copy / "ORACLE.json").read_text())["gripper_samples_clipped_to_unit_range"][
            "left"
        ]
        == 1
    )


def test_calibrate_skips_twins_without_records(tmp_path):
    from digital_twin.grounding.calibrate import calibrate_thresholds

    record = calibrate_thresholds([tmp_path / "nowhere"], output=tmp_path / "thresholds.json")
    assert read_json(tmp_path / "thresholds.json") == DEFAULT_THRESHOLDS
    assert list(record["measured"].values())[0]["skipped"] == "no config.json"

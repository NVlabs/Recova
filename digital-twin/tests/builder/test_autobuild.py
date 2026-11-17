# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The automated-build helpers: recording inspection, headless replay, previews, guards."""

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import pytest
from builder_helpers import SYNTHETIC, recording_metadata

from digital_twin.autobuild import RECORDINGS_DIR, cameras, guard, orchestrate, recordings, review
from digital_twin.autobuild import twin as twin_module
from digital_twin.autobuild.__main__ import dispatch
from digital_twin.autobuild.guard import Guard
from digital_twin.autobuild.headless import run_headless
from digital_twin.autobuild.playbook import REPORT_SCHEMA, build_prompt, improve_prompt, playbook
from digital_twin.autobuild.preview import compare_saved, preview_initial
from digital_twin.autobuild.session import SessionResult
from digital_twin.builders.pencil_box import packaging_from
from digital_twin.config import load_config
from digital_twin.storage import read_json

CAMERAS = ("top", "bottom", "left", "right")


def write_episode(folder, samples=40, period=1 / 30):
    """A small but complete YAM episode with real (tiny) videos."""
    folder.mkdir(parents=True)
    times = 100.0 + np.arange(samples) * period
    np.save(folder / "timestamp.npy", times)
    opening = np.ones(samples)
    opening[10:25] = 0.1  # one close/open cycle on the left gripper
    left = np.zeros((samples, 7))
    left[:, 0] = np.linspace(0, 0.5, samples)
    left[:, 6] = opening
    right = np.zeros((samples, 7))
    right[:, 6] = 1.0
    np.save(folder / "action-left-pos.npy", left)
    np.save(folder / "action-right-pos.npy", right)
    for side, actions in (("left", left), ("right", right)):
        np.save(folder / f"{side}-joint_pos.npy", actions[:, :6])
        np.save(folder / f"{side}-gripper_pos.npy", actions[:, 6:7])
    (folder / "metadata.json").write_text(json.dumps(recording_metadata("Test task.")))
    (folder / "action-source.json").write_text(json.dumps(["human"] * samples))
    for camera in CAMERAS:
        writer = imageio.get_writer(
            str(folder / f"{camera}_camera-images-rgb.mp4"), fps=30, codec="libx264",
            pixelformat="yuv420p", macro_block_size=2,
        )  # fmt: skip
        for index in range(samples):
            frame = np.zeros((48, 64, 3), dtype=np.uint8)
            frame[:, : min(64, index * 2), :] = (200, 120, 40)
            writer.append_data(frame)
        writer.close()
    return folder


def test_summary_reports_gripper_events_and_motion(tmp_path):
    episode = write_episode(tmp_path / "task" / "episode")
    summary = recordings.summarize(episode)
    assert summary["sample_count"] == 40
    assert summary["canonical_name"] == "task/episode"
    events = summary["arms"]["left"]["gripper_events"]
    assert [e["event"] for e in events] == ["close", "open"]
    assert events[0]["sample"] == 10 and events[1]["sample"] == 25
    assert summary["arms"]["right"]["gripper_events"] == []
    assert summary["arms"]["left"]["motion_window"]["start_s"] == 0
    assert summary["action_sources"] == {"human": 40}
    times = recordings.suggested_times(summary)
    assert times[0] == 0 and abs(times[-1] - summary["duration_s"]) < 1e-6
    assert len(times) <= recordings.MAX_SHEET_FRAMES


def test_extract_frames_addresses_by_sample_and_writes_sheets(tmp_path):
    episode = write_episode(tmp_path / "task" / "episode")
    result = recordings.extract_frames(episode, [0.0, 0.5, 100.0], tmp_path / "frames")
    for camera in CAMERAS:
        frames = result[camera]["frames"]
        assert [f["sample"] for f in frames] == [0, 15, 39]
        assert all(Path(f["image"]).is_file() for f in frames)
        assert Path(result[camera]["sheet"]).is_file()
    image = np.asarray(imageio.imread(result["top"]["frames"][1]["image"]))
    assert image[:, 0, 0].mean() > 150, "frame 15 has its left half painted"


def test_manifest_detects_changes_and_links_are_canonical(tmp_path):
    episode = write_episode(tmp_path / "data" / "task" / "episode")
    expected = recordings.manifest(episode)
    assert not recordings.changed_files(episode, expected)
    (episode / "timestamp.npy").write_bytes(b"changed")
    assert recordings.changed_files(episode, expected) == ["timestamp.npy"]
    link = recordings.link_into_data(episode, tmp_path / "recordings")
    assert link == tmp_path / "recordings" / "task" / "episode"
    assert link.resolve() == episode.resolve()
    assert recordings.link_into_data(episode, tmp_path / "recordings") == link
    inside = recordings.link_into_data(link, tmp_path / "recordings")
    assert inside == link.resolve() or inside == link
    with pytest.raises(FileNotFoundError):
        recordings.check_episode(tmp_path / "nowhere")


@pytest.fixture
def synthetic_local(tmp_path):
    config = tmp_path / "synthetic" / "config.json"
    config.parent.mkdir()
    raw = read_json(SYNTHETIC)
    raw.update(execution_mode="local_replay", initial_rounds=1, refinement={"max_trials": 0})
    raw["render"].update(width=160, height=120, fps=4)
    raw["output_dir"] = str(tmp_path / "runs")
    raw["scene"]["model"] = str(SYNTHETIC.parent / raw["scene"]["model"])
    raw["replay"]["path"] = str(SYNTHETIC.parent / raw["replay"]["path"])
    raw["video"]["path"] = str(SYNTHETIC.parent / raw["video"]["path"])
    if raw.get("observations"):
        raw["observations"] = str(SYNTHETIC.parent / raw["observations"])
    config.write_text(json.dumps(raw))
    return config


def test_headless_replay_preview_compare_and_review(synthetic_local, tmp_path):
    preview = preview_initial(synthetic_local, tmp_path / "preview")
    assert "block" in preview["tracked_bodies"]
    images = preview["images"]["main"]
    assert all(Path(p).is_file() for p in images.values())
    assert set(images) >= {"sim", "real", "side_by_side", "blend", "difference", "real_grid"}

    phases = []
    result = run_headless(synthetic_local, progress=phases.append)
    assert result["completed"], result
    assert result["rounds"][0]["status"] == "completed"
    assert any("waiting_for_feedback" in p for p in phases)
    run_dir = Path(result["run_directory"])
    assert run_dir.parent == tmp_path / "runs"

    info = review.digest(run_dir)
    assert info["round"]["number"] == 1
    assert info["round"]["replay"]["warnings"] in ({}, None)
    assert info["round"]["tracked_bodies"]["block"]["displacement_m"] >= 0
    assert info["round"]["keyframes"], "keyframe comparisons are listed"
    assert all(Path(k["images"]["main"]).is_file() for k in info["round"]["keyframes"])
    text = review.render_markdown(info)
    assert "Round 1" in text and "Keyframe comparisons" in text

    comparison = compare_saved(run_dir / "round_001", [0.0, 0.3], tmp_path / "compare")
    assert len(comparison["samples"]) == 2
    assert Path(comparison["samples"][1]["images"]["main"]["blend"]).is_file()

    found = twin_module.Twin(synthetic_local.parent)
    assert found.latest_run() is None or found.latest_run() == run_dir


def test_scene_cameras_project_and_unproject_consistently(synthetic_local, tmp_path):
    config = load_config(synthetic_local)
    from digital_twin.replay.inputs import inspect_actions
    from digital_twin.scene.model import build_scene, bundle_model, initialize

    inputs = tmp_path / "inputs"
    inspection = inspect_actions(config, inputs)
    bundle_model(config.scene.model, inputs / "base_scene")
    values = {p.name: p.initial for p in config.scene.parameters}
    model = build_scene(inputs / "base_scene", config, values, tmp_path / "scene")
    data, _ = initialize(model, config, inspection)
    scene = cameras.SceneCameras(tmp_path / "scene" / "model.xml", data, config.render)
    camera = config.render.camera
    if camera is None:
        pytest.skip("the synthetic task renders from a free camera")
    pixel = scene.project(camera, [0.0, 0.0, 0.02])
    back = scene.unproject(camera, pixel, 0.02)
    assert abs(back[0]) < 0.002 and abs(back[1]) < 0.002


def test_fit_projection_recovers_a_pinhole_camera():
    rng = np.random.default_rng(0)
    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1]], dtype=float)
    Rt = np.array([[1, 0, 0, 0.1], [0, -1, 0, 0.2], [0, 0, -1, 1.5]], dtype=float)
    P = K @ Rt
    world = rng.uniform([-0.3, -0.3, 0.0], [0.3, 0.3, 0.4], size=(20, 3))
    pixels = cameras.project(P, world) + rng.normal(0, 0.05, size=(20, 2))
    fitted = cameras.fit_projection(world, pixels)
    assert np.allclose(cameras.project(fitted, world), cameras.project(P, world), atol=0.5)
    pixel = cameras.project(P, [[0.1, -0.05, 0.3]])[0]
    assert np.allclose(cameras.unproject(fitted, pixel, 0.3)[:2], [0.1, -0.05], atol=0.002)


def test_guard_protects_recordings_runs_and_accepted_twins(tmp_path):
    output = twin_module.TASKS_DIR / "autobuild_test" / "episode"
    recording = tmp_path / "rec"
    guard = Guard.for_output(output, recordings=[recording])
    assert guard.write_violation(str(output / "layout.json")) is None
    assert guard.write_violation(
        str(twin_module.TASKS_DIR / "pencil_box" / "assemble_pen" / "layout.json")
    )
    assert guard.write_violation(str(recording / "metadata.json"))
    assert guard.write_violation(str(twin_module.TWIN_ROOT / "scenes" / "rings" / "model.xml"))
    assert guard.write_violation(str(twin_module.RUNS_DIR / "x" / "state.json"))
    assert guard.write_violation("/etc/passwd")
    assert (
        guard.write_violation(
            str(twin_module.TWIN_ROOT / "digital_twin" / "builders" / "new_builder.py")
        )
        is None
    )
    assert guard.bash_violation("git push origin main")
    assert guard.bash_violation("sudo rm -rf /")
    assert guard.bash_violation("rm -rf /")
    assert guard.bash_violation(f"rm -rf {recording}")
    assert guard.bash_violation("rm -rf runs/20260101T000000_abcdef")
    assert (
        guard.bash_violation(f"python -c 'import numpy; numpy.load(\"{recording}/timestamp.npy\")'")
        is None
    )
    assert (
        guard.bash_violation(
            "python -m digital_twin.autobuild replay --config tasks/autobuild_test/episode/config.json"
        )
        is None
    )
    assert guard.bash_violation("git status") is None
    # Cases seen in a real session: mentions of protected folders are fine, writes are not.
    assert (
        guard.bash_violation("ls runs | head; ls tasks/pencil_box/build 2>/dev/null | head") is None
    )
    assert (
        guard.bash_violation(
            "python -m digital_twin.autobuild compare runs/x/round_001 --times 14 --output "
            + str(output / "build/work/c")
        )
        is None
    )
    assert (
        guard.bash_violation(f"cp tasks/pencil_box/assemble_pen/layout.json {output}/layout.json")
        is None
    )
    assert guard.bash_violation(
        f"cp {output}/layout.json tasks/pencil_box/assemble_pen/layout.json"
    )
    assert guard.bash_violation("mv tasks/pencil_box/assemble_pen /tmp/elsewhere")
    assert guard.bash_violation(f"echo x > {recording}/notes.txt")
    assert guard.bash_violation(f"python x.py > {output}/build/work/out.txt 2>&1") is None
    assert guard.bash_violation("sed -i 's/a/b/' scenes/rings/model.xml")
    assert guard.bash_violation("tee runs/x/notes.txt")


def test_dispatch_maps_wrapper_flags_to_subcommands():
    assert dispatch(["--recording", "r"])[0] == "build"
    assert dispatch(["--twin", "t", "--instruction", "x"])[0] == "improve"
    assert dispatch(["--twin", "t", "--rerun"]) == ["rerun", "--twin", "t"]
    assert dispatch(["--file", "t", "--status"]) == ["status", "--file", "t"]


def test_prompts_and_schema_are_consistent():
    text = playbook()
    for command in ("inspect-recording", "preview", "locate", "replay", "review", "compare"):
        assert command in text
    assert set(REPORT_SCHEMA["required"]) <= set(REPORT_SCHEMA["properties"])
    prompt = build_prompt(
        RECORDINGS_DIR / "t" / "e", twin_module.TASKS_DIR / "t" / "e", 3, notes="hello"
    )
    assert (
        "data/recordings/t/e" in prompt and "at most 3 full replays" in prompt and "hello" in prompt
    )
    fake = twin_module.Twin(twin_module.TASKS_DIR / "t" / "e")
    improve = improve_prompt(fake, "The box is too large", 2, previous='{"status": "accepted"}')
    assert "The box is too large" in improve and "feedback_resolution" in improve


def test_twin_records_sessions_and_history(tmp_path):
    folder = tmp_path / "tasks" / "t" / "e"
    folder.mkdir(parents=True)
    t = twin_module.Twin(folder)
    assert t.session() is None and t.report() is None and t.history() == []
    t.save_session({"kind": "build", "status": "running"})
    t.update_session(session_id="abc")
    assert t.session()["session_id"] == "abc" and "updated_at" in t.session()
    t.append_history({"kind": "build", "status": "accepted"})
    t.append_history({"kind": "improve", "status": "needs_review"})
    assert [h["kind"] for h in t.history()] == ["build", "improve"]
    assert twin_module.resolve_twin(folder).folder == folder
    with pytest.raises(FileNotFoundError):
        twin_module.resolve_twin(tmp_path / "missing")


def test_packaging_overrides_keep_defaults_and_compile():
    assert packaging_from({})["overridden"] is False
    custom = packaging_from(
        {
            "packaging": {
                "sleeve": {"length": 0.19, "width": 0.046},
                "tray": {"length": 0.19, "width": 0.042},
                "evidence": "smaller box",
            }
        }
    )
    assert custom["sleeve"]["length"] == 0.19 and custom["tray"]["width"] == 0.042
    assert custom["sleeve"]["wall"] == 0.0012, "untouched fields keep the accepted values"
    with pytest.raises(ValueError, match="evidence"):
        packaging_from({"packaging": {"sleeve": {"length": 0.19}}})
    with pytest.raises(ValueError, match="narrower"):
        packaging_from({"packaging": {"sleeve": {"width": 0.045}, "evidence": "x"}})
    with pytest.raises(ValueError, match="between"):
        packaging_from({"packaging": {"tray": {"height": 0.5}, "evidence": "x"}})
    from digital_twin.builders.pencil_box import add_objects

    root = ET.fromstring(
        '<mujoco><compiler angle="radian"/><asset/><worldbody><geom name="table" type="plane" size="1 1 .01"/></worldbody></mujoco>'
    )
    layout = {
        "objects": {
            name: {"position": [i * 0.3, 0, 0.02], "quaternion": [1, 0, 0, 0]}
            for i, name in enumerate(("apple_pencil", "pencil_sleeve", "pencil_tray"))
        },
        "packaging": {
            "sleeve": {"length": 0.19, "width": 0.046},
            "tray": {"length": 0.19, "width": 0.042},
            "evidence": "smaller box",
        },
    }
    add_objects(root, layout)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert np.isclose(model.geom("sleeve_bottom").size[0], 0.095)
    assert np.isclose(model.geom("tray_floor").size[1], 0.021)


def test_check_episode_requires_observations_and_sane_metadata(tmp_path):
    episode = write_episode(tmp_path / "task" / "episode")
    assert recordings.check_episode(episode) == episode.resolve()
    (episode / "left-joint_pos.npy").unlink()
    with pytest.raises(FileNotFoundError, match="left-joint_pos.npy"):
        recordings.check_episode(episode)
    assert recordings.check_episode(episode, require_observations=False) == episode.resolve()
    np.save(episode / "timestamp.npy", np.zeros(40))
    with pytest.raises(ValueError, match="increasing"):
        recordings.check_episode(episode, require_observations=False)


def test_suggested_times_always_keeps_gripper_events():
    events = [
        {"time_s": t, "sample": int(t * 30), "event": "close" if i % 2 == 0 else "open"}
        for i, t in enumerate(np.linspace(3, 57, 10))
    ]
    summary = {
        "duration_s": 60.0,
        "arms": {"left": {"gripper_events": events}, "right": {"gripper_events": []}},
    }
    times = recordings.suggested_times(summary)
    assert len(times) <= recordings.MAX_SHEET_FRAMES
    for event in events:
        assert round(event["time_s"], 2) in times
    assert 0.0 in times and 60.0 in times


def test_guard_protects_harness_synthetic_and_outside_paths():
    output = twin_module.TASKS_DIR / "autobuild_test" / "episode"
    g = Guard.for_output(output)
    assert g.write_violation(str(twin_module.TASKS_DIR / "synthetic" / "config.json"))
    assert g.write_violation(str(twin_module.TASKS_DIR / "README.md"))
    assert g.write_violation(
        str(twin_module.TWIN_ROOT / "digital_twin" / "autobuild" / "session.py")
    )
    assert g.write_violation(str(twin_module.TWIN_ROOT / "digital_twin" / "runner.py"))
    assert (
        g.write_violation(
            str(twin_module.TWIN_ROOT / "digital_twin" / "builders" / "new_builder.py")
        )
        is None
    )
    assert (
        g.write_violation(str(twin_module.TWIN_ROOT / "tests" / "builder" / "test_new.py")) is None
    )
    assert g.write_violation(str(output / "layout.json")) is None
    assert g.bash_violation("rm -rf /*")
    assert g.bash_violation("rm -rf ~/stuff")
    assert g.bash_violation("rm -rf $HOME/stuff")
    assert g.bash_violation("rm -rf /tmp/scratch") is None
    assert g.bash_violation(f"rm -rf {output}/build/work/x") is None
    assert g.bash_violation("cp x.txt /etc/motd")
    # An output that is a family folder would unprotect the accepted twins below it.
    family = Guard.for_output(twin_module.TASKS_DIR / "pencil_box")
    assert (
        family.write_violation(
            str(twin_module.TASKS_DIR / "pencil_box" / "assemble_pen" / "layout.json")
        )
        is None
    )
    with pytest.raises(ValueError, match="two levels"):
        orchestrate.check_output_folder(twin_module.TASKS_DIR / "pencil_box")
    with pytest.raises(ValueError, match="inside"):
        orchestrate.check_output_folder(twin_module.RUNS_DIR / "x")
    assert (
        orchestrate.check_output_folder(twin_module.TASKS_DIR / "family" / "x")
        == (twin_module.TASKS_DIR / "family" / "x").resolve()
    )


def test_inventory_reports_added_removed_and_modified(tmp_path, monkeypatch):
    root = tmp_path / "component"
    (root / "scenes").mkdir(parents=True)
    (root / "scenes" / "a.xml").write_text("a")
    (root / "runs" / "r1" / "round_001").mkdir(parents=True)
    (root / "runs" / "r1" / "state.json").write_text("{}")
    (root / "runs" / "r1" / "config.json").write_text("{}")
    monkeypatch.setattr(guard, "TWIN_ROOT", root)
    monkeypatch.setattr(guard, "RUNS_DIR", root / "runs")
    monkeypatch.setattr(guard, "RECORDINGS_DIR", root / "data" / "recordings")
    g = Guard(
        writable=[root],
        protected=[root / "scenes", root / "runs"],
        output=root / "tasks" / "t" / "e",
    )
    before = guard.inventory(g)
    assert "scenes/a.xml" in before and "runs/r1/state.json" in before
    (root / "scenes" / "a.xml").write_text("changed content")
    (root / "scenes" / "b.xml").write_text("b")
    (root / "runs" / "r1" / "config.json").unlink()
    changes = guard.inventory_changes(before, guard.inventory(g))
    assert "scenes/a.xml (modified)" in changes
    assert "scenes/b.xml (added)" in changes
    assert "runs/r1/config.json (removed)" in changes


def test_dispatch_handles_equals_forms_and_continue():
    assert dispatch(["--recording=/data/x"])[0] == "build"
    assert dispatch(["--twin=t", "--instruction=The box is too large"])[0] == "improve"
    assert dispatch(["--twin", "t", "--continue"]) == ["improve", "--twin", "t", "--continue"]
    assert dispatch(["--twin", "t", "--from-monitor"])[0] == "improve"
    assert dispatch(["--twin", "t"]) == ["improve", "--twin", "t", "--continue"]
    assert dispatch(["--doctor"]) == ["doctor"]
    assert dispatch(["--twin", "t", "--rerun"]) == ["rerun", "--twin", "t"]


def test_review_merges_keyframes_that_differ_by_a_few_milliseconds(tmp_path):
    run = tmp_path / "run"
    (run / "round_001" / "frames").mkdir(parents=True)
    (run / "round_001" / "views" / "bottom" / "frames").mkdir(parents=True)
    (run / "state.json").write_text(
        json.dumps(
            {
                "id": "r",
                "task": "t",
                "status": "waiting_for_feedback",
                "phase": "x",
                "rounds": [{"number": 1, "status": "completed", "directory": "round_001"}],
            }
        )
    )
    (run / "config.json").write_text("{}")
    evaluation = {
        "video_comparison": {
            "pairs": [{"time_s": 8.0, "available": True, "comparison": "frames/comparison_001.png"}]
        },
        "additional_views": {
            "bottom": {
                "pairs": [
                    {
                        "time_s": 8.02,
                        "available": True,
                        "comparison": "views/bottom/frames/comparison_001.png",
                    }
                ]
            }
        },
        "physics": {},
        "limitations": [],
    }
    (run / "round_001" / "evaluation.json").write_text(json.dumps(evaluation))
    info = review.digest(run)
    rows = info["round"]["keyframes"]
    assert len(rows) == 1 and set(rows[0]["images"]) == {"main", "bottom"}
    assert rows[0]["images"]["bottom"].endswith("round_001/views/bottom/frames/comparison_001.png")


def test_lock_blocks_live_sessions_and_ignores_dead_ones(tmp_path):
    t = twin_module.Twin(tmp_path / "tasks" / "f" / "e")
    t.acquire_lock("build")
    t.acquire_lock("improve")  # the same process may re-enter
    t.lock_path.write_text(json.dumps({"pid": 4194303, "kind": "build", "started_at": "x"}))
    t.acquire_lock("improve")  # a dead pid is stale
    import os

    t.lock_path.write_text(json.dumps({"pid": os.getppid(), "kind": "build", "started_at": "x"}))
    with pytest.raises(RuntimeError, match="busy"):
        t.acquire_lock("improve")
    t.release_lock()
    assert not t.lock_path.exists()


def test_finish_records_outcomes_and_verifies_runs(synthetic_local, tmp_path):
    twin = twin_module.Twin(synthetic_local.parent)
    result = run_headless(synthetic_local)
    run = Path(result["run_directory"])
    good = SessionResult(
        session_id="abc", subtype="success", is_error=False, num_turns=5, total_cost_usd=1.5,
        structured_output={
            "status": "accepted", "task_folder": str(twin.folder), "config": "config.json",
            "run_directory": str(run), "builder": "synthetic", "template": None, "rounds": [],
            "summary": "ok", "phase_comparison": [], "open_issues": [], "evidence": [], "next_steps": [],
        }, result_text="done",
    )  # fmt: skip
    twin.save_session(
        {
            "kind": "build",
            "status": "running",
            "created_at": "2000-01-01T00:00:00+00:00",
            "runs": [],
        }
    )
    code = orchestrate.finish(twin, good, "build", started_at="2000-01-01T00:00:00+00:00")
    assert code == 0
    assert twin.report()["status"] == "accepted" and twin.report()["verification_problems"] == []
    assert twin.report()["config"].endswith(
        "config.json"
    ) and twin.report_markdown.read_text().startswith("done")
    assert twin.session()["latest_run"] == str(run) or twin.session()["latest_run"].endswith(
        run.name
    )
    assert twin.history()[-1]["cost_usd"] == 1.5

    # A resumed session reports the conversation total; its own share is the difference.
    stopped = SessionResult(
        session_id="abc",
        subtype="error_max_budget_usd",
        is_error=True,
        num_turns=3,
        total_cost_usd=2.5,
    )
    code = orchestrate.finish(
        twin, stopped, "improve", started_at="2000-01-01T00:00:00+00:00", instruction="x"
    )
    assert code == 2
    assert twin.session()["status"] == "stopped_budget"
    assert abs(twin.history()[-1]["cost_usd"] - 1.0) < 1e-9
    assert any(entry.endswith(run.name) for entry in twin.session()["runs"]), (
        "finished runs are discovered"
    )

    foreign = tmp_path / "elsewhere"
    foreign.mkdir()
    (foreign / "state.json").write_text(
        json.dumps({"status": "waiting_for_feedback", "rounds": []})
    )
    (foreign / "config.json").write_text("{}")
    problems = orchestrate.verify_report(
        {**good.structured_output, "run_directory": str(foreign)},
        twin,
        started_at="2000-01-01T00:00:00+00:00",
    )
    assert any("outside runs" in p for p in problems) and any(
        "no completed replay" in p for p in problems
    )
    stale = orchestrate.check_run(run, twin, started_at="2999-01-01T00:00:00+00:00")
    assert any("predates" in p for p in stale)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The shipped task folders are valid, compile, and match their builders."""

import json
import shutil
from pathlib import Path

import mujoco
import pytest
from builder_helpers import TASKS, TWIN

from digital_twin.builders import box_replay, mahjong, pencil_box, pencil_replay, ring_replay, rings
from digital_twin.config import load_config
from digital_twin.scene.model import build_scene, bundle_model
from digital_twin.storage import read_json

ULTRA_TASKS = [
    "rings/insert_green",
    "rings/push",
    "rings/take",
    "pencil_box/assemble_pen",
    "pencil_box/reinsert_pen",
    "pencil_box/reinsert_box",
]


@pytest.mark.parametrize("task", ULTRA_TASKS)
def test_task_scene_compiles_with_its_hardware_profile(task, tmp_path):
    config = load_config(TASKS / task / "config.json")
    assert config.execution_mode == "local_replay"
    assert Path(config.output_dir) == (TWIN / "runs").resolve()
    bundle_model(config.scene.model, tmp_path / "base")
    model = build_scene(
        tmp_path / "base",
        config,
        {p.name: p.initial for p in config.scene.parameters},
        tmp_path / "scene",
    )
    assert model.nu == len(config.replay.channels)
    assert (tmp_path / "scene/hardware.json").is_file()


def test_mahjong_station_settings_compile(tmp_path):
    config = load_config(TASKS / "mahjong/station/base_config.json")
    bundle_model(config.scene.model, tmp_path / "base")
    values = {p.name: p.initial for p in config.scene.parameters}
    model = build_scene(tmp_path / "base", config, values, tmp_path / "scene")
    assert model.nu == 14


def test_task_files_carry_no_local_paths():
    for path in TASKS.rglob("*.json"):
        parts = set(path.relative_to(TASKS).parts)
        if "work" in parts:
            continue  # gitignored scratch files of agent sessions (tasks/**/build/work/)
        text = path.read_text()
        for marker in ("/mnt/", "/home/", "/lustre", "twin_runs", "agent_logs"):
            assert marker not in text, f"{path.relative_to(TWIN)} contains {marker}"


def recording(task):
    """The recording a shipped task replays; skipped when it is not downloaded."""
    folder = Path(load_config(TASKS / task / "config.json").replay.path)
    if not folder.is_dir():
        pytest.skip(f"Recording {folder.name} of {task} is not in data/recordings")
    return folder


def same_model(a, b):
    ma, mb = mujoco.MjModel.from_xml_path(str(a)), mujoco.MjModel.from_xml_path(str(b))
    for name in (
        "body_pos",
        "body_quat",
        "body_mass",
        "geom_size",
        "geom_friction",
        "mesh_vert",
        "actuator_gainprm",
        "cam_pos",
    ):
        assert (getattr(ma, name) == getattr(mb, name)).all(), name


BUILDS = {
    "rings/insert_green": lambda out: rings.prepare(
        recording("rings/insert_green"), TASKS / "rings/insert_green/calibration", out,
        read_json(TASKS / "rings/insert_green/reconstruction.json"),
    ),
    "rings/push": lambda out: ring_replay.prepare(
        recording("rings/push"), TASKS / "rings/insert_green", out, read_json(TASKS / "rings/push/layout.json")
    ),
    "rings/take": lambda out: ring_replay.prepare(
        recording("rings/take"), TASKS / "rings/insert_green", out, read_json(TASKS / "rings/take/layout.json")
    ),
    "pencil_box/assemble_pen": lambda out: pencil_box.prepare(
        recording("pencil_box/assemble_pen"), TASKS / "rings/take", out, read_json(TASKS / "pencil_box/assemble_pen/layout.json")
    ),
    "pencil_box/reinsert_pen": lambda out: pencil_replay.prepare(
        recording("pencil_box/reinsert_pen"), TASKS / "pencil_box/assemble_pen", out, read_json(TASKS / "pencil_box/reinsert_pen/layout.json")
    ),
    "pencil_box/reinsert_box": lambda out: box_replay.prepare(
        recording("pencil_box/reinsert_box"), TASKS / "pencil_box/reinsert_pen", out, read_json(TASKS / "pencil_box/reinsert_box/layout.json")
    ),
}  # fmt: skip


@pytest.mark.parametrize("task", sorted(BUILDS))
def test_builder_reproduces_shipped_task(task, tmp_path):
    """Needs the source recordings in data/recordings (see data/README.md)."""
    output = tmp_path / Path(task).name
    if task == "rings/insert_green":
        shutil.copytree(TASKS / task / "calibration", output / "calibration")
    BUILDS[task](output)
    assert (output / "station.xml").read_text() == (TASKS / task / "station.xml").read_text()
    shipped, rebuilt = read_json(TASKS / task / "config.json"), read_json(output / "config.json")
    for config in (shipped, rebuilt):
        config["output_dir"] = config["replay"]["path"] = None
        config["video"]["path"] = None
        for view in config["views"].values():
            view["video"]["path"] = None
    assert json.dumps(shipped, sort_keys=True) == json.dumps(rebuilt, sort_keys=True)


@pytest.mark.parametrize("task", ["draw", "discard"])
def test_mahjong_builder_matches_shipped_configs(task, tmp_path):
    source = recording(f"mahjong/{task}")
    output = mahjong.prepare(task, source, tmp_path / task)
    for name in ("config.json", "build_config.json", "contact_and_command_revision.json"):
        shipped, rebuilt = read_json(TASKS / "mahjong" / task / name), read_json(output / name)
        if name != "contact_and_command_revision.json":
            for config in (shipped, rebuilt):
                for key in ("output_dir",):
                    config[key] = None
                config["replay"]["path"] = config["scene"]["model"] = config["video"]["path"] = None
                config["views"]["top"]["video"]["path"] = None
                for obj in config["scene"]["objects"]:
                    obj["visual_mesh"] = (
                        Path(obj["visual_mesh"]).name if obj["visual_mesh"] else None
                    )
                    obj["visual_texture"] = (
                        Path(obj["visual_texture"]).name if obj["visual_texture"] else None
                    )
        assert json.dumps(shipped, sort_keys=True) == json.dumps(rebuilt, sort_keys=True), name
    built = TASKS / "mahjong" / task / "scene/model.xml"
    if built.is_file():
        same_model(output / "scene/model.xml", built)

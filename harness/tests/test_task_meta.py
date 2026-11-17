# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task meta files: creation, the learned-skill registry and per-session counts."""

import json

import pytest

from failrecover.task_meta import TaskMeta, valid_task_name

SKILL = "Stack the fallen tiles back onto the wall."


def test_task_names():
    assert valid_task_name("mahjong_draw")
    assert valid_task_name("rings-2")
    assert not valid_task_name("")
    assert not valid_task_name("../bad")
    assert not valid_task_name("_leading")
    with pytest.raises(AssertionError):
        TaskMeta("/tmp", "../bad")


def test_create_and_reload(tmp_path):
    meta = TaskMeta(tmp_path, "task")
    assert not meta.exists
    meta.create("Draw a tile.", "", "lays it flat first")
    again = TaskMeta(tmp_path, "task")
    assert again.exists
    assert again.data["task"] == "Draw a tile."
    assert again.data["policy_behavior_notes"] == "lays it flat first"
    assert again.data["learned_recover_skills"] == [] and again.data["sessions"] == []


def test_requirement_is_written_once(tmp_path):
    meta = TaskMeta(tmp_path, "task")
    meta.create("Draw a tile.")
    meta.set_requirement_once("first")
    meta.set_requirement_once("second")
    assert TaskMeta(tmp_path, "task").data["completion_requirement"] == "first"


def test_episode_counts_and_collected_skills(tmp_path):
    meta = TaskMeta(tmp_path, "task")
    meta.create("Draw a tile.")
    meta.record_episode("s1", "success")
    meta.record_episode("s1", "recover", recover_skill=SKILL)
    meta.record_episode("s1", "recover", recover_skill=SKILL)
    meta.record_episode("s2", "expand")
    data = json.loads((tmp_path / "task.json").read_text())
    s1, s2 = data["sessions"]
    assert (s1["total_traj"], s1["success_traj"], s1["recover_traj"]) == (3, 1, 2)
    assert s1["recover_skills"] == [{"instruction": SKILL, "count": 2}]
    assert (s2["session_path"], s2["expand_traj"]) == ("s2", 1)


def test_skill_menu_puts_learned_skills_first_and_dedupes(tmp_path):
    meta = TaskMeta(tmp_path, "task")
    meta.create("Draw a tile.")
    meta.data["learned_recover_skills"] = ["Learned one.", SKILL]
    meta.record_episode("s1", "recover", recover_skill="Collected one.")
    meta.record_episode("s2", "recover", recover_skill=SKILL)
    assert meta.all_recover_skills() == ["Learned one.", SKILL, "Collected one."]
    assert meta.is_learned("  Learned one. ")
    assert not meta.is_learned("Collected one.")


def test_policy_recoveries_are_counted_per_session(tmp_path):
    meta = TaskMeta(tmp_path, "task")
    meta.create("Draw a tile.")
    meta.record_policy_recovery("s1")
    meta.record_policy_recovery("s1")
    assert TaskMeta(tmp_path, "task").data["sessions"][0]["policy_recovered"] == 2

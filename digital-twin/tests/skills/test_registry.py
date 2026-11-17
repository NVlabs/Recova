# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Skill registry, suite definitions and recovery accounting (no physics)."""

import pytest

from digital_twin.skills import SKILLS, find_skill, pencil_box, rings, scene_model
from digital_twin.skills.evaluate import SUITES, summarize
from digital_twin.skills.render import clip_window, recovery_segments


def test_registry_lists_the_24_paper_skills_and_one_extra():
    assert len(SKILLS) == 25
    assert sum(s.paper_name is not None for s in SKILLS) == 24
    assert [s.code for s in SKILLS if s.paper_name is None] == ["relay_pen"]
    for family in ("pencil_box", "rings", "mahjong_draw", "mahjong_discard"):
        assert sum(s.family == family and s.paper_name is not None for s in SKILLS) == 6
    assert len({(s.family, s.code) for s in SKILLS}) == 25
    for skill in SKILLS:
        assert callable(skill.entry) and skill.entry.__name__.startswith("recover_")
    assert find_skill("recenter_ring").paper_name == "Realign a ring on the peg rim"
    assert (
        find_skill("lower_regrasp", "mahjong_discard").entry
        is find_skill("lower_wall_regrasp", "mahjong_draw").entry
    )


def test_every_suite_scene_exists_and_job_lists_match_the_frozen_evaluations():
    counts = {name: len(suite.jobs()) for name, suite in SUITES.items()}
    assert counts == {
        "pencil_box_task": 25,
        "pencil_box_recoveries": 18,
        "pencil_box_more_recoveries": 12,
        "rings_task": 17,
        "rings_recoveries": 12,
        "mahjong_draw": 21,
        "mahjong_discard": 21,
    }
    for suite in SUITES.values():
        assert scene_model(suite.scene).is_file()
    rings_task = SUITES["rings_task"]
    assert ("nominal", 0) in rings_task.jobs()
    assert ("cached_peg", 203) in rings_task.jobs()
    fresh = rings_task.jobs(count=2, seed_offset=1000, modes=["cached_peg"])
    assert fresh == [("cached_peg", 1200), ("cached_peg", 1201)]


@pytest.mark.parametrize(
    "start_event,skill",
    [
        ("recovery_funnel_rim", "funnel_rim"),
        ("recovery_reacquire_pickup", "reacquire_pickup"),
        ("recovery_clear_sleeve", "clear_sleeve"),
        ("recovery_recenter_ring", "recenter_ring"),
        ("recovery_level_released_ring", "level_released_ring"),
    ],
)
def test_aborted_recovery_is_a_failed_attempt_with_a_video_clip(start_event, skill):
    events = [{"event": start_event, "time_s": 30}, {"event": "execution_error", "time_s": 32}]
    attempts = pencil_box.recovery_attempts(events) + rings.recovery_attempts(events)
    assert attempts == [{"skill": skill, "success": False, "aborted": True}]
    (segment,) = recovery_segments({"events": events, "duration_s": 32})
    assert segment["skill"] == skill and not segment["success"] and segment["aborted"]
    assert clip_window(segment, 0.0, 32) == (26, 32)


def test_mahjong_recovery_segments_pair_start_and_end_events():
    events = [
        {"event": "recovery_start", "time_s": 10.0, "skill": "slide_end_to_contact"},
        {"event": "end_slide_servo", "time_s": 12.0},
        {"event": "recovery_end", "time_s": 15.0, "skill": "slide_end_to_contact", "success": True},
    ]
    (segment,) = recovery_segments({"events": events, "duration_s": 40.0})
    assert segment == {
        "skill": "slide_end_to_contact",
        "success": True,
        "aborted": False,
        "start_s": 10.0,
        "end_s": 15.0,
    }
    assert clip_window(segment, 0.0, 40.0) == (6.0, 16.0)


def test_summary_counts_first_attempt_and_recovered_episodes():
    rows = [
        {"mode": "cached", "success": True, "failures": [], "recoveries": []},
        {
            "mode": "cached",
            "success": True,
            "failures": ["miss"],
            "recoveries": [{"skill": "a", "success": True}],
        },
        {
            "mode": "cached",
            "success": False,
            "failures": ["miss"],
            "recoveries": [{"skill": "a", "success": False}],
        },
    ]
    summary = summarize(rows)
    assert summary["groups"]["cached"] == {
        "episodes": 3,
        "successes": 2,
        "first_attempt_successes": 1,
        "episodes_with_failures": 2,
        "recovered_episodes": 1,
    }
    assert summary["recovery_skills"] == {"a": {"attempts": 2, "successes": 1}}

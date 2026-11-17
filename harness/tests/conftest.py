# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures: a synthetic recorded session with a gated session bag."""

import json
import time

import numpy as np
import pytest

from failrecover.bag import SessionBag
from failrecover.monitor import CAMS, to_jpeg
from failrecover.task_meta import LABELS, TaskMeta

TASK = "mahjong_test"
INSTRUCTION = "Draw one tile from the tile wall."
RECOVERY = "Stack the fallen tiles back onto the wall."


@pytest.fixture(scope="session")
def recorded_session(tmp_path_factory):
    """A session directory with one saved episode per bucket and a bag holding
    three active spans separated by idle gaps (a hold inside the second)."""
    root = tmp_path_factory.mktemp("failrecover")
    session_dir = root / "2000-01-01-00-00-00"
    for label in LABELS:
        episode = session_dir / label / f"episode_{label}"
        episode.mkdir(parents=True)
        (episode / "metadata.json").write_text(
            json.dumps(
                {"task_name": INSTRUCTION, "failrecover": {"task_name": TASK, "label": label}}
            )
        )
    meta_dir = root / "tasks"
    TaskMeta(meta_dir, TASK).create(INSTRUCTION, "one more tile stands in the hand row")

    state = {"active": False, "held": False, "tick": 0}

    def frames():
        state["tick"] += 1
        return {
            cam: np.full((48, 64, 3), (state["tick"] * 9 + 50 * i) % 255, np.uint8)
            for i, cam in enumerate(CAMS)
        }

    bag = SessionBag(session_dir / "bag", video_width=160, video_fps=5.0, segment_secs=1.0)
    bag.start_video(frames, active=lambda: state["active"], held=lambda: state["held"])
    jpg = to_jpeg(np.zeros((24, 32, 3), np.uint8))
    for gen in (1, 2, 3):
        bag.event(
            "round_start",
            gen=gen,
            task=TASK,
            kind="policy",
            instruction=INSTRUCTION,
            requirement="one more tile stands in the hand row",
            learned_skills=[RECOVERY],
            collected_skills=[{"instruction": RECOVERY, "count": gen - 1}],
            counts={"success": gen - 1, "recover": 0, "expand": 0, "policy_recovered": 0},
        )
        state["active"] = True
        bag.event("actor", actor="policy", mode="rollout", gen=gen)
        time.sleep(0.8)
        if gen == 2:
            state["held"] = True
            time.sleep(0.6)
            state["held"] = False
        bag.vlm_record(
            {
                "check": "completion",
                "gen": gen,
                "step": 60,
                "latency_s": 0.1,
                "complete": True,
                "reason": "tile placed",
                "layout": "composite",
                "record": {
                    "prompt": "scripted prompt",
                    "response": '{"complete": true}',
                    "images": [("initial_tile", jpg), ("current_tile", jpg)],
                },
            }
        )
        bag.dialog("save-success", f"task completed by the policy — saved round {gen}")
        bag.event(
            "round_end",
            gen=gen,
            outcome="success",
            task=TASK,
            steps=60,
            saved=f"/episodes/{gen}",
            saved_ok=True,
        )
        state["active"] = False
        bag.event("actor", actor="none", mode="idle", gen=gen)
        time.sleep(0.5)
    bag.close()
    return {
        "root": root,
        "session_dir": session_dir,
        "meta_dir": meta_dir,
        "bag_dir": session_dir / "bag",
    }

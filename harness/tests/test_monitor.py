# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""VLM monitor requests: golden prompts, image layouts and request bodies (pure)."""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from failrecover import monitor

GOLDEN = Path(__file__).parent / "golden"
GOLDEN_LABELS = json.loads((GOLDEN / "labels.json").read_text())
BASE_RGB = {
    "top": (200, 40, 40),
    "bottom": (40, 200, 40),
    "left": (40, 40, 200),
    "right": (200, 200, 40),
}
TAGS = ["initial", "t-4.3s", "t-3.3s", "t-2.3s", "t-1.3s", "t-0.3s", "t-0.0s"]


def golden(name: str) -> str:
    return (GOLDEN / f"{name}.txt").read_text()


def sentinel_frames(scale):
    """Small frames whose colour identifies the camera (and the moment)."""
    return {
        cam: np.full((48, 64, 3), 0, np.uint8) + np.array([int(c * scale) for c in rgb], np.uint8)
        for cam, rgb in BASE_RGB.items()
    }


def decode(jpg: bytes) -> np.ndarray:
    return cv2.cvtColor(
        cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB
    )


INITIAL = sentinel_frames(1.0)
SNAPS = [sentinel_frames(0.35 + 0.1 * i) for i in range(6)]
INSTRUCTION = "Draw a tile from the wall."
REQUIREMENT = "One more tile stands at the end of the hand row."
NOTES = "The policy lays the tile flat before standing it up."
HISTORY = list(zip([170, 200, 230, 260, 290, 300], SNAPS, strict=True))
JOBS = {
    "completion": (
        "completion",
        {
            "instruction": INSTRUCTION,
            "requirement": REQUIREMENT,
            "initial": INITIAL,
            "current": SNAPS[5],
        },
    ),
    "intervention": (
        "intervention",
        {
            "instruction": INSTRUCTION,
            "requirement": REQUIREMENT,
            "initial": INITIAL,
            "history": HISTORY,
            "notes": NOTES,
            "skills": [
                "Place the drawn tile back onto the tile wall.",
                "Stand the fallen hand tile upright.",
            ],
            "verdicts": [
                {"ago": 13.33, "intervene": False, "reason": "gripper approaching the wall"},
                {"ago": 6.67, "intervene": False, "reason": "still hovering over the same tile"},
            ],
        },
    ),
    "intervention_bare": (
        "intervention",
        {
            "instruction": INSTRUCTION,
            "requirement": REQUIREMENT,
            "initial": INITIAL,
            "history": HISTORY,
            "notes": "",
            "skills": [],
        },
    ),
    "requirement": (
        "requirement",
        {"instruction": INSTRUCTION, "initial": INITIAL, "notes": NOTES},
    ),
    "restoration": (
        "restoration",
        {
            "recovery": "Place the drawn tile back onto the tile wall.",
            "initial": INITIAL,
            "current": SNAPS[5],
        },
    ),
}
N_IMAGES = {
    "completion": 8,
    "intervention": 28,
    "intervention_bare": 28,
    "requirement": 4,
    "restoration": 8,
}


@pytest.mark.parametrize("name", sorted(JOBS))
def test_interleaved_request_is_byte_identical_to_golden(name):
    check, job = JOBS[name]
    req = monitor.build_request(check, job, "interleaved")
    assert req["prompt"] == golden(name)
    blocks = req["content"]
    assert blocks[0] == {"type": "text", "text": req["prompt"]}
    assert len(blocks) == 1 + N_IMAGES[name]
    assert all(b["type"] == "image_url" for b in blocks[1:])
    assert [label for label, _ in req["images"]] == GOLDEN_LABELS[name]
    assert "[image " not in req["prompt"]


def test_probe_frame_is_the_downsized_jpeg():
    req = monitor.build_request("intervention", JOBS["intervention"][1], "interleaved")
    assert req["images"][4] == ("t-4.3s_top", monitor.to_jpeg(monitor.downsize(SNAPS[0]["top"])))


def test_interleaved_labeled_layout():
    job = JOBS["intervention"][1]
    req = monitor.build_request("intervention", job, "interleaved-labeled")
    kinds = [b["type"] for b in req["content"]]
    assert kinds == ["text"] + (["text"] + ["image_url"] * 4) * 7
    captions = [b["text"] for b in req["content"][1:] if b["type"] == "text"]
    assert len(captions) == 7
    assert "4.3 s ago" in captions[1] and "0.3 s ago" in captions[5]
    assert captions[6].startswith("Current scene, now")
    assert [label for label, _ in req["images"]] == GOLDEN_LABELS["intervention"]
    assert all(
        f"[image {i:02d}_{label}.jpg]" in req["prompt"]
        for i, (label, _) in enumerate(req["images"])
    )
    pair = monitor.build_request("completion", JOBS["completion"][1], "interleaved-labeled")
    assert [b["type"] for b in pair["content"]] == ["text"] + (["text"] + ["image_url"] * 4) * 2


def test_camera_major_layout():
    req = monitor.build_request("intervention", JOBS["intervention"][1], "camera-major")
    assert [b["type"] for b in req["content"]] == ["text"] + (["text"] + ["image_url"] * 7) * 4
    assert [label for label, _ in req["images"]] == [
        f"{cam}_{tag}" for cam in ("top", "bottom", "left", "right") for tag in TAGS
    ]
    strip = decode(req["images"][0][1])
    center = strip[strip.shape[0] // 2, strip.shape[1] // 2].astype(int)
    assert all(abs(int(center[i]) - v) <= 12 for i, v in enumerate(BASE_RGB["top"]))
    pair = monitor.build_request("completion", JOBS["completion"][1], "camera-major")
    assert [b["type"] for b in pair["content"]] == ["text"] + (["text"] + ["image_url"] * 2) * 4


def test_composite_layout():
    req = monitor.build_request("intervention", JOBS["intervention"][1], "composite")
    assert [b["type"] for b in req["content"]] == ["text"] + ["image_url"] * 7
    assert [label for label, _ in req["images"]] == [f"{t}_tile" for t in TAGS]
    head = req["content"][0]["text"]
    assert "Image [1]:" in head and "- image [7]: now" in head
    tile = decode(req["images"][0][1])
    qh, qw = (tile.shape[0] - 2) // 2, (tile.shape[1] - 2) // 2
    centers = {
        "top": (qh // 2, qw // 2),
        "bottom": (qh // 2, qw + 2 + qw // 2),
        "left": (qh + 2 + qh // 2, qw // 2),
        "right": (qh + 2 + qh // 2, qw + 2 + qw // 2),
    }
    for cam, (y, x) in centers.items():
        dom = int(np.argmax(BASE_RGB[cam]))
        assert abs(int(tile[y, x, dom]) - BASE_RGB[cam][dom]) <= 12, cam
    pair = monitor.build_request("completion", JOBS["completion"][1], "composite")
    assert [label for label, _ in pair["images"]] == ["initial_tile", "current_tile"]


def test_composite_tiles_are_downsized_after_tiling():
    frames = {c: np.zeros((252, 448, 3), np.uint8) for c in monitor.CAMS}
    job = {
        "instruction": "x",
        "requirement": "y",
        "initial": frames,
        "history": [(20 * k, frames) for k in range(4)],
        "notes": "",
        "skills": [],
    }
    default = monitor.build_request("intervention", job, layout="composite")
    assert all(decode(jpg).shape[1] == 448 for _, jpg in default["images"])
    wide = monitor.build_request("intervention", job, layout="composite", composite_width=640)
    assert all(decode(jpg).shape[1] == 640 for _, jpg in wide["images"])


def test_requirement_check_is_always_interleaved():
    job = JOBS["requirement"][1]
    interleaved = monitor.build_request("requirement", job, "interleaved")
    composite = monitor.build_request("requirement", job, "composite")
    assert composite["prompt"] == interleaved["prompt"] == golden("requirement")
    assert composite["content"] == interleaved["content"]
    assert [label for label, _ in composite["images"]] == GOLDEN_LABELS["requirement"]


def test_restoration_wording_survives_every_layout():
    job = JOBS["restoration"][1]
    for layout in monitor.LAYOUTS:
        assert (
            "BEFORE the task started" in monitor.build_request("restoration", job, layout)["prompt"]
        )


def test_unknown_layout_is_rejected():
    with pytest.raises(ValueError):
        monitor.build_request("completion", JOBS["completion"][1], "bogus")
    with pytest.raises(ValueError):
        monitor.VLMMonitor("k", layout="bogus")


def test_request_body_dialects():
    content = [{"type": "text", "text": "hi"}]
    gemini = monitor.VLMMonitor("k")._build_body(content, 1024, effort="low")
    assert gemini["max_tokens"] == 1024 and gemini["temperature"] == 0.0
    assert "max_completion_tokens" not in gemini and gemini["reasoning_effort"] == "low"
    gpt = monitor.VLMMonitor("k", model="openai/gpt-6-astra")._build_body(content, 512)
    assert gpt["max_completion_tokens"] == 512
    assert "max_tokens" not in gpt and "temperature" not in gpt
    assert gpt["model"] == "openai/gpt-6-astra"
    assert [m["role"] for m in gpt["messages"]] == ["system", "user"]
    assert gpt["messages"][1]["content"] is content
    assert monitor._is_openai_model("openai/openai/gpt-6-astra")
    assert monitor._is_openai_model("gpt-5")
    assert not monitor._is_openai_model("gemini-3.8-flash")


def test_api_key_comes_from_the_named_variable(monkeypatch):
    monkeypatch.setenv("FAILRECOVER_TEST_KEY", "secret")
    assert monitor.load_api_key("FAILRECOVER_TEST_KEY") == "secret"
    monkeypatch.delenv("FAILRECOVER_TEST_KEY")
    assert monitor.load_api_key("FAILRECOVER_TEST_KEY") is None


def test_worker_result_is_drainable_once_idle():
    worker = monitor._Worker("t", lambda job: {"x": 1})
    worker.submit({"gen": 1, "step": 0, "_record": None})
    t0 = time.time()
    while worker.busy and time.time() - t0 < 5:
        time.sleep(0.002)
    assert len(worker.drain()) == 1

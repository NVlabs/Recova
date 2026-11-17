# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session bag: event log, VLM records and gated, segmented camera video."""

import json
import time

import cv2
import numpy as np

from failrecover.bag import SessionBag


def count_frames(path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def read_events(bag_dir):
    lines = (bag_dir / "events.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_event_log_and_vlm_records(recorded_session):
    events = read_events(recorded_session["bag_dir"])
    types = [e["type"] for e in events]
    assert types[0] == "bag_start" and types[-1] == "bag_end"
    assert {"dialog", "vlm", "round_start", "round_end", "actor", "hold_span"} <= set(types)
    vlm = [e for e in events if e["type"] == "vlm"]
    assert len(vlm) == 3 and all(e["layout"] == "composite" for e in vlm)
    files = vlm[0]["files"]
    rec_dir = recorded_session["bag_dir"] / files["dir"]
    assert (rec_dir / "prompt.txt").read_text() == "scripted prompt"
    assert (rec_dir / "response.txt").read_text() == '{"complete": true}'
    assert files["images"] == ["00_initial_tile.jpg", "01_current_tile.jpg"]
    assert (rec_dir / files["images"][0]).read_bytes()[:2] == b"\xff\xd8"


def test_hold_spans_are_marked(recorded_session):
    holds = [
        e["phase"] for e in read_events(recorded_session["bag_dir"]) if e["type"] == "hold_span"
    ]
    assert holds == ["start", "end"]


def test_video_is_gated_to_active_spans(recorded_session):
    bag_dir = recorded_session["bag_dir"]
    spans = (bag_dir / "video" / "spans.jsonl").read_text().splitlines()
    assert len(spans) == 3
    meta = json.loads((bag_dir / "video" / "meta.json").read_text())
    assert meta["gated"] is True and meta["segment_frames"] == 5
    segments = sorted((bag_dir / "video").glob("top_*.mp4"))
    assert len(segments) >= 2  # rotated into 1 s segments
    events = read_events(bag_dir)
    wall = events[-1]["t"] - events[0]["t"]
    video_secs = sum(count_frames(p) for p in segments) / meta["fps"]
    assert 0 < video_secs < wall  # idle time between rounds is not recorded


def test_native_resolution_by_default(tmp_path):
    bag = SessionBag(tmp_path / "bag", video_width=0, video_fps=5.0, segment_secs=1.0)
    bag.start_video(lambda: {"top": np.zeros((84, 132, 3), np.uint8)})
    time.sleep(1.5)
    bag.close()
    segments = sorted((tmp_path / "bag" / "video").glob("top_*.mp4"))
    assert segments
    cap = cv2.VideoCapture(str(segments[0]))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape[:2] == (84, 132)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session bag: everything needed to re-watch and audit a collection session.

Layout of <session_dir>/bag/:

    events.jsonl            one JSON object per line, each with a unix "t":
                            dialog entries, VLM records, round and actor
                            markers, hold spans
    vlm/<ms>_<check>/       per query: prompt.txt, response.txt and the exact
                            downsized JPEGs that were sent
    video/<cam>_<seg>.mp4   recording of all four cameras, rotated into a new
                            segment every segment_secs so finished segments
                            are valid files while the harness runs (a killed
                            process loses at most the current segment)
    video/meta.json         {"start_t", "fps", "width", "segment_frames", "gated"}
    video/spans.jsonl       one anchor per active span: {"wall_t", "video_f"}

Video is recorded only while a round is active (see start_video). Within an
active span, frame index = elapsed wall time * fps, with gaps filled by
repeating the latest frame, so the replay viewer can place every event on the
video timeline with plain arithmetic. Frames come from the camera reader
threads, not the control loop.

Replay a bag with `python -m failrecover.replay.viewer --bag <dir>`.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from pathlib import Path

import cv2

logger = logging.getLogger("failrecover.bag")


class SessionBag:
    """Writes the event log, VLM records and gated camera video of one session."""

    def __init__(
        self,
        bag_dir: Path,
        video_width: int | None = 0,
        video_fps: float = 5.0,
        segment_secs: float = 60.0,
    ):
        """video_width 0 or None records at the cameras' native resolution; a
        positive width downsizes each frame to it (aspect preserved)."""
        self.dir = Path(bag_dir)
        (self.dir / "vlm").mkdir(parents=True, exist_ok=True)
        (self.dir / "video").mkdir(parents=True, exist_ok=True)
        self.video_width = int(video_width or 0)
        self.video_fps = video_fps
        self.segment_secs = segment_secs
        self._events = open(self.dir / "events.jsonl", "a", buffering=1)
        self._elock = threading.Lock()
        self._running = True
        self._video_thread = None
        self.event("bag_start", fps=video_fps, width=self.video_width or None)

    # ----- events -------------------------------------------------------------

    def event(self, type: str, **fields):
        line = json.dumps({"t": time.time(), "type": type, **fields})
        with self._elock:
            if not self._events.closed:  # a wedged thread may outlive close()
                self._events.write(line + "\n")

    def dialog(self, kind: str, text: str):
        self.event("dialog", kind=kind, text=text)

    def vlm_record(self, result: dict):
        """Persist one monitor result: the verdict fields go to events.jsonl,
        the exact prompt, images and response to vlm/<ms>_<check>/."""
        keys = (
            "check",
            "gen",
            "step",
            "latency_s",
            "t_done",
            "complete",
            "intervene",
            "scene_intact",
            "restored",
            "requirement",
            "reason",
            "recovery",
            "layout",
            "error",
        )
        entry = {k: result.get(k) for k in keys if k in result}
        record = result.get("record")
        if record:
            rec_dir = self.dir / "vlm" / f"{int(time.time() * 1000)}_{result['check']}"
            rec_dir.mkdir(parents=True, exist_ok=True)
            (rec_dir / "prompt.txt").write_text(record.get("prompt") or "")
            (rec_dir / "response.txt").write_text(
                record.get("response") or result.get("error") or ""
            )
            names = []
            for i, (label, jpg) in enumerate(record.get("images") or []):
                name = f"{i:02d}_{label}.jpg"
                (rec_dir / name).write_bytes(jpg)
                names.append(name)
            entry["files"] = {"dir": str(rec_dir.relative_to(self.dir)), "images": names}
        self.event("vlm", **entry)

    # ----- gated video --------------------------------------------------------

    def start_video(self, frame_source, active=None, held=None):
        """Record camera video on the bag's own thread.

        frame_source() -> {cam: HxWx3 uint8 RGB}, polled about fps times a
        second. active() gates recording: while it is False nothing is
        written, and each False -> True transition appends an anchor to
        video/spans.jsonl (video frame index <-> wall time). held() marks
        robot-frozen waits (VLM holds, the intervene menu, manual scene
        adjustment): those frames are recorded, and their start and end are
        logged as hold_span events so the replay viewer can skip them.
        """
        self._frame_source = frame_source
        self._active = active or (lambda: True)
        self._held = held or (lambda: False)
        self._video_thread = threading.Thread(target=self._video_loop, daemon=True)
        self._video_thread.start()

    def _video_loop(self):
        start = time.time()
        seg_frames = max(1, int(self.segment_secs * self.video_fps))
        (self.dir / "video" / "meta.json").write_text(
            json.dumps(
                {
                    "start_t": start,
                    "fps": self.video_fps,
                    "width": self.video_width or None,
                    "segment_frames": seg_frames,
                    "gated": True,
                }
            )
        )
        spans = open(self.dir / "video" / "spans.jsonl", "a", buffering=1)
        writers, written, latest = {}, {}, {}
        period = 1.0 / self.video_fps
        # Wall-time alignment holds within a span; frames advance only while
        # active, so the videos contain no idle footage.
        span_t = None  # wall time this span started
        span_base = 0  # global frame index at span start
        global_target = 0
        held_prev = False
        while self._running:
            # Hold markers are sampled before the active gate, so a hold that
            # ends into an inactive state (stop -> idle) still gets its "end".
            held_now = bool(self._held())
            if held_now != held_prev:
                self.event("hold_span", phase="start" if held_now else "end")
                held_prev = held_now
            if not self._active():
                if span_t is not None:
                    span_t = None  # span closed; frames freeze here
                time.sleep(period)
                continue
            if span_t is None:
                span_t = time.time()
                span_base = global_target
                spans.write(json.dumps({"wall_t": span_t, "video_f": span_base}) + "\n")
            try:
                frames = self._frame_source()
            except Exception as e:
                logger.warning("bag video grab failed: %s", e)
                frames = {}
            global_target = span_base + int((time.time() - span_t) * self.video_fps) + 1
            target = global_target
            for cam, rgb in frames.items():
                if self.video_width and rgb.shape[1] > self.video_width:
                    h = round(rgb.shape[0] * self.video_width / rgb.shape[1])
                    rgb = cv2.resize(rgb, (self.video_width, h), interpolation=cv2.INTER_AREA)
                latest[cam] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                written.setdefault(cam, 0)
            # Pad every stream up to the wall-clock frame index so all videos
            # stay aligned across hiccups or late cameras. Releasing a writer
            # finalizes its mp4, so every completed segment is playable while
            # the harness is still running.
            for cam in written:
                while written[cam] < target:
                    seg, local = divmod(written[cam], seg_frames)
                    if local == 0:
                        if cam in writers:
                            writers[cam].release()
                        h, w = latest[cam].shape[:2]
                        writers[cam] = cv2.VideoWriter(
                            str(self.dir / "video" / f"{cam}_{seg:03d}.mp4"),
                            cv2.VideoWriter_fourcc(*"mp4v"),
                            self.video_fps,
                            (w, h),
                        )
                    writers[cam].write(latest[cam])
                    written[cam] += 1
            time.sleep(max(0.0, (span_t + (target - span_base) * period) - time.time()))
        for writer in writers.values():
            writer.release()
        spans.close()

    def close(self):
        self.event("bag_end")
        self._running = False
        if self._video_thread is not None:
            self._video_thread.join(timeout=3.0)
        with self._elock:
            self._events.close()

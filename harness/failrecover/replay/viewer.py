# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay a session bag in the browser, as if watching the session live.

The four camera streams and the dialog advance in sync on a scrubbable
timeline. VLM cards expand to show the exact images, prompt and raw response
of that query (from bag/vlm/). Hold spans (robot frozen on a VLM query or the
operator) are skipped by default.

Frames are decoded server-side from the bag's mp4 segments and sent as JPEGs,
so browser codec support does not matter.

    python -m failrecover.replay.viewer --bag <session_dir>/bag [--port 8895]

then open http://localhost:8895.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

CAM_ORDER = ("top", "bottom", "left", "right")
PLAYER_HTML = Path(__file__).with_name("player.html").read_text()
DEFAULT_META_DIR = Path(__file__).resolve().parents[2] / "tasks"


class BagReader:
    """Reads a bag whose videos are split into per-segment files
    (<cam>_<seg>.mp4). A truncated tail segment from a killed harness reads as
    0 frames and is skipped; single-file bags (<cam>.mp4) are one segment."""

    def __init__(self, bag_dir: Path):
        self.dir = Path(bag_dir)
        meta = json.loads((self.dir / "video" / "meta.json").read_text())
        self.start_t = meta["start_t"]
        self.fps = meta["fps"]
        self.seg_frames = meta.get("segment_frames") or 10**9
        # Gated bags record video only during active spans; the spans.jsonl
        # anchors (wall_t -> video frame) map event wall times onto the
        # compressed video timeline. Ungated bags use the identity mapping.
        self.spans = []
        spans_path = self.dir / "video" / "spans.jsonl"
        if spans_path.is_file():
            for line in spans_path.read_text().splitlines():
                try:
                    span = json.loads(line)
                    self.spans.append((span["wall_t"], span["video_f"]))
                except (json.JSONDecodeError, KeyError):
                    continue
        self._lock = threading.Lock()
        self._segments = {}  # cam -> {segment index -> path}
        for p in (self.dir / "video").glob("*.mp4"):
            cam, _, seg = p.stem.rpartition("_")
            if cam and seg.isdigit():
                self._segments.setdefault(cam, {})[int(seg)] = p
            else:
                self._segments.setdefault(p.stem, {})[0] = p
        self.cams = sorted(
            self._segments, key=lambda c: CAM_ORDER.index(c) if c in CAM_ORDER else 9
        )
        self._caps = {}  # cam -> [segment index, VideoCapture, next local index]
        self.duration = 0.0
        for segs in self._segments.values():
            # Positional, not summed: segment k always starts at k*seg_frames,
            # so a corrupt middle segment does not shift later footage.
            last = max(segs)
            cap = cv2.VideoCapture(str(segs[last]))
            tail_frames = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            cap.release()
            frames = last * self.seg_frames + tail_frames if last > 0 else tail_frames
            self.duration = max(self.duration, frames / self.fps)
        self.events = []
        for line in (self.dir / "events.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            try:  # a killed harness can leave a torn final line
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if self.spans:
                # Events in idle gaps (or after the last active span) land on
                # the nearest recorded moment, never stretching the timeline.
                ev["rel_t"] = min(self._wall_to_video(ev["t"]), round(self.duration, 3))
            else:  # ungated bags: identity mapping, may extend the duration
                ev["rel_t"] = round(ev["t"] - self.start_t, 3)
            self.events.append(ev)
        if self.events and not self.spans:
            self.duration = max(self.duration, self.events[-1]["rel_t"])
        self.tasks = sorted(
            {
                ev.get("task")
                for ev in self.events
                if ev.get("type") == "round_start" and ev.get("task")
            }
        )

    def _wall_to_video(self, t: float) -> float:
        """Map a wall-clock time onto the (possibly gap-compressed) video
        timeline. Events in an idle gap land on the gap boundary."""
        if not self.spans:
            return round(t - self.start_t, 3)
        video_t = 0.0
        for i, (wall_t, video_f) in enumerate(self.spans):
            span_start = video_f / self.fps
            if t < wall_t:
                break
            span_end = self.spans[i + 1][1] / self.fps if i + 1 < len(self.spans) else float("inf")
            video_t = min(span_start + (t - wall_t), span_end)
        return round(video_t, 3)

    def close(self):
        with self._lock:
            for state in self._caps.values():
                state[1].release()
            self._caps.clear()

    def frames_at(self, t: float) -> dict:
        """{cam: base64 JPEG} at bag time t (seconds on the video timeline)."""
        idx = max(0, int(t * self.fps))
        seg, local = divmod(idx, self.seg_frames)
        out = {}
        with self._lock:
            for cam in self.cams:
                path = self._segments[cam].get(seg)
                if path is None:
                    continue  # beyond the recording (or a lost tail segment)
                state = self._caps.get(cam)
                if state is None or state[0] != seg:
                    if state is not None:
                        state[1].release()
                    state = self._caps[cam] = [seg, cv2.VideoCapture(str(path)), 0]
                cap = state[1]
                if local != state[2]:  # scrub: random seek; otherwise a sequential read
                    cap.set(cv2.CAP_PROP_POS_FRAMES, local)
                ok, frame = cap.read()
                state[2] = local + 1
                if ok:
                    ok2, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok2:
                        out[cam] = base64.b64encode(jpg.tobytes()).decode()
        return out


def load_task_info(task_names, meta_dir) -> dict:
    """{task_name: {task, completion_requirement}} from the task meta files,
    shown in the replay panel."""
    out = {}
    for name in task_names or []:
        try:
            meta = json.loads((Path(meta_dir) / f"{name}.json").read_text())
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        out[name] = {
            "task": meta.get("task", ""),
            "completion_requirement": meta.get("completion_requirement", ""),
        }
    return out


def bag_response(bag: BagReader, subpath: str, query: str, task_info: dict | None = None):
    """(body, content_type, status) for one bag-scoped request.

    Shared by the standalone server below and by browse.py, which mounts each
    bag under /s/<session>/<bag>/; the player uses relative asset URLs, so the
    same page works under any prefix.
    """
    subpath = subpath.lstrip("/")
    if subpath == "":
        return PLAYER_HTML.encode(), "text/html; charset=utf-8", 200
    if subpath == "meta":
        body = {
            "duration": bag.duration,
            "fps": bag.fps,
            "cams": bag.cams,
            "start_t": bag.start_t,
            "events": bag.events,
            "tasks": task_info or {},
        }
        return json.dumps(body).encode(), "application/json", 200
    if subpath == "frames":
        t = float(parse_qs(query).get("t", ["0"])[0])
        return json.dumps(bag.frames_at(t)).encode(), "application/json", 200
    if subpath.startswith("file/"):
        # The saved prompt/response/images of one VLM query. Paths are
        # bag-relative (events.jsonl files.dir) and confined to vlm/.
        target = (bag.dir / subpath[len("file/") :]).resolve()
        vlm_root = str((bag.dir / "vlm").resolve()) + os.sep
        if not str(target).startswith(vlm_root) or not target.is_file():
            return b"not found", "text/plain", 404
        ctype = "image/jpeg" if target.suffix == ".jpg" else "text/plain; charset=utf-8"
        return target.read_bytes(), ctype, 200
    return b"not found", "text/plain", 404


def build_handler(bag: BagReader, task_info: dict | None = None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def do_GET(self):
            url = urlparse(self.path)
            body, ctype, code = bag_response(bag, url.path, url.query, task_info)
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--bag", type=Path, required=True, help="bag directory (<session_dir>/bag)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8895)
    ap.add_argument(
        "--meta-dir",
        type=Path,
        default=DEFAULT_META_DIR,
        help="task meta files (task + completion requirement shown in the panel)",
    )
    args = ap.parse_args()

    bag = BagReader(args.bag)
    task_info = load_task_info(bag.tasks, args.meta_dir)
    print(
        f"replaying {args.bag} — {bag.duration:.0f} s, cams: {', '.join(bag.cams)}, "
        f"{len(bag.events)} events"
    )
    server = ThreadingHTTPServer((args.host, args.port), build_handler(bag, task_info))
    server.daemon_threads = True
    print(f"open http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

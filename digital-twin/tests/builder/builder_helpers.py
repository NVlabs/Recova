# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Paths and helpers shared by the twin-building tests (imported as a plain module)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

TWIN = Path(__file__).resolve().parents[2]
TASKS = TWIN / "tasks"
SYNTHETIC = TASKS / "synthetic/config.json"
STATION_CONFIG = TASKS / "mahjong/station/base_config.json"


def wait(runner):
    runner.thread.join(30)
    assert not runner.thread.is_alive(), "Worker did not finish"
    assert runner.snapshot()["status"] == "waiting_for_feedback", runner.snapshot().get("error")


def responses_body(answer, model="test-agent"):
    """A Responses-API reply carrying `answer` as JSON output text."""
    return {
        "model": model,
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": json.dumps(answer)}]}
        ],
        "usage": {"input_tokens": 100, "output_tokens": 40, "total_tokens": 140},
    }


def serve_agent(answer_for):
    """Start a local HTTP test agent. `answer_for(context)` returns the reply JSON.

    Returns (server, calls); calls collects (path, payload, context) tuples.
    """
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            context = json.loads(payload["input"][0]["content"][0]["text"])
            calls.append((self.path, payload, context))
            data = json.dumps(responses_body(answer_for(context))).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, calls


CAMERA_VIEWS = ("top", "bottom", "left", "right")


def recording_metadata(task_name):
    """Metadata of a fake YAM Ultra recording, as the template builders check it."""
    return dict(
        arm_type="YAM_ULTRA",
        gripper_type="LINEAR_4310",
        i2rt_revision="pinned",
        robot_info={s: dict(kp=[80] * 6, gripper_limits=[6.4, 1.1]) for s in ("left", "right")},
        config={"gripper": {"pd_force_n": 2}},
        task_name=task_name,
        camera_info={v + "_camera": {"intrinsic_data": {"fx": 600}} for v in CAMERA_VIEWS},
    )


def fake_recording(folder, metadata):
    """Metadata, timestamps and placeholder videos; builders never decode the videos."""
    (folder / "metadata.json").write_text(json.dumps(metadata))
    np.save(folder / "timestamp.npy", [100.0, 100.033, 100.067])
    for view in CAMERA_VIEWS:
        (folder / f"{view}_camera-images-rgb.mp4").write_bytes(
            b"video is not decoded by preparation"
        )


def resolved(path, base):
    """A config path (relative to its task folder `base`) as an absolute path."""
    return (base / path).resolve()

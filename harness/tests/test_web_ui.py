# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator web UI: page, SSE stream, task-meta lookup and command validation.

Runs against a minimal stand-in session (no robot stack): it records the
commands the UI forwards; the session's own task_meta_info is used as is.
"""

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from failrecover.session import FailRecoverSession
from failrecover.task_meta import TaskMeta
from failrecover.web import server as web

from .conftest import INSTRUCTION, TASK


class FakeSession:
    max_steps = 4000

    def __init__(self, meta_dir):
        self.meta_dir = meta_dir
        self.requests = []

    def post_request(self, kind, **kw):
        self.requests.append({"kind": kind, **kw})
        return {"ok": True}

    def status(self):
        return {
            "state": "idle",
            "task_name": "",
            "pending_label": "",
            "consec": 0,
            "round_kind": "policy",
            "counts": {"success": 0, "recover": 0, "expand": 0},
        }

    def latest_frames(self):
        return {"top": np.zeros((48, 64, 3), np.uint8)}

    task_meta_info = FailRecoverSession.task_meta_info


@pytest.fixture
def ui(tmp_path):
    TaskMeta(tmp_path, TASK).create(INSTRUCTION, "one more tile stands")
    session = FakeSession(tmp_path)
    web.Handler.session = session
    web.Handler.intervention_alert = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield session, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def get_json(url):
    return json.loads(urllib.request.urlopen(url, timeout=10).read())


def post(url, body=b"{}"):
    req = urllib.request.Request(
        url, data=body, method="POST", headers={"Content-Type": "application/json"}
    )
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


def assert_rejected(url, body):
    with pytest.raises(urllib.error.HTTPError) as err:
        post(url, body)
    assert err.value.code == 400, body


def test_frontend_page(ui):
    _, base = ui
    page = urllib.request.urlopen(base + "/", timeout=10).read().decode()
    for marker in (
        "Fail-Recover",
        "taskname",
        "btn-intervene",
        "n-expand",
        "comp-every",
        "int-every",
        "vlm-layout",
        "task_meta",
        "hist-secs",
        "hist-frames",
        "hold-comp",
        "hold-int",
        "hold-rest",
        "recover-steps",
        "n-policyrec",
        "iv-menu",
        "iv-adjust",
        "iv-expand",
        "iv-recover",
        "iv-annotation",
        "alert-toggle",
        "alert-title",
        "alert-hint",
        "intervention_alert",
        "requestFullscreen",
    ):
        assert marker in page, marker


def test_task_meta_lookup(ui):
    _, base = ui
    meta = get_json(base + f"/api/task_meta?name={TASK}")
    assert meta["exists"] and meta["task"] == INSTRUCTION
    assert meta["completion_requirement"] == "one more tile stands"
    assert "all_recover_skills" in meta
    assert get_json(base + "/api/task_meta?name=no_such_task_xyz") == {"exists": False}
    assert get_json(base + "/api/task_meta?name=..%2Fbad") == {"exists": False}


def test_stream_carries_status_frames_and_alert_seed(ui):
    _, base = ui
    stream = urllib.request.urlopen(base + "/stream", timeout=10)
    first = stream.readline()
    stream.close()
    assert first.startswith(b"data: ")
    event = json.loads(first[len(b"data: ") :])
    assert event["status"]["state"] == "idle" and "top" in event["frames"]
    assert event["ui"] == {"intervention_alert": False}
    web.Handler.intervention_alert = True
    stream = urllib.request.urlopen(base + "/stream", timeout=10)
    event = json.loads(stream.readline()[len(b"data: ") :])
    stream.close()
    assert event["ui"] == {"intervention_alert": True}


def test_valid_commands_are_forwarded(ui):
    session, base = ui
    post(base + "/api/start", json.dumps({"task_name": TASK}).encode())
    post(base + "/api/vlm", b'{"enabled": false}')
    post(base + "/api/check_every", b'{"completion": 40, "intervention": 80}')
    post(base + "/api/history", b'{"window_secs": 1.0, "frames": 3}')
    post(base + "/api/pause_checks", b'{"completion": true}')
    post(base + "/api/intervene_choice", b'{"mode": "recover", "annotation": "  Fix it. "}')
    post(base + "/api/recover_max_steps", b'{"steps": 900}')
    post(base + "/api/vlm_layout", b'{"layout": "camera-major"}')
    post(base + "/api/flip_label")
    kinds = [r["kind"] for r in session.requests]
    assert kinds == [
        "start",
        "vlm",
        "check_every",
        "history",
        "pause_checks",
        "intervene_choice",
        "recover_max_steps",
        "vlm_layout",
        "flip_label",
    ]
    assert session.requests[0]["task_name"] == TASK
    assert session.requests[5]["annotation"] == "Fix it."
    with pytest.raises(urllib.error.HTTPError) as err:
        post(base + "/api/no_such_command")
    assert err.value.code == 404


@pytest.mark.parametrize(
    "command,body",
    [
        ("vlm", b""),
        ("vlm", b"{}"),
        ("vlm", b'{"enabled": "false"}'),
        ("check_every", b"{}"),
        ("check_every", b'{"steps": 30}'),
        ("check_every", b'{"completion": "30"}'),
        ("check_every", b'{"intervention": true}'),
        ("check_every", b'{"completion": 5}'),
        ("check_every", b'{"intervention": 999999}'),
        ("history", b"{}"),
        ("history", b'{"frames": 1}'),
        ("history", b'{"frames": "4"}'),
        ("history", b'{"window_secs": 0.1}'),
        ("history", b'{"window_secs": true}'),
        ("intervene_choice", b"{}"),
        ("intervene_choice", b'{"mode": "fly"}'),
        ("intervene_choice", b'{"mode": "recover"}'),
        ("intervene_choice", b'{"mode": "recover", "annotation": "  "}'),
        ("intervene_choice", b'{"mode": "recover", "annotation": 3}'),
        ("recover_max_steps", b"{}"),
        ("recover_max_steps", b'{"steps": true}'),
        ("recover_max_steps", b'{"steps": 10}'),
        ("recover_max_steps", b'{"steps": "900"}'),
        ("recover_max_steps", b'{"steps": 20000}'),
        ("pause_checks", b'{"enabled": "yes"}'),
        ("vlm_layout", b""),
        ("vlm_layout", b"{}"),
        ("vlm_layout", b'{"layout": "nope"}'),
        ("vlm_layout", b'{"layout": 3}'),
    ],
)
def test_malformed_commands_are_rejected(ui, command, body):
    session, base = ui
    assert_rejected(base + f"/api/{command}", body)
    assert session.requests == []

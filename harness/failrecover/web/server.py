# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Operator web UI for the fail-recover harness (stdlib only).

A ThreadingHTTPServer serves the single-page frontend, a Server-Sent-Events
stream (status JSON plus the four camera JPEGs at ~10 Hz; EventSource
reconnects automatically), and small POST endpoints that validate operator
commands and forward them to the session's control thread. Using only the
standard library keeps the harness free of web-framework dependencies.
"""

from __future__ import annotations

import base64
import json
import logging
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2

from ..monitor import LAYOUTS

logger = logging.getLogger("failrecover.web")

FRONTEND = Path(__file__).with_name("frontend.html")
STREAM_HZ = 10.0

API_COMMANDS = (
    "start",
    "stop",
    "intervene",
    "flip_label",
    "home",
    "ready",
    "vlm",
    "check_every",
    "vlm_layout",
    "history",
    "pause_checks",
    "recover_max_steps",
    "intervene_choice",
)


def _encode_frames(frames: dict) -> dict:
    out = {}
    for name, rgb in frames.items():
        ok, jpg = cv2.imencode(
            ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80]
        )
        if ok:
            out[name] = base64.b64encode(jpg.tobytes()).decode()
    return out


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    session = None  # injected by serve()
    # Seeds the frontend's full-screen intervention alert (solid green while
    # the policy runs or the harness idles, solid red when a human must act).
    # Display-only, so it lives here rather than in the session: after the
    # first stream event the browser owns the mode.
    intervention_alert = False

    def log_message(self, fmt, *args):  # keep the console for the session log
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _error(self, message: str):
        self._json({"ok": False, "error": message}, 400)

    def do_GET(self):
        if self.path == "/":
            body = FRONTEND.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            try:
                while True:
                    payload = {
                        "status": self.session.status(),
                        "ui": {"intervention_alert": self.intervention_alert},
                    }
                    try:
                        payload["frames"] = _encode_frames(self.session.latest_frames())
                    except Exception as e:  # a stale camera etc.; status still flows
                        payload["frames_error"] = str(e)
                    self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
                    self.wfile.flush()
                    time.sleep(1.0 / STREAM_HZ)
            except (BrokenPipeError, ConnectionResetError):
                return
        elif self.path == "/api/status":
            self._json(self.session.status())
        elif self.path.startswith("/api/task_meta"):
            name = parse_qs(urlparse(self.path).query).get("name", [""])[0]
            self._json(self.session.task_meta_info(name))
        else:
            self._json({"ok": False, "error": "not found"}, 404)

    def do_POST(self):
        cmd = self.path.removeprefix("/api/")
        if cmd not in API_COMMANDS:
            self._json({"ok": False, "error": f"unknown command {cmd!r}"}, 404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}") if length else {}
        if cmd == "start":
            self._json(
                self.session.post_request(
                    "start",
                    task_name=body.get("task_name", ""),
                    instruction=body.get("instruction", ""),
                    requirement=body.get("requirement", ""),
                    notes=body.get("notes", ""),
                )
            )
        elif cmd == "vlm":
            # Validate rather than coerce: bool(None) from a body-less POST
            # would silently switch monitoring OFF, and bool("false") ON.
            enabled = body.get("enabled")
            if not isinstance(enabled, bool):
                self._error("vlm requires a boolean 'enabled', e.g. {\"enabled\": true}")
                return
            self._json(self.session.post_request("vlm", enabled=enabled))
        elif cmd == "pause_checks":
            kw = {}
            for key in ("enabled", "completion", "intervention", "restoration"):
                if key in body:
                    if not isinstance(body[key], bool):
                        self._error(f"'{key}' must be a boolean")
                        return
                    kw[key] = body[key]
            if not kw:
                self._error(
                    "pause_checks needs at least one boolean of 'completion'/"
                    "'intervention'/'restoration' ('enabled' sets the first two)"
                )
                return
            self._json(self.session.post_request("pause_checks", **kw))
        elif cmd == "check_every":
            hi = self.session.max_steps
            gaps = {}
            for key in ("completion", "intervention"):
                if key not in body:
                    continue
                steps = body[key]
                if isinstance(steps, bool) or not isinstance(steps, int) or not 10 <= steps <= hi:
                    self._error(f"'{key}' must be an integer in [10, {hi}]")
                    return
                gaps[key] = steps
            if not gaps:
                self._error(
                    "check_every needs 'completion' and/or 'intervention', e.g. "
                    '{"completion": 200, "intervention": 100}'
                )
                return
            self._json(self.session.post_request("check_every", **gaps))
        elif cmd == "history":
            kw = {}
            if "frames" in body:
                frames = body["frames"]
                if isinstance(frames, bool) or not isinstance(frames, int) or not 2 <= frames <= 8:
                    self._error("'frames' must be an integer in [2, 8]")
                    return
                kw["frames"] = frames
            if "window_secs" in body:
                window = body["window_secs"]
                if (
                    isinstance(window, bool)
                    or not isinstance(window, (int, float))
                    or not 0.5 <= window <= 30
                ):
                    self._error("'window_secs' must be a number in [0.5, 30]")
                    return
                kw["window_secs"] = window
            if not kw:
                self._error(
                    "history needs 'frames' and/or 'window_secs', e.g. "
                    '{"window_secs": 2, "frames": 4}'
                )
                return
            self._json(self.session.post_request("history", **kw))
        elif cmd == "intervene_choice":
            mode = body.get("mode")
            if mode not in ("adjust", "expand", "recover", "resume"):
                self._error("'mode' must be one of adjust/expand/recover/resume")
                return
            kw = {"mode": mode}
            if mode == "recover":
                annotation = body.get("annotation")
                if (
                    not isinstance(annotation, str)
                    or not annotation.strip()
                    or len(annotation.strip()) > 300
                ):
                    self._error("recover needs a non-empty 'annotation' string (<= 300 chars)")
                    return
                kw["annotation"] = annotation.strip()
            self._json(self.session.post_request("intervene_choice", **kw))
        elif cmd == "recover_max_steps":
            steps = body.get("steps")
            if isinstance(steps, bool) or not isinstance(steps, int) or not 30 <= steps <= 18000:
                self._error("'steps' must be an integer in [30, 18000]")
                return
            self._json(self.session.post_request("recover_max_steps", steps=steps))
        elif cmd == "vlm_layout":
            layout = body.get("layout")
            if layout not in LAYOUTS:
                self._error(f"vlm_layout requires 'layout' in {list(LAYOUTS)}")
                return
            self._json(self.session.post_request("vlm_layout", layout=layout))
        else:
            self._json(self.session.post_request(cmd))


def serve(
    session,
    host: str = "127.0.0.1",
    port: int = 8890,
    intervention_alert: bool = False,
    on_ready=None,
):
    """Serve the UI until Ctrl-C, then close the session."""
    Handler.session = session
    Handler.intervention_alert = bool(intervention_alert)
    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    logger.info("UI on http://%s:%d", host, port)
    print(f"fail-recover UI ready — open http://{host}:{port}")
    if on_ready is not None:
        try:
            on_ready(host, port)  # the socket is bound and listening: safe to connect
        except Exception:
            # A convenience hook (e.g. --open-browser) must never stop the UI.
            logger.exception("on_ready hook failed — UI still serving")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down (in-flight episode is discarded; arms hold position)")
    finally:
        server.shutdown()
        session.close()

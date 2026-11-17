# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HTTP client for a policy server that returns 14-D joint action chunks.

The task policy and the recovery policy are each served by their own server
process (one port per policy). Protocol:

    POST <server>/act    {"top_cam", "left_cam", "right_cam", ["bottom_cam"],
                          "state", "instruction", "session_id"}
                         -> {"actions": [[...14 floats...], ...]}  shape (H, 14)
    POST <server>/reset  {"session_id"}   (optional; clears server-side state)
    GET  <server>/health                  (used as a preflight check)

Images and the state vector use the json_numpy wire format
{"__numpy__": base64(raw bytes), "dtype": "<f4", "shape": [...]}, which is
about 4x smaller and much faster to encode than nested JSON lists. Actions are
absolute joint targets in the recorded-data layout [left j0..j5, left
gripper, right j0..j5, right gripper].

get_action() runs one inference and returns (first_action, info) with the
whole chunk under info["action_chunk"]; the chunking wrappers of stack.py
execute the chunk so only one inference happens per executed chunk.
"""

from __future__ import annotations

import base64
import re
import time

import numpy as np
import requests

_TRAILING_PUNCT = ".,!?;:"


def normalize_instruction(text: str) -> str:
    """Collapse whitespace, strip trailing sentence punctuation, lowercase.

    The policies were trained on normalized instructions (e.g. 'stand the
    fallen tile upright and insert it to the row'); the raw 'Stand ... row.'
    would tokenize differently. Servers normalize as well; doing it here too
    keeps older servers consistent.
    """
    normalized = re.sub(r"\s+", " ", str(text or "")).strip()
    normalized = normalized.rstrip(_TRAILING_PUNCT).rstrip()
    return normalized.lower()


def check_server(url: str, timeout: float = 5.0) -> str | None:
    """GET <url>/health: None when healthy, else "ErrorType: message"."""
    try:
        requests.get(url.rstrip("/") + "/health", timeout=timeout).raise_for_status()
    except Exception as e:
        return f"{type(e).__name__}: {e}"
    return None


def encode_array(arr: np.ndarray) -> dict:
    """numpy array -> json_numpy wire dict."""
    arr = np.ascontiguousarray(arr)
    return {
        "__numpy__": base64.b64encode(arr.tobytes()).decode("ascii"),
        "dtype": arr.dtype.str,
        "shape": list(arr.shape),
    }


def decode_array(obj: dict) -> np.ndarray:
    """json_numpy wire dict -> numpy array."""
    raw = base64.b64decode(obj["__numpy__"])
    return np.frombuffer(raw, dtype=np.dtype(obj["dtype"])).reshape(obj["shape"])


class HttpPolicyClient:
    """Chunked policy behind an HTTP server (see the module docstring)."""

    def __init__(
        self,
        server: str,
        instruction: str,
        action_bounds: dict | None = None,
        session_id: str = "yam-real-eval",
        request_timeout: float = 120.0,
    ):
        """server: base URL, e.g. http://localhost:8000. instruction: task
        string; a per-step observation["annotation.task"] (set by the session)
        takes precedence. action_bounds: {key: (low, high)} per action key
        (RobotEnv.action_bounds()); when given, predicted chunks are clipped
        to them as a position safety envelope."""
        self.server = server.rstrip("/")
        self.instruction = instruction
        self.action_bounds = action_bounds
        self.session_id = session_id
        self.request_timeout = request_timeout
        self.last_latency_ms = None

    def reset(self, options=None):
        """Clear any per-session state the server keeps (history, queues)."""
        try:
            requests.post(f"{self.server}/reset", json={"session_id": self.session_id}, timeout=30)
        except requests.RequestException:
            pass  # /reset is optional: every /act request is self-contained
        return {}

    def get_action(self, observation, options=None, **kwargs):
        state = np.concatenate(
            [
                observation["left_joint_pos"],
                observation["left_gripper_pos"],
                observation["right_joint_pos"],
                observation["right_gripper_pos"],
            ]
        ).astype(np.float32)

        payload = {
            "top_cam": encode_array(observation["top_camera_image"]),
            "left_cam": encode_array(observation["left_camera_image"]),
            "right_cam": encode_array(observation["right_camera_image"]),
        }
        # Four-camera policies require the bottom view; three-camera policies ignore it.
        if observation.get("bottom_camera_image") is not None:
            payload["bottom_cam"] = encode_array(observation["bottom_camera_image"])
        payload["state"] = encode_array(state)
        payload["instruction"] = normalize_instruction(
            observation.get("annotation.task") or self.instruction
        )
        payload["session_id"] = self.session_id

        start = time.monotonic()
        resp = requests.post(f"{self.server}/act", json=payload, timeout=self.request_timeout)
        resp.raise_for_status()
        body = resp.json()
        self.last_latency_ms = (time.monotonic() - start) * 1000

        actions = np.asarray(body["actions"], dtype=np.float32)  # (H, 14)
        if actions.ndim != 2 or actions.shape[1] != 14:
            raise RuntimeError(f"Unexpected action shape from server: {actions.shape}")

        chunk = {
            "left_joint_pos": actions[:, 0:6],
            "left_gripper_pos": actions[:, 6:7],
            "right_joint_pos": actions[:, 7:13],
            "right_gripper_pos": actions[:, 13:14],
        }
        if self.action_bounds:
            for key, (low, high) in self.action_bounds.items():
                if key in chunk:
                    chunk[key] = np.clip(chunk[key], low, high)

        first_action = {key: value[0] for key, value in chunk.items()}
        info = {"action_chunk": chunk, "forward_time_ms": self.last_latency_ms}
        return first_action, info

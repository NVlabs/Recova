# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A simulated YAM station: the reference backend of the harness.

    SimRobotEnv      two arms whose joints follow the commanded targets with a
                     first-order lag, and four synthetic camera views that show
                     the motion
    SimLeaderArms    leader arms driven from code: a scripted operator (press
                     the sync button, move the arms) for tests and demos
    SimPolicyServer  a toy task-policy server speaking the /act protocol
    SimBackend       wires the three together for `--robot sim`

Only the hardware is simulated; the recorder, the speed limiter, the policy
chain and the takeover state machine are the real stack (stack.py).
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

from .policy_client import decode_array
from .robot import (
    ACTION_KEYS,
    ARMS,
    BUTTONS,
    CAMERA_NAMES,
    HOME_STATE,
    Camera,
    RobotBackend,
    RobotEnv,
    TeleopDevice,
    pack_state,
)

JOINT_LOW = np.array([-2.618, 0.0, 0.0, -1.571, -1.571, -2.094], np.float32)
JOINT_HIGH = np.array([3.054, 3.665, 3.665, 1.571, 1.571, 2.094], np.float32)
HOME_14 = HOME_STATE.copy()  # [left j0..j5, left grip, right j0..j5, right grip]
RESET_SECS = 2.0


class SimCamera(Camera):
    def __init__(self, name: str, env: SimRobotEnv):
        self.name = name
        self.env = env

    def get_image(self) -> np.ndarray:
        return self.env.render_camera(self.name)

    def info(self) -> dict:
        return {"device_id": f"sim-{self.name}", "resolution": [640, 480], "fps": 30}


class SimRobotEnv(RobotEnv):
    """The real station's observation/action contract, 30 Hz pacing (pace=0
    disables sleeping for fast tests), joints that follow commands with a
    first-order lag, and synthetic frames."""

    joint_low = JOINT_LOW
    joint_high = JOINT_HIGH

    def __init__(self, control_freq: float = 30.0, pace: float = 1.0):
        self.control_freq = float(control_freq)
        self.control_period = 1.0 / self.control_freq
        self.pace = float(pace)
        self.qpos = HOME_14.copy()
        self.target = HOME_14.copy()
        self.tick = 0
        self.cameras = {name: SimCamera(name, self) for name in CAMERA_NAMES}

    # ----- rendering ---------------------------------------------------------------

    def render_camera(self, name: str) -> np.ndarray:
        img = np.full((480, 640, 3), (24, 26, 30), np.uint8)
        cv2.rectangle(img, (80, 140), (560, 420), (228, 224, 214), -1)  # the table
        # Two blocks track joint 0 of each arm; their height follows the gripper.
        for x0, joint, grip, color in (
            (220, self.qpos[0], self.qpos[6], (60, 120, 216)),
            (420, self.qpos[7], self.qpos[13], (216, 96, 60)),
        ):
            x = int(x0 + 110 * np.tanh(joint))
            h = int(22 + 22 * float(np.clip(grip, 0, 1)))
            cv2.rectangle(img, (x - 22, 282 - h), (x + 22, 282 + h), color, -1)
        cv2.rectangle(img, (300, 200), (340, 240), (52, 168, 83), -1)  # a fixed object
        label = f"{name} cam  t={self.tick}"
        cv2.putText(img, label, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        return img

    # ----- the RobotEnv interface -----------------------------------------------

    def get_observation(self) -> dict:
        obs = {
            "left_joint_pos": self.qpos[0:6].astype(np.float32),
            "left_gripper_pos": self.qpos[6:7].astype(np.float32),
            "right_joint_pos": self.qpos[7:13].astype(np.float32),
            "right_gripper_pos": self.qpos[13:14].astype(np.float32),
        }
        for cam in CAMERA_NAMES:
            obs[f"{cam}_camera_image"] = self.render_camera(cam)
        return obs

    def step(self, action: dict) -> dict:
        self.target = pack_state(action)
        self.qpos += 0.5 * (self.target - self.qpos)
        self.tick += 1
        if self.pace:
            time.sleep(self.control_period * self.pace)
        return self.get_observation()

    def reset(self, initial_state: dict | None = None) -> dict:
        goal = pack_state(initial_state) if initial_state is not None else HOME_14.copy()
        if self.pace:  # move there over RESET_SECS, as a real station would
            start, steps = self.qpos.copy(), max(1, int(RESET_SECS * self.control_freq))
            for i in range(1, steps + 1):
                self.qpos = start + (goal - start) * (i / steps)
                time.sleep(self.control_period * self.pace)
        self.qpos = goal.copy()
        self.target = goal.copy()
        return self.get_observation()

    def metadata(self) -> dict:
        return {"robot": "simulated YAM station (failrecover.sim)", "simulated": True}


class SimLeaderArms(TeleopDevice):
    """Leader arms driven from code.

    read() serves the scripted pose and buttons; servo_to() (what reverse
    sync sends) moves the scripted pose toward the commanded one, so the
    takeover state machine's proximity check really passes after a few ticks.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.qpos = {"left": HOME_14[0:7].copy(), "right": HOME_14[7:14].copy()}
        self.buttons = dict.fromkeys(BUTTONS, False)
        self.servoing = False
        self.released = 0

    def read(self):
        with self.lock:
            pose = np.concatenate([self.qpos["left"], self.qpos["right"]])
            return pose, dict(self.buttons)

    def servo_to(self, pose):
        pose = np.asarray(pose, dtype=np.float64).reshape(14)
        with self.lock:
            self.servoing = True
            for arm, sl in (("left", slice(0, 6)), ("right", slice(7, 13))):
                self.qpos[arm][:6] += np.clip(pose[sl] - self.qpos[arm][:6], -0.2, 0.2)

    def release(self):
        with self.lock:
            self.servoing = False
            self.released += 1

    # ----- the scripted operator ------------------------------------------------

    def press(self, button: str, pressed: bool = True):
        if button not in BUTTONS:
            raise ValueError(f"unknown button {button!r}; one of {BUTTONS}")
        with self.lock:
            self.buttons[button] = bool(pressed)

    def nudge(self, delta: float = 0.05):
        """The operator moves both leader arms a little."""
        with self.lock:
            for arm in ARMS:
                self.qpos[arm][0] += delta

    def set_pose(self, pose):
        pose = np.asarray(pose, dtype=np.float64).reshape(14)
        with self.lock:
            self.qpos["left"] = pose[0:7].copy()
            self.qpos["right"] = pose[7:14].copy()

    def gesture(self, hold_secs: float):
        """Hold the sync button past the gesture threshold, then release."""
        self.press("sync", True)
        time.sleep(hold_secs)
        self.press("sync", False)


class ScriptedOperator:
    """Plays the human in a simulated session: whenever the harness waits for a
    takeover, performs the sync gesture, moves the leader arms for a few
    seconds, and hands control back with a second gesture."""

    def __init__(
        self, leaders: SimLeaderArms, session, *, hold_secs: float, demo_secs: float = 4.0
    ):
        self.leaders = leaders
        self.session = session
        self.hold_secs = float(hold_secs)
        self.demo_secs = float(demo_secs)
        self.performed = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while getattr(self.session, "running", True):
            if self.session.state == "awaiting_human":
                time.sleep(1.0)
                if self.session.state != "awaiting_human":
                    continue
                self.leaders.gesture(self.hold_secs + 0.3)
                deadline = time.monotonic() + 10.0
                while self.session.state != "takeover" and time.monotonic() < deadline:
                    time.sleep(0.05)
                end = time.monotonic() + self.demo_secs
                while time.monotonic() < end and self.session.state == "takeover":
                    self.leaders.nudge(0.02 * np.sin(time.monotonic() * 2.0))
                    time.sleep(0.05)
                if self.session.state == "takeover":
                    self.leaders.gesture(self.hold_secs + 0.3)
                self.performed += 1
            time.sleep(0.2)


class SimPolicyServer:
    """Toy policy server: POST /act decodes the json_numpy payload and returns a
    smooth (30, 14) wave chunk around the current state; any other POST
    (e.g. /reset) and GET /health answer ok."""

    def __init__(self, port: int = 0):
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                pass

            def _reply(self, body: bytes):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self._reply(b'{"ok": true}')

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length) or b"{}")
                if self.path == "/act":
                    state = decode_array(payload["state"])
                    stub.requests += 1
                    body = json.dumps({"actions": stub.chunk(state).tolist()}).encode()
                else:
                    body = b'{"ok": true}'
                self._reply(body)

        self.requests = 0
        self.phase = 0.0
        self.server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.server.daemon_threads = True

    def start(self) -> str:
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def stop(self):
        self.server.shutdown()

    def chunk(self, state: np.ndarray) -> np.ndarray:
        actions = np.tile(state.astype(np.float32), (30, 1))
        t = self.phase + np.arange(30) / 30.0
        actions[:, 0] = 0.35 * np.sin(0.8 * np.pi * t)  # wave left joint 0
        actions[:, 7] = -0.35 * np.sin(0.8 * np.pi * t)  # mirror on the right
        self.phase += 1.0
        return actions


def _flag(value, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


class SimBackend(RobotBackend):
    """`--robot sim`: the simulated station, scripted leader arms and, unless
    --policy-server names another, a toy task-policy server.

    Options (--robot-option key=value): pace (1 = real time, 0 = as fast as
    possible; default 1), leader_arms (default true), operator (true = a
    scripted operator performs every takeover; default true).
    """

    name = "sim"

    def __init__(self, pace=1.0, leader_arms=True, operator=True, **options):
        super().__init__(pace=pace, leader_arms=leader_arms, operator=operator, **options)
        self.pace = float(pace)
        self.leader_arms = _flag(leader_arms, True)
        self.scripted_operator = _flag(operator, True)
        self.env = None
        self.teleop = None
        self.toy_server = None
        self.operator = None
        self.sync_hold_secs = 2.0

    def make_env(self, control_freq: float) -> RobotEnv:
        self.env = SimRobotEnv(control_freq=control_freq, pace=self.pace)
        return self.env

    def make_teleop(self):
        if not self.leader_arms:
            return None
        self.teleop = SimLeaderArms()
        return self.teleop

    def policy_server(self, requested):
        if requested:
            return requested
        self.toy_server = SimPolicyServer()
        url = self.toy_server.start()
        print(f"SIMULATION — toy task-policy server on {url}")
        return url

    def on_session(self, session):
        if self.teleop is not None and self.scripted_operator:
            hold = getattr(getattr(session, "policy", None), "gesture", None)
            hold_secs = hold.hold_secs if hold is not None else self.sync_hold_secs
            self.operator = ScriptedOperator(self.teleop, session, hold_secs=hold_secs)
            print("SIMULATION — a scripted operator performs every human takeover")

    def describe(self) -> str:
        parts = ["simulated YAM station"]
        parts.append("scripted leader arms" if self.leader_arms else "no leader arms")
        return ", ".join(parts)

    def close(self):
        if self.toy_server is not None:
            self.toy_server.stop()
            self.toy_server = None


__all__ = [
    "ACTION_KEYS",
    "HOME_14",
    "JOINT_HIGH",
    "JOINT_LOW",
    "ScriptedOperator",
    "SimBackend",
    "SimLeaderArms",
    "SimPolicyServer",
    "SimRobotEnv",
]

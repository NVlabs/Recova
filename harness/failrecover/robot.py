# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The robot interface of the fail-recover harness.

The session (session.py) never touches hardware. It steps an environment and
queries a policy chain that stack.build_stack() assembles on top of a
*backend*: three small classes that every station, simulated or real,
implements.

    RobotBackend   builds the two below from `--robot-option key=value` pairs
    RobotEnv       the robot: observations, absolute joint targets, cameras
    TeleopDevice   the operator's device for human takeover (leader arms); optional

sim.py is the reference implementation, a simulated station. REAL_ROBOT.md
describes what a real-robot backend provides and how to run the harness on
it; nothing else in the harness changes between the two.

Observation and action layout, shared by every backend
------------------------------------------------------
observation   {left,right}_joint_pos    (6,) float32, rad
              {left,right}_gripper_pos  (1,) float32, normalized opening in
                                        [0, 1] (1 = open)
              {top,bottom,left,right}_camera_image  (H, W, 3) uint8 RGB
action        the same four joint/gripper keys as absolute targets, plus an
              optional "source" tag ("policy" | "human" | "hold" |
              "recover_policy") that the recorder stores with the frame
state vector  the 14-D concatenation [left j0..j5, left gripper, right
              j0..j5, right gripper] used by the policy servers and the
              recorded data (pack_state / unpack_action)
"""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod

import numpy as np

ARMS = ("left", "right")
CAMERA_NAMES = ("top", "bottom", "left", "right")
ACTION_KEYS = ("left_joint_pos", "left_gripper_pos", "right_joint_pos", "right_gripper_pos")
STATE_DIM = 14
BUTTONS = ("sync", "pause", "discard")

# The default home pose: every joint at zero, both grippers open.
HOME_STATE = np.concatenate([np.zeros(6), [1.0], np.zeros(6), [1.0]])


def pack_state(values: dict) -> np.ndarray:
    """The 14-D state vector of an observation or of an action (same keys)."""
    return np.concatenate(
        [np.asarray(values[key], dtype=np.float64).reshape(-1) for key in ACTION_KEYS]
    )


def unpack_action(vector, source: str | None = None) -> dict:
    """A 14-D target vector as an action dict (copies), optionally tagged."""
    v = np.asarray(vector, dtype=np.float64).reshape(-1)
    if v.shape != (STATE_DIM,):
        raise ValueError(f"expected a {STATE_DIM}-D vector, got shape {v.shape}")
    action = {
        "left_joint_pos": v[0:6].copy(),
        "left_gripper_pos": v[6:7].copy(),
        "right_joint_pos": v[7:13].copy(),
        "right_gripper_pos": v[13:14].copy(),
    }
    if source:
        action["source"] = source
    return action


def hold_action_from_proprio(observation: dict) -> dict:
    """An action that commands the measured joint and gripper pose (no motion)."""
    return {key: np.array(observation[key], dtype=np.float64).reshape(-1) for key in ACTION_KEYS}


def copy_action(action: dict) -> dict:
    return {k: (v if k == "source" else np.array(v, copy=True)) for k, v in action.items()}


class Camera(ABC):
    """One camera of the station. The UI, the session bag and the recorder read it."""

    name: str = ""

    @abstractmethod
    def get_image(self) -> np.ndarray:
        """The latest frame, (H, W, 3) uint8 RGB."""

    def info(self) -> dict:
        """Stored in each episode's metadata.json (serial, resolution, intrinsics, ...)."""
        return {}


class RobotEnv(ABC):
    """A bimanual station: two 6-DoF arms with grippers and four cameras.

    Every method runs on the session's control thread and returns when done;
    step() paces the loop at `control_freq`.
    """

    control_freq: float = 30.0
    # Per-joint position bounds (rad): policy outputs are clipped to them.
    joint_low: np.ndarray = np.full(6, -np.pi)
    joint_high: np.ndarray = np.full(6, np.pi)
    # Speed limits the stack enforces on every commanded target, per step.
    max_joint_speed: float = 1.5  # rad/s
    max_gripper_speed: float = 2.0  # normalized opening per second
    cameras: dict = {}  # name -> Camera, one per CAMERA_NAMES

    @abstractmethod
    def get_observation(self) -> dict:
        """A fresh observation (joints, grippers, the four frames) without commanding anything."""

    @abstractmethod
    def step(self, action: dict) -> dict:
        """Command absolute joint/gripper targets, wait for the next control tick, observe."""

    @abstractmethod
    def reset(self, initial_state: dict | None = None) -> dict:
        """Move both arms slowly (about two seconds) to `initial_state` (joint
        and gripper keys; the home pose with open grippers when None) and
        return the observation once there."""

    def action_bounds(self) -> dict:
        """{key: (low, high)} clipping bounds for policy outputs: a position safety envelope."""
        return {
            "left_joint_pos": (self.joint_low, self.joint_high),
            "right_joint_pos": (self.joint_low, self.joint_high),
            "left_gripper_pos": (np.zeros(1), np.ones(1)),
            "right_gripper_pos": (np.zeros(1), np.ones(1)),
        }

    def metadata(self) -> dict:
        """A description of the robot, stored in every episode's metadata.json."""
        return {}

    def close(self):
        """Release the hardware; nothing to do by default."""
        return None


class TeleopDevice(ABC):
    """The operator's input device for takeover: leader arms with buttons.

    The intervention wrapper (stack.InterventionPolicy) polls it every control
    step. Buttons are reported by role, not by hardware position: "sync"
    (hold for two seconds and release to take over, and again to hand back),
    "pause" (opens the intervene menu) and "discard" (discards the round).
    """

    @abstractmethod
    def read(self) -> tuple[np.ndarray, dict]:
        """The leaders' pose as a 14-D state vector, and the buttons
        {"sync": bool, "pause": bool, "discard": bool}."""

    @abstractmethod
    def servo_to(self, pose: np.ndarray) -> None:
        """Drive the leader arms toward `pose` (14-D): reverse sync, called
        every control step until the leaders are close to the robot."""

    @abstractmethod
    def release(self) -> None:
        """Stop servoing: the leaders go limp (gravity compensation) so the
        operator can move them."""

    def close(self):
        """Release the device; nothing to do by default."""
        return None


class RobotBackend(ABC):
    """Builds a station's RobotEnv and TeleopDevice.

    `--robot sim` selects sim.SimBackend; `--robot package.module:ClassName`
    any other. Keyword options come from repeated `--robot-option key=value`
    flags (values are parsed as JSON when they are valid JSON).
    """

    name = "robot"

    def __init__(self, **options):
        self.options = options

    @abstractmethod
    def make_env(self, control_freq: float) -> RobotEnv:
        """Connect to the robot and return it."""

    def make_teleop(self) -> TeleopDevice | None:
        """The leader arms, or None for a station without them (policy-only)."""
        return None

    def policy_server(self, requested: str | None) -> str | None:
        """The task-policy server URL to use. `requested` is --policy-server
        (None when not given); a backend may start or choose one of its own."""
        return requested

    def on_session(self, session) -> None:
        """Called once the session exists (the simulation attaches its scripted operator)."""
        return None

    def describe(self) -> str:
        return self.name

    def close(self):
        """Release whatever the backend holds; nothing to do by default."""
        return None


BUILTIN_BACKENDS = {"sim": "failrecover.sim:SimBackend"}


def load_backend(spec: str, **options) -> RobotBackend:
    """'sim' or 'package.module:ClassName' -> a backend instance."""
    spec = BUILTIN_BACKENDS.get(spec, spec)
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ValueError(f"--robot expects 'sim' or 'package.module:ClassName', got {spec!r}")
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise ValueError(f"cannot import the robot backend module {module_name!r}: {e}") from e
    factory = getattr(module, attr, None)
    if factory is None:
        raise ValueError(f"module {module_name!r} has no attribute {attr!r}")
    backend = factory(**options)
    if not isinstance(backend, RobotBackend):
        raise ValueError(f"{spec} did not produce a RobotBackend")
    return backend

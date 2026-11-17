# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The environment and policy stacks the session runs, assembled on a backend.

    env    = RobotEnv -> EpisodeRecorder -> SpeedLimiter
    policy = HttpPolicyClient -> SyncChunkingPolicy | AsyncChunkingPolicy
             -> LowPassFilterPolicy -> PausableHoldPolicy
             -> InterventionPolicy (leader arms) | LeaderlessPolicyWrapper

Everything here is robot-agnostic: it reaches the hardware only through the
RobotEnv and TeleopDevice interfaces of robot.py, so the same stack runs on
the simulated station and on a real one. The low-pass filter sits below the
intervention wrapper, so human actions are never filtered.

What the session relies on
--------------------------
env (the speed limiter, outermost):
  step(action) -> observation; reset(options) -> observation (the recorder's
  options, below); sync(observation) re-anchors the limiter after a move it
  did not command; get_observation().
recorder:
  output_dir, episode_type, task_name (the language annotation) and
  is_recording. reset(options) first finalizes the episode being recorded:
  saved under output_dir, or dropped with "discard_episode". Unless
  "skip_next_episode" is set, it then starts a new episode annotated with
  options["task_name"]. The robot moves to the reset pose ("initial_state",
  default home) only with "force_reset" or when nothing was commanded since
  the last reset; otherwise the previous action is re-sent, so a recording
  cut causes no motion.
policy (the intervention wrapper, outermost):
  get_action(observation) -> (action, info) with info["intervention_state"]
  in {"policy_control", "reverse_sync", "leader_control"}, the sync gesture
  under info["sync_gesture"] and the button events info["pause_toggle"],
  info["discard_button"]; reset(); in_takeover(); release_human();
  clear_anchor(); reset_gesture(); leader_arms_enabled.
"""

from __future__ import annotations

import collections
import datetime
import json
import shutil
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .policy_client import HttpPolicyClient, check_server
from .robot import (
    ARMS,
    BUTTONS,
    CAMERA_NAMES,
    RobotBackend,
    RobotEnv,
    TeleopDevice,
    copy_action,
    hold_action_from_proprio,
    pack_state,
    unpack_action,
)


class StackError(RuntimeError):
    """The robot stack could not be brought up (message is operator-facing)."""


# ----------------------------------------------------------------- recorder


def _episode_id() -> str:
    stamp = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


class _Episode:
    """One episode being written: arrays in memory, videos streamed to disk."""

    def __init__(self, scratch_root: Path, fps: float):
        self.id = _episode_id()
        self.dir = scratch_root / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self.timestamps = []
        self.joints = {arm: [] for arm in ARMS}
        self.grippers = {arm: [] for arm in ARMS}
        self.actions = {arm: [] for arm in ARMS}
        self.sources = []
        self.writers = {}

    def append(self, observation: dict, action: dict):
        self.timestamps.append(time.time())
        for arm in ARMS:
            self.joints[arm].append(np.asarray(observation[f"{arm}_joint_pos"], np.float32))
            self.grippers[arm].append(np.asarray(observation[f"{arm}_gripper_pos"], np.float32))
            self.actions[arm].append(
                np.concatenate(
                    [
                        np.asarray(action[f"{arm}_joint_pos"], np.float32).reshape(-1),
                        np.asarray(action[f"{arm}_gripper_pos"], np.float32).reshape(-1),
                    ]
                )
            )
        self.sources.append(str(action.get("source") or "policy"))
        for cam in CAMERA_NAMES:
            frame = observation.get(f"{cam}_camera_image")
            if frame is None:
                continue
            writer = self.writers.get(cam)
            if writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(self.dir / f"{cam}_camera-images-rgb.mp4"),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    self.fps,
                    (width, height),
                )
                self.writers[cam] = writer
            writer.write(cv2.cvtColor(np.ascontiguousarray(frame), cv2.COLOR_RGB2BGR))

    def _close_writers(self):
        for writer in self.writers.values():
            writer.release()
        self.writers = {}

    def save(self, output_dir: Path, metadata: dict) -> Path | None:
        """Write the arrays and move the folder under output_dir; None if empty."""
        self._close_writers()
        steps = len(self.timestamps)
        if steps == 0:
            self.discard()
            return None
        np.save(self.dir / "timestamp.npy", np.asarray(self.timestamps, np.float64))
        for arm in ARMS:
            joints = np.stack(self.joints[arm]).reshape(steps, 6)
            grippers = np.stack(self.grippers[arm]).reshape(steps, 1)
            actions = np.stack(self.actions[arm]).reshape(steps, 7)
            np.save(self.dir / f"{arm}-joint_pos.npy", joints)
            np.save(self.dir / f"{arm}-gripper_pos.npy", grippers)
            np.save(self.dir / f"action-{arm}-pos.npy", actions)
        (self.dir / "action-source.json").write_text(json.dumps(self.sources))
        (self.dir / "metadata.json").write_text(
            json.dumps({**metadata, "num_steps": steps}, indent=2)
        )
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        final = output_dir / self.id
        shutil.move(str(self.dir), str(final))
        return final

    def discard(self):
        self._close_writers()
        shutil.rmtree(self.dir, ignore_errors=True)


class EpisodeRecorder:
    """Records episodes around a RobotEnv in the raw YAM episode format.

    Per episode directory: timestamp.npy (T,), {left,right}-joint_pos.npy
    (T, 6), {left,right}-gripper_pos.npy (T, 1), action-{left,right}-pos.npy
    (T, 7: six joints and the gripper), one <cam>_camera-images-rgb.mp4 per
    camera with one frame per step, action-source.json (T labels) and
    metadata.json (task_name, episode_type, operator, env_loop_frequency,
    camera_info, the robot's own metadata). The reset(options) protocol is
    described in the module docstring.
    """

    def __init__(
        self,
        env: RobotEnv,
        output_dir,
        *,
        operator: str = "",
        episode_type: str = "failrecover",
        scratch_dir=None,
    ):
        self.env = env
        self.output_dir = Path(output_dir)
        self.operator = operator
        self.episode_type = episode_type
        self.task_name = ""
        self.scratch_dir = (
            Path(scratch_dir) if scratch_dir else self.output_dir.parent / ".recording"
        )
        self._episode = None
        self._last_action = None
        self.last_saved = None

    @property
    def control_freq(self) -> float:
        return float(self.env.control_freq)

    @property
    def cameras(self) -> dict:
        return self.env.cameras

    @property
    def is_recording(self) -> bool:
        return self._episode is not None

    def get_observation(self) -> dict:
        return self.env.get_observation()

    def step(self, action: dict) -> dict:
        observation = self.env.step(action)
        self._last_action = copy_action(action)
        if self._episode is not None:
            self._episode.append(observation, action)
        return observation

    def reset(self, options: dict | None = None) -> dict:
        options = dict(options or {})
        if self._episode is not None:
            episode, self._episode = self._episode, None
            if options.get("discard_episode"):
                episode.discard()
            else:
                self.last_saved = episode.save(self.output_dir, self._metadata())
        if options.get("force_reset") or self._last_action is None:
            observation = self.env.reset(options.get("initial_state"))
            self._last_action = None
        else:
            resend = copy_action(self._last_action)
            resend["source"] = "hold"
            observation = self.env.step(resend)
        if not options.get("skip_next_episode"):
            self.task_name = str(options.get("task_name") or "")
            self._episode = _Episode(self.scratch_dir, self.control_freq)
        return observation

    def _metadata(self) -> dict:
        return {
            **self.env.metadata(),
            "task_name": self.task_name,
            "episode_type": self.episode_type,
            "operator": self.operator,
            "env_loop_frequency": self.control_freq,
            "recorded_at": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
            "camera_info": {name: cam.info() for name, cam in self.env.cameras.items()},
        }

    def close(self):
        if self._episode is not None:
            self._episode.discard()
            self._episode = None


# ------------------------------------------------------------ speed limiter


class SpeedLimiter:
    """Bounds the per-step change of the commanded joint and gripper targets.

    The reference is the last commanded target; sync(observation) re-anchors
    it to the measured pose after a move the limiter did not command (a reset,
    or arms moved by hand while idle).
    """

    def __init__(self, env, *, max_joint_speed: float, max_gripper_speed: float):
        self.env = env
        period = 1.0 / float(env.control_freq)
        joint, gripper = max_joint_speed * period, max_gripper_speed * period
        self.max_delta = np.array([joint] * 6 + [gripper] + [joint] * 6 + [gripper])
        self._reference = None

    @property
    def control_freq(self) -> float:
        return float(self.env.control_freq)

    def get_observation(self) -> dict:
        return self.env.get_observation()

    def sync(self, observation: dict):
        self._reference = pack_state(observation)

    def step(self, action: dict) -> dict:
        target = pack_state(action)
        if self._reference is None:
            self._reference = pack_state(self.env.get_observation())
        delta = np.clip(target - self._reference, -self.max_delta, self.max_delta)
        limited = self._reference + delta
        self._reference = limited
        return self.env.step(unpack_action(limited, action.get("source")))

    def reset(self, options: dict | None = None) -> dict:
        observation = self.env.reset(options)
        self._reference = pack_state(observation)
        return observation


# ---------------------------------------------------------- policy chaining


def _chunk_actions(info: dict, horizon: int) -> list:
    """The first `horizon` per-step actions of info["action_chunk"]."""
    chunk = info.get("action_chunk")
    if not chunk:
        raise RuntimeError("the policy returned no action chunk")
    length = min(horizon, min(len(v) for v in chunk.values()))
    return [
        {key: np.array(value[i], copy=True) for key, value in chunk.items()}
        for i in range(length)
    ]


class SyncChunkingPolicy:
    """Runs one inference, executes the first `execute_horizon` actions of the
    returned chunk, then infers again."""

    def __init__(self, policy, execute_horizon: int):
        self.policy = policy
        self.execute_horizon = max(1, int(execute_horizon))
        self._queue = collections.deque()
        self._last_info = {}

    def get_action(self, observation):
        if not self._queue:
            _, info = self.policy.get_action(observation)
            self._queue.extend(_chunk_actions(info, self.execute_horizon))
            self._last_info = {"forward_time_ms": info.get("forward_time_ms")}
        return self._queue.popleft(), dict(self._last_info)

    def reset(self):
        self._queue.clear()
        return self.policy.reset()


class AsyncChunkingPolicy:
    """Executes chunks like SyncChunkingPolicy but requests the next chunk in
    a background thread `latency_steps` before the queue runs out, so the
    robot never waits for inference. The new chunk was predicted from an
    observation that is `n` steps old when it arrives, so its first `n`
    actions are skipped. A late chunk holds the last action (source "hold")
    for up to `max_wait_s` per step until it lands."""

    def __init__(
        self, policy, execute_horizon: int, latency_steps: int = 4, max_wait_s: float = 0.0
    ):
        self.policy = policy
        self.execute_horizon = max(1, int(execute_horizon))
        self.latency_steps = max(0, int(latency_steps))
        self.max_wait_s = max(0.0, float(max_wait_s))
        self._queue = collections.deque()
        self._pending = None  # (thread, holder)
        self._steps_since_request = 0
        self._last = None
        self._last_info = {}

    def _request(self, observation):
        holder = {}
        snapshot = dict(observation)

        def run():
            try:
                holder["result"] = self.policy.get_action(snapshot)
            except Exception as e:  # surfaced on the control thread by _collect
                holder["error"] = e

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        self._pending = (thread, holder)
        self._steps_since_request = 0

    def _collect(self, timeout) -> bool:
        thread, holder = self._pending
        thread.join(timeout=timeout)
        if thread.is_alive():
            return False
        self._pending = None
        if "error" in holder:
            raise holder["error"]
        _, info = holder["result"]
        chunk = _chunk_actions(info, self.execute_horizon)
        skip = min(self._steps_since_request, len(chunk) - 1)
        self._queue.clear()
        self._queue.extend(chunk[skip:])
        self._last_info = {"forward_time_ms": info.get("forward_time_ms")}
        return True

    def get_action(self, observation):
        if self._pending is not None:
            self._steps_since_request += 1
            self._collect(timeout=0.0)
        if not self._queue and self._pending is None:
            self._request(observation)
            self._collect(timeout=None)  # nothing to execute yet: wait for the first chunk
        elif self._pending is None and len(self._queue) <= self.latency_steps:
            self._request(observation)
        if not self._queue and not self._collect(timeout=self.max_wait_s):
            if self._last is not None:
                hold = copy_action(self._last)
            else:
                hold = hold_action_from_proprio(observation)
            hold["source"] = "hold"
            return hold, {**self._last_info, "chunk_late": True}
        action = self._queue.popleft()
        self._last = copy_action(action)
        return action, dict(self._last_info)

    def reset(self):
        if self._pending is not None:
            self._pending[0].join(timeout=5.0)
            self._pending = None
        self._queue.clear()
        self._last = None
        return self.policy.reset()


class LowPassFilterPolicy:
    """Smooths the commanded targets with an exponentially weighted average of
    the last `k` targets (weights alpha^0, alpha^1, ..., normalized)."""

    def __init__(self, policy, k: int = 3, alpha: float = 0.5):
        self.policy = policy
        self.k = max(1, int(k))
        self.alpha = float(alpha)
        self._history = collections.deque(maxlen=self.k)

    def get_action(self, observation):
        action, info = self.policy.get_action(observation)
        self._history.appendleft(pack_state(action))
        weights = self.alpha ** np.arange(len(self._history))
        filtered = np.tensordot(weights / weights.sum(), np.stack(self._history), axes=1)
        return unpack_action(filtered, action.get("source")), info

    def reset(self):
        self._history.clear()
        return self.policy.reset()


def make_chunked_policy(
    policy,
    *,
    execute_horizon: int,
    async_chunking: bool = False,
    latency_steps: int = 4,
    control_freq: float = 30.0,
    low_pass: bool = True,
):
    """Execute `execute_horizon` steps of each predicted chunk, optionally
    prefetching the next chunk, then low-pass filter (k=3, alpha=0.5)."""
    if async_chunking:
        policy = AsyncChunkingPolicy(
            policy, execute_horizon, latency_steps=latency_steps, max_wait_s=0.5 / control_freq
        )
    else:
        policy = SyncChunkingPolicy(policy, execute_horizon)
    if low_pass:
        policy = LowPassFilterPolicy(policy, k=3, alpha=0.5)
    return policy


# --------------------------------------------------------- human takeover


class HoldReleaseToggle:
    """A hold-then-release gesture on one button: holding it for `hold_secs`
    arms the gesture, releasing it then toggles `latched`. Shorter presses
    (accidental taps) do nothing."""

    def __init__(self, hold_secs: float):
        self.hold_secs = float(hold_secs)
        self.latched = False
        self._press_t = None
        self._armed = False

    def update(self, pressed: bool) -> dict:
        now = time.monotonic()
        toggled = False
        if pressed:
            if self._press_t is None:
                self._press_t = now
            if not self._armed and now - self._press_t >= self.hold_secs:
                self._armed = True
        elif self._press_t is not None:
            if self._armed:
                self.latched = not self.latched
                toggled = True
            self._press_t = None
            self._armed = False
        return {
            "holding": bool(pressed),
            "armed": self._armed,
            "latched": self.latched,
            "toggled": toggled,
        }

    def reset(self):
        self.latched = False
        self._press_t = None
        self._armed = False


class InterventionPolicy:
    """Human takeover through a TeleopDevice, as the outermost policy wrapper.

    States, reported as info["intervention_state"] after each tick:

        policy_control  the inner policy drives; a sync gesture (hold the
                        button for `hold_secs`, release) starts a takeover
        reverse_sync    the robot holds its pose while the leader arms are
                        servoed to it; within `proximity_deg` on every joint
                        the operator gets control (a second gesture meanwhile
                        aborts back to policy control)
        leader_control  the robot follows the leader arms (actions tagged
                        "human"); the gesture hands control back and releases
                        the leaders to gravity compensation

    The pause and discard buttons are reported as rising edges in
    info["pause_toggle"] and info["discard_button"].
    """

    leader_arms_enabled = True
    STATES = ("policy_control", "reverse_sync", "leader_control")

    def __init__(
        self, policy, teleop: TeleopDevice, *, proximity_deg: float = 6.0, hold_secs: float = 2.0
    ):
        self.policy = policy
        self.teleop = teleop
        self.proximity_rad = np.deg2rad(float(proximity_deg))
        self.gesture = HoldReleaseToggle(hold_secs)
        self.state = "policy_control"
        self._hold_action = None  # the pose held during reverse sync (the takeover anchor)
        self._last_action = None  # the last policy action, the default anchor
        self._prev_buttons = dict.fromkeys(BUTTONS, False)

    # ----- the surface the session uses ------------------------------------------

    def reset(self):
        self.release_human()
        self._last_action = None
        self._prev_buttons = dict.fromkeys(BUTTONS, False)
        return self.policy.reset()

    def in_takeover(self) -> bool:
        return self.state != "policy_control"

    def release_human(self):
        """Back to policy control; the leaders go limp."""
        self.state = "policy_control"
        self._hold_action = None
        self.gesture.reset()
        self.teleop.release()

    def clear_anchor(self):
        """Forget the last policy action (after a homing it would be stale)."""
        self._last_action = None

    def reset_gesture(self):
        self.gesture.reset()

    # ----- the control tick -------------------------------------------------------

    def _edges(self, buttons: dict) -> dict:
        edges = {}
        for name in BUTTONS:
            pressed = bool(buttons.get(name, False))
            edges[name] = pressed and not self._prev_buttons.get(name, False)
            self._prev_buttons[name] = pressed
        return edges

    def _anchor(self, observation: dict) -> dict:
        if self._last_action is not None:
            hold = copy_action(self._last_action)
        else:
            hold = hold_action_from_proprio(observation)
        hold["source"] = "hold"
        return hold

    def get_action(self, observation):
        pose, buttons = self.teleop.read()
        gesture = self.gesture.update(bool(buttons.get("sync", False)))
        edges = self._edges(buttons)
        info = {}
        if self.state == "policy_control":
            if gesture["latched"]:
                self._hold_action = self._anchor(observation)
                self.state = "reverse_sync"
                action = copy_action(self._hold_action)
            else:
                action, info = self.policy.get_action(observation)
                action.setdefault("source", "policy")
                self._last_action = copy_action(action)
        elif self.state == "reverse_sync":
            if not gesture["latched"]:
                self.release_human()
                action = hold_action_from_proprio(observation)
                action["source"] = "hold"
            else:
                target = pack_state(self._hold_action)
                self.teleop.servo_to(target)
                joints = np.r_[0:6, 7:13]
                if np.max(np.abs(np.asarray(pose)[joints] - target[joints])) <= self.proximity_rad:
                    self.state = "leader_control"
                    self.teleop.release()
                action = copy_action(self._hold_action)
        else:  # leader_control
            if not gesture["latched"]:
                self.release_human()
                action = hold_action_from_proprio(observation)
                action["source"] = "hold"
            else:
                action = unpack_action(pose, source="human")
        info = {
            **info,
            "intervention_state": self.state,
            "intervention_active": self.state != "policy_control",
            "sync_gesture": gesture,
            "pause_toggle": edges["pause"],
            "discard_button": edges["discard"],
        }
        return action, info


# ---------------------------------------------------------------- assembly


def make_recording_env(base_env: RobotEnv, output_dir, *, operator: str):
    """Wrap the base env with the episode recorder and the speed limiter.

    Returns (env, recorder): env is the outermost wrapper the session steps.
    """
    recorder = EpisodeRecorder(base_env, output_dir, operator=operator, episode_type="failrecover")
    env = SpeedLimiter(
        recorder,
        max_joint_speed=base_env.max_joint_speed,
        max_gripper_speed=base_env.max_gripper_speed,
    )
    return env, recorder


def teleop_error(teleop: TeleopDevice, timeout: float = 5.0) -> str | None:
    """None if the teleop device answers one read, else the error text.

    The wrapper reads the leaders on every control step; a device that blocks
    would wedge the loop (and Stop with it), so probe once with a deadline.
    """
    probe = {}

    def _probe():
        try:
            pose, buttons = teleop.read()
            np.asarray(pose, dtype=np.float64).reshape(14)
            dict(buttons)
            probe["ok"] = True
        except Exception as e:
            probe["err"] = e

    thread = threading.Thread(target=_probe, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if probe.get("ok"):
        return None
    return str(probe.get("err", "timeout"))


@dataclass
class RobotStack:
    backend: RobotBackend
    base_env: RobotEnv  # the backend's env (observations, cameras)
    env: Any  # outermost env wrapper (speed limiter) the session steps
    recorder: EpisodeRecorder  # the episode recorder inside env
    policy: Any  # outermost policy wrapper (intervention or leaderless)
    pausable: Any  # wrappers.PausableHoldPolicy
    recover_policy: Any | None  # chunked recovery policy, or None
    teleop: TeleopDevice | None
    policy_server: str  # task-policy URL actually used

    def close(self):
        self.recorder.close()
        if self.teleop is not None:
            self.teleop.close()
        self.base_env.close()
        self.backend.close()


def build_stack(
    backend: RobotBackend,
    *,
    session_dir: Path,
    operator: str,
    control_freq: float = 30.0,
    policy_server: str | None = None,
    instruction: str = "",
    execute_horizon: int = 30,
    async_chunking: bool = False,
    policy_latency_steps: int = 4,
    low_pass: bool = True,
    leader_arms: bool = True,
    proximity_deg: float = 6.0,
    sync_hold_secs: float = 2.0,
    recover_policy_server: str = "",
    recover_timeout: float = 20.0,
) -> RobotStack:
    """Bring up the env and policy stacks on `backend`; raises StackError when not ready."""
    from .wrappers import LeaderlessPolicyWrapper, PausableHoldPolicy

    base_env = backend.make_env(control_freq=control_freq)
    env, recorder = make_recording_env(base_env, Path(session_dir) / "success", operator=operator)

    url = backend.policy_server(policy_server)
    if not url:
        raise StackError("no task-policy server: pass --policy-server http://host:port")
    _preflight("task", url)
    policy = HttpPolicyClient(
        server=url,
        instruction=instruction,
        action_bounds=base_env.action_bounds(),
        session_id="yam-failrecover",
    )
    policy = make_chunked_policy(
        policy,
        execute_horizon=execute_horizon,
        async_chunking=async_chunking,
        latency_steps=policy_latency_steps,
        control_freq=control_freq,
        low_pass=low_pass,
    )
    pausable = PausableHoldPolicy(policy)

    teleop = backend.make_teleop() if leader_arms else None
    if teleop is None:
        outer = LeaderlessPolicyWrapper(pausable)
        print(
            "leader arms disabled — policy-only mode (no reverse-sync "
            "takeover or human demo recording)"
        )
    else:
        error = teleop_error(teleop)
        if error is not None:
            raise StackError(
                f"the leader arms do not answer ({error}). The control loop would hang "
                "without them. Start them first, or pass --no-leader-arm."
            )
        outer = InterventionPolicy(
            pausable, teleop, proximity_deg=proximity_deg, hold_secs=sync_hold_secs
        )

    recover_policy = None
    if recover_policy_server:
        _preflight("recover", recover_policy_server)
        recover_policy = HttpPolicyClient(
            server=recover_policy_server,
            instruction="",
            action_bounds=base_env.action_bounds(),
            session_id="yam-failrecover-recover",
            request_timeout=recover_timeout,
        )
        recover_policy = make_chunked_policy(
            recover_policy, execute_horizon=execute_horizon, low_pass=low_pass
        )
        print(f"recover policy: {recover_policy_server}")

    return RobotStack(
        backend=backend,
        base_env=base_env,
        env=env,
        recorder=recorder,
        policy=outer,
        pausable=pausable,
        recover_policy=recover_policy,
        teleop=teleop,
        policy_server=url,
    )


def _preflight(name: str, url: str):
    error = check_server(url)
    if error is not None:
        raise StackError(
            f"{name} policy server {url} failed its health check ({error}) — "
            "start it first or fix the URL. For a remote host, check the "
            "tunnel/firewall and NO_PROXY."
        )
    print(f"{name} policy server healthy: {url}")

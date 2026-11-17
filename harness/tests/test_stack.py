# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The robot-agnostic stack on the simulated station: recorder semantics,
speed limiter, chunking, low-pass filter and the takeover state machine."""

import json
import time

import numpy as np

from failrecover import sim, stack
from failrecover.robot import hold_action_from_proprio, pack_state, unpack_action


def _hold(env, source="policy"):
    action = hold_action_from_proprio(env.get_observation())
    action["source"] = source
    return action


def test_recorder_reset_protocol(tmp_path):
    env = sim.SimRobotEnv(pace=0.0)
    recorder = stack.EpisodeRecorder(env, tmp_path / "success", operator="test")
    assert not recorder.is_recording
    # Nothing commanded yet: a plain reset homes and opens an episode.
    obs = recorder.reset(options={"task_name": "draw a tile"})
    assert recorder.is_recording and recorder.task_name == "draw a tile"
    for _ in range(5):
        action = unpack_action(pack_state(obs) + 0.01, source="policy")
        obs = recorder.step(action)
    # A discard drops the episode; without force_reset the last action is
    # re-sent instead of homing, so the cut causes no motion.
    recorder.reset(options={"discard_episode": True, "skip_next_episode": True})
    assert not recorder.is_recording
    assert not (tmp_path / "success").exists() or not list((tmp_path / "success").iterdir())
    assert np.allclose(env.target, pack_state(action))
    # Four human frames saved into another bucket, homing afterwards; the
    # annotation can change while the episode is open.
    recorder.reset(options={"task_name": "recover"})
    for _ in range(4):
        obs = recorder.step(_hold(env, "human"))
    recorder.output_dir = tmp_path / "recover"
    recorder.task_name = "stack the tiles"
    recorder.reset(options={"skip_next_episode": True, "force_reset": True})
    episodes = list((tmp_path / "recover").iterdir())
    assert len(episodes) == 1 and np.allclose(env.qpos, sim.HOME_14)
    ep = episodes[0]
    assert np.load(ep / "timestamp.npy").shape == (4,)
    assert np.load(ep / "left-joint_pos.npy").shape == (4, 6)
    assert np.load(ep / "right-gripper_pos.npy").shape == (4, 1)
    assert np.load(ep / "action-left-pos.npy").shape == (4, 7)
    assert json.loads((ep / "action-source.json").read_text()) == ["human"] * 4
    assert sorted(p.name for p in ep.glob("*.mp4")) == sorted(
        f"{cam}_camera-images-rgb.mp4" for cam in ("top", "bottom", "left", "right")
    )
    meta = json.loads((ep / "metadata.json").read_text())
    assert meta["task_name"] == "stack the tiles" and meta["env_loop_frequency"] == 30.0
    assert meta["operator"] == "test" and meta["num_steps"] == 4 and meta["simulated"] is True
    assert set(meta["camera_info"]) == {"top", "bottom", "left", "right"}
    # An empty episode leaves nothing behind.
    recorder.reset(options={"task_name": "empty"})
    recorder.reset(options={"skip_next_episode": True})
    assert len(list((tmp_path / "recover").iterdir())) == 1
    assert not list((tmp_path / ".recording").iterdir())


def test_speed_limiter_bounds_each_step_and_resyncs(tmp_path):
    env = sim.SimRobotEnv(pace=0.0)
    recorder = stack.EpisodeRecorder(env, tmp_path / "success", operator="test")
    limiter = stack.SpeedLimiter(recorder, max_joint_speed=0.3, max_gripper_speed=3.0)
    limiter.reset(options={"skip_next_episode": True, "force_reset": True})
    far = unpack_action(np.concatenate([[1.0] * 6, [0.0], [1.0] * 6, [0.0]]), source="policy")
    limiter.step(far)
    assert np.allclose(env.target[:6], 0.01) and np.isclose(env.target[6], 0.9)
    limiter.step(far)
    assert np.allclose(env.target[:6], 0.02) and np.isclose(env.target[6], 0.8)
    # Arms moved by hand while idle: sync re-anchors the reference, so a hold holds.
    env.qpos[:] = 0.5
    obs = env.get_observation()
    limiter.sync(obs)
    limiter.step(hold_action_from_proprio(obs))
    assert np.allclose(env.target, 0.5)


class _ChunkPolicy:
    """Returns chunks whose first joint reads <call>*100 + <step>."""

    def __init__(self, horizon=6, delay=0.0):
        self.calls, self.resets, self.horizon, self.delay = 0, 0, horizon, delay

    def get_action(self, observation):
        self.calls += 1
        time.sleep(self.delay)
        rows = np.zeros((self.horizon, 14))
        rows[:, 0] = self.calls * 100.0 + np.arange(self.horizon)
        chunk = {
            "left_joint_pos": rows[:, 0:6],
            "left_gripper_pos": rows[:, 6:7],
            "right_joint_pos": rows[:, 7:13],
            "right_gripper_pos": rows[:, 13:14],
        }
        first = {key: value[0] for key, value in chunk.items()}
        return first, {"action_chunk": chunk, "forward_time_ms": 1.0}

    def reset(self):
        self.resets += 1
        return {}


def _first_joint(policy, n):
    return [float(policy.get_action({})[0]["left_joint_pos"][0]) for _ in range(n)]


def test_sync_chunking_executes_the_horizon_then_requeries():
    inner = _ChunkPolicy(horizon=6)
    policy = stack.SyncChunkingPolicy(inner, execute_horizon=4)
    assert _first_joint(policy, 6) == [100, 101, 102, 103, 200, 201] and inner.calls == 2
    policy.reset()
    assert inner.resets == 1 and _first_joint(policy, 1) == [300]


def test_async_chunking_prefetches_and_skips_the_stale_steps():
    inner = _ChunkPolicy(horizon=8, delay=0.2)
    policy = stack.AsyncChunkingPolicy(inner, execute_horizon=8, latency_steps=2, max_wait_s=1.0)
    # The second chunk is requested with two actions left; it lands two steps
    # later, so its first two (stale) actions are skipped.
    expected = [100, 101, 102, 103, 104, 105, 106, 107, 202, 203, 204, 205, 206, 207]
    assert _first_joint(policy, 14) == expected
    policy.reset()
    assert inner.resets == 1


def test_async_chunking_holds_when_the_chunk_is_late():
    inner = _ChunkPolicy(horizon=2, delay=0.2)
    policy = stack.AsyncChunkingPolicy(inner, execute_horizon=2, latency_steps=1, max_wait_s=0.0)
    assert _first_joint(policy, 2) == [100, 101]
    action, info = policy.get_action({})
    assert action["source"] == "hold" and info["chunk_late"] and action["left_joint_pos"][0] == 101
    time.sleep(0.3)
    assert _first_joint(policy, 1) == [201]  # one stale step skipped after the hold


def test_low_pass_filter_is_a_weighted_average_of_recent_targets():
    class _Const:
        values = iter([0.0, 1.0, 1.0, 1.0])

        def get_action(self, observation):
            return unpack_action(np.full(14, next(self.values)), source="policy"), {}

        def reset(self):
            return {}

    policy = stack.LowPassFilterPolicy(_Const(), k=3, alpha=0.5)
    outs = _first_joint(policy, 4)
    assert np.allclose(outs, [0.0, 1.0 / 1.5, 1.5 / 1.75, 1.0])


def test_hold_release_toggle_ignores_taps():
    gesture = stack.HoldReleaseToggle(hold_secs=0.05)
    assert gesture.update(True)["armed"] is False
    assert gesture.update(False)["latched"] is False  # a tap
    gesture.update(True)
    time.sleep(0.07)
    assert gesture.update(True)["armed"] is True
    done = gesture.update(False)
    assert done["latched"] is True and done["toggled"] is True


class _HoldPolicy:
    def get_action(self, observation):
        return hold_action_from_proprio(observation), {"forward_time_ms": 1.0}

    def reset(self):
        return {}


def _gesture(policy, leaders, obs, hold=0.08):
    leaders.press("sync", True)
    policy.get_action(obs)
    time.sleep(hold)
    policy.get_action(obs)
    leaders.press("sync", False)
    return policy.get_action(obs)


def test_intervention_policy_state_machine():
    env = sim.SimRobotEnv(pace=0.0)
    leaders = sim.SimLeaderArms()
    policy = stack.InterventionPolicy(_HoldPolicy(), leaders, proximity_deg=6.0, hold_secs=0.05)
    obs = env.reset()
    action, info = policy.get_action(obs)
    assert info["intervention_state"] == "policy_control" and action["source"] == "policy"
    # The robot sits away from the leaders when the operator takes over: the
    # robot holds its last policy action while the leaders are servoed to it.
    env.qpos[:6] = 0.5
    obs = env.get_observation()
    policy.get_action(obs)
    action, info = _gesture(policy, leaders, obs)
    assert info["intervention_state"] == "reverse_sync" and action["source"] == "hold"
    assert np.allclose(pack_state(action)[:6], 0.5)
    states = [policy.get_action(obs)[1]["intervention_state"] for _ in range(6)]
    assert states[-1] == "leader_control" and policy.in_takeover()
    assert np.allclose(leaders.qpos["left"][:6], 0.5, atol=np.deg2rad(6) + 1e-9)
    assert leaders.released == 1  # released to gravity compensation at takeover
    leaders.nudge(0.1)
    action, info = policy.get_action(obs)
    assert action["source"] == "human" and info["intervention_state"] == "leader_control"
    assert np.isclose(action["left_joint_pos"][0], leaders.qpos["left"][0])
    # Buttons arrive as rising edges.
    leaders.press("pause", True)
    assert policy.get_action(obs)[1]["pause_toggle"] is True
    assert policy.get_action(obs)[1]["pause_toggle"] is False
    leaders.press("pause", False)
    leaders.press("discard", True)
    assert policy.get_action(obs)[1]["discard_button"] is True
    leaders.press("discard", False)
    # The second gesture hands control back.
    action, info = _gesture(policy, leaders, obs)
    assert info["intervention_state"] == "policy_control" and not policy.in_takeover()
    assert action["source"] == "hold"
    # A takeover abandoned during reverse sync, and a forced release.
    _, info = _gesture(policy, leaders, obs)
    assert info["intervention_state"] == "reverse_sync"
    _, info = _gesture(policy, leaders, obs)
    assert info["intervention_state"] == "policy_control"
    _, info = _gesture(policy, leaders, obs)
    assert info["intervention_state"] == "reverse_sync"
    policy.release_human()
    assert not policy.in_takeover()
    assert policy.get_action(obs)[1]["intervention_state"] == "policy_control"

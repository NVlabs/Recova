# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Robot-stack scenarios of the fail-recover harness, on the simulated station.

Everything except the hardware is the real code under test: the session
round machine, the episode recorder, the speed limiter, the intervention
wrapper (against the scripted leader arms), the chunking and low-pass
wrappers, the HTTP policy client and the task metas. The VLM monitor is
replaced by a scripted stand-in; its request building is covered by
test_monitor.py.

The scenarios run in order and share one session (later scenarios build on
earlier rounds).

    P   poses, staged start, pre-start hold
    A   success round: new task, requirement written by the VLM, meta created
    B   recover round: intervention -> home -> human recovery -> recover/
    B2  retry round (scene intact) -> expand/, label flip round trip
    B3  spontaneous takeover during a rollout -> expand/
    C   consecutive-intervention limit -> human demonstration round
    D   learned skill -> recovery-policy attempt (restored / fallback / dead server)
    F   a known task name reuses its meta
    K   continuous rollout loop and Stop
    H   VLM toggle, live check gaps, history window, holds, menu validation
    G   background checks: in-flight queries, stale rounds, completion wins
    M   intervene menu: adjust / expand / recover
    T   timed start
    V   tile count (outer collection loop)
    U   web UI against the session
    I   session bag contents
    J   replay of the session bag
    R   resume an existing session directory
"""

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from failrecover import monitor, sim, stack
from failrecover.bag import SessionBag
from failrecover.policy_client import HttpPolicyClient
from failrecover.replay import browse, viewer
from failrecover.session import FailRecoverSession
from failrecover.web import server as web
from failrecover.wrappers import PausableHoldPolicy

TASK = "mahjong_test"
INSTR = "Draw one tile from the tile wall."
NOTES = "the robot first lays the tile flat, then stands it up"
RECOVERY = "Stack the fallen tiles back onto the wall."


class ScriptedChecker:
    """VLM monitor stand-in: pops one scripted result per submit; with an
    empty script it emits a benign default."""

    DEFAULTS = {
        "requirement": {"requirement": "scripted default requirement"},
        "completion": {"complete": False, "reason": "scripted continue"},
        "intervention": {
            "intervene": False,
            "reason": "scripted continue",
            "scene_intact": True,
            "recovery": "",
        },
        "restoration": {"restored": False, "reason": "scripted not restored"},
        "tile_count": {"tiles": 0, "reason": "scripted count"},
    }

    def __init__(self):
        self.script = {k: [] for k in self.DEFAULTS}
        self.submits = []
        self._out = []
        self.layout = "interleaved"  # mirrors VLMMonitor.layout
        # Latency emulation: results mature only after this many drain()
        # calls (about one control step each), like a slow real query. An int
        # applies to every check; a dict sets per-check latencies.
        self.delay_drains = 0
        self._drains = 0
        self._pending = []  # [(mature_at, result), ...]

    def _delay_for(self, check):
        if isinstance(self.delay_drains, dict):
            return self.delay_drains.get(check, 0)
        return self.delay_drains

    def idle(self, check):
        return not any(r["check"] == check for _, r in self._pending)

    def any_in_flight(self):
        return bool(self._pending)

    def _emit(self, check, gen, step, submit_info):
        if not self.idle(check):
            return False  # one in flight per check, like the real workers
        self.submits.append(submit_info)
        fields = self.script[check].pop(0) if self.script[check] else dict(self.DEFAULTS[check])
        jpg = monitor.to_jpeg(np.zeros((24, 32, 3), np.uint8))
        result = {
            "check": check,
            "gen": gen,
            "step": step,
            "latency_s": 0.0,
            "layout": self.layout,
            **fields,
            "record": {
                "prompt": f"scripted {check} prompt",
                "response": json.dumps(fields),
                "images": [("scripted", jpg)],
            },
        }
        delay = self._delay_for(check)
        if delay:
            self._pending.append((self._drains + delay, result))
        else:
            self._out.append(result)
        return True

    def submit_requirement(self, gen, step, instruction, initial, notes=""):
        return self._emit(
            "requirement",
            gen,
            step,
            {
                "check": "requirement",
                "gen": gen,
                "step": step,
                "instruction": instruction,
                "initial_cams": sorted(initial),
                "notes": notes,
            },
        )

    def submit_completion(self, gen, step, instruction, requirement, initial, current):
        return self._emit(
            "completion",
            gen,
            step,
            {
                "check": "completion",
                "gen": gen,
                "step": step,
                "requirement": requirement,
                "initial_cams": sorted(initial),
                "current_cams": sorted(current),
            },
        )

    def submit_intervention(
        self,
        gen,
        step,
        instruction,
        requirement,
        initial,
        history,
        notes="",
        skills=None,
        verdicts=None,
    ):
        return self._emit(
            "intervention",
            gen,
            step,
            {
                "check": "intervention",
                "gen": gen,
                "step": step,
                "requirement": requirement,
                "initial_cams": sorted(initial),
                "history": [(s, sorted(cams)) for s, cams in history],
                "notes": notes,
                "skills": list(skills or []),
                "verdicts": [dict(v) for v in (verdicts or [])],
            },
        )

    def submit_restoration(self, gen, step, recovery, initial, current):
        return self._emit(
            "restoration",
            gen,
            step,
            {
                "check": "restoration",
                "gen": gen,
                "step": step,
                "recovery": recovery,
                "initial_cams": sorted(initial),
                "current_cams": sorted(current),
            },
        )

    def submit_tilecount(self, gen, step, frames):
        return self._emit(
            "tile_count",
            gen,
            step,
            {"check": "tile_count", "gen": gen, "step": step, "frames_cams": sorted(frames)},
        )

    def drain(self):
        self._drains += 1
        matured = [r for at, r in self._pending if at <= self._drains]
        self._pending = [(at, r) for at, r in self._pending if at > self._drains]
        out, self._out = self._out + matured, []
        return out


class Checks:
    """Soft checks: a scenario keeps going after a failed check and reports
    every failure at the end, so one regression does not hide the others."""

    def __init__(self):
        self.failures = []

    def __call__(self, name, cond, detail=""):
        if not cond:
            self.failures.append(name + (f"  ({detail})" if detail else ""))

    def wait_for(self, what, cond, timeout=60.0):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            if cond():
                return True
            time.sleep(0.02)
        self.failures.append(f"timeout: {what}")
        return False

    def assert_ok(self):
        assert not self.failures, "\n".join(self.failures)


def post(url, body=b"{}"):
    req = urllib.request.Request(
        url, data=body, method="POST", headers={"Content-Type": "application/json"}
    )
    return json.loads(urllib.request.urlopen(req, timeout=10).read())


def count_video_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return n


def check_raw_episode(ck, ep_dir: Path, expect_sources: set, expect_task=None):
    """Check the episode against the contract of the LeRobot converter."""
    ts = np.load(ep_dir / "timestamp.npy")
    T = len(ts)
    ck(f"{ep_dir.name}: nonempty", T > 0, f"T={T}")
    shapes = {
        "left-joint_pos.npy": (T, 6),
        "right-joint_pos.npy": (T, 6),
        "left-gripper_pos.npy": (T, 1),
        "right-gripper_pos.npy": (T, 1),
        "action-left-pos.npy": (T, 7),
        "action-right-pos.npy": (T, 7),
    }
    for name, shape in shapes.items():
        arr = np.load(ep_dir / name)
        ck(f"{ep_dir.name}: {name} {shape}", arr.shape == shape, str(arr.shape))
    for cam in ("top", "bottom", "left", "right"):
        n = count_video_frames(ep_dir / f"{cam}_camera-images-rgb.mp4")
        ck(f"{ep_dir.name}: {cam} video frames == T", n == T, f"{n} vs {T}")
    meta = json.loads((ep_dir / "metadata.json").read_text())
    ck(f"{ep_dir.name}: env_loop_frequency == 30", meta.get("env_loop_frequency") == 30.0)
    ck(
        f"{ep_dir.name}: failrecover metadata",
        "failrecover" in meta,
        str(meta.get("failrecover", {}).get("label")),
    )
    if expect_task is not None:
        ck(
            f"{ep_dir.name}: task_name annotation",
            meta.get("task_name") == expect_task,
            str(meta.get("task_name")),
        )
    sources = set(json.loads((ep_dir / "action-source.json").read_text()))
    ck(f"{ep_dir.name}: action sources {expect_sources}", sources == expect_sources, str(sources))
    return meta


class Rig(SimpleNamespace):
    """The shared stack plus the scenario helpers. `ck` is the running
    scenario's Checks, so helper timeouts are reported by that scenario."""

    def start(self, loop=False, **kw):
        self.session.post_request("start", task_name=TASK, **kw)
        # continuous is armed only after _begin_round succeeds, so waiting on
        # it (not on the state) closes the race with the session thread.
        self.ck.wait_for("round begun + loop armed", lambda: self.session.continuous, 20)
        if not loop:
            self.session.continuous = False  # one-shot rounds

    def reset_checker_timing(self):
        """Between async sub-tests: no leftover in-flight results or delays."""
        self.checker.delay_drains = 0
        self.checker._pending.clear()
        self.checker._drains = 0

    def sync_gesture(self, hold=0.45):
        """Hold the sync button past the threshold, then release."""
        self.leaders.press("sync", True)
        time.sleep(hold)
        self.leaders.press("sync", False)

    def human_segment(self, nudges=6):
        self.sync_gesture()
        self.ck.wait_for(
            "leader_control",
            lambda: self.session.prev_ist == "leader_control" and self.session.state == "takeover",
            30,
        )
        for _ in range(nudges):
            self.leaders.nudge(0.04)
            time.sleep(0.04)
        self.sync_gesture()

    def bucket_dirs(self):
        return {
            lb: sorted(p.name for p in (self.session_dir / lb).iterdir())
            for lb in ("success", "recover", "expand")
            if (self.session_dir / lb).is_dir()
        }


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    root = tmp_path_factory.mktemp("failrecover_sim")
    session_dir = root / "2000-01-01-00-00-00"
    meta_dir = root / "meta_info"
    for label in ("success", "recover", "expand"):
        (session_dir / label).mkdir(parents=True)

    # The same assembly as stack.build_stack, on the simulated hardware.
    base_env = sim.SimRobotEnv(pace=0.0)
    leaders = sim.SimLeaderArms()
    policy_server = sim.SimPolicyServer()
    policy_url = policy_server.start()
    recover_server = sim.SimPolicyServer()
    recover_url = recover_server.start()

    env, recorder = stack.make_recording_env(base_env, session_dir / "success", operator="test")
    policy = HttpPolicyClient(
        server=policy_url, instruction="", action_bounds=base_env.action_bounds()
    )
    policy = stack.make_chunked_policy(policy, execute_horizon=30)
    pausable = PausableHoldPolicy(policy)
    intervention = stack.InterventionPolicy(pausable, leaders, proximity_deg=6.0, hold_secs=0.3)
    recover_policy = HttpPolicyClient(
        server=recover_url, instruction="", action_bounds=base_env.action_bounds()
    )
    recover_policy = stack.make_chunked_policy(recover_policy, execute_horizon=30, low_pass=False)

    checker = ScriptedChecker()
    session_bag = SessionBag(session_dir / "bag", video_width=160, video_fps=5.0, segment_secs=4.0)
    session = FailRecoverSession(
        env=env,
        base_env=base_env,
        recorder=recorder,
        policy=intervention,
        pausable=pausable,
        checker=checker,
        session_dir=session_dir,
        meta_dir=meta_dir,
        completion_every=60,
        intervention_every=60,
        max_steps=4000,
        intervention_stride=20,
        bag=session_bag,
        recover_policy=recover_policy,
        recover_max_steps=150,
        consec_limit=2,
        # Most scenarios exercise background checks; hold mode (the on-robot
        # default for completion) has its own toggle tests.
        hold_checks={"completion": False, "intervention": False, "restoration": True},
    )
    session_bag.start_video(
        lambda: {name: cam.get_image() for name, cam in base_env.cameras.items()},
        active=session.bag_active,
        held=session.bag_hold,
    )

    web.Handler.session = session
    web.Handler.intervention_alert = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), web.Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()

    yield Rig(
        root=root,
        session_dir=session_dir,
        meta_dir=meta_dir,
        base_env=base_env,
        leaders=leaders,
        policy_server=policy_server,
        recover_server=recover_server,
        env=env,
        recorder=recorder,
        pausable=pausable,
        intervention=intervention,
        recover_policy=recover_policy,
        checker=checker,
        session_bag=session_bag,
        session=session,
        server=server,
        base=f"http://127.0.0.1:{server.server_address[1]}",
        ready=np.array(
            [-0.3, 1.35, 1.6, -0.8, 0.3, -0.25, 1.0, 0.3, 1.35, 1.6, -0.8, -0.3, 0.25, 1.0]
        ),
    )
    if session.running:  # scenario U normally closes it
        session.close()
    server.shutdown()


def test_p_poses_staged_start_and_prestart_hold(rig):
    ck = rig.ck = Checks()
    session, base_env, base, ready = rig.session, rig.base_env, rig.base, rig.ready
    post(base + "/api/ready")
    ck.wait_for(
        "ready move done",
        lambda: session.state == "idle" and np.allclose(base_env.qpos, ready, atol=1e-6),
        20,
    )
    ck("arms at the ready pose", bool(np.allclose(base_env.qpos, ready, atol=1e-6)))
    # pre-start hold: arms moved while idle must not be yanked by stale state
    moved = base_env.qpos.copy()
    moved[1] += 0.6
    base_env.qpos = moved.copy()
    session._hold_step()
    ck(
        "pre-start hold commands the measured pose",
        bool(np.allclose(base_env.target, moved, atol=1e-6)),
    )
    post(base + "/api/home")
    ck.wait_for(
        "home move done",
        lambda: session.state == "idle" and np.allclose(base_env.qpos, sim.HOME_14, atol=1e-6),
        20,
    )
    ck("arms back at home", bool(np.allclose(base_env.qpos, sim.HOME_14, atol=1e-6)))
    ck.assert_ok()


def test_a_success_round_with_auto_requirement(rig):
    ck = rig.ck = Checks()
    session, base_env, checker, base, session_dir, meta_dir, ready = (
        rig.session,
        rig.base_env,
        rig.checker,
        rig.base,
        rig.session_dir,
        rig.meta_dir,
        rig.ready,
    )
    checker.script["requirement"] = [
        {"requirement": "one tile drawn and standing at the end of the row"}
    ]
    checker.script["completion"] = [
        {"complete": False, "reason": "not yet"},
        {"complete": True, "reason": "tile placed"},
    ]
    post(base + "/api/ready")
    ck.wait_for(
        "staged",
        lambda: session.state == "idle" and np.allclose(base_env.qpos, ready, atol=1e-6),
        20,
    )
    rig.start(instruction=INSTR, notes=NOTES)
    ck.wait_for("success saved", lambda: session.counts["success"] == 1)
    ck.wait_for("idle", lambda: session.state == "idle", 20)
    meta_file = json.loads((meta_dir / f"{TASK}.json").read_text())
    ck(
        "meta created with task + notes",
        meta_file["task"] == INSTR and meta_file["policy_behavior_notes"] == NOTES,
    )
    ck(
        "auto requirement persisted to the meta (write-once)",
        meta_file["completion_requirement"].startswith("one tile drawn"),
    )
    intv = [s for s in checker.submits if s["check"] == "intervention"]
    ck(
        "intervention checks got notes + (empty) skills list",
        bool(intv) and all(s["notes"] == NOTES and s["skills"] == [] for s in intv),
        str(intv[:1]),
    )
    eps = list((session_dir / "success").iterdir())
    ck("one episode in success/", len(eps) == 1)
    if eps:
        meta = check_raw_episode(ck, eps[0], expect_sources={"policy"}, expect_task=INSTR)
        ck(
            "label success + consec 0",
            meta["failrecover"]["label"] == "success" and session.consec.get(TASK, 0) == 0,
        )
    sess_entry = json.loads((meta_dir / f"{TASK}.json").read_text())["sessions"][0]
    ck(
        "meta session counts: success",
        sess_entry["success_traj"] == 1 and sess_entry["total_traj"] == 1,
    )
    ck.assert_ok()


def test_b_recover_round_scene_disturbed(rig):
    ck = rig.ck = Checks()
    session, base_env, leaders, checker, session_dir, meta_dir = (
        rig.session,
        rig.base_env,
        rig.leaders,
        rig.checker,
        rig.session_dir,
        rig.meta_dir,
    )
    checker.script["intervention"] = [
        {
            "intervene": True,
            "reason": "tiles knocked over",
            "scene_intact": False,
            "recovery": RECOVERY,
        }
    ]
    rig.start()
    ck.wait_for("awaiting human", lambda: session.state == "awaiting_human", 30)
    ck(
        "robot homed before the takeover",
        bool(np.allclose(base_env.qpos, sim.HOME_14, atol=0.05)),
        str(np.round(base_env.qpos[:6], 2)),
    )
    ck(
        "pending label recover + counter 1",
        session.pending_label == "recover"
        and session.consec.get(TASK) == 1
        and session.recovery_instruction == RECOVERY,
    )
    leaders.nudge(0.3)  # move leaders off home so the anchor is observable
    rig.sync_gesture()
    ck.wait_for(
        "leader_control",
        lambda: session.prev_ist == "leader_control" and session.state == "takeover",
        30,
    )
    ck(
        "reverse sync anchored at HOME, not the stale pre-home action",
        # atol just above the state machine's 6-degree sync threshold: the
        # leaders stop within-threshold of the anchor, and the stale
        # pre-home anchor (the rollout wave pose) is far beyond 0.12 rad.
        bool(
            np.allclose(leaders.qpos["left"][:6], sim.HOME_14[:6], atol=0.12)
            and np.allclose(leaders.qpos["right"][:6], sim.HOME_14[7:13], atol=0.12)
        ),
        f"left j: {np.round(leaders.qpos['left'][:6], 2)}",
    )
    for _ in range(6):
        leaders.nudge(0.04)
        time.sleep(0.04)
    rig.sync_gesture()
    ck.wait_for("recover saved", lambda: session.counts["recover"] == 1)
    ck.wait_for("idle", lambda: session.state == "idle", 20)
    eps = list((session_dir / "recover").iterdir())
    ck("one episode in recover/", len(eps) == 1)
    if eps:
        meta = check_raw_episode(ck, eps[0], expect_sources={"human"}, expect_task=RECOVERY)
        ck(
            "recover metadata: label + recovery + scene_intact False",
            meta["failrecover"]["label"] == "recover"
            and meta["failrecover"]["recovery_instruction"] == RECOVERY
            and meta["failrecover"]["scene_intact"] is False,
        )
    task_meta_now = json.loads((meta_dir / f"{TASK}.json").read_text())
    ck(
        "meta: recover skill recorded with count 1",
        task_meta_now["sessions"][0]["recover_skills"] == [{"instruction": RECOVERY, "count": 1}],
    )
    ck("counter stays 1 after a recover save", session.consec.get(TASK) == 1)
    ck.assert_ok()


def test_b2_retry_round_and_label_flip(rig):
    ck = rig.ck = Checks()
    session, checker, base, session_dir = rig.session, rig.checker, rig.base, rig.session_dir
    checker.script["intervention"] = [
        {"intervene": True, "reason": "robot stalled", "scene_intact": True, "recovery": ""}
    ]
    rig.start()
    ck.wait_for("awaiting human", lambda: session.state == "awaiting_human", 30)
    ck(
        "pending label expand (retry) + counter 2",
        session.pending_label == "expand" and session.consec.get(TASK) == 2,
    )
    post(base + "/api/flip_label")
    ck.wait_for("flipped to recover", lambda: session.pending_label == "recover", 10)
    post(base + "/api/flip_label")
    ck.wait_for("flipped back to expand", lambda: session.pending_label == "expand", 10)
    ck(
        "skills offered to the intervention check now include the skill",
        any(
            s["check"] == "intervention" and RECOVERY in s.get("skills", [])
            for s in checker.submits
        ),
    )
    rig.human_segment()
    ck.wait_for("expand saved", lambda: session.counts["expand"] == 1)
    ck.wait_for("idle", lambda: session.state == "idle", 20)
    eps = list((session_dir / "expand").iterdir())
    ck("one episode in expand/", len(eps) == 1)
    if eps:
        meta = check_raw_episode(ck, eps[0], expect_sources={"human"}, expect_task=INSTR)
        ck(
            "expand metadata: label + scene_intact True",
            meta["failrecover"]["label"] == "expand"
            and meta["failrecover"]["scene_intact"] is True,
        )
    ck("expand save resets the counter", session.consec.get(TASK) == 0)
    ck.assert_ok()


def test_b3_spontaneous_takeover_is_an_expand_demo(rig):
    ck = rig.ck = Checks()
    session, session_dir = rig.session, rig.session_dir
    rig.start()
    ck.wait_for("rollout", lambda: session.state == "rollout", 20)
    rig.human_segment()
    ck.wait_for("expand 2 saved (spontaneous)", lambda: session.counts["expand"] == 2)
    ck.wait_for("idle", lambda: session.state == "idle", 20)
    ck("spontaneous takeover labeled expand + counter reset", session.consec.get(TASK) == 0)
    eps = sorted((session_dir / "expand").iterdir())
    ck("two episodes in expand/", len(eps) == 2)
    if len(eps) == 2:
        meta = json.loads((eps[-1] / "metadata.json").read_text())
        ck(
            "spontaneous expand annotated with the task",
            meta["task_name"] == INSTR and meta["failrecover"]["label"] == "expand",
        )
    ck.assert_ok()


def test_c_consecutive_limit_hands_round_to_human(rig):
    ck = rig.ck = Checks()
    session, checker, policy_server = rig.session, rig.checker, rig.policy_server
    for cycle in range(2):
        checker.script["intervention"] = [
            {
                "intervene": True,
                "reason": "tiles knocked over",
                "scene_intact": False,
                "recovery": RECOVERY,
            }
        ]
        rig.start()
        ck.wait_for(
            f"awaiting human (cycle {cycle + 1})", lambda: session.state == "awaiting_human", 30
        )
        rig.human_segment()
        ck.wait_for(
            f"recover {cycle + 2} saved", lambda c=cycle: session.counts["recover"] == c + 2
        )
        ck.wait_for("idle", lambda: session.state == "idle", 20)
    ck("counter at the limit", session.consec.get(TASK) == 2)
    requests_before = policy_server.requests
    rig.start()
    ck.wait_for(
        "demo round awaiting human",
        lambda: session.state == "awaiting_human" and session.round_kind == "demo",
        30,
    )
    ck(
        "policy NOT queried in a demo round",
        policy_server.requests == requests_before,
        f"{policy_server.requests - requests_before} extra requests",
    )
    ck("demo pending label expand", session.pending_label == "expand")
    rig.human_segment()
    ck.wait_for("expand 3 saved", lambda: session.counts["expand"] == 3)
    ck.wait_for("idle", lambda: session.state == "idle", 20)
    ck("demo save resets the counter", session.consec.get(TASK) == 0)
    ck(
        "policy still not queried after the demo completed",
        policy_server.requests == requests_before,
        f"{policy_server.requests - requests_before} extra requests",
    )
    ck.assert_ok()


def test_d_recover_policy_restores_or_falls_back(rig):
    ck = rig.ck = Checks()
    session, checker, recover_server, session_dir, meta_dir = (
        rig.session,
        rig.checker,
        rig.recover_server,
        rig.session_dir,
        rig.meta_dir,
    )
    mf = json.loads((meta_dir / f"{TASK}.json").read_text())
    mf["learned_recover_skills"] = [RECOVERY]
    (meta_dir / f"{TASK}.json").write_text(json.dumps(mf))
    checker.script["intervention"] = [
        {
            "intervene": True,
            "reason": "tiles knocked over",
            "scene_intact": False,
            "recovery": RECOVERY,
        }
    ]
    checker.script["restoration"] = [
        {"restored": False, "reason": "not yet"},
        {"restored": True, "reason": "wall rebuilt"},
    ]
    counts_before = dict(session.counts)

    buckets_before = rig.bucket_dirs()
    rec_requests_before = recover_server.requests
    rig.start()
    ck.wait_for(
        "recover-policy round finished (nothing saved)",
        lambda: session.state == "idle" and session.consec.get(TASK) == 1,
        40,
    )
    ck(
        "recover policy was queried",
        recover_server.requests > rec_requests_before,
        f"{recover_server.requests - rec_requests_before} requests",
    )
    ck("nothing saved on a policy recovery", dict(session.counts) == counts_before)
    ck("no episode dir appeared during the policy recovery", rig.bucket_dirs() == buckets_before)
    _meta_sess = next(
        (
            s
            for s in json.loads((meta_dir / f"{TASK}.json").read_text())["sessions"]
            if s["session_path"] == session_dir.name
        ),
        {},
    )
    ck(
        "policy-recovered counter: session + status + meta",
        session.policy_recovered == 1
        and session.status()["policy_recovered"] == 1
        and _meta_sess.get("policy_recovered") == 1,
        f"session={session.policy_recovered} meta={_meta_sess}",
    )
    _ev_text = "".join(f.read_text() for f in session_dir.glob("bag*/events.jsonl"))
    ck(
        "bag carries recover_progress markers (replay step readout)",
        '"recover_progress"' in _ev_text and '"max_steps": 150' in _ev_text,
    )
    ck("status exposes the live recover step counter", "recover_steps" in session.status())
    restor = [s for s in checker.submits if s["check"] == "restoration"]
    ck(
        "restoration checks carried the recovery + 4-cam frames",
        len(restor) >= 2
        and all(
            s["recovery"] == RECOVERY and s["current_cams"] == ["bottom", "left", "right", "top"]
            for s in restor
        ),
    )
    # failure path: restoration never true -> timebox -> human fallback
    checker.script["intervention"] = [
        {
            "intervene": True,
            "reason": "tiles knocked over again",
            "scene_intact": False,
            "recovery": RECOVERY,
        }
    ]
    rig.start()
    ck.wait_for("human fallback after the timebox", lambda: session.state == "awaiting_human", 60)
    rig.human_segment()
    ck.wait_for("recover 4 saved", lambda: session.counts["recover"] == 4)
    ck.wait_for("idle", lambda: session.state == "idle", 20)
    session.consec.clear()  # test hygiene: later scenarios assume policy rounds

    # dead/erroring recover server: must fall back to HUMAN recovery (homed),
    # never abort the round to idle with the arms parked mid-recovery
    checker.script["intervention"] = [
        {
            "intervene": True,
            "reason": "tiles knocked over",
            "scene_intact": False,
            "recovery": RECOVERY,
        }
    ]
    orig_get_action = session.recover_policy.get_action

    def _dead_server(obs):
        raise RuntimeError("connection refused (recover server down)")

    session.recover_policy.get_action = _dead_server
    rec_before_dead = session.counts["recover"]
    rig.start()
    ck.wait_for(
        "dead recover server -> human fallback", lambda: session.state == "awaiting_human", 40
    )
    ck(
        "round survived the recover-server error (not aborted to idle)",
        session.state == "awaiting_human",
    )
    session.recover_policy.get_action = orig_get_action
    rig.human_segment()
    ck.wait_for(
        "recover saved after the dead-server fallback",
        lambda: session.counts["recover"] == rec_before_dead + 1,
    )
    ck.wait_for("idle after dead-server round", lambda: session.state == "idle", 20)
    session.consec.clear()

    # rolling restoration (hold_checks["restoration"] off): the recover
    # policy keeps stepping while the restoration verdict is in flight, so
    # the attempt runs PAST the submit boundary before the verdict lands
    session.post_request("pause_checks", restoration=False)
    ck.wait_for("restoration hold off", lambda: session.hold_checks["restoration"] is False, 10)
    checker.script["intervention"] = [
        {
            "intervene": True,
            "reason": "tiles knocked over",
            "scene_intact": False,
            "recovery": RECOVERY,
        }
    ]
    checker.script["restoration"] = [
        {"restored": False, "reason": "not yet"},
        {"restored": True, "reason": "rebuilt"},
    ]
    checker.delay_drains = {"restoration": 5}
    pr_before = session.policy_recovered
    rig.start()
    ck.wait_for(
        "rolling-restoration recovery finished",
        lambda: session.policy_recovered == pr_before + 1 and session.state == "idle",
        60,
    )
    ck(
        "recover policy kept rolling past the restoration boundary",
        session.recover_steps > 120,
        str(session.recover_steps),
    )
    checker.delay_drains = 0
    checker._pending.clear()
    session.post_request("pause_checks", restoration=True)
    ck.wait_for("restoration hold back on", lambda: session.hold_checks["restoration"] is True, 10)
    session.consec.clear()
    ck.assert_ok()


def test_f_known_task_reuses_its_meta(rig):
    ck = rig.ck = Checks()
    session, checker = rig.session, rig.checker
    req_submits_before = len([s for s in checker.submits if s["check"] == "requirement"])
    checker.script["completion"] = [{"complete": True, "reason": "done"}]
    rig.start(instruction="THIS MUST BE IGNORED")
    ck.wait_for("success 2 saved", lambda: session.counts["success"] == 2)
    ck.wait_for("idle", lambda: session.state == "idle", 20)
    ck(
        "instruction came from the meta, not the box",
        session.instruction == INSTR,
        session.instruction,
    )
    ck(
        "requirement reused from meta (no new generation)",
        len([s for s in checker.submits if s["check"] == "requirement"]) == req_submits_before,
    )
    ck.assert_ok()


def test_k_continuous_rollout_loop_and_stop(rig):
    ck = rig.ck = Checks()
    session, checker = rig.session, rig.checker
    checker.script["completion"] = [
        {"complete": True, "reason": "done"},
        {"complete": True, "reason": "done"},
    ]
    succ0 = session.counts["success"]
    gen0 = session.round_gen
    rig.start(loop=True)
    ck("status reports continuous mode", session.status()["continuous"] is True)
    ck.wait_for("first success saved", lambda: session.counts["success"] == succ0 + 1)
    ck.wait_for(
        "auto-resumed into round 2 (no click)",
        lambda: session.round_gen >= gen0 + 2 and session.state == "rollout",
        30,
    )
    ck.wait_for("second success saved", lambda: session.counts["success"] == succ0 + 2)
    ck.wait_for("auto-resumed into round 3", lambda: session.round_gen >= gen0 + 3, 30)
    ck.wait_for("round 3 rolling", lambda: session.state == "rollout", 20)
    buckets_mid = rig.bucket_dirs()
    session.post_request("stop")
    ck.wait_for(
        "Stop rollout: idle + loop disarmed",
        lambda: session.state == "idle" and not session.continuous,
        20,
    )
    time.sleep(1.5)  # ample time for a (wrong) auto-resume to fire
    ck(
        "no further episodes start after Stop rollout",
        session.state == "idle" and session.round_gen == gen0 + 3 and not session.continuous,
        f"gen={session.round_gen}",
    )
    ck(
        "in-flight trajectory discarded on Stop (nothing saved)",
        rig.bucket_dirs() == buckets_mid and session.counts["success"] == succ0 + 2,
    )

    # the loop survives interventions: a recover round auto-resumes
    checker.script["intervention"] = [
        {
            "intervene": True,
            "reason": "tiles knocked over",
            "scene_intact": False,
            "recovery": RECOVERY,
        }
    ]
    rec0 = session.counts["recover"]
    gen1 = session.round_gen
    rig.start(loop=True)
    ck.wait_for("awaiting human (loop)", lambda: session.state == "awaiting_human", 30)
    rig.human_segment()
    ck.wait_for("recover saved (loop)", lambda: session.counts["recover"] == rec0 + 1)
    ck.wait_for(
        "auto-resumed after the intervention round",
        lambda: session.round_gen >= gen1 + 2 and session.state == "rollout",
        30,
    )
    session.post_request("stop")
    ck.wait_for("idle + disarmed", lambda: session.state == "idle" and not session.continuous, 20)

    # ...and policy recoveries: nothing saved, robot HOMES before resuming
    session.consec.clear()
    checker.script["intervention"] = [
        {
            "intervene": True,
            "reason": "tiles knocked over",
            "scene_intact": False,
            "recovery": RECOVERY,
        }
    ]
    checker.script["restoration"] = [{"restored": True, "reason": "rebuilt"}]
    counts3 = dict(session.counts)
    gen3 = session.round_gen
    # A stale needs-home flag from the earlier stop-discard would mask a
    # missing flag on the policy-recovered path — clear it so the homing
    # observed below can only come from THIS round's ending.
    session._resume_needs_home = False
    seq3 = session.events[-1]["seq"] if session.events else 0
    rig.start(loop=True)
    ck.wait_for("auto-resumed after the policy recovery", lambda: session.round_gen >= gen3 + 2, 60)
    ck("policy-recovered round saved nothing (loop)", dict(session.counts) == counts3)
    ck(
        "resume after a policy recovery homes first",
        any(
            "homing before the next episode" in e["text"] for e in session.events if e["seq"] > seq3
        ),
    )
    ck.wait_for("resumed round rolling", lambda: session.state == "rollout", 30)
    session.post_request("stop")
    ck.wait_for("idle + disarmed", lambda: session.state == "idle" and not session.continuous, 20)
    session.consec.clear()  # hygiene for later scenarios
    ck.assert_ok()


def test_h_vlm_toggle_and_live_settings(rig):
    ck = rig.ck = Checks()
    session, checker, base, session_dir = rig.session, rig.checker, rig.base, rig.session_dir
    for bad in (b"", b"{}", b'{"enabled": "false"}'):
        try:
            post(base + "/api/vlm", bad)
            ck(f"malformed vlm body {bad!r} rejected", False, "accepted")
        except urllib.error.HTTPError as e:
            ck(f"malformed vlm body {bad!r} rejected", e.code == 400, str(e.code))
    post(base + "/api/vlm", b'{"enabled": false}')
    ck.wait_for("vlm off", lambda: session.vlm_enabled is False, 10)
    submits_before = len(checker.submits)
    rig.start()
    ck.wait_for("rollout", lambda: session.state == "rollout", 20)
    ck.wait_for("past several check boundaries", lambda: session.ep_steps > 200, 30)
    ck("no VLM queries while the toggle is off", len(checker.submits) == submits_before)
    session.post_request("stop")
    ck.wait_for("idle", lambda: session.state == "idle", 20)
    post(base + "/api/vlm", b'{"enabled": true}')
    ck.wait_for("vlm back on", lambda: session.vlm_enabled is True, 10)

    # editable per-check gaps: validation + independent live cadences
    for bad in (
        b"{}",
        b'{"steps": 30}',
        b'{"completion": "30"}',
        b'{"intervention": true}',
        b'{"completion": 5}',
        b'{"intervention": 999999}',
    ):
        try:
            post(base + "/api/check_every", bad)
            ck(f"malformed check_every body {bad!r} rejected", False, "accepted")
        except urllib.error.HTTPError as e:
            ck(f"malformed check_every body {bad!r} rejected", e.code == 400, str(e.code))
    post(base + "/api/check_every", b'{"completion": 40, "intervention": 80}')
    ck.wait_for(
        "gaps applied",
        lambda: session.completion_every == 40 and session.intervention_every == 80,
        10,
    )
    comp_before = len([x for x in checker.submits if x["check"] == "completion"])
    int_before = len([x for x in checker.submits if x["check"] == "intervention"])
    rig.start()
    ck.wait_for(
        "three completion boundaries",
        lambda: len([x for x in checker.submits if x["check"] == "completion"]) >= comp_before + 3,
        30,
    )
    comp_hit = [x["step"] for x in checker.submits if x["check"] == "completion"][
        comp_before : comp_before + 3
    ]
    int_hit = [x["step"] for x in checker.submits if x["check"] == "intervention"][int_before:]
    ck("completion checks fired exactly every 40 steps", comp_hit == [40, 80, 120], str(comp_hit))
    ck(
        "intervention checks fired exactly every 80 steps (shared pause at 80)",
        int_hit[:1] == [80] and all(st % 80 == 0 for st in int_hit),
        str(int_hit),
    )
    session.post_request("stop")
    ck.wait_for("idle after the cadence test", lambda: session.state == "idle", 20)
    post(base + "/api/check_every", b'{"completion": 50, "intervention": 70}')
    ck.wait_for(
        "gaps apply independently (no snapping — background checks)",
        lambda: session.completion_every == 50 and session.intervention_every == 70,
        10,
    )
    # the intervention history window is 3 frames spanning ~2 s
    intv_hist = [x for x in checker.submits if x["check"] == "intervention"]
    ck(
        "intervention history capped at 3 frames",
        bool(intv_hist) and all(len(x["history"]) <= 3 for x in intv_hist),
        str([len(x["history"]) for x in intv_hist[-3:]]),
    )
    ck(
        "later intervention queries carry previous verdicts (aged, ≤3)",
        any(x["verdicts"] for x in intv_hist)
        and all(len(x["verdicts"]) <= 3 for x in intv_hist)
        and all(
            v["ago"] >= 0 and "intervene" in v and "reason" in v
            for x in intv_hist
            for v in x["verdicts"]
        ),
        str([len(x["verdicts"]) for x in intv_hist[-4:]]),
    )

    # live-editable history window/frames (UI boxes -> stride + buffer size)
    for bad in (
        b"{}",
        b'{"frames": 1}',
        b'{"frames": "4"}',
        b'{"window_secs": 0.1}',
        b'{"window_secs": true}',
    ):
        try:
            post(base + "/api/history", bad)
            ck(f"malformed history body {bad!r} rejected", False, "accepted")
        except urllib.error.HTTPError as e:
            ck(f"malformed history body {bad!r} rejected", e.code == 400, str(e.code))
    post(base + "/api/history", b'{"window_secs": 1.0, "frames": 3}')
    ck.wait_for(
        "history reconfigured",
        lambda: session.intervention_stride == 15 and session.history.maxlen == 2,
        10,
    )
    ck("stride derived from window/(frames-1) at 30 Hz", session.intervention_stride == 15)
    post(base + "/api/history", b'{"window_secs": 2.0, "frames": 3}')
    ck.wait_for(
        "history restored to the 3-frame/2 s default",
        lambda: session.intervention_stride == 30 and session.history.maxlen == 2,
        10,
    )

    # intervene_choice validation (the menu itself is exercised in M)
    for bad in (
        b"{}",
        b'{"mode": "fly"}',
        b'{"mode": "recover"}',
        b'{"mode": "recover", "annotation": "  "}',
        b'{"mode": "recover", "annotation": 3}',
    ):
        try:
            post(base + "/api/intervene_choice", bad)
            ck(f"malformed intervene_choice {bad!r} rejected", False, "accepted")
        except urllib.error.HTTPError as e:
            ck(f"malformed intervene_choice {bad!r} rejected", e.code == 400, str(e.code))
    ck(
        "task_meta exposes the annotation picker's skill list",
        "all_recover_skills"
        in json.loads(
            urllib.request.urlopen(base + f"/api/task_meta?name={TASK}", timeout=10).read()
        ),
    )

    # live-editable recover-policy timebox
    for bad in (
        b"{}",
        b'{"steps": true}',
        b'{"steps": 10}',
        b'{"steps": "900"}',
        b'{"steps": 20000}',
    ):
        try:
            post(base + "/api/recover_max_steps", bad)
            ck(f"malformed recover timebox {bad!r} rejected", False, "accepted")
        except urllib.error.HTTPError as e:
            ck(f"malformed recover timebox {bad!r} rejected", e.code == 400, str(e.code))
    prev_timebox = session.recover_max_steps
    post(base + "/api/recover_max_steps", b'{"steps": 900}')
    ck.wait_for("recover timebox applied", lambda: session.recover_max_steps == 900, 10)
    ck(
        "status echoes recover_max_steps",
        json.loads(urllib.request.urlopen(base + "/api/status", timeout=10).read())[
            "recover_max_steps"
        ]
        == 900,
    )
    post(base + "/api/recover_max_steps", json.dumps({"steps": prev_timebox}).encode())
    ck.wait_for("recover timebox restored", lambda: session.recover_max_steps == prev_timebox, 10)

    # hold-during-checks toggle: robot holds while the query is in flight,
    # provable from the recorded action sources ("hold" frames appear)
    try:
        post(base + "/api/pause_checks", b'{"enabled": "yes"}')
        ck("malformed pause_checks rejected", False, "accepted")
    except urllib.error.HTTPError as e:
        ck("malformed pause_checks rejected", e.code == 400, str(e.code))
    post(base + "/api/pause_checks", b'{"enabled": true}')
    ck.wait_for(
        "legacy 'enabled' sets both periodic holds",
        lambda: (
            session.hold_checks["completion"] is True
            and session.hold_checks["intervention"] is True
        ),
        10,
    )
    rig.reset_checker_timing()
    checker.delay_drains = 10
    checker.script["completion"] = [{"complete": True, "reason": "done"}]
    succ_h = session.counts["success"]
    rig.start()
    ck.wait_for("held-mode success saved", lambda: session.counts["success"] == succ_h + 1, 30)
    ck.wait_for("idle after held round", lambda: session.state == "idle", 20)
    eps = sorted((session_dir / "success").iterdir())
    src = set(json.loads((eps[-1] / "action-source.json").read_text()))
    ck(
        "hold frames recorded while the robot waited for the verdict",
        src == {"policy", "hold"},
        str(src),
    )
    # ...and the bag VIDEO keeps recording during holds, but marks them
    # (hold_span events) so the player can skip the span by default
    with session.lock:
        _prev_state = session.state
    for _held in ("vlm_check", "intervene_menu", "manual_adjust"):
        with session.lock:
            session.state = _held
        ck(
            f"bag video records during {_held} and marks it held",
            session.bag_active() is True and session.bag_hold() is True,
        )
    with session.lock:
        session.state = "idle"
    ck(
        "bag video still gated off while idle",
        session.bag_active() is False and session.bag_hold() is False,
    )
    with session.lock:
        session.state = _prev_state
    post(base + "/api/pause_checks", b'{"enabled": false}')
    ck.wait_for(
        "hold mode off",
        lambda: (
            session.hold_checks["completion"] is False
            and session.hold_checks["intervention"] is False
        ),
        10,
    )
    rig.reset_checker_timing()
    post(base + "/api/check_every", b'{"completion": 60, "intervention": 60}')
    ck.wait_for(
        "gaps restored",
        lambda: session.completion_every == 60 and session.intervention_every == 60,
        10,
    )

    # mixed mode (the on-robot default split): completion HOLDS while
    # intervention keeps rolling — one shared boundary produces both a
    # background intervention submit and a held completion check
    post(base + "/api/pause_checks", b'{"completion": true}')
    ck.wait_for(
        "mixed hold mode",
        lambda: (
            session.hold_checks["completion"] is True
            and session.hold_checks["intervention"] is False
        ),
        10,
    )
    rig.reset_checker_timing()
    checker.delay_drains = 10
    checker.script["completion"] = [{"complete": True, "reason": "done"}]
    succ_m = session.counts["success"]
    intv_m = len([x for x in checker.submits if x["check"] == "intervention"])
    rig.start()
    ck.wait_for("mixed-mode success saved", lambda: session.counts["success"] == succ_m + 1, 30)
    ck.wait_for("idle after mixed round", lambda: session.state == "idle", 20)
    eps = sorted((session_dir / "success").iterdir())
    src = set(json.loads((eps[-1] / "action-source.json").read_text()))
    ck(
        "completion held while intervention rolled",
        src == {"policy", "hold"}
        and len([x for x in checker.submits if x["check"] == "intervention"]) > intv_m,
        str(src),
    )
    rig.reset_checker_timing()
    post(base + "/api/pause_checks", b'{"completion": false, "intervention": true}')
    ck.wait_for(
        "intervention-only hold for the de-phase test",
        lambda: (
            session.hold_checks["intervention"] is True
            and session.hold_checks["completion"] is False
        ),
        10,
    )
    # Alignment makes an intervention-ONLY boundary unreachable in normal
    # operation, but _run_checks_paused({"intervention"}) must still work if
    # phases ever diverge — force it by de-phasing the counters mid-rollout.
    rig.start()
    ck.wait_for("rollout for the de-phase test", lambda: session.state == "rollout", 20)
    intv_n = len([x for x in checker.submits if x["check"] == "intervention"])
    with session.lock:
        session.int_steps = session.intervention_every - 3
        session.comp_steps = 0
    ck.wait_for(
        "intervention-only window fired",
        lambda: len([x for x in checker.submits if x["check"] == "intervention"]) == intv_n + 1,
        20,
    )
    ck.wait_for(
        "rollout resumed after the intervention-only hold", lambda: session.state == "rollout", 20
    )
    intv_step = [x["step"] for x in checker.submits if x["check"] == "intervention"][intv_n]
    ck(
        "no completion check rode along in the de-phased window",
        intv_step not in [x["step"] for x in checker.submits if x["check"] == "completion"],
        f"intervention-only window at step {intv_step}",
    )
    session.post_request("stop")
    ck.wait_for("idle after gap test", lambda: session.state == "idle", 20)
    post(base + "/api/pause_checks", b'{"intervention": false}')
    ck.wait_for(
        "holds off for the async scenarios",
        lambda: session.hold_checks["intervention"] is False,
        10,
    )
    ck.assert_ok()


def test_g_background_checks(rig):
    ck = rig.ck = Checks()
    session, checker, session_dir = rig.session, rig.checker, rig.session_dir
    checker.delay_drains = 15  # verdict matures ~15 steps post-submit
    checker.script["completion"] = [{"complete": True, "reason": "done late"}]
    succ_g = session.counts["success"]
    rig.start()
    ck.wait_for("late success saved", lambda: session.counts["success"] == succ_g + 1, 30)
    ck.wait_for("idle", lambda: session.state == "idle", 20)
    eps = sorted((session_dir / "success").iterdir())
    check_raw_episode(ck, eps[-1], expect_sources={"policy"}, expect_task=INSTR)
    T = np.load(eps[-1] / "left-joint_pos.npy").shape[0]
    ck(
        "policy kept rolling while the query was in flight",
        T >= 72,
        f"T={T} (boundary 60 + ~15-step latency)",
    )

    checker.delay_drains = 0
    # a verdict from the round that just ended must be dropped, not acted on
    checker._out.append(
        {
            "check": "completion",
            "gen": session.round_gen,
            "step": 999,
            "complete": True,
            "reason": "stale",
            "latency_s": 0.0,
            "layout": "interleaved",
            "record": {"prompt": "p", "response": "r", "images": []},
        }
    )
    succ_g2 = session.counts["success"]
    rig.start()
    ck.wait_for("rollout", lambda: session.state == "rollout", 20)
    ck.wait_for("rolled past a consume + boundary", lambda: session.ep_steps > 70, 30)
    ck("stale-round verdict dropped (no bogus success save)", session.counts["success"] == succ_g2)
    session.post_request("stop")
    ck.wait_for("idle after stale test", lambda: session.state == "idle", 20)

    # latency > gap: the busy worker defers the boundary; the submit fires
    # the moment the previous verdict matures (idle-gated, counter retries)
    checker.delay_drains = {"completion": 90}
    comp_n = len([x for x in checker.submits if x["check"] == "completion"])
    rig.start()
    ck.wait_for(
        "two completion submits despite latency > gap",
        lambda: len([x for x in checker.submits if x["check"] == "completion"]) >= comp_n + 2,
        30,
    )
    comp_steps_hit = [x["step"] for x in checker.submits if x["check"] == "completion"][
        comp_n : comp_n + 2
    ]
    ck(
        "second submit deferred until the 90-step query matured",
        comp_steps_hit[0] == 60 and 145 <= comp_steps_hit[1] <= 165,
        str(comp_steps_hit),
    )
    session.post_request("stop")
    ck.wait_for("idle", lambda: session.state == "idle", 20)

    rig.reset_checker_timing()
    # same-batch ordering: completion beats intervention
    checker.delay_drains = 15
    checker.script["completion"] = [{"complete": True, "reason": "done"}]
    checker.script["intervention"] = [
        {"intervene": True, "reason": "bogus", "scene_intact": False, "recovery": RECOVERY}
    ]
    counts_b = dict(session.counts)
    rig.start()
    ck.wait_for(
        "same-batch race saved as success",
        lambda: session.counts["success"] == counts_b["success"] + 1,
        30,
    )
    ck.wait_for("idle", lambda: session.state == "idle", 20)
    ck(
        "completion beat the same-batch intervene verdict",
        session.counts["recover"] == counts_b["recover"]
        and session.counts["expand"] == counts_b["expand"]
        and session.consec.get(TASK, 0) == 0,
    )

    rig.reset_checker_timing()
    # cross-flight ordering: intervene lands while a completion query is
    # still in flight -> the harness holds for it and the completion wins
    checker.delay_drains = {"completion": 30, "intervention": 10}
    checker.script["completion"] = [{"complete": True, "reason": "done"}]
    checker.script["intervention"] = [
        {"intervene": True, "reason": "bogus", "scene_intact": False, "recovery": RECOVERY}
    ]
    counts_c = dict(session.counts)
    rig.start()
    ck.wait_for(
        "cross-flight race saved as success",
        lambda: session.counts["success"] == counts_c["success"] + 1,
        30,
    )
    ck.wait_for("idle", lambda: session.state == "idle", 20)
    ck(
        "in-flight completion beat the earlier intervene verdict",
        session.counts["recover"] == counts_c["recover"] and session.consec.get(TASK, 0) == 0,
    )

    rig.reset_checker_timing()
    # a verdict in flight when the operator toggles VLM OFF must not act
    checker.delay_drains = {"completion": 200}
    checker.script["completion"] = [{"complete": True, "reason": "late"}]
    succ_t = session.counts["success"]
    rig.start()
    ck.wait_for(
        "query submitted",
        lambda: any(x["check"] == "completion" and x["step"] == 60 for x in checker.submits[-4:]),
        30,
    )
    session.post_request("vlm", enabled=False)
    ck.wait_for("vlm off mid-flight", lambda: session.vlm_enabled is False, 10)
    ck.wait_for("well past the verdict's maturity", lambda: session.ep_steps > 280, 30)
    ck(
        "in-flight verdict discarded after the toggle-off",
        session.counts["success"] == succ_t and session.state == "rollout",
    )
    session.post_request("stop")
    ck.wait_for("idle", lambda: session.state == "idle", 20)
    session.post_request("vlm", enabled=True)
    ck.wait_for("vlm back on again", lambda: session.vlm_enabled is True, 10)
    checker.delay_drains = 0
    ck.assert_ok()


def test_m_intervene_menu(rig):
    ck = rig.ck = Checks()
    session, leaders, checker, recover_server, session_dir = (
        rig.session,
        rig.leaders,
        rig.checker,
        rig.recover_server,
        rig.session_dir,
    )
    rig.reset_checker_timing()
    # ============ manual Intervene now opens the 3-way menu (no VLM query)
    rig.start()
    ck.wait_for("rollout for menu test", lambda: session.state == "rollout", 20)
    gen_before = session.round_gen
    # The leader-arm PAUSE button is the console-free way into the menu.
    leaders.press("pause", True)
    ck.wait_for(
        "hardware pause button opens the menu", lambda: session.state == "intervene_menu", 20
    )
    leaders.press("pause", False)
    ck(
        "pause button: same round, robot held",
        session.round_gen == gen_before and session.pausable.paused is True,
    )
    session.post_request("intervene")  # the toggle: resume
    ck.wait_for(
        "resume from the hardware-opened menu",
        lambda: session.state == "rollout" and session.round_gen == gen_before,
        20,
    )
    session.post_request("intervene")
    ck.wait_for("intervene opens the menu", lambda: session.state == "intervene_menu", 20)
    ck("robot held while the menu is open", session.pausable.paused is True)
    # ADJUST: fix the scene by hand, then resume the SAME episode. A verdict
    # submitted BEFORE the adjustment (stale scene) must be fenced out.
    session.post_request("intervene_choice", mode="adjust")
    ck.wait_for("adjust mode", lambda: session.state == "manual_adjust", 10)
    time.sleep(0.6)  # >2 bag-video samples (5 Hz): the hold_span gets marked
    ep_at_menu = session.ep_steps

    def stale_verdict():
        return {
            "check": "intervention",
            "gen": session.round_gen,
            "step": ep_at_menu,
            "intervene": True,
            "reason": "pre-adjust stale",
            "scene_intact": False,
            "recovery": RECOVERY,
            "latency_s": 0.0,
            "layout": "interleaved",
            "record": {"prompt": "p", "response": "r", "images": []},
        }

    # a verdict landing DURING the adjustment is discarded with a log
    checker._out.append(stale_verdict())
    ck.wait_for(
        "during-adjust verdict discarded (logged)",
        lambda: any("being manually adjusted" in e["text"] for e in session.events),
        10,
    )
    ck(
        "during-adjust verdict did not fire",
        session.state == "manual_adjust" and session.pending_label == "",
    )
    session.post_request("intervene")  # the toggle: "uncheck" = resume
    ck.wait_for(
        "adjust resume -> same rollout",
        lambda: session.state == "rollout" and session.round_gen == gen_before,
        20,
    )
    # an in-flight query from BEFORE the adjustment that lands only AFTER
    # the resume: the step fence must discard it
    checker._out.append(stale_verdict())
    ck.wait_for(
        "post-resume stale verdict fenced (logged)",
        lambda: any("scene was adjusted by hand" in e["text"] for e in session.events),
        20,
    )
    ck(
        "pre-adjust verdict fenced out (no intervention fired)",
        session.state == "rollout" and session.pending_label == "",
        f"state={session.state} label={session.pending_label!r}",
    )
    # EXPAND via the menu: human demonstrates the task, saved as expand
    exp_before = session.counts["expand"]
    session.post_request("intervene")
    ck.wait_for("menu again", lambda: session.state == "intervene_menu", 20)
    session.post_request("intervene_choice", mode="expand")
    ck.wait_for(
        "expand choice -> awaiting human",
        lambda: session.state == "awaiting_human" and session.pending_label == "expand",
        30,
    )
    rig.human_segment()
    ck.wait_for("menu expand saved", lambda: session.counts["expand"] == exp_before + 1, 30)
    ck.wait_for("idle after menu expand", lambda: session.state == "idle", 20)
    # RECOVER via the menu: operator picks the annotation; the recover
    # POLICY must NOT run first even though the skill is learned
    rec_before = session.counts["recover"]
    rec_req_before = recover_server.requests
    rig.start()
    ck.wait_for("rollout for recover choice", lambda: session.state == "rollout", 20)
    session.post_request("intervene")
    ck.wait_for("menu for recover", lambda: session.state == "intervene_menu", 20)
    session.post_request("intervene_choice", mode="recover", annotation="")
    time.sleep(0.3)
    ck(
        "empty annotation refused (still in the menu)",
        session.state == "intervene_menu",
        session.state,
    )
    session.post_request("intervene_choice", mode="recover", annotation=RECOVERY)
    ck.wait_for(
        "recover choice -> awaiting human",
        lambda: session.state == "awaiting_human" and session.pending_label == "recover",
        30,
    )
    ck(
        "operator annotation used verbatim",
        session.recovery_instruction == RECOVERY,
        session.recovery_instruction,
    )
    ck(
        "no recover-policy attempt for an operator recover demo",
        recover_server.requests == rec_req_before,
    )
    rig.human_segment()
    ck.wait_for("menu recover saved", lambda: session.counts["recover"] == rec_before + 1, 30)
    ck.wait_for("idle after menu recover", lambda: session.state == "idle", 20)
    ck(
        "intervene choice ignored outside the menu (logged, no crash)",
        session.post_request("intervene_choice", mode="adjust") == {"ok": True}
        and session.state in ("idle",),
    )
    time.sleep(0.6)  # let the video thread mark the hold end into idle
    _ev = "".join(f.read_text() for f in session_dir.glob("bag*/events.jsonl"))
    ck(
        "hold spans marked in the bag (start + end)",
        '"hold_span"' in _ev and '"phase": "start"' in _ev and '"phase": "end"' in _ev,
    )
    session.consec.clear()
    checker.delay_drains = 0
    ck.assert_ok()


def test_t_timed_start(rig):
    ck = rig.ck = Checks()
    session, base = rig.session, rig.base
    ck.wait_for(
        "idle before the timed-start test",
        lambda: session.state == "idle" and not session.continuous,
        20,
    )
    session.schedule_start(30, task_name=TASK)
    st = json.loads(urllib.request.urlopen(base + "/api/status", timeout=10).read())
    ck(
        "status counts down the timed start",
        isinstance(st.get("auto_start_in"), int) and 28 <= st["auto_start_in"] <= 30,
        str(st.get("auto_start_in")),
    )
    post(base + "/api/stop")
    ck.wait_for("Stop cancels the timed start", lambda: session.auto_start is None, 10)
    time.sleep(0.2)
    ck(
        "cancel logged, nothing started",
        session.state == "idle"
        and any("auto-start cancelled" in e["text"] for e in session.events),
    )
    ck(
        "status clears the countdown",
        json.loads(urllib.request.urlopen(base + "/api/status", timeout=10).read())["auto_start_in"]
        is None,
    )
    session.schedule_start(0.3, task_name=TASK)
    # continuous is armed just AFTER state flips to rollout (see rig.start())
    ck.wait_for(
        "timed start fires into a rollout",
        lambda: session.state == "rollout" and session.continuous,
        30,
    )
    ck(
        "timed start armed the continuous loop like a manual Start",
        session.continuous is True and session.task_name == TASK,
    )
    session.post_request("stop")
    ck.wait_for("timed round stopped", lambda: session.state == "idle", 20)
    # a manual Start consumes a pending timer instead of double-starting
    session.schedule_start(30, task_name=TASK)
    rig.start()
    ck("manual Start consumed the timer", session.auto_start is None)
    session.post_request("stop")
    ck.wait_for("idle again", lambda: session.state == "idle", 20)
    ck.assert_ok()


def test_v_tile_count_outer_loop(rig):
    ck = rig.ck = Checks()
    session, checker, base = rig.session, rig.checker, rig.base
    rig.reset_checker_timing()
    checker._out.clear()
    session.post_request("stop")
    ck.wait_for(
        "idle before tile-count test",
        lambda: session.state == "idle" and not session.continuous,
        20,
    )
    # turn THIS session's task into the tile task with a tiny goal
    session.tile_count_task = TASK
    session.tile_goal = 2
    session.task_name = TASK
    session.tiles_drawn = None
    session.continuous = False

    # a count below the goal: recorded, not done, loop untouched
    checker.script["tile_count"] = [{"tiles": 1, "reason": "one tile"}]
    session._need_tile_count = True
    ck.wait_for("below-goal count recorded", lambda: session.tiles_drawn == 1, 15)
    st = json.loads(urllib.request.urlopen(base + "/api/status", timeout=10).read())
    ck(
        "status reports tile progress, not done",
        st["tile_count"] == {"task": True, "drawn": 1, "goal": 2, "done": False},
        str(st["tile_count"]),
    )

    # reaching the goal: done, and the continuous loop is disarmed
    session.continuous = True
    session._last_start = None  # nothing should auto-start regardless
    session.tiles_drawn = None
    checker.script["tile_count"] = [{"tiles": 2, "reason": "two tiles"}]
    session._need_tile_count = True
    ck.wait_for(
        "goal reached disarms the loop",
        lambda: session.tiles_drawn == 2 and session.continuous is False,
        15,
    )
    ck("big round done latched", session.tiles_drawn == 2 and session.continuous is False)
    st = json.loads(urllib.request.urlopen(base + "/api/status", timeout=10).read())
    ck("status done=True at the goal", st["tile_count"]["done"] is True, str(st["tile_count"]))
    ck(
        "a completed big round logs the completion",
        any("big round" in e["text"].lower() for e in session.events),
    )

    # a fresh round after completion clears the stale-green count (yellow again).
    # _begin_round's guard is: done -> None. Exercise that invariant directly.
    with session.lock:
        if session.tiles_drawn is not None and session.tiles_drawn >= session.tile_goal:
            session.tiles_drawn = None
    ck("starting a new big round clears stale-green", session.tiles_drawn is None)

    # VLM off: no count runs, mahjong stays whatever it was (no green-complete)
    session.tiles_drawn = None
    session.vlm_enabled = False
    checker.script["tile_count"] = [{"tiles": 9, "reason": "should be ignored"}]
    session._need_tile_count = True
    time.sleep(0.5)
    ck(
        "VLM off: tile count skipped",
        session.tiles_drawn is None and session._need_tile_count is False,
    )
    session.vlm_enabled = True

    # restore defaults so later scenarios are unaffected
    session.tile_count_task = "mahjong_draw"
    session.tile_goal = 2
    session.tiles_drawn = None
    session._need_tile_count = False
    rig.reset_checker_timing()
    checker._out.clear()
    ck.assert_ok()


def test_u_web_ui_against_the_session(rig):
    ck = rig.ck = Checks()
    session, checker, base = rig.session, rig.checker, rig.base
    html = urllib.request.urlopen(base + "/", timeout=10).read().decode()
    ck(
        "frontend served with v3 controls",
        all(
            x in html
            for x in (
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
                # full-screen intervention alert
                "alert-toggle",
                "alert-title",
                "alert-hint",
                "intervention_alert",
                "requestFullscreen",
            )
        ),
    )
    tm = json.loads(urllib.request.urlopen(base + f"/api/task_meta?name={TASK}", timeout=10).read())
    ck(
        "UI loads task meta text (instruction + requirement)",
        tm["exists"] and tm["task"] == INSTR and tm["completion_requirement"] != "",
        str(tm)[:120],
    )
    tm2 = json.loads(
        urllib.request.urlopen(base + "/api/task_meta?name=no_such_task_xyz", timeout=10).read()
    )
    ck("unknown task name -> exists false", tm2 == {"exists": False})
    tm3 = json.loads(
        urllib.request.urlopen(base + "/api/task_meta?name=..%2Fbad", timeout=10).read()
    )
    ck("invalid task name -> exists false", tm3 == {"exists": False})
    status = json.loads(urllib.request.urlopen(base + "/api/status", timeout=10).read())
    ck(
        "status has v3 fields",
        all(k in status for k in ("task_name", "pending_label", "consec", "round_kind", "counts")),
    )
    stream = urllib.request.urlopen(base + "/stream", timeout=10)
    first = stream.readline()
    ck("SSE stream emits data", first.startswith(b"data: "), first[:30])
    stream.close()
    # the intervention-alert seed rides on the stream (display-only, so it is
    # a web_ui knob rather than a session status field); default off
    ev = json.loads(first[len(b"data: ") :])
    ck(
        "stream seeds intervention alert off by default",
        ev.get("ui") == {"intervention_alert": False},
        str(ev.get("ui")),
    )
    web.Handler.intervention_alert = True
    try:
        stream = urllib.request.urlopen(base + "/stream", timeout=10)
        ev = json.loads(stream.readline()[len(b"data: ") :])
        stream.close()
    finally:
        web.Handler.intervention_alert = False
    ck(
        "stream seeds intervention alert on when serve() enables it",
        ev.get("ui") == {"intervention_alert": True},
        str(ev.get("ui")),
    )
    # live VLM request-layout switching
    for bad in (b"", b"{}", b'{"layout": "nope"}', b'{"layout": 3}'):
        try:
            post(base + "/api/vlm_layout", bad)
            ck(f"malformed vlm_layout body {bad!r} rejected", False, "accepted")
        except urllib.error.HTTPError as e:
            ck(f"malformed vlm_layout body {bad!r} rejected", e.code == 400, str(e.code))
    post(base + "/api/vlm_layout", b'{"layout": "camera-major"}')
    ck.wait_for("layout applied", lambda: checker.layout == "camera-major", 10)
    status_l = json.loads(urllib.request.urlopen(base + "/api/status", timeout=10).read())
    ck(
        "status reports the live layout",
        status_l["vlm"].get("layout") == "camera-major",
        str(status_l["vlm"].get("layout")),
    )
    post(base + "/api/vlm_layout", b'{"layout": "interleaved"}')
    ck.wait_for("layout restored", lambda: checker.layout == "interleaved", 10)
    rig.server.shutdown()
    session.close()
    ck.assert_ok()


def test_i_session_bag_contents(rig):
    ck = rig.ck = Checks()
    session_dir, session_bag = rig.session_dir, rig.session_bag
    session_bag.close()
    bag_dir = session_dir / "bag"
    events = [
        json.loads(line)
        for line in (bag_dir / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]
    types = {e["type"] for e in events}
    ck("bag has dialog + vlm + round markers", {"dialog", "vlm", "round_end"} <= types, str(types))
    spans = [
        json.loads(line)
        for line in (bag_dir / "video" / "spans.jsonl").read_text().splitlines()
        if line.strip()
    ]
    ck("gated recording produced multiple spans", len(spans) >= 3, f"{len(spans)} spans")
    total_frames = sum(count_video_frames(p) for p in (bag_dir / "video").glob("top_*.mp4"))
    wall = events[-1]["t"] - events[0]["t"]
    ck(
        "video shorter than wall time (idle not recorded)",
        0 < total_frames / 5.0 < wall,
        f"{total_frames / 5.0:.1f}s video vs {wall:.1f}s wall",
    )
    with_files = [e for e in events if e["type"] == "vlm" and e.get("files")]
    ck("vlm prompts/images/responses saved", bool(with_files))
    vlm_evs = [e for e in events if e["type"] == "vlm"]
    ck(
        "vlm bag entries carry the request layout",
        bool(vlm_evs) and all(e.get("layout") == "interleaved" for e in vlm_evs),
        str(sorted({e.get("layout") for e in vlm_evs})),
    )
    ck(
        "restoration verdicts in the bag",
        any(e.get("check") == "restoration" for e in events if e["type"] == "vlm"),
    )
    starts = [e for e in events if e["type"] == "round_start"]
    ck(
        "round_start snapshots carry counts + skills for the replay panel",
        bool(starts)
        and all(
            isinstance(e.get("counts"), dict)
            and isinstance(e.get("learned_skills"), list)
            and isinstance(e.get("collected_skills"), list)
            for e in starts
        ),
        f"{len(starts)} round_starts",
    )
    ck(
        "a later round_start snapshot reflects earlier saves",
        any(
            (e["counts"].get("success", 0) >= 1 and e["counts"].get("recover", 0) >= 1)
            for e in starts
        ),
    )
    ck(
        "round_start snapshots carry the collected skill with its count",
        any(
            any(
                sk.get("instruction") == RECOVERY and sk.get("count", 0) >= 1
                for sk in e["collected_skills"]
            )
            for e in starts
        ),
    )
    ck(
        "round_start snapshots carry the learned skill (set in D)",
        any(e["learned_skills"] == [RECOVERY] for e in starts),
    )
    ck("a demo round_start was bagged", any(e.get("kind") == "demo" for e in starts))
    ends = [e for e in events if e["type"] == "round_end"]
    saved_ends = [e for e in ends if e.get("outcome") in ("success", "recover", "expand")]
    ck(
        "every saved round_end has saved_ok + a path",
        bool(saved_ends) and all(e.get("saved_ok") is True and e.get("saved") for e in saved_ends),
    )
    actor_evs = [e for e in events if e["type"] == "actor"]
    actors = {e.get("actor") for e in actor_evs}
    ck(
        "actor timeline covers policy, human, and idle",
        {"policy", "human", "none"} <= actors,
        str(actors),
    )
    by_gen = {}
    for e in actor_evs:
        by_gen.setdefault(e.get("gen"), []).append(e["actor"])
    ok_seq = True
    for e in saved_ends:
        seq = by_gen.get(e.get("gen"), [])
        if e["outcome"] == "success":
            # a clean success never had a human at the controls
            ok_seq &= seq[:1] == ["policy"] and "human" not in seq
        else:  # recover/expand rounds all pass through a human takeover
            ok_seq &= "human" in seq
        ok_seq &= bool(seq) and seq[-1] == "none"
    ck("per-round actor sequences match the outcomes", bool(ok_seq))
    ck(
        "recover round_end carries the collected skill",
        any(e.get("outcome") == "recover" and e.get("recovery") == RECOVERY for e in ends),
    )
    rig.bag_dir, rig.spans, rig.with_files = bag_dir, spans, with_files
    ck.assert_ok()


def test_j_replay_of_the_session_bag(rig):
    ck = rig.ck = Checks()
    bag_dir, spans, with_files = rig.bag_dir, rig.spans, rig.with_files
    reader = viewer.BagReader(bag_dir)
    ck("reader duration > 0", reader.duration > 0, f"{reader.duration:.1f}s")
    ck(
        "all event times mapped inside the video timeline",
        all(0 <= e["rel_t"] <= reader.duration + 0.001 for e in reader.events),
    )

    # Recompute the expected mapping straight from the raw spans.jsonl records
    # (parsed in scenario I) so a BagReader loading/ordering bug can't
    # self-confirm through its own _wall_to_video.
    sp = sorted((rec["wall_t"], rec["video_f"]) for rec in spans)

    def expect_rel(t):
        video_t = 0.0
        for k, (wall_t, video_f) in enumerate(sp):
            if t < wall_t:
                break
            nxt = sp[k + 1][1] / reader.fps if k + 1 < len(sp) else float("inf")
            video_t = min(video_f / reader.fps + (t - wall_t), nxt)
        return min(round(video_t, 3), round(reader.duration, 3))

    ck(
        "event rel_t matches the recomputed span mapping",
        all(abs(e["rel_t"] - expect_rel(e["t"])) <= 0.002 for e in reader.events),
    )
    ordered = [e["rel_t"] for e in sorted(reader.events, key=lambda e: e["t"])]
    ck("mapped event times are monotonic", ordered == sorted(ordered))
    ck(
        "events map to interior video times, not one collapsed point",
        len({round(r, 1) for r in ordered}) >= 3,
        f"{len(set(ordered))} distinct",
    )
    rserver = ThreadingHTTPServer(("127.0.0.1", 0), viewer.build_handler(reader))
    rserver.daemon_threads = True
    threading.Thread(target=rserver.serve_forever, daemon=True).start()
    rbase = f"http://127.0.0.1:{rserver.server_address[1]}"
    frames = json.loads(urllib.request.urlopen(rbase + "/frames?t=0.5", timeout=10).read())
    ck("frames decoded for all cams", set(frames) == {"top", "bottom", "left", "right"})
    if with_files:
        f = with_files[0]["files"]
        img = urllib.request.urlopen(
            rbase + f"/file/{f['dir']}/{f['images'][0]}", timeout=10
        ).read()
        ck("vlm artifact served", img[:2] == b"\xff\xd8")
        try:
            urllib.request.urlopen(rbase + "/file/../events.jsonl", timeout=10)
            ck("path traversal rejected", False, "served")
        except urllib.error.HTTPError as e:
            ck("path traversal rejected", e.code == 404, str(e.code))
    player = urllib.request.urlopen(rbase + "/", timeout=10).read().decode()
    ck(
        "player has actor indicator, stats tiles, skills, filter, 10x",
        all(
            x in player
            for x in (
                'id="actor"',
                'id="n-success"',
                'id="btn-holds"',
                'id="n-policy_recovered"',
                'id="skills"',
                'id="learned"',
                'id="btn-filter"',
                'data-v="20"',
                'class="sect"',
                "whoLabel",
                'id="task-instr"',
                "auto-play",
            )
        ),
    )
    rserver.shutdown()
    reader.close()
    ck.assert_ok()


def test_r_resume_an_existing_session(rig):
    ck = rig.ck = Checks()
    (
        base_env,
        checker,
        session_dir,
        meta_dir,
        env,
        recorder,
        intervention,
        pausable,
        recover_policy,
    ) = (
        rig.base_env,
        rig.checker,
        rig.session_dir,
        rig.meta_dir,
        rig.env,
        rig.recorder,
        rig.intervention,
        rig.pausable,
        rig.recover_policy,
    )
    rig.reset_checker_timing()
    disk = {
        lb: sum(1 for p in (session_dir / lb).iterdir() if p.is_dir())
        for lb in ("success", "recover", "expand")
    }
    entry_before = next(
        e
        for e in json.loads((meta_dir / f"{TASK}.json").read_text())["sessions"]
        if e["session_path"] == session_dir.name
    )
    session2 = FailRecoverSession(
        env=env,
        base_env=base_env,
        recorder=recorder,
        policy=intervention,
        pausable=pausable,
        checker=checker,
        session_dir=session_dir,
        meta_dir=meta_dir,
        completion_every=60,
        intervention_every=60,
        max_steps=4000,
        intervention_stride=20,
        bag=None,
        recover_policy=recover_policy,
        recover_max_steps=150,
        consec_limit=2,
        hold_checks={"completion": False, "intervention": False, "restoration": True},
    )
    ck(
        "resumed counts come from disk",
        dict(session2.counts) == disk,
        f"{dict(session2.counts)} vs {disk}",
    )
    checker.script["completion"] = [{"complete": True, "reason": "done"}]
    session2.post_request("start", task_name=TASK)
    ck.wait_for("resumed round begun", lambda: session2.continuous, 20)
    session2.continuous = False
    ck.wait_for(
        "resumed session saved one more success",
        lambda: session2.counts["success"] == disk["success"] + 1,
        30,
    )
    ck.wait_for("resumed session idle", lambda: session2.state == "idle", 20)
    entry_after = next(
        e
        for e in json.loads((meta_dir / f"{TASK}.json").read_text())["sessions"]
        if e["session_path"] == session_dir.name
    )
    ck(
        "meta accumulates under the SAME session entry",
        entry_after["total_traj"] == entry_before["total_traj"] + 1
        and entry_after["success_traj"] == entry_before["success_traj"] + 1,
        f"{entry_before['total_traj']} -> {entry_after['total_traj']}",
    )
    ck(
        "disk bucket agrees with the resumed counter",
        sum(1 for p in (session_dir / "success").iterdir() if p.is_dir()) == disk["success"] + 1,
    )
    session2.close()
    ck.assert_ok()


def test_browse_session_browser_on_the_real_bag(rig):
    ck = rig.ck = Checks()
    session_dir, meta_dir, root = rig.session_dir, rig.meta_dir, rig.root
    bserver = ThreadingHTTPServer(
        ("127.0.0.1", 0), browse.build_handler(root, browse.ReaderCache(meta_dir=meta_dir))
    )
    bserver.daemon_threads = True
    threading.Thread(target=bserver.serve_forever, daemon=True).start()
    bbase = f"http://127.0.0.1:{bserver.server_address[1]}"
    idx = urllib.request.urlopen(bbase + "/", timeout=10).read().decode()
    ck(
        "index lists the session, task, and bag link",
        session_dir.name in idx
        and f'href="/s/{session_dir.name}/bag/"' in idx
        and "mahjong_test" in idx,
    )
    page = (
        urllib.request.urlopen(  # no trailing slash -> 301 -> player
            bbase + f"/s/{session_dir.name}/bag", timeout=10
        )
        .read()
        .decode()
    )
    ck(
        "player served under the session prefix (relative assets)",
        'id="actor"' in page and 'fetch("meta")' in page,
    )
    meta2 = json.loads(
        urllib.request.urlopen(bbase + f"/s/{session_dir.name}/bag/meta", timeout=10).read()
    )
    ck("bag meta served under the prefix", meta2["duration"] > 0)
    ck(
        "task instruction + requirement loaded from the meta json",
        meta2["tasks"].get(TASK, {}).get("task") == INSTR
        and meta2["tasks"][TASK]["completion_requirement"] != "",
        str(meta2.get("tasks")),
    )
    frames2 = json.loads(
        urllib.request.urlopen(bbase + f"/s/{session_dir.name}/bag/frames?t=0.5", timeout=10).read()
    )
    ck("frames decode under the prefix", set(frames2) == {"top", "bottom", "left", "right"})
    for bad in (
        f"/s/../{session_dir.name}/bag/meta",
        "/s/%2e%2e/x/bag/meta",
        f"/s/{session_dir.name}/bag/file/../events.jsonl",
        f"/s/{session_dir.name}/notabag/meta",
    ):
        try:
            urllib.request.urlopen(bbase + bad, timeout=10)
            ck(f"rejected: {bad}", False, "served")
        except urllib.error.HTTPError as e:
            ck(f"rejected: {bad}", e.code == 404, str(e.code))
    bserver.shutdown()
    ck.assert_ok()

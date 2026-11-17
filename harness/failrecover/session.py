# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fail-recover session: the 30 Hz control loop and the round state machine.

One thread drives everything through the robot stack (see stack.py):

    env    = base env -> episode recorder -> speed limiter
    policy = HTTP policy -> chunking -> low-pass filter
             -> PausableHoldPolicy -> intervention wrapper (leader arms)

Round flow (state names in parentheses; the operator UI keys off them):

    Start(task_name)
      -> demo round if the task reached the consecutive-intervention limit:
         home -> (awaiting_human) sync gesture -> (takeover) the human
         demonstrates the TASK -> gesture -> saved to expand/, counter reset
      -> otherwise a policy round:
         (starting) load or create the task meta; if no completion
         requirement is known, the requirement check writes one while the
         robot is still (before recording starts)
         -> (rollout) the task policy drives. Completion and intervention
            checks have independent cadences. By default the completion check
            holds the robot while its query runs and the intervention check
            runs in the background while the policy keeps moving; a
            background verdict acts when it arrives, one query latency after
            the frames it judged. Each check's hold mode is a UI toggle.
         -> completion => saved to success/, counter reset
         -> intervention (or the Intervene button):
              counter += 1; the pending label is expand if the scene is
              intact (a retry: the human just finishes the task), else recover
              1. the failed attempt is discarded and the robot homes
              2. if the recovery instruction is a learned skill and a
                 recovery policy is served: one timeboxed recovery-policy
                 attempt (recover_policy), checked by the restoration query;
                 success ends the round with nothing saved, failure homes again
              3. (awaiting_human) sync gesture -> (takeover) the human
                 performs ONLY the recovery (or, for a retry, the task)
                 -> gesture -> saved to recover/ or expand/
         The operator can flip the pending label before the save.

Labels: success (no intervention), recover (the human recovery segment,
recorded with task_name = the recovery instruction), expand (a human task
demonstration). The recorder writes the raw YAM episode format; episodes are
routed into buckets by pointing recorder.output_dir at the bucket before the
finalizing reset. The cut at leader-control entry re-sends the previous action
instead of homing, so it causes no motion.

Per-task meta files (task_meta.py) persist the task text, completion
requirement, behavior notes, per-session trajectory counts and the collected
recovery skills. The intervention check receives the accumulated skills for
verbatim reuse, and `learned_recover_skills` routes recoveries to the
recovery policy.

A recovery the recovery policy completes is counted (status and task meta)
but its trajectory is not saved.
"""

from __future__ import annotations

import collections
import json
import logging
import threading
import time
from pathlib import Path

import numpy as np

from . import monitor
from .robot import hold_action_from_proprio
from .task_meta import LABELS, TaskMeta, valid_task_name

logger = logging.getLogger("failrecover")

# All four cameras go to the VLM checks and the bag; the policy client reads
# only its own keys from the observation.
VLM_CAMS = ("top", "bottom", "left", "right")


def vlm_frames(obs, downsized=False, width=None) -> dict:
    """{cam: HxWx3 uint8 RGB} for the four VLM cameras present in obs.

    Always returns arrays independent of obs (downsized copies, or copies).
    """
    out = {}
    for cam in VLM_CAMS:
        frame = obs.get(f"{cam}_camera_image")
        if frame is not None:
            out[cam] = (
                monitor.downsize(frame, width or monitor.DEFAULT_IMAGE_WIDTH)
                if downsized
                else frame.copy()
            )
    return out


# The task-ready pose: arms raised with the grippers angled down over the
# table, mirrored left/right, grippers open. Passed to reset() as the
# "initial_state", so the arms interpolate there over 2 s.
READY_POSE = {
    "left_joint_pos": np.array([-0.3, 1.35, 1.6, -0.8, 0.3, -0.25]),
    "left_gripper_pos": np.ones(1),
    "right_joint_pos": np.array([0.3, 1.35, 1.6, -0.8, -0.3, 0.25]),
    "right_gripper_pos": np.ones(1),
}


class FailRecoverSession:
    """Owns the control loop; the web UI and the VLM monitor talk to it."""

    def __init__(
        self,
        env,
        base_env,
        recorder,
        policy,
        pausable,
        checker,
        session_dir: Path,
        meta_dir: Path,
        completion_every: int = 600,
        intervention_every: int = 300,
        max_steps: int = 5400,
        intervention_stride: int = 30,
        vlm_enabled: bool = True,
        bag=None,
        recover_policy=None,
        recover_max_steps: int = 1500,
        consec_limit: int = 2,
        task_prefill: str = "",
        instruction_prefill: str = "",
        control_hz: float = 30.0,
        tile_goal: int = 8,
        tile_count_task: str = "mahjong_draw",
        hold_checks: dict | None = None,
    ):
        self.env = env  # outermost env wrapper (speed limiter)
        self.base_env = base_env  # the backend's RobotEnv (observations, cameras)
        self.recorder = recorder  # the episode recorder inside env
        self.policy = policy  # outermost policy wrapper (intervention)
        self.leader_arms_enabled = bool(getattr(policy, "leader_arms_enabled", True))
        self.pausable = pausable
        self.checker = checker  # the VLM monitor (monitor.VLMMonitor) or a test stand-in
        self.vlm_enabled = vlm_enabled and checker is not None
        self.vlm_width = getattr(checker, "image_width", monitor.DEFAULT_IMAGE_WIDTH)
        self.session_dir = Path(session_dir)
        self.meta_dir = Path(meta_dir)
        self.completion_every = completion_every
        self.intervention_every = intervention_every
        self.max_steps = max_steps
        self.intervention_stride = intervention_stride
        self.bag = bag  # SessionBag or None
        self.recover_policy = recover_policy  # chunked HTTP recovery policy or None
        self.recover_max_steps = recover_max_steps
        self.consec_limit = consec_limit
        self.task_prefill = task_prefill
        self.instruction_prefill = instruction_prefill
        self.control_hz = control_hz
        # Mahjong collection: after each episode the VLM counts the tiles in
        # the hand row; at tile_goal the long run is done, the continuous loop
        # stops and the alert screen turns green until Start is pressed again.
        self.tile_goal = tile_goal
        self.tile_count_task = tile_count_task
        self.tiles_drawn = None  # last VLM hand-row count (None = unknown)
        self._need_tile_count = False  # set the moment an episode ends
        # Per-check hold toggles (UI switches): hold the robot while that
        # check's query runs instead of rolling through it.
        self.hold_checks = {"completion": True, "intervention": False, "restoration": True}
        if hold_checks:
            self.hold_checks.update(
                {k: bool(v) for k, v in hold_checks.items() if k in self.hold_checks}
            )

        self.lock = threading.Lock()
        self.state = "standby"
        self.requests = []  # commands from the UI -> control thread
        # Continuous rollout: Start arms a loop that begins a new episode after
        # every round until Stop disarms it.
        self.continuous = False
        self._last_start = None  # the request dict to replay on resume
        # One-shot timed Start (--start-rollout-after): {"at": monotonic
        # deadline, "request": start kwargs}. Fires from the control loop the
        # first time the harness is standby/idle past the deadline; a manual
        # Start consumes it, Stop cancels it.
        self.auto_start = None
        self._resume_needs_home = False  # round ended without the save homing
        self._last_actor = ""  # last (actor, mode) sent to the bag
        self.obs = None
        # Counted from disk, so a resumed session continues its totals.
        self.counts = {
            label: (
                sum(1 for p in (self.session_dir / label).iterdir() if p.is_dir())
                if (self.session_dir / label).is_dir()
                else 0
            )
            for label in LABELS
        }
        # Rounds restored by the recovery policy save no episode, so their
        # count lives in the task metas; re-summed here on resume.
        self.policy_recovered = 0
        for mp in sorted(self.meta_dir.glob("*.json")):
            try:
                data = json.loads(mp.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            for sess in data.get("sessions") or []:
                if sess.get("session_path") == self.session_dir.name:
                    self.policy_recovered += int(sess.get("policy_recovered") or 0)
        self.consec = {}  # task_name -> consecutive interventions
        self.last_saved = None
        self.events = []  # [{seq, kind, text}]
        self._seq = 0
        self.last_latency_ms = None

        # Per-round bookkeeping (reset in _begin_round)
        self.round_gen = 0
        self.task_name = ""
        self.meta = None  # TaskMeta
        self.instruction = ""
        self.requirement = ""
        self.requirement_source = ""  # "meta" | "user" | "auto" | ""
        self.behavior_notes = ""
        self.ep_steps = 0
        self.comp_steps = 0  # steps since the last completion check
        self.int_steps = 0  # steps since the last intervention check
        self.recover_steps = 0  # live step count of a recovery-policy attempt
        # Verdicts submitted before this step are stale (the operator adjusted
        # the scene by hand after they were submitted).
        self.verdict_min_step = 0
        self._menu_hold = None  # frozen action for menu/adjust holds
        self.ep_verdicts = []
        self.pending_label = ""  # "recover" | "expand" during an intervention
        self.recovery_instruction = ""
        self.scene_intact = None
        self.round_kind = "policy"  # "policy" | "demo"
        self.prev_ist = "policy_control"
        self.initial_frames = {}
        # Strided four-camera history for the intervention check: one
        # downsized snapshot every `intervention_stride` steps; 2 kept + the
        # current frames at query time = a 3-frame window over the last 2 s
        # (stride 30 at 30 Hz). The query also carries the start-of-task
        # frames.
        self.history = collections.deque(maxlen=2)
        self._gesture_notified = False

        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # ----- UI-facing API -------------------------------------------------------

    def post_request(self, kind: str, **kw) -> dict:
        # A list, not a single slot: a loop iteration can block for seconds
        # (homing, a VLM wait), and a queued Stop must never be overwritten.
        with self.lock:
            self.requests.append({"kind": kind, **kw})
        return {"ok": True}

    def schedule_start(self, delay_secs: float, **request):
        """Post a Start on the operator's behalf once `delay_secs` have passed
        and the harness is standby/idle (a Ready/Home move in progress defers
        it). The countdown is reported in status()."""
        with self.lock:
            self.auto_start = {"at": time.monotonic() + float(delay_secs), "request": dict(request)}
        self.log_event(
            f"rollout auto-starts in {delay_secs:g} s with task "
            f"'{request.get('task_name', '')}' — press Start to "
            "begin now, or Stop rollout to cancel",
            "alert",
        )

    def _cancel_auto_start(self, why: str) -> bool:
        with self.lock:
            pending, self.auto_start = self.auto_start, None
        if pending:
            self.log_event(f"auto-start cancelled — {why}")
        return pending is not None

    def _fire_auto_start_if_due(self):
        with self.lock:
            # `not self.requests`: a Stop (or Start) posted while a Ready/Home
            # move straddled the deadline is handled on the next iteration
            # before the timer may fire, as in the continuous-mode branch.
            due = (
                self.auto_start is not None
                and not self.requests
                and self.state in ("standby", "idle")
                and time.monotonic() >= self.auto_start["at"]
            )
            request = self.auto_start["request"] if due else None
            if due:
                self.auto_start = None
        if due:
            self.log_event("auto-start timer elapsed — starting the rollout")
            self._handle_request({"kind": "start", **request})

    def log_event(self, text: str, kind: str = "info"):
        with self.lock:
            self._seq += 1
            self.events.append({"seq": self._seq, "kind": kind, "text": text})
            self.events = self.events[-300:]
        logger.info("[%s] %s", kind, text)
        if self.bag is not None:
            self.bag.dialog(kind, text)

    def status(self) -> dict:
        with self.lock:
            checker = self.checker
            return {
                "state": self.state,
                "continuous": self.continuous,
                "task_name": self.task_name,
                "instruction": self.instruction,
                "task_prefill": self.task_prefill,
                "auto_start_in": (
                    max(0, round(self.auto_start["at"] - time.monotonic()))
                    if self.auto_start
                    else None
                ),
                "instruction_prefill": self.instruction_prefill,
                "step": self.ep_steps,
                "max_steps": self.max_steps,
                "intervention_state": self.prev_ist,
                "pending_label": self.pending_label,
                "recovery": self.recovery_instruction,
                "round_kind": self.round_kind,
                "consec": self.consec.get(self.task_name, 0),
                "consec_limit": self.consec_limit,
                "recover_max_steps": self.recover_max_steps,
                "recover_steps": self.recover_steps,
                "policy_recovered": self.policy_recovered,
                "leader_arms_enabled": self.leader_arms_enabled,
                "counts": dict(self.counts),
                "tile_count": {
                    # task_prefill, so a prefilled mahjong run reads yellow
                    # during the pre-Start idle/countdown, not green
                    "task": (self.task_name or self.task_prefill) == self.tile_count_task,
                    "drawn": self.tiles_drawn,
                    "goal": self.tile_goal,
                    "done": (self.tiles_drawn is not None and self.tiles_drawn >= self.tile_goal),
                },
                "last_saved": self.last_saved,
                "policy_latency_ms": self.last_latency_ms,
                "session_dir": str(self.session_dir),
                "vlm": {
                    "available": checker is not None,
                    "enabled": self.vlm_enabled,
                    "completion_every": self.completion_every,
                    "intervention_every": self.intervention_every,
                    "hold_checks": dict(self.hold_checks),
                    "history_frames": self.history.maxlen + 1,
                    "history_window_secs": round(
                        self.intervention_stride * self.history.maxlen / self.control_hz, 1
                    ),
                    "in_flight": bool(checker and checker.any_in_flight()),
                    "layout": getattr(checker, "layout", None),
                    "next_check_in": (
                        # max(0, ...): a live edit can shrink a gap below the
                        # running counter for one control step
                        max(
                            0,
                            min(
                                self.completion_every - self.comp_steps,
                                self.intervention_every - self.int_steps,
                            ),
                        )
                        if self.state == "rollout" and self.vlm_enabled and self.requirement
                        else None
                    ),
                    "checks": len(self.ep_verdicts),
                    "requirement": self.requirement,
                    "requirement_source": self.requirement_source,
                },
                "events": self.events[-80:],
            }

    def task_meta_info(self, name: str) -> dict:
        """The saved meta text for a task name (GET /api/task_meta), so the
        UI boxes show what a known name will actually load."""
        name = (name or "").strip()
        if not valid_task_name(name):
            return {"exists": False}
        meta = TaskMeta(self.meta_dir, name)
        if not meta.exists:
            return {"exists": False}
        return {
            "exists": True,
            "task": meta.data.get("task", ""),
            "completion_requirement": meta.data.get("completion_requirement", ""),
            "policy_behavior_notes": meta.data.get("policy_behavior_notes", ""),
            "learned_recover_skills": list(meta.data.get("learned_recover_skills") or []),
            # learned + collected, deduplicated: the recover-demo annotation
            # picker in the intervene menu offers these
            "all_recover_skills": meta.all_recover_skills(),
        }

    def latest_frames(self) -> dict:
        """{name: HxWx3 uint8 RGB} for the UI."""
        with self.lock:
            obs, state = self.obs, self.state
        if obs is not None and state not in ("standby", "idle", "moving"):
            return vlm_frames(obs)
        cams = getattr(self.base_env, "cameras", None) or {}
        return {name: cam.get_image() for name, cam in cams.items()}

    def bag_active(self) -> bool:
        """Record bag video only while a round is active. Hold states (VLM
        check, intervene menu, manual adjustment) are recorded too; the bag
        marks them with hold_span events (see bag_hold) and the replay viewer
        skips them by default."""
        return self.state not in ("standby", "idle", "moving")

    def bag_hold(self) -> bool:
        """The robot is frozen, waiting on the operator or a VLM query:
        recorded, but marked so the replay viewer can skip the span."""
        return self.state in ("vlm_check", "intervene_menu", "manual_adjust")

    # ----- control loop --------------------------------------------------------

    def _loop(self):
        while self.running:
            with self.lock:
                requests, self.requests = self.requests, []
            try:
                for request in requests:
                    self._handle_request(request)
                self._fire_auto_start_if_due()
                self._maybe_run_tile_count()
                if self.continuous and self._last_start and self.state == "idle":
                    with self.lock:
                        pending = bool(self.requests)
                    if not pending:
                        if self._resume_needs_home:
                            # The previous round ended without the finalizing
                            # homing (max-steps discard, policy recovery):
                            # never roll out from that stale pose.
                            with self.lock:
                                self.state = "moving"
                            self.log_event("continuous rollout: homing before the next episode")
                            self.obs = self.env.reset(
                                options={"skip_next_episode": True, "force_reset": True}
                            )
                            self._resume_needs_home = False
                            with self.lock:
                                self.state = "idle"
                        self.log_event("continuous rollout: starting the next episode")
                        self._begin_round(self._last_start)
                        if self.state == "idle":  # the start was refused; don't spin
                            self._disarm_continuous()
                if self.state in ("rollout", "awaiting_human", "takeover"):
                    self._step_round()
                elif self.state in ("intervene_menu", "manual_adjust"):
                    # The robot holds the frozen pose while the operator
                    # decides or edits the scene; keep stepping so the
                    # recorder and cameras stay in lockstep (frames tagged
                    # source "hold").
                    self.obs = self.env.step(dict(self._menu_hold))
                    # Verdicts landing now judged the scene before the pause:
                    # bag them, tell the operator, never act on them.
                    for v in self.checker.drain() if self.checker else []:
                        if self.bag is not None:
                            self.bag.vlm_record(v)
                        if v.get("gen") == self.round_gen:
                            self.log_event(
                                f"VLM {v['check']} verdict discarded — the "
                                "scene is being manually adjusted"
                            )
                else:
                    self._drain_to_bag()
                    time.sleep(0.05)  # standby/idle: the arms hold on the servo PD
            except Exception as e:
                logger.exception("control loop error")
                self.log_event(f"ERROR: {e} — round aborted, robot holding", "error")
                self._release_leaders()
                try:
                    if self.recorder.is_recording:
                        self.obs = self.env.reset(
                            options={"discard_episode": True, "skip_next_episode": True}
                        )
                except Exception:
                    logger.exception("abort cleanup failed")
                with self.lock:
                    self.state = "idle"
                self.pausable.paused = False
                self._disarm_continuous()
                try:  # close the round in the bag (replay actor/stats)
                    self._bag_actor("none", "idle")
                    if self.bag is not None:
                        self.bag.event(
                            "round_end",
                            gen=self.round_gen,
                            outcome="error",
                            task=self.task_name,
                            steps=self.ep_steps,
                            note=str(e),
                        )
                except Exception:
                    logger.exception("bag round_end after crash failed")

    def _stop_requested(self) -> bool:
        """Consume a queued Stop during blocking sub-loops. A Stop always
        disarms continuous mode too: no further episodes are started."""
        with self.lock:
            found = False
            for i, request in enumerate(self.requests):
                if request["kind"] == "stop":
                    del self.requests[i]
                    found = True
                    break
        if found:
            self._disarm_continuous()
        return found

    def _disarm_continuous(self) -> bool:
        """Returns True if continuous mode was armed (and logs the disarm)."""
        with self.lock:
            was, self.continuous = self.continuous, False
        if was:
            self.log_event("continuous rollout OFF — no further episodes will start on their own")
        return was

    def _handle_request(self, request: dict):
        kind = request["kind"]
        if kind == "start" and self.state in ("standby", "idle"):
            self._cancel_auto_start("Start pressed")
            self._begin_round(request)
            # Arm the loop only if a round is actually in flight: a refused
            # start (bad task name, missing instruction) or one stopped during
            # requirement generation must not leave the loop armed.
            if self.state not in ("standby", "idle"):
                self._last_start = dict(request)
                if not self.continuous:
                    with self.lock:
                        self.continuous = True
                    self.log_event(
                        "continuous rollout ON — a new episode "
                        "starts after every save until Stop "
                        "rollout is pressed"
                    )
        elif kind == "stop":
            was = self._disarm_continuous()
            cancelled = self._cancel_auto_start("Stop pressed")
            if self.state in (
                "starting",
                "rollout",
                "vlm_check",
                "intervening",
                "recover_policy",
                "awaiting_human",
                "takeover",
                "intervene_menu",
                "manual_adjust",
            ):
                self._discard_round("stopped by operator — round discarded")
            elif not was and not cancelled:
                self.log_event(f"ignored 'stop' in state '{self.state}'")
        elif kind == "intervene" and self.state == "rollout":
            self._enter_intervene_menu()
        elif kind == "intervene" and self.state in ("intervene_menu", "manual_adjust"):
            # The button is a toggle: pressing Intervene again resumes.
            self._handle_intervene_choice({"mode": "resume"})
        elif kind == "intervene_choice":
            self._handle_intervene_choice(request)
        elif kind == "flip_label" and self.state in ("awaiting_human", "takeover"):
            self._flip_label()
        elif kind == "vlm":
            self._handle_vlm_toggle(request)
        elif kind == "vlm_layout":
            self._handle_vlm_layout(request)
        elif kind == "check_every":
            self._handle_check_every(request)
        elif kind == "history":
            self._handle_history(request)
        elif kind == "recover_max_steps":
            self._handle_recover_max_steps(request)
        elif kind == "pause_checks":
            updates = {}
            if "enabled" in request:  # the older whole-switch form
                updates["completion"] = bool(request["enabled"])
                updates["intervention"] = bool(request["enabled"])
            for key in ("completion", "intervention", "restoration"):
                if key in request:
                    updates[key] = bool(request[key])
            changed = {k: v for k, v in updates.items() if v != self.hold_checks.get(k)}
            if changed:
                with self.lock:
                    self.hold_checks.update(changed)
                self.log_event(
                    "hold during checks: "
                    + ", ".join(
                        f"{k}={'HOLD' if v else 'rolling'}" for k, v in self.hold_checks.items()
                    )
                )
        elif kind in ("home", "ready") and self.state in ("standby", "idle"):
            with self.lock:
                self.state = "moving"
            self.log_event(f"moving both arms to the {kind} pose (2 s)")
            options = {"skip_next_episode": True, "force_reset": True}
            if kind == "ready":
                options["initial_state"] = READY_POSE
            self.obs = self.env.reset(options=options)
            with self.lock:
                self.state = "idle"
        else:
            self.log_event(f"ignored '{kind}' in state '{self.state}'")

    def _handle_check_every(self, request: dict):
        """Live-editable gaps between checks (any state). On any accepted
        change both counters restart, for predictable phasing."""
        changed = False
        for key, attr in (
            ("completion", "completion_every"),
            ("intervention", "intervention_every"),
        ):
            if key not in request:
                continue
            steps = request[key]
            if (
                isinstance(steps, bool)
                or not isinstance(steps, int)
                or not 10 <= steps <= self.max_steps
            ):
                self.log_event(
                    f"ignored {key} check gap {steps!r} — needs "
                    f"an integer in [10, {self.max_steps}]",
                    "alert",
                )
                continue
            if steps == getattr(self, attr):
                continue
            with self.lock:
                setattr(self, attr, steps)
            changed = True
            self.log_event(
                f"{key} checks now every {steps} steps"
                + (" (applies from the next boundary)" if self.state == "rollout" else "")
            )
        if changed:
            with self.lock:
                self.comp_steps = 0
                self.int_steps = 0

    def _handle_history(self, request: dict):
        """Live-editable intervention history window: the UI speaks in
        (window seconds, frame count); the stride and buffer size are
        derived. Mid-round changes just alter the sampling cadence."""
        frames = request.get("frames", self.history.maxlen + 1)
        window = request.get(
            "window_secs", self.intervention_stride * self.history.maxlen / self.control_hz
        )
        if isinstance(frames, bool) or not isinstance(frames, int) or not 2 <= frames <= 8:
            self.log_event(
                f"ignored history frames {frames!r} — needs an integer in [2, 8]", "alert"
            )
            return
        if (
            isinstance(window, bool)
            or not isinstance(window, (int, float))
            or not 0.5 <= window <= 30
        ):
            self.log_event(
                f"ignored history window {window!r} — needs seconds in [0.5, 30]", "alert"
            )
            return
        stride = max(1, round(window * self.control_hz / (frames - 1)))
        with self.lock:
            self.intervention_stride = stride
            self.history = collections.deque(self.history, maxlen=frames - 1)
        actual = stride * (frames - 1) / self.control_hz
        self.log_event(
            f"intervention history: {frames} frames over "
            f"~{actual:.1f} s (one snapshot every {stride} steps)"
        )

    def _handle_recover_max_steps(self, request: dict):
        """Live-editable recovery-policy timebox. Requests are drained by the
        control loop, so an edit posted during an attempt applies from the
        next attempt."""
        steps = request.get("steps")
        if isinstance(steps, bool) or not isinstance(steps, int) or not 30 <= steps <= 18000:
            self.log_event(
                f"ignored recover timebox {steps!r} — needs an integer in [30, 18000]", "alert"
            )
            return
        with self.lock:
            self.recover_max_steps = steps
        self.log_event(
            f"recover-policy timebox: {steps} steps "
            f"(~{steps / self.control_hz:.0f} s at "
            f"{self.control_hz:.0f} Hz)"
        )

    def _handle_vlm_toggle(self, request: dict):
        want = bool(request["enabled"])
        if self.checker is None:
            self.log_event("no VLM monitor on this run — restart with the VLM API key set", "alert")
        elif want != self.vlm_enabled:
            with self.lock:
                self.vlm_enabled = want
                self.comp_steps = 0
                self.int_steps = 0
            self.log_event(
                f"VLM checking {'enabled' if want else 'disabled'}"
                + (
                    ""
                    if want
                    else " — no automatic completion/intervention "
                    "detection until it is switched back on"
                )
            )

    def _handle_vlm_layout(self, request: dict):
        layout = request.get("layout")
        if self.checker is None:
            self.log_event("no VLM monitor on this run — restart with the VLM API key set", "alert")
        elif layout not in monitor.LAYOUTS:
            self.log_event(
                f"ignored VLM layout {layout!r} — choose from {', '.join(monitor.LAYOUTS)}",
                "alert",
            )
        elif layout != self.checker.layout:
            with self.lock:
                self.checker.layout = layout
            self.log_event(f"VLM request layout now '{layout}' (applies from the next query)")

    # ----- round lifecycle -------------------------------------------------------

    def _begin_round(self, request: dict):
        task_name = (request.get("task_name") or "").strip()
        if not valid_task_name(task_name):
            self.log_event(
                "task name is required (letters/digits/_/-), e.g. mahjong_draw — not starting",
                "alert",
            )
            return
        meta = TaskMeta(self.meta_dir, task_name)
        if meta.exists:
            instruction = meta.data["task"]
            requirement = meta.data.get("completion_requirement") or ""
            notes = meta.data.get("policy_behavior_notes") or ""
            source = "meta" if requirement else ""
            self.log_event(
                f"task meta loaded: {meta.path.name} — instruction/"
                "requirement/notes come from the meta file"
            )
        else:
            instruction = (request.get("instruction") or "").strip()
            requirement = (request.get("requirement") or "").strip()
            notes = (request.get("notes") or "").strip()
            if not instruction:
                self.log_event(
                    f"new task '{task_name}': type the task instruction first — not starting",
                    "alert",
                )
                return
            meta.create(instruction, requirement, notes)
            source = "user" if requirement else ""
            self.log_event(f"new task meta created: {meta.path.name}")

        with self.lock:
            self.round_gen += 1
            self.task_name = task_name
            self.meta = meta
            self.instruction = instruction
            self.requirement = requirement
            self.requirement_source = source
            self.behavior_notes = notes
            self.state = "starting"
            self.ep_steps = 0
            self.comp_steps = 0
            self.int_steps = 0
            self.verdict_min_step = 0
            self.ep_verdicts = []
            self.pending_label = ""
            self.recovery_instruction = ""
            self.scene_intact = None
            self.prev_ist = "policy_control"
            # A new long run after completion starts in progress (yellow), not
            # stale green from the previous run's final count.
            if self.tiles_drawn is not None and self.tiles_drawn >= self.tile_goal:
                self.tiles_drawn = None
            self.history.clear()
        self.pausable.paused = False
        self._reset_sync_gesture()

        # Past the consecutive-intervention limit: a human demonstration round.
        if self.leader_arms_enabled and self.consec.get(task_name, 0) >= self.consec_limit:
            self._begin_demo_round()
            return

        with self.lock:
            self.round_kind = "policy"
        self.log_event(
            f'[{task_name}] instruction: "{instruction}" — policy '
            "rollout starts from the current arm pose"
        )

        # Four-camera pre-task scene, used by every check this round.
        self.initial_frames = vlm_frames(
            self.base_env.get_observation(), downsized=True, width=self.vlm_width
        )
        # The requirement query runs with the robot still; it is needed before
        # recording starts anyway.
        if not self.requirement and self.vlm_enabled:
            if not self._generate_requirement_sync():
                self._discard_round("stopped by operator — round discarded")
                return

        self._bag_round_start()
        self.policy.reset()  # clears the chunk queue, the HTTP session, takeover state
        self._hold_step()
        self.obs = self.env.reset(options={"task_name": instruction})
        with self.lock:
            self.state = "rollout"
        self._bag_actor("policy", "rollout")
        self.log_event(
            "rollout started (background checks: completion "
            f"every {self.completion_every}, intervention every "
            f"{self.intervention_every} steps)"
        )

    def _begin_demo_round(self):
        with self.lock:
            self.round_kind = "demo"
            self.pending_label = "expand"
        self._bag_round_start()
        self.log_event(
            f"[{self.task_name}] {self.consec.get(self.task_name, 0)} "
            "consecutive interventions — the policy is suspended for this "
            "task; please DEMONSTRATE the task yourself (label: expand)",
            "alert",
        )
        with self.lock:
            self.state = "moving"
        self.obs = self.env.reset(options={"skip_next_episode": True, "force_reset": True})
        self._anchor_at_home()
        self._await_human(f'demonstrate the task: "{self.instruction}"')

    def _generate_requirement_sync(self) -> bool:
        """False if the operator stopped the round while we were waiting."""
        self.log_event(
            "requirement missing — asking the VLM to write it from "
            "the initial scene (robot is stationary meanwhile)"
        )
        if not self._submit_when_idle(
            "requirement",
            lambda: self.checker.submit_requirement(
                self.round_gen, 0, self.instruction, self.initial_frames, notes=self.behavior_notes
            ),
        ):
            return False
        results = self._wait_for_checks({"requirement"}, step_env=False)
        if results.get("stopped"):
            return False
        v = results.get("requirement")
        if v and not v.get("error") and v.get("requirement"):
            with self.lock:
                self.requirement = v["requirement"]
                self.requirement_source = "auto"
            self.meta.set_requirement_once(v["requirement"])
            self.log_event(
                "VLM wrote the completion requirement: "
                f'"{v["requirement"]}" (saved to the task meta)',
                "vlm-requirement",
            )
        else:
            why = (v or {}).get("error", "no result")
            self.log_event(
                f"requirement generation failed ({why}) — checks are disabled this round",
                "alert",
            )
            if self.continuous:
                # Without checks the loop would run unmonitored max-step
                # rollouts forever: run this one round, no more.
                self._disarm_continuous()
        return True

    # ----- stepping ---------------------------------------------------------------

    def _hold_step(self):
        """Command the current measured pose for one control step.

        Nothing moves, but the recorder is left holding a fresh previous
        action, so the following reset() re-sends that action (no motion)
        instead of moving to home, and a stale target from before a homing is
        never re-sent raw (that internal step bypasses the speed limiter). The
        speed limiter gets the same fresh sample, or it would clip the hold
        back toward its stale reference and command motion.
        """
        self.obs = self.base_env.get_observation()
        self.env.sync(self.obs)
        hold = hold_action_from_proprio(self.obs)
        hold["source"] = "hold"
        self.obs = self.env.step(hold)

    def _step_round(self):
        policy_obs = dict(self.obs)  # keep annotation.task out of the recorder
        policy_obs["annotation.task"] = self.instruction
        action, info = self.policy.get_action(policy_obs)
        if info.get("forward_time_ms"):
            self.last_latency_ms = round(info["forward_time_ms"], 1)

        # Intervention-wrapper transitions, checked BEFORE stepping so the
        # tick that ends a takeover is never executed or recorded.
        ist = info.get("intervention_state", "policy_control")
        prev = self.prev_ist
        self.prev_ist = ist
        if ist == "leader_control" and prev != "leader_control":
            # The human has control: start recording the human segment.
            # Recover segments are annotated with the RECOVERY instruction,
            # the language label the recovery policy trains on.
            if not self.pending_label:
                # Spontaneous takeover during a rollout (no intervention):
                # the human demonstrates the task -> expand. The rollout so
                # far is discarded by the reset below.
                with self.lock:
                    self.pending_label = "expand"
                self.pausable.paused = True  # the policy is done this round
                self.log_event(
                    "spontaneous takeover during the rollout — labeled expand (task demonstration)",
                    "alert",
                )
            self.obs = self.env.reset(
                options={"discard_episode": True, "task_name": self._takeover_instruction()}
            )
            with self.lock:
                self.state = "takeover"
            self._bag_actor("human", "takeover")
            self.log_event(
                "human has control — recording "
                f"({self.pending_label}); hold the sync button 2 s "
                "and release to finish",
                "alert",
            )
            return
        if prev == "leader_control" and ist == "policy_control":
            self._finalize_round(self.pending_label, "human segment finished (sync gesture)")
            return
        if ist == "reverse_sync" and prev == "policy_control":
            with self.lock:
                self._pre_sync_state = self.state
                self.state = "takeover"
            self._bag_actor("human", "takeover")
            self.log_event("reverse sync: leader arms moving to the robot pose")
        elif prev == "reverse_sync" and ist == "policy_control":
            # Restore whatever the sync was entered from: awaiting_human for
            # the intervention/demo path, rollout for a spontaneous gesture
            # (where the policy legitimately resumes driving).
            with self.lock:
                self.state = getattr(self, "_pre_sync_state", "awaiting_human")
            self._bag_actor("policy" if self.state == "rollout" else "human", self.state)
            self.log_event(f"reverse sync aborted (sync toggled off) — back to {self.state}")

        if self.pausable.paused and ist == "policy_control":
            action["source"] = "hold"  # true provenance (the wrapper tagged "policy")
        self.obs = self.env.step(action)
        self.ep_steps += 1
        if self.state == "rollout" and self.ep_steps % self.intervention_stride == 0:
            self.history.append(
                (self.ep_steps, vlm_frames(self.obs, downsized=True, width=self.vlm_width))
            )

        gesture = info.get("sync_gesture")
        if gesture:
            if gesture["armed"] and not self._gesture_notified:
                self._gesture_notified = True
                self.log_event(
                    "sync gesture armed — release now to "
                    + ("finish" if gesture["latched"] else "take over"),
                    "alert",
                )
            if not gesture["holding"]:
                self._gesture_notified = False

        # Leader-arm buttons: the pause button opens the intervene menu like
        # the UI button; the discard button discards the round.
        if info.get("pause_toggle") and self.state == "rollout":
            self._enter_intervene_menu()
            return
        if info.get("discard_button"):
            self._disarm_continuous()
            self._discard_round("discard button pressed — round discarded")
            return

        if self.state == "rollout":
            self._consume_rollout_verdicts()
        elif self.state != "takeover":
            # During a takeover results stay queued: a spontaneous reverse
            # sync can abort back to rollout, where they must still act; if
            # the round ends instead, the next drain drops them into the bag.
            self._drain_to_bag()
        if self.state == "rollout":
            if self.vlm_enabled and self.requirement:
                self.comp_steps += 1
                self.int_steps += 1
                due = set()
                if self.comp_steps >= self.completion_every:
                    due.add("completion")
                if self.int_steps >= self.intervention_every:
                    due.add("intervention")
                held = {k for k in due if self.hold_checks.get(k)}
                # Rolling checks submit in the background first (a busy worker
                # keeps the counter past the threshold, so the submit retries
                # each step); their query then runs while a held sibling check
                # pauses the robot, and _run_checks_paused acts on whichever
                # verdicts land during its wait.
                if "completion" in due - held and self.checker.idle("completion"):
                    self.comp_steps = 0
                    self.checker.submit_completion(
                        self.round_gen,
                        self.ep_steps,
                        self.instruction,
                        self.requirement,
                        self.initial_frames,
                        vlm_frames(self.obs, downsized=True, width=self.vlm_width),
                    )
                if "intervention" in due - held and self.checker.idle("intervention"):
                    self.int_steps = 0
                    self._submit_intervention_async()
                if held:
                    if "completion" in held:
                        self.comp_steps = 0
                    if "intervention" in held:
                        self.int_steps = 0
                    self._run_checks_paused(held)
            if self.state == "rollout" and self.ep_steps >= self.max_steps:
                self._discard_round(f"max steps ({self.max_steps}) reached — round discarded")

    def _drain_to_bag(self):
        """Results are normally consumed by the waits below; anything else
        (stopped rounds, stragglers) still lands in the bag."""
        if self.checker is None:
            return
        for v in self.checker.drain():
            if self.bag is not None:
                self.bag.vlm_record(v)

    # ----- checks that hold the robot ---------------------------------------------

    def _maybe_run_tile_count(self):
        """After an episode of the tile-count task, count the hand-row tiles.
        Skipped when the VLM is off (no green "done" detection then)."""
        if not self._need_tile_count:
            return
        self._need_tile_count = False
        if (
            self.state != "idle"
            or self.task_name != self.tile_count_task
            or not self.vlm_enabled
            or self.checker is None
            or self.obs is None
        ):
            return
        self._run_tile_count_check()

    def _run_tile_count_check(self):
        """Synchronous (the robot is idle between episodes): count the hand
        row; at the goal, stop the continuous loop and latch 'done' (green)."""
        frames = vlm_frames(self.obs, downsized=True, width=self.vlm_width)
        self.log_event("counting hand-row tiles (VLM)…")
        if not self._submit_when_idle(
            "tile_count",
            lambda: self.checker.submit_tilecount(self.round_gen, self.ep_steps, frames),
        ):
            return  # the operator stopped while we were waiting
        results = self._wait_for_checks({"tile_count"}, step_env=False)
        if results.get("stopped"):
            return
        v = results.get("tile_count") or {}
        if v.get("error") or v.get("tiles") is None:
            self.log_event(f"tile count failed ({v.get('error') or 'no count returned'})", "alert")
            return
        n = int(v["tiles"])
        with self.lock:
            self.tiles_drawn = n
        if n >= self.tile_goal:
            self.log_event(
                f"hand row: {n} / {self.tile_goal} tiles — big round "
                "COMPLETE; auto-rollout stopped, screen stays green until you "
                "reset the scene and Start again",
                "vlm-finished",
            )
            self._disarm_continuous()
        else:
            self.log_event(f"hand row: {n} / {self.tile_goal} tiles drawn")

    def _submit_when_idle(self, kind: str, submit_fn) -> bool:
        """Wait until the `kind` worker is idle, then submit; False if stopped.

        A worker still busy with a query from an aborted round would silently
        drop a new submit, and the wait that follows would hold the robot
        forever. The wait is bounded by the worker's own HTTP timeout.
        """
        while not self.checker.idle(kind):
            if self._stop_requested():
                return False
            self._drain_to_bag()
            time.sleep(0.05)
        # Idle guarantees any finished result is already drainable (the
        # worker enqueues before clearing busy). Flush it, or the wait below
        # would mistake a stale same-kind verdict for the fresh one.
        self._drain_to_bag()
        submit_fn()
        return True

    def _wait_for_checks(
        self, kinds: set, step_env: bool = True, count_steps: bool = False
    ) -> dict:
        """Hold position until every check in `kinds` returned (or errored).

        Steps the env with a frozen hold action so the recorder stays in
        lockstep; a queued Stop returns {"stopped": True}.
        """
        results = {}
        hold = None
        while kinds - set(results):
            if self._stop_requested():
                results["stopped"] = True
                return results
            if step_env:
                if hold is None:
                    hold = hold_action_from_proprio(self.obs)
                    hold["source"] = "hold"
                self.obs = self.env.step(hold)
                if count_steps:
                    self.ep_steps += 1
            else:
                time.sleep(0.03)
            for v in self.checker.drain():
                if self.bag is not None:
                    self.bag.vlm_record(v)
                if v.get("gen") != self.round_gen:
                    continue
                entry = {k: val for k, val in v.items() if k != "record"}
                self.ep_verdicts.append(entry)
                results[v["check"]] = v
        return results

    def _completion_beats_intervention(self) -> bool:
        """An intervene verdict arrived while a fresher completion query may
        still be in flight. "Completion wins" must hold across batches, or a
        finished episode is discarded and the counter bumped, so hold the
        robot briefly (at most one completion latency) to let it land.
        Returns False if the round is already over (completed or stopped)."""
        if self.checker.idle("completion"):
            return True
        self.log_event(
            "intervention verdict arrived while a completion "
            "check is in flight — holding for it (a completed "
            "task beats an intervention)"
        )
        self.pausable.paused = True
        with self.lock:
            self.state = "vlm_check"
        # Hold until the completion worker is idle, NOT until a same-round
        # verdict arrives: the in-flight query may belong to an ended round
        # (its verdict is dropped), and waiting for "ours" would then hold
        # the robot forever.
        hold, comp = None, None
        while comp is None:
            if self._stop_requested():
                self._discard_round("stopped by operator — round discarded")
                return False
            if hold is None:
                hold = hold_action_from_proprio(self.obs)
                hold["source"] = "hold"
            self.obs = self.env.step(hold)
            for v in self.checker.drain():
                if self.bag is not None:
                    self.bag.vlm_record(v)
                if v.get("gen") != self.round_gen:
                    continue
                self.ep_verdicts.append({k: val for k, val in v.items() if k != "record"})
                if v["check"] == "completion":
                    comp = v
            if comp is None and self.checker.idle("completion"):
                break  # the in-flight query was a stale round's; proceed
        if comp and not comp.get("error") and comp.get("complete"):
            self.log_event(
                f"VLM: task complete — {comp.get('reason', '')} (beats the pending intervention)",
                "vlm-finished",
            )
            self._finalize_round("success", "task completed by the policy")
            return False
        return True  # not complete / errored / stale -> intervene as planned

    def _run_checks_paused(self, kinds: set):
        """Hold mode: pause the policy and the robot, run the due checks, act
        on the verdicts, resume, so verdicts judge the exact held scene
        instead of one query latency ago. Hold frames are recorded with
        source "hold"."""
        with self.lock:
            self.state = "vlm_check"
        self.pausable.paused = True
        ok = True
        if "completion" in kinds:
            ok = self._submit_when_idle(
                "completion",
                lambda: self.checker.submit_completion(
                    self.round_gen,
                    self.ep_steps,
                    self.instruction,
                    self.requirement,
                    self.initial_frames,
                    vlm_frames(self.obs, downsized=True, width=self.vlm_width),
                ),
            )
        if ok and "intervention" in kinds:
            ok = self._submit_when_idle("intervention", lambda: self._submit_intervention_async())
        if not ok:
            self._discard_round("stopped by operator — round discarded")
            return
        results = self._wait_for_checks(set(kinds))
        if results.get("stopped"):
            self._discard_round("stopped by operator — round discarded")
            return
        completion = results.get("completion") or {}
        intervention = results.get("intervention") or {}
        for v in (completion, intervention):
            if v.get("error"):
                self.log_event(
                    f"VLM {v.get('check')} check failed ({v['error']}) — continuing", "alert"
                )
        # Completion wins: a finished task beats an intervention.
        if completion.get("complete"):
            self.log_event(f"VLM: task complete — {completion['reason']}", "vlm-finished")
            self._finalize_round("success", "task completed by the policy")
            return
        if "completion" in kinds and not completion.get("error"):
            self.log_event(
                f"VLM: not complete yet — {completion.get('reason', '')}", "vlm-continue"
            )
        if intervention.get("intervene"):
            self._start_intervention(intervention)
            return
        if "intervention" in kinds and not intervention.get("error"):
            self.log_event(f"VLM: keep going — {intervention.get('reason', '')}", "vlm-continue")
        self.pausable.paused = False  # the frozen chunk resumes where it held
        with self.lock:
            self.state = "rollout"

    def _intervention_verdict_history(self) -> list:
        """This round's previous intervention verdicts, oldest first, aged by
        step deltas (like the frame captions) and capped at the last 3; the
        prompt's ">30 s stuck on one atomic action" rule reads persistence
        off these instead of needing a longer frame window."""
        return [
            {
                "ago": round((self.ep_steps - v["step"]) / self.control_hz, 2),
                "intervene": bool(v.get("intervene")),
                "reason": str(v.get("reason") or ""),
            }
            for v in self.ep_verdicts
            if v.get("check") == "intervention" and not v.get("error")
        ][-3:]

    def _submit_intervention_async(self):
        history = list(self.history)
        if not history or history[-1][0] != self.ep_steps:
            history.append(
                (self.ep_steps, vlm_frames(self.obs, downsized=True, width=self.vlm_width))
            )
        self.checker.submit_intervention(
            self.round_gen,
            self.ep_steps,
            self.instruction,
            self.requirement,
            self.initial_frames,
            history,
            notes=self.behavior_notes,
            skills=self.meta.all_recover_skills(),
            verdicts=self._intervention_verdict_history(),
        )

    def _consume_rollout_verdicts(self):
        """Background checks: a verdict acts when it arrives. The policy kept
        rolling meanwhile, so it describes the scene about one query latency
        before now. Verdicts of ended rounds are dropped (round_gen filter);
        within a batch the completion verdict wins."""
        if self.checker is None:
            return
        verdicts = []
        for v in self.checker.drain():
            if self.bag is not None:
                self.bag.vlm_record(v)
            if v.get("gen") != self.round_gen:
                continue  # submitted by a round that already ended
            if not self.vlm_enabled:
                # In flight when the operator switched checking off; the
                # toggle promised no automatic detection until re-enabled.
                self.log_event(
                    f"VLM {v['check']} verdict discarded — "
                    "checking was switched off while the query "
                    "was in flight"
                )
                continue
            if v.get("step", 0) < self.verdict_min_step:
                # Submitted before the operator adjusted the scene by hand:
                # it judged a scene that no longer exists.
                self.log_event(
                    f"VLM {v['check']} verdict discarded — the "
                    "scene was adjusted by hand after this query "
                    "was submitted"
                )
                continue
            self.ep_verdicts.append({k: val for k, val in v.items() if k != "record"})
            verdicts.append(v)
        for v in sorted(verdicts, key=lambda x: x["check"] != "completion"):
            if v.get("error"):
                self.log_event(
                    f"VLM {v['check']} check failed ({v['error']}) — continuing", "alert"
                )
                continue
            if v["check"] == "completion":
                if v.get("complete"):
                    self.log_event(
                        f"VLM: task complete — {v['reason']} (judged at step {v['step']})",
                        "vlm-finished",
                    )
                    self._finalize_round("success", "task completed by the policy")
                    return
                self.log_event(f"VLM: not complete yet — {v.get('reason', '')}", "vlm-continue")
            elif v["check"] == "intervention":
                if v.get("intervene"):
                    if not self._completion_beats_intervention():
                        return  # stopped, or completed: the round is already over
                    self._start_intervention(v)
                    return
                self.log_event(f"VLM: keep going — {v.get('reason', '')}", "vlm-continue")

    # ----- intervention sequence -------------------------------------------------

    def _enter_intervene_menu(self):
        """The operator pressed Intervene mid-rollout: hold the robot and offer
        three choices in the UI (adjust scene / expand demo / recover demo).
        No VLM query; the operator decides. The episode keeps recording hold
        frames so the recorder stays in lockstep."""
        self.pausable.paused = True
        self._menu_hold = hold_action_from_proprio(self.obs)
        self._menu_hold["source"] = "hold"
        with self.lock:
            self.state = "intervene_menu"
        self._bag_actor("human", "intervene_menu")
        self.log_event(
            "manual intervention — choose: ADJUST the scene by "
            "hand (nothing demo-recorded), EXPAND demo (you finish "
            "the task), or RECOVER demo (pick/type the annotation "
            "first). Intervene again resumes the rollout.",
            "alert",
        )

    def _handle_intervene_choice(self, request: dict):
        mode = request.get("mode")
        if self.state not in ("intervene_menu", "manual_adjust"):
            self.log_event(f"ignored intervene choice {mode!r} in state '{self.state}'")
            return
        if mode == "resume":
            self._resume_from_menu()
        elif mode == "adjust":
            with self.lock:
                self.state = "manual_adjust"
            self._bag_actor("human", "manual_adjust")
            self.log_event(
                "manual scene adjustment — fix the scene by hand; "
                "nothing is demo-recorded. Press Resume rollout "
                "(the Intervene button) to continue this episode.",
                "alert",
            )
        elif mode == "expand":
            if not self.leader_arms_enabled:
                self.log_event(
                    "expand demos require leader arms; choose Adjust scene or Resume rollout",
                    "alert",
                )
                return
            self._start_intervention(
                {
                    "intervene": True,
                    "reason": "operator: expand demo",
                    "scene_intact": True,
                    "recovery": "",
                },
                policy_first=False,
            )
        elif mode == "recover":
            if not self.leader_arms_enabled:
                self.log_event(
                    "recover demos require leader arms; choose Adjust scene or Resume rollout",
                    "alert",
                )
                return
            annotation = str(request.get("annotation") or "").strip()
            if not annotation:
                self.log_event(
                    "recover demo needs a language annotation — "
                    "pick an existing skill or type a new one",
                    "alert",
                )
                return
            self._start_intervention(
                {
                    "intervene": True,
                    "reason": "operator: recover demo",
                    "scene_intact": False,
                    "recovery": annotation,
                },
                policy_first=False,
            )
        else:
            self.log_event(f"unknown intervene choice {mode!r}", "alert")

    def _resume_from_menu(self):
        """Back to the SAME rollout episode. Anything the VLM judged before the
        operator touched the scene is now stale: fence those verdicts out by
        submit step, re-phase the cadences, and drop the frame history."""
        adjusted = self.state == "manual_adjust"
        with self.lock:
            self.state = "rollout"
            self.verdict_min_step = self.ep_steps + 1
            self.comp_steps = 0
            self.int_steps = 0
        self.history.clear()
        self._menu_hold = None
        self.pausable.paused = False
        self._bag_actor("policy", "rollout")
        self.log_event(
            ("scene adjustment done — " if adjusted else "intervention menu dismissed — ")
            + "rollout resumed (verdicts from before the pause "
            "are discarded)"
        )

    def _start_intervention(self, v: dict, policy_first: bool = True):
        task = self.task_name
        self.consec[task] = self.consec.get(task, 0) + 1
        intact = bool(v.get("scene_intact"))
        recovery = (v.get("recovery") or "").strip()
        with self.lock:
            self.pending_label = "expand" if intact else "recover"
            self.recovery_instruction = "" if intact else recovery
            self.scene_intact = intact
        self.log_event(f"VLM: intervention needed — {v.get('reason', '')}", "vlm-intervene")
        self.log_event(
            f"[{task}] intervention {self.consec[task]}/{self.consec_limit} — "
            + (
                "scene intact: this becomes a RETRY (label expand, human finishes the task)"
                if intact
                else f'recovery needed (label recover): "{recovery}"'
            ),
            "vlm-intervene",
        )

        # Step 1: the failed attempt is discarded and the robot homes.
        with self.lock:
            self.state = "intervening"
        self._bag_actor("human", "intervention")
        self.obs = self.env.reset(
            options={"discard_episode": True, "skip_next_episode": True, "force_reset": True}
        )
        self._anchor_at_home()

        # Step 2: a learned skill with a served recovery policy is tried by
        # the policy first (skipped for operator-chosen recover demos: the
        # human explicitly asked to perform the recovery).
        if (
            policy_first
            and not intact
            and recovery
            and self.recover_policy is not None
            and self.meta.is_learned(recovery)
        ):
            outcome = self._run_recover_policy(recovery)
            if outcome == "stopped":
                self._discard_round("stopped by operator — round discarded")
                return
            if outcome == "restored":
                self._need_tile_count = True  # count the hand row after this
                self._resume_needs_home = True  # the arms end wherever it stopped
                with self.lock:
                    self.policy_recovered += 1
                self.meta.record_policy_recovery(self.session_dir.name)
                self.log_event(
                    "recover policy restored the scene — round "
                    "over, nothing saved (counter stays at "
                    f"{self.consec[task]})",
                    "vlm-finished",
                )
                if self.bag is not None:
                    self.bag.event(
                        "round_end",
                        gen=self.round_gen,
                        outcome="policy_recovered",
                        task=task,
                        steps=self.ep_steps,
                        recovery=recovery,
                    )
                self._reset_round_state()
                return
            self.log_event(
                "recover policy did NOT restore the scene — falling back to human recovery",
                "alert",
            )
            with self.lock:
                self.state = "intervening"
            self.obs = self.env.reset(options={"skip_next_episode": True, "force_reset": True})
            self._anchor_at_home()

        if not self.leader_arms_enabled:
            self._disarm_continuous()
            note = (
                "intervention requires human takeover, but leader arms "
                "are disabled — failed rollout discarded; robot homed"
            )
            self.log_event(note, "alert")
            if self.bag is not None:
                self.bag.event(
                    "round_end",
                    gen=self.round_gen,
                    outcome="discard",
                    task=self.task_name,
                    steps=self.ep_steps,
                    note=note,
                )
            self._resume_needs_home = False
            self._reset_round_state()
            return

        # Step 3: hand over to the human.
        self._await_human(
            f'perform ONLY the recovery: "{recovery}"'
            if not intact
            else f'scene is intact — finish the task: "{self.instruction}"'
        )

    def _bag_round_start(self):
        """Context for the replay viewer: its stats and skills panel is
        rebuilt from these snapshots plus the round_end outcomes."""
        if self.bag is None:
            return
        sess = next(
            (
                entry
                for entry in self.meta.data.get("sessions", [])
                if entry.get("session_path") == self.session_dir.name
            ),
            {},
        )
        self.bag.event(
            "round_start",
            gen=self.round_gen,
            task=self.task_name,
            kind=self.round_kind,
            instruction=self.instruction,
            requirement=self.requirement,
            learned_skills=list(self.meta.data.get("learned_recover_skills") or []),
            collected_skills=[dict(sk) for sk in sess.get("recover_skills", [])],
            counts={**self.counts, "policy_recovered": self.policy_recovered},
        )

    def _bag_actor(self, actor: str, mode: str):
        """Who produces the current action ("policy" | "human" | "none"), for
        the replay viewer's actor indicator; emitted when (actor, mode)
        changes."""
        if (actor, mode) != self._last_actor:
            self._last_actor = (actor, mode)
            if self.bag is not None:
                self.bag.event("actor", actor=actor, mode=mode, gen=self.round_gen)

    def _anchor_at_home(self):
        """After an intervention or demo homing, drop every stale motion
        anchor: the pausable's last action (it would re-command the pose from
        before homing), the intervention wrapper's anchor (a takeover would
        hold the robot at the last policy action and drive it back toward the
        failed pose), and any sync press armed before the
        homing (it would latch a takeover the moment ticks resume). paused
        stays True: the task policy is done for this round."""
        self.pausable.reset()
        self.pausable.paused = True
        self.policy.clear_anchor()
        self._reset_sync_gesture()

    def _await_human(self, what: str):
        with self.lock:
            self.state = "awaiting_human"
        self._bag_actor("human", "awaiting_human")
        self.log_event(
            f"{what} — hold the sync button 2 s and release to "
            "take over; the label can be flipped in the UI before "
            "the save",
            "alert",
        )

    def _takeover_instruction(self) -> str:
        if self.pending_label == "recover":
            # No recovery instruction from the VLM (a manual intervention
            # with the VLM off, or a label flip): fall back to a generic,
            # task-agnostic restoration clause.
            return self.recovery_instruction or "Restore the scene to its pre-task state."
        return self.instruction

    def _flip_label(self):
        with self.lock:
            self.pending_label = "expand" if self.pending_label == "recover" else "recover"
            label = self.pending_label
        self.recorder.task_name = self._takeover_instruction()
        self.log_event(
            f"pending label flipped to {label.upper()} (recording "
            f'annotation: "{self.recorder.task_name}")',
            "alert",
        )

    # ----- recovery-policy attempt -----------------------------------------------

    def _run_recover_policy(self, recovery: str) -> str:
        """One timeboxed attempt; returns 'restored' | 'failed' | 'stopped'.

        Not saved as data (the recovery policy already knows this skill); the
        bag still captures the video and the restoration checks.
        """
        with self.lock:
            self.state = "recover_policy"
        self._bag_actor("policy", "recover_policy")
        self.log_event(
            f'recover policy attempting: "{recovery}" (up to {self.recover_max_steps} steps)'
        )
        self.recover_policy.reset()
        steps = 0
        self.recover_steps = 0
        while steps < self.recover_max_steps:
            if self._stop_requested():
                return "stopped"
            policy_obs = dict(self.obs)
            policy_obs["annotation.task"] = recovery
            try:
                action, _ = self.recover_policy.get_action(policy_obs)
            except Exception as e:
                # A dead or slow recovery server must not abort the round to
                # idle with the arms parked over a disturbed scene: treat it
                # as a failed attempt, so the caller homes and hands off to a
                # human recovery.
                self.log_event(
                    f"recover policy error ({type(e).__name__}: {e}) — "
                    "falling back to human recovery",
                    "error",
                )
                return "failed"
            action.setdefault("source", "recover_policy")
            self.obs = self.env.step(action)
            steps += 1
            self.recover_steps = steps  # live readout for the UI status
            if self.bag is not None and steps % 50 == 0:
                # Coarse markers so the replay viewer can show the attempt's
                # running step count next to the actor indicator.
                self.bag.event(
                    "recover_progress",
                    gen=self.round_gen,
                    steps=steps,
                    max_steps=self.recover_max_steps,
                )
            # Rolling restoration mode (hold_checks["restoration"] off):
            # verdicts act as they arrive while the policy keeps recovering.
            # Other stragglers just land in the bag.
            for v in self.checker.drain() if self.checker else []:
                if self.bag is not None:
                    self.bag.vlm_record(v)
                if v.get("check") != "restoration" or v.get("gen") != self.round_gen:
                    continue
                if v.get("error"):
                    self.log_event(f"restoration check failed ({v['error']})", "alert")
                elif v.get("restored"):
                    self.log_event(f"VLM: scene restored — {v['reason']}", "vlm-finished")
                    return "restored"
                else:
                    self.log_event(f"VLM: not restored yet — {v['reason']}", "vlm-continue")
            due_check = steps % self.intervention_every == 0 or steps == self.recover_max_steps
            if (
                due_check
                and not self.hold_checks.get("restoration", True)
                and steps < self.recover_max_steps
            ):
                # Rolling: submit in the background; a busy worker just skips
                # this boundary (a sparser check, never a missed verdict).
                if self.checker.idle("restoration"):
                    self.checker.submit_restoration(
                        self.round_gen, steps, recovery, self.initial_frames, vlm_frames(self.obs)
                    )
                continue
            # Hold mode (the default), and always at the timebox's final step,
            # so the last partial window is judged before giving up: a scene
            # restored just before the timebox is not declared failed.
            if due_check:
                # The lambda runs inside _submit_when_idle, before `steps` changes.
                if not self._submit_when_idle(
                    "restoration",
                    lambda: self.checker.submit_restoration(
                        self.round_gen,
                        steps,  # noqa: B023
                        recovery,
                        self.initial_frames,
                        vlm_frames(self.obs),
                    ),
                ):
                    return "stopped"
                results = self._wait_for_checks({"restoration"})
                if results.get("stopped"):
                    return "stopped"
                v = results.get("restoration") or {}
                if v.get("error"):
                    self.log_event(f"restoration check failed ({v['error']})", "alert")
                elif v.get("restored"):
                    self.log_event(f"VLM: scene restored — {v['reason']}", "vlm-finished")
                    return "restored"
                else:
                    self.log_event(f"VLM: not restored yet — {v['reason']}", "vlm-continue")
        return "failed"

    # ----- round endings -----------------------------------------------------------

    def _reset_round_state(self):
        self._bag_actor("none", "idle")
        with self.lock:
            self.state = "idle"
            self.pending_label = ""
        self.pausable.paused = False
        self.prev_ist = "policy_control"
        self._reset_sync_gesture()

    def _discard_round(self, note: str):
        self._resume_needs_home = True  # a discard never homes
        self._release_leaders()
        if self.recorder.is_recording:
            self.obs = self.env.reset(
                options={"discard_episode": True, "skip_next_episode": True}
            )
        self.log_event(note, "alert")  # surfaces in the replay highlights
        if self.bag is not None:
            self.bag.event(
                "round_end",
                gen=self.round_gen,
                outcome="discard",
                task=self.task_name,
                steps=self.ep_steps,
                note=note,
            )
        self._reset_round_state()

    def _finalize_round(self, label: str, note: str):
        """Save the recorded episode into <session>/<label>/ and update the
        task meta and the consecutive-intervention counter."""
        assert label in LABELS, label
        self._need_tile_count = True  # count the hand row after this episode
        self._release_leaders()
        bucket = self.session_dir / label
        bucket.mkdir(parents=True, exist_ok=True)
        with self.lock:
            self.state = "moving"
        self.recorder.output_dir = bucket
        self.recorder.episode_type = f"failrecover_{label}"
        before = {p.name for p in bucket.iterdir()}
        self.obs = self.env.reset(options={"skip_next_episode": True, "force_reset": True})
        new = [p for p in bucket.iterdir() if p.name not in before]
        self._resume_needs_home = False  # the save reset above homed
        saved_path = str(new[0]) if new else None
        if new:
            self._enrich_metadata(new[0], label)
            self.meta.record_episode(
                self.session_dir.name,
                label,
                recover_skill=self.recovery_instruction if label == "recover" else "",
            )
            with self.lock:
                self.counts[label] += 1
                self.last_saved = saved_path
            self.log_event(f"{note} — saved to {new[0]}", f"save-{label}")
        else:
            self.log_event(f"{note} — but nothing was recorded (empty episode)", "alert")
        # Counter: a Success or any saved Expand (a completed task or a human
        # demonstration) resets it; a Recover keeps the increment from the
        # intervention that caused it.
        if label in ("success", "expand") and new:
            self.consec[self.task_name] = 0
        if self.bag is not None:
            self.bag.event(
                "round_end",
                gen=self.round_gen,
                outcome=label,
                task=self.task_name,
                steps=self.ep_steps,
                saved=saved_path,
                note=note,
                saved_ok=bool(new),
                recovery=(self.recovery_instruction or None) if label == "recover" else None,
            )
        self._reset_round_state()

    def _enrich_metadata(self, episode_dir: Path, label: str):
        """Add fail-recover context to the episode's metadata.json (a pure
        superset; the LeRobot converter reads only task_name and
        env_loop_frequency)."""
        meta_path = episode_dir / "metadata.json"
        try:
            meta = json.loads(meta_path.read_text())
            meta["failrecover"] = {
                "label": label,
                "task_name": self.task_name,
                "round_kind": self.round_kind,
                "instruction": self.instruction,
                "requirement": self.requirement,
                "requirement_source": self.requirement_source,
                "behavior_notes": self.behavior_notes,
                "scene_intact": self.scene_intact,
                "recovery_instruction": self.recovery_instruction or None,
                "consecutive_interventions": self.consec.get(self.task_name, 0),
                "vlm_verdicts": self.ep_verdicts,
                "session_dir": str(self.session_dir),
            }
            meta_path.write_text(json.dumps(meta, indent=2))
        except Exception:
            logger.exception("metadata enrichment failed for %s", episode_dir)

    # ----- shared helpers -------------------------------------------------------------

    def _reset_sync_gesture(self):
        self.policy.reset_gesture()

    def _release_leaders(self):
        """If a round ends while the intervention machinery is mid-flight, the
        wrapper never gets another get_action to run its own cleanup, and the
        leaders would stay stiffly servoed. Release them to gravity
        compensation here."""
        if not self.leader_arms_enabled:
            return
        try:
            if self.policy.in_takeover():
                self.policy.release_human()
                self.log_event("leader arms released to gravity comp")
            self._reset_sync_gesture()
        except Exception:
            logger.exception("leader release failed")

    def close(self):
        self.running = False
        self.thread.join(timeout=5.0)
        if self.thread.is_alive():
            # The loop is stuck in a blocking call (policy server, homing).
            # Touching the env or recorder from this thread too would race it.
            logger.warning(
                "control thread still busy at shutdown — leaving "
                "the in-flight episode to the temp-dir cleanup"
            )
            return
        self._release_leaders()
        try:
            if self.recorder.is_recording:
                self.env.reset(options={"discard_episode": True, "skip_next_episode": True})
        except Exception:
            logger.exception("final discard failed")
        # A query still in flight at shutdown would otherwise vanish; give the
        # bag whatever has finished by now.
        if self.checker is not None and self.bag is not None:
            for v in self.checker.drain():
                self.bag.vlm_record(v)

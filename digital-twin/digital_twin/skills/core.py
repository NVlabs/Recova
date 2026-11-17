# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Motion layer shared by every recovery skill.

A skill observes the simulator (body poses, contacts, contact forces) and acts
only through the twin's 14 position actuators: six arm joints and one gripper
per arm. After reset nothing writes object poses, applies forces, or adds
welds. A recovery therefore continues the exact physical state in which the
failure happened.

This module holds what all task families share: rotation helpers, the
damped-least-squares arm IK, and `SkillEnvironment`, which steps the physics
and records events, failure checkpoints, controls and states.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

ARMS = ("left", "right")

# Raised ready posture of both YAM arms (radians, joints 1-6). Every episode
# starts here, and IK falls back to it as a seed.
READY = {
    "left": np.array([-0.3, 1.35, 1.6, -0.8, 0.3, -0.25]),
    "right": np.array([0.3, 1.35, 1.6, -0.8, -0.3, 0.25]),
}

# Worktop height of the YAM Ultra station used by the pencil-box and ring twins (m).
TABLE_Z = 0.746

FRAME_PERIOD_S = 1 / 20  # saved state rate (20 Hz)
CONTROL_PERIOD_S = 0.02  # interval between Cartesian/joint waypoint commands
PENETRATION_REPORT_M = 0.0001  # contacts deeper than this count as initial overlaps


class MotionError(RuntimeError):
    """A motion or precondition failed; the episode records it as an error."""


def down_rotation(yaw):
    """Downward grasp frame: site X along the object, Y closes the jaws, Z points down."""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


def rotation_error(current, target):
    """Axis-angle vector that rotates `current` onto `target` (world frame)."""
    delta = target @ current.T
    quat = np.empty(4)
    mujoco.mju_mat2Quat(quat, delta.ravel())
    if quat[0] < 0:
        quat *= -1
    norm = np.linalg.norm(quat[1:])
    return quat[1:] * (2 * np.arctan2(norm, quat[0]) / norm if norm > 1e-9 else 2)


def align_axis(current, target):
    """Shortest rotation taking unit vector `current` onto `target`."""
    cross = np.cross(current, target)
    cosine = float(np.clip(current @ target, -1, 1))
    if cosine < -0.999:
        raise MotionError("Antiparallel grasp axis")
    skew = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]], [-cross[1], cross[0], 0]])
    return np.eye(3) + skew + skew @ skew / (1 + cosine)


class ArmIK:
    """Damped-least-squares IK for one arm's grasp site, on a private MjData."""

    def __init__(self, model, arm="left"):
        self.m = model
        self.d = mujoco.MjData(model)
        self.arm = arm
        self.sid = model.site(f"{arm}_grasp_site").id
        joints = [model.joint(f"{arm}_joint{i}").id for i in range(1, 7)]
        self.qadr = model.jnt_qposadr[joints]
        self.dof = model.jnt_dofadr[joints]
        self.low, self.high = model.jnt_range[joints].T
        self.aids = np.array([model.actuator(f"{arm}_joint{i}").id for i in range(1, 7)])
        self.jp = np.zeros((3, model.nv))
        self.jr = np.zeros((3, model.nv))

    def solve(self, pos, rotation, seed, iterations=180):
        """Joint vector reaching `pos`/`rotation` from `seed`, or None if it does not converge."""
        q = np.clip(np.asarray(seed).copy(), self.low + 0.0001, self.high - 0.0001)
        for _ in range(iterations):
            self.d.qpos[self.qadr] = q
            mujoco.mj_kinematics(self.m, self.d)
            mujoco.mj_comPos(self.m, self.d)
            ep = np.asarray(pos) - self.d.site_xpos[self.sid]
            er = rotation_error(self.d.site_xmat[self.sid].reshape(3, 3), rotation)
            if np.linalg.norm(ep) < 0.00008 and np.linalg.norm(er) < 0.001:
                return q
            mujoco.mj_jacSite(self.m, self.d, self.jp, self.jr, self.sid)
            # Rotation errors are weighted down so 1 rad counts like 18 cm.
            J = np.vstack([self.jp[:, self.dof], 0.18 * self.jr[:, self.dof]])
            error = np.r_[ep, 0.18 * er]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(6), error)
            dq *= min(1.0, 0.12 / max(np.max(abs(dq)), 1e-9))
            q = np.clip(q + dq, self.low + 0.0001, self.high - 0.0001)
        return None

    def multistart(self, pos, rotation, seed):
        """Try `seed`, the ready pose and three fixed postures; raise if none converges."""
        seeds = [
            seed,
            READY[self.arm],
            [0.0, 1.0, 1.8, 0, 0, 0],
            [0.5, 1.0, 2.2, -0.5, 0.5, 0],
            [-0.5, 1.0, 2.2, -0.5, -0.5, 0],
        ]
        for q in seeds:
            result = self.solve(pos, rotation, q)
            if result is not None:
                return result
        raise MotionError(f"Unreachable {self.arm} grasp pose: {np.round(pos, 4).tolist()}")


class SkillEnvironment:
    """A twin scene driven only through its actuators, with a full episode record.

    Subclasses set the task-specific reset and the defaults below. The record
    holds events (with simulation times), command transitions (`controls`),
    20 Hz states (`frames`) and exact failure checkpoints, and `save` writes
    them to an episode directory.
    """

    default_arm = "left"
    move_speed = 0.065  # Cartesian speed of `move` (m/s)
    move_settle = 0.25  # hold after a `move` (s)

    def __init__(self, model_path, seed=0):
        self.model_path = Path(model_path)
        self.m = mujoco.MjModel.from_xml_path(str(model_path))
        self.d = mujoco.MjData(self.m)
        self.ik = {arm: ArmIK(self.m, arm) for arm in ARMS}
        self.seed = seed
        self.phase = "initialize"
        self.events, self.frames, self.controls, self.checkpoints = [], [], [], []
        self.next_frame = 0.0
        self.max_penetration = 0.0
        self.deepest_contact = None
        self.event_log = None  # optional text stream receiving one JSON line per event

    # ----- reset helpers ---------------------------------------------------------

    def reset_arms(self, finger_opening):
        """Put both arms in READY with each finger `finger_opening` m from centre."""
        for arm, ik in self.ik.items():
            self.d.qpos[ik.qadr] = READY[arm]
            self.d.ctrl[ik.aids] = READY[arm]
            self.d.qpos[self.m.joint(arm + "_left_finger").qposadr[0]] = finger_opening
            self.d.qpos[self.m.joint(arm + "_right_finger").qposadr[0]] = -finger_opening
            self.d.ctrl[self.m.actuator(arm + "_gripper").id] = self.gripper_command(
                arm, finger_opening
            )

    def gripper_command(self, arm, finger_opening):
        """Actuator control holding each finger `finger_opening` m from centre."""
        return finger_opening

    def initial_overlaps(self):
        """Contacts penetrating deeper than PENETRATION_REPORT_M in the current state."""
        return [
            {"geoms": [self.m.geom(g).name for g in (c.geom1, c.geom2)], "depth_m": -float(c.dist)}
            for c in self.d.contact
            if c.dist < -PENETRATION_REPORT_M
        ]

    # ----- observation -----------------------------------------------------------

    def observe(self, name):
        """World position and rotation matrix of body `name`."""
        body = self.d.body(name)
        return body.xpos.copy(), body.xmat.reshape(3, 3).copy()

    def site(self, arm=None):
        """World position and rotation of an arm's grasp site."""
        site = self.d.site(self.ik[arm or self.default_arm].sid)
        return site.xpos.copy(), site.xmat.reshape(3, 3).copy()

    def body_finger_contacts(self, body, arm):
        """Names of `arm`'s finger bodies currently touching `body`."""
        bid = self.m.body(body).id
        contacts = set()
        for c in self.d.contact:
            bodies = [int(self.m.geom_bodyid[g]) for g in (c.geom1, c.geom2)]
            if bid in bodies:
                contacts.update(
                    self.m.body(b).name
                    for b in bodies
                    if self.m.body(b).name.startswith(arm + "_") and "finger" in self.m.body(b).name
                )
        return sorted(contacts)

    def contact_force(self, first, second):
        """Total contact force magnitude between two bodies (N)."""
        ids = {self.m.body(first).id, self.m.body(second).id}
        total = 0.0
        for i, c in enumerate(self.d.contact):
            if {int(self.m.geom_bodyid[g]) for g in (c.geom1, c.geom2)} == ids:
                force = np.zeros(6)
                mujoco.mj_contactForce(self.m, self.d, i, force)
                total += np.linalg.norm(force[:3])
        return float(total)

    # ----- episode record --------------------------------------------------------

    def event(self, name, **details):
        """Record a named event at the current simulation time; it also becomes the phase."""
        self.phase = name
        row = {"time_s": float(self.d.time), "event": name, **details}
        self.events.append(row)
        if self.event_log is not None:
            print(json.dumps(row), file=self.event_log, flush=True)

    def checkpoint(self, failure):
        """Save the exact failure state, then continue the SAME simulation."""
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.m, spec))
        mujoco.mj_getState(self.m, self.d, state, spec)
        self.checkpoints.append((failure, float(self.d.time), state))
        self.event(
            "failure_checkpoint", failure=failure, checkpoint=len(self.checkpoints) - 1, reset=False
        )

    # ----- actuation -------------------------------------------------------------

    def step(self, seconds):
        """Advance physics, tracking the deepest contact and saving 20 Hz states."""
        # Record each command transition at the time it takes effect, before
        # stepping. These are generated controls, in native actuator units.
        if not self.controls or not np.array_equal(self.controls[-1][1], self.d.ctrl):
            self.controls.append((float(self.d.time), self.d.ctrl.copy()))
        steps = int(round(seconds / self.m.opt.timestep))
        for _ in range(steps):
            mujoco.mj_step(self.m, self.d)
            if not np.isfinite(self.d.qpos).all() or any(w.number for w in self.d.warning):
                raise MotionError("Non-finite simulation state or MuJoCo warning")
            if self.d.ncon:
                index = int(np.argmin(self.d.contact.dist))
                depth = -float(self.d.contact[index].dist)
                if depth > self.max_penetration:
                    self.max_penetration = depth
                    c = self.d.contact[index]
                    self.deepest_contact = {
                        "time_s": float(self.d.time),
                        "phase": self.phase,
                        "geoms": [self.m.geom(g).name for g in (c.geom1, c.geom2)],
                        "depth_m": depth,
                    }
            if self.d.time + 1e-8 >= self.next_frame:
                self.frames.append(self.current_frame())
                self.next_frame += FRAME_PERIOD_S
        mujoco.mj_forward(self.m, self.d)

    def hold(self, seconds, opening=None, arm=None):
        """Optionally command a jaw opening (m between fingers), then simulate `seconds`."""
        if opening is not None:
            self.d.ctrl[self.m.actuator((arm or self.default_arm) + "_gripper").id] = opening / 2
        self.step(seconds)

    def move(self, target, rotation=None, arm=None, speed=None, settle=None):
        """Straight-line Cartesian move of the grasp site with smooth-step timing.

        Each 20 ms waypoint is solved by IK from the previous joint vector and
        sent to the position servos; a jump above 0.06 rad aborts the motion.
        """
        arm = arm or self.default_arm
        speed = self.move_speed if speed is None else speed
        settle = self.move_settle if settle is None else settle
        ik = self.ik[arm]
        start, R0 = self.site(arm)
        rotation = R0 if rotation is None else np.asarray(rotation)
        target = np.asarray(target)
        angle = np.linalg.norm(rotation_error(R0, rotation))
        duration = max(0.4, 1.5 * np.linalg.norm(target - start) / speed, angle / 0.5)
        count = int(math.ceil(duration / CONTROL_PERIOD_S))
        q = self.d.qpos[ik.qadr].copy()
        q0, q1 = np.empty(4), np.empty(4)
        mujoco.mju_mat2Quat(q0, R0.ravel())
        mujoco.mju_mat2Quat(q1, rotation.ravel())
        if q0 @ q1 < 0:
            q1 *= -1
        for i in range(1, count + 1):
            u = i / count
            u = u * u * (3 - 2 * u)
            quat = (1 - u) * q0 + u * q1
            quat /= np.linalg.norm(quat)
            R = np.empty(9)
            mujoco.mju_quat2Mat(R, quat)
            point = start + u * (target - start)
            result = ik.solve(point, R.reshape(3, 3), q, iterations=35)
            if result is None:
                result = ik.multistart(point, R.reshape(3, 3), q)
            if np.max(abs(result - q)) > 0.06:
                raise MotionError("Discontinuous IK branch or excessive joint speed")
            q = result
            self.d.ctrl[ik.aids] = q
            self.step(CONTROL_PERIOD_S)
        self.step(settle)

    def joint_move(self, arm, goal, joint_speed, settle, event):
        """Smooth-step joint-space move of one arm to `goal`, then hold `settle` s."""
        self.event(event)
        ik = self.ik[arm]
        start = self.d.qpos[ik.qadr].copy()
        count = int(math.ceil(max(0.6, 1.5 * np.max(abs(goal - start)) / joint_speed) / 0.02))
        for i in range(1, count + 1):
            u = i / count
            u = u * u * (3 - 2 * u)
            self.d.ctrl[ik.aids] = start + u * (goal - start)
            self.step(0.02)
        self.hold(settle)

    # ----- saving ----------------------------------------------------------------

    def current_frame(self):
        return (float(self.d.time), self.d.qpos.copy(), self.d.qvel.copy(), self.phase)

    def final_metrics(self):
        """Task-specific success metrics of the current state."""
        raise NotImplementedError

    def reset_record(self):
        """Task-specific reset information stored in result.json."""
        return {}

    def save(self, directory, result):
        """Write states.npz, controls.npz, failure_XX.npz and result.json to `directory`."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        frames = [*self.frames, self.current_frame()]
        np.savez_compressed(
            directory / "states.npz",
            times=[f[0] for f in frames],
            qpos=[f[1] for f in frames],
            qvel=[f[2] for f in frames],
            phase=[f[3] for f in frames],
            initial_qpos=self.initial_qpos,
        )
        np.savez_compressed(
            directory / "controls.npz",
            times=[c[0] for c in self.controls],
            controls=[c[1] for c in self.controls],
        )
        for i, (failure, time, state) in enumerate(self.checkpoints):
            np.savez_compressed(
                directory / f"failure_{i:02d}.npz",
                state=state,
                state_spec=int(mujoco.mjtState.mjSTATE_INTEGRATION),
                time_s=time,
                failure=failure,
            )
        result.update(
            seed=self.seed,
            initial_poses=self.initial_poses,
            **self.reset_record(),
            duration_s=float(self.d.time),
            events=self.events,
            max_penetration_m=self.max_penetration,
            deepest_contact=self.deepest_contact,
            final=self.final_metrics(),
            warnings={
                mujoco.mjtWarning(i).name: int(w.number)
                for i, w in enumerate(self.d.warning)
                if w.number
            },
        )
        (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")

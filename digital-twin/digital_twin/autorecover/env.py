# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A twin that replays its recorded demonstration and can also be driven by skills.

`TwinEnvironment` is a `SkillEnvironment` (digital_twin/skills/core.py), so a
recovery is written with the same calls as the shipped skills: `move`, `hold`,
`joint_move`, `observe`, `site`, `event`. On top of that it

* starts from the twin's recorded initial state with the objects optionally moved
  (`Perturbation`),
* plays the recorded actions with the replay's own event schedule (`play_demo`),
  so the unperturbed run is the twin's replay bit for bit,
* logs which parts of the scene touched between saved frames,
* saves and restores exact simulation states (`snapshot`, `restore`), and
* re-runs one grasp of the demonstration moved to where the object is now
  (`retry_phase`), the building block of the built-in recovery.

Objects are only ever moved by the robot: nothing here writes object poses
after the initial layout is set.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ..replay.simulate import TIME_EPSILON
from ..skills.core import ARMS, FRAME_PERIOD_S, TABLE_Z, MotionError, SkillEnvironment
from .geometry import (
    Transform,
    matrix_to_quat,
    quat_angle,
    quat_normalize,
    quat_to_matrix,
    relative_transform,
    slerp,
)
from .perturb import apply_to_poses

__all__ = ["ENTITY_FIXED", "TwinEnvironment", "smoothstep"]

ENTITY_FIXED = ("other", "table", "left_fingers", "right_fingers", "left_arm", "right_arm")
SETTLE_SPEED_M_S = 0.002  # an object nudged in place counts as settled below this speed
RETARGET_MAX_SHIFT_M = 0.20
RETARGET_MAX_ANGLE_RAD = math.radians(50.0)


def smoothstep(value):
    value = min(1.0, max(0.0, float(value)))
    return value * value * (3.0 - 2.0 * value)


class TwinEnvironment(SkillEnvironment):
    """One episode in a twin: recorded demonstration, skills, and a contact log."""

    default_arm = "left"
    move_speed = 0.08
    move_settle = 0.25

    def __init__(self, scene, task=None, perturbation=None, seed=0, settle_s=4.0):
        super().__init__(scene.model_path, seed)
        self.scene = scene
        self.task = task
        self.perturbation = perturbation
        self.base_dt = scene.timestep
        self.m.opt.timestep = self.base_dt
        self.duration = scene.duration
        self.demo_times = scene.times
        self.demo_controls = scene.controls
        self.actuator_ids = scene.actuator_ids
        actuators = list(scene.meta["actuators"])
        self.arm_columns = {
            arm: [actuators.index(f"{arm}_joint{i}") for i in range(1, 7)] for arm in ARMS
        }
        self.gripper_column = {arm: actuators.index(f"{arm}_gripper") for arm in ARMS}
        self._schedule = scene.schedule()
        self._event_index = 0
        self.demo_time = 0.0  # demonstration time reached so far
        self.demo_offset = 0.0  # simulation time minus demonstration time while the demo plays
        self._demo_dirty = False  # skill motion happened since the demo last advanced
        self._override = None  # (first sample, last sample, columns, joint table) while retargeting
        self.deadline = None  # simulation time a recovery must finish by

        # Bodies and the contact bookkeeping.
        self.objects = scene.free_bodies
        self._qadr, self._dadr = {}, {}
        for name in self.objects:
            joint = int(self.m.body(name).jntadr[0])
            self._qadr[name] = int(self.m.jnt_qposadr[joint])
            self._dadr[name] = int(self.m.jnt_dofadr[joint])
        self.entities = [*ENTITY_FIXED, *self.objects]
        self.entity_index = {name: i for i, name in enumerate(self.entities)}
        self._entity_of_geom = np.zeros(self.m.ngeom, dtype=np.int64)
        for geom in range(self.m.ngeom):
            body = int(self.m.geom_bodyid[geom])
            name = self.m.body(body).name
            if name in self.entity_index:
                entity = self.entity_index[name]
            elif name.startswith(("left_", "right_")):
                side = name.split("_", 1)[0]
                entity = self.entity_index[f"{side}_fingers" if "finger" in name else f"{side}_arm"]
            elif int(self.m.body_weldid[body]) == 0:
                entity = self.entity_index["table"]
            else:
                entity = 0
            self._entity_of_geom[geom] = entity
        size = len(self.entities)
        self._touch = np.zeros((size, size), dtype=bool)
        self.touch_frames = []
        self.frame_demo_times = []

        # Initial state: recorded robot joints, objects where the twin has them, then the perturbation.
        self.d.qpos[:] = scene.initial_qpos
        self.nominal_layout = {name: self.pose(name) for name in self.objects}
        self.layout = {"valid": True, "settled": False}
        self.d.ctrl[self.actuator_ids] = self.demo_controls[0]
        if perturbation is not None and perturbation.kind != "nominal":
            if task is None:
                raise ValueError(
                    "A perturbed layout needs the task model (group members and pivot)"
                )
            moved = apply_to_poses(
                perturbation,
                self.nominal_layout,
                task.group_members,
                self.nominal_layout[task.pivot][0],
            )
            for name, (pos, quat) in moved.items():
                adr = self._qadr[name]
                self.d.qpos[adr : adr + 3] = pos
                self.d.qpos[adr + 3 : adr + 7] = quat_normalize(quat)
            mujoco.mj_forward(self.m, self.d)
            if perturbation.kind == "object":
                self._settle(perturbation.target, moved[perturbation.target], settle_s)
        mujoco.mj_forward(self.m, self.d)
        self.initial_qpos = self.d.qpos.copy()
        self.initial_poses = {
            name: [float(v) for v in np.concatenate(self.pose(name))] for name in self.objects
        }

    # ----- initial layout ----------------------------------------------------------

    def _settle(self, target, intended, seconds):
        """Let a nudged object come to rest before the demonstration starts (not recorded)."""
        steps = int(round(seconds / self.base_dt))
        for _ in range(steps):
            mujoco.mj_step(self.m, self.d)
            if not np.isfinite(self.d.qpos).all():
                raise MotionError("The nudged layout is unstable")
        mujoco.mj_forward(self.m, self.d)
        speed = max(
            float(np.linalg.norm(self.d.qvel[self._dadr[name] : self._dadr[name] + 3]))
            for name in self.objects
        )
        pos, quat = self.pose(target)
        shift = float(np.linalg.norm(pos - intended[0]))
        tilt = math.degrees(quat_angle(quat, intended[1]))
        others = max(
            (
                float(np.linalg.norm(self.pose(name)[0] - self.nominal_layout[name][0]))
                for name in self.objects
                if name != target
            ),
            default=0.0,
        )
        reason = None
        if speed > SETTLE_SPEED_M_S:
            reason = f"still moving at {1000 * speed:.1f} mm/s after {seconds:.0f} s"
        elif pos[2] < intended[0][2] - 0.015 or shift > 0.03 or tilt > 25.0:
            reason = (
                f"the object left its place (moved {1000 * shift:.0f} mm, turned {tilt:.0f} deg)"
            )
        elif others > 0.01:
            reason = f"the nudge displaced a neighbour by {1000 * others:.0f} mm"
        self.layout = {
            "valid": reason is None,
            "settled": True,
            "reason": reason,
            "settle_s": float(seconds),
            "settled_shift_mm": round(1000 * shift, 2),
            "settled_tilt_deg": round(tilt, 2),
            "max_speed_mm_s": round(1000 * speed, 3),
        }
        # The demonstration starts at simulation time zero, from rest.
        self.d.time = 0.0
        self.d.qvel[:] = 0.0

    # ----- observation ---------------------------------------------------------------

    def pose(self, name):
        """World position and quaternion (w, x, y, z) of a free body."""
        adr = self._qadr[name]
        return self.d.qpos[adr : adr + 3].copy(), self.d.qpos[adr + 3 : adr + 7].copy()

    def speed(self, name):
        adr = self._dadr[name]
        return float(np.linalg.norm(self.d.qvel[adr : adr + 3]))

    def touching(self, first, second):
        """Whether two entities (object names, "table", "left_fingers", ...) are in contact now."""
        a, b = self.entity_index[first], self.entity_index[second]
        count = self.d.ncon
        if not count:
            return False
        pairs = self._entity_of_geom[self.d.contact.geom[:count]]
        return bool(
            np.any(
                ((pairs[:, 0] == a) & (pairs[:, 1] == b))
                | ((pairs[:, 0] == b) & (pairs[:, 1] == a))
            )
        )

    def command_pose(self, arm, joints):
        """Grasp-site position and rotation the servos aim for with joint command `joints`."""
        ik = self.ik[arm]
        ik.d.qpos[ik.qadr] = joints
        mujoco.mj_kinematics(ik.m, ik.d)
        return ik.d.site_xpos[ik.sid].copy(), ik.d.site_xmat[ik.sid].reshape(3, 3).copy()

    def demo_index(self, demo_time):
        """Index of the recorded action sample in effect at `demo_time`."""
        index = int(np.searchsorted(self.demo_times, demo_time + 1e-12, side="right")) - 1
        return min(len(self.demo_times) - 1, max(0, index))

    def demo_site_pose(self, arm, demo_time):
        """Grasp-site pose commanded by the recording at `demo_time`."""
        row = self.demo_controls[self.demo_index(demo_time)]
        return self.command_pose(arm, row[self.arm_columns[arm]])

    # ----- stepping --------------------------------------------------------------------

    def _after_step(self):
        d = self.d
        count = d.ncon
        if count:
            pairs = self._entity_of_geom[d.contact.geom[:count]]
            self._touch[pairs[:, 0], pairs[:, 1]] = True
            index = int(np.argmin(d.contact.dist[:count]))
            depth = -float(d.contact.dist[index])
            if depth > self.max_penetration:
                self.max_penetration = depth
                contact = d.contact[index]
                self.deepest_contact = {
                    "time_s": float(d.time),
                    "phase": self.phase,
                    "geoms": [self.m.geom(g).name for g in (contact.geom1, contact.geom2)],
                    "depth_m": depth,
                }
        if d.time + 1e-8 >= self.next_frame:
            # Stability is checked once per saved frame (every 50 ms), not every step.
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all():
                raise MotionError("Simulation became unstable")
            if any(w.number for w in d.warning):
                raise MotionError("MuJoCo warning during the episode")
            if self.deadline is not None and d.time > self.deadline:
                raise MotionError("The recovery ran past its time limit")
            self.frames.append(self.current_frame())
            self.touch_frames.append(self._touch | self._touch.T)
            self._touch = np.zeros_like(self._touch)
            self.frame_demo_times.append(
                self.demo_time if self._demo_dirty else d.time - self.demo_offset
            )
            self.next_frame += FRAME_PERIOD_S

    def step(self, seconds):
        """Advance physics under the current controls (skill motion; the demonstration waits)."""
        if not self.controls or not np.array_equal(self.controls[-1][1], self.d.ctrl):
            self.controls.append((float(self.d.time), self.d.ctrl.copy()))
        self._demo_dirty = True
        self.m.opt.timestep = self.base_dt
        for _ in range(int(round(seconds / self.base_dt))):
            mujoco.mj_step(self.m, self.d)
            self._after_step()
        mujoco.mj_forward(self.m, self.d)

    def _demo_control(self, demo_time):
        index = self.demo_index(demo_time)
        row = self.demo_controls[index]
        if self._override is not None:
            first, last, columns, table = self._override
            if first <= index <= last:
                row = row.copy()
                row[columns] = table[index - first]
        return row

    def play_demo(self, until=None):
        """Play the recorded actions up to demonstration time `until` (default: to the end).

        Steps end exactly on the replay's event times, as in the twin's own replay.
        """
        until = self.duration if until is None else min(float(until), self.duration)
        m, d, ids = self.m, self.d, self.actuator_ids
        if self._demo_dirty:
            self.demo_offset = float(d.time) - self.demo_time
            self._demo_dirty = False
        offset = self.demo_offset
        try:
            while self._event_index < len(self._schedule):
                target = self._schedule[self._event_index]
                if target > until + 1e-9:
                    break
                goal = target + offset if offset else target
                while d.time < goal - TIME_EPSILON:
                    d.ctrl[ids] = self._demo_control(d.time - offset if offset else d.time)
                    m.opt.timestep = min(self.base_dt, goal - d.time)
                    before = d.time
                    mujoco.mj_step(m, d)
                    if d.time <= before:
                        raise MotionError("Simulation time did not advance")
                    self._after_step()
                d.ctrl[ids] = self._demo_control(target)
                self._event_index += 1
                self.demo_time = target
        finally:
            m.opt.timestep = self.base_dt
        mujoco.mj_forward(m, d)

    def seek_demo(self, demo_time):
        """Continue the demonstration from `demo_time` at the current simulation state."""
        self.demo_time = float(demo_time)
        self._event_index = int(np.searchsorted(self._schedule, demo_time + 1e-9, side="right"))
        self._demo_dirty = True

    def return_to_demo(self, demo_time):
        """Bring both arms back onto the recorded path at `demo_time`; the demo continues there."""
        if not self._demo_dirty and abs(self.demo_time - demo_time) < 1e-9:
            return
        row = self.demo_controls[self.demo_index(demo_time)]
        for arm in ARMS:
            goal = row[self.arm_columns[arm]]
            if float(np.max(np.abs(self.d.qpos[self.ik[arm].qadr] - goal))) > 0.03:
                try:
                    self.raise_arm(arm)
                except MotionError:
                    pass  # no straight lift with this wrist orientation; the joint move below still applies
                self.joint_move(arm, goal, joint_speed=0.6, settle=0.2, event=f"return_{arm}_arm")
            column = self.gripper_column[arm]
            self.d.ctrl[self.actuator_ids[column]] = row[column]
        self.seek_demo(demo_time)

    # ----- exact states ----------------------------------------------------------------

    def snapshot(self):
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.m, spec))
        mujoco.mj_getState(self.m, self.d, state, spec)
        return {
            "state": state,
            "state_spec": int(spec),
            "demo_time": float(self.demo_time),
            "demo_offset": float(self.demo_offset),
            "event_index": int(self._event_index),
            "demo_dirty": bool(self._demo_dirty),
        }

    def restore(self, snapshot):
        mujoco.mj_setState(
            self.m, self.d, np.asarray(snapshot["state"]), int(snapshot["state_spec"])
        )
        mujoco.mj_forward(self.m, self.d)
        self.demo_time = float(snapshot["demo_time"])
        self.demo_offset = float(snapshot["demo_offset"])
        self._event_index = int(snapshot["event_index"])
        self._demo_dirty = bool(snapshot["demo_dirty"])
        self._override = None
        self._touch[:] = False
        self.next_frame = float(self.d.time)

    def log(self):
        """Everything recorded so far, as arrays (frames at 20 Hz)."""
        frames = self.frames or [self.current_frame()]
        size = len(self.entities)
        return {
            "times": np.array([f[0] for f in frames]),
            "qpos": np.array([f[1] for f in frames]),
            "phase": np.array([f[3] for f in frames]),
            "demo_times": np.array(self.frame_demo_times or [self.demo_time]),
            "touch": np.array(self.touch_frames, dtype=np.uint8).reshape(-1, size, size),
            "entities": np.array(self.entities),
        }

    def final_metrics(self):
        return {name: [float(v) for v in np.concatenate(self.pose(name))] for name in self.objects}

    # ----- skill helpers ------------------------------------------------------------------

    def open_gripper(self, arm, seconds=0.6, opening=0.09):
        self.hold(seconds, opening=opening, arm=arm)

    def close_gripper(self, arm, seconds=0.8, opening=0.0):
        self.hold(seconds, opening=opening, arm=arm)

    def gripper_gap(self, arm):
        """Current distance between the two pads (m)."""
        return 2.0 * float(self.d.qpos[self.m.joint(arm + "_left_finger").qposadr[0]])

    def servo_to(self, position, rotation=None, arm=None, tolerance=0.002, attempts=3, speed=None):
        """`move`, repeated with the remaining error added to the command.

        The arms of an agent-built twin can carry joint friction, so one `move`
        may stop a few millimetres short; this closes the gap.
        """
        arm = arm or self.default_arm
        goal = np.asarray(position, dtype=float)
        command = goal.copy()
        for _ in range(attempts):
            self.move(command, rotation, arm=arm, speed=speed, settle=0.4)
            error = goal - self.site(arm)[0]
            if np.linalg.norm(error) <= tolerance:
                break
            command = command + error
        return float(np.linalg.norm(goal - self.site(arm)[0]))

    def raise_arm(self, arm, height=0.20, speed=0.10):
        """Lift the grasp site straight up until it is `height` above the table."""
        position, rotation = self.site(arm)
        if position[2] < TABLE_Z + height:
            self.move([position[0], position[1], TABLE_Z + height], rotation, arm=arm, speed=speed)

    def retarget_commands(self, arm, first, last, pose_map):
        """Joint commands for samples first..last whose commanded grasp-site pose is remapped.

        `pose_map(sample, position, rotation) -> (position, rotation)` receives the
        pose the recording commands at that sample and returns the pose to command
        instead. The result follows the recording's own timing, so the servos lag it
        the way they lag the original.
        """
        ik = self.ik[arm]
        columns = self.arm_columns[arm]
        table = np.empty((last - first + 1, 6))
        previous, previous_recorded = None, None
        for row, sample in enumerate(range(first, last + 1)):
            recorded = self.demo_controls[sample, columns]
            position, rotation = pose_map(sample, *self.command_pose(arm, recorded))
            seed = recorded if previous is None else previous
            solution = ik.solve(position, rotation, seed, iterations=60)
            if solution is None:
                solution = ik.multistart(position, rotation, seed)
            if previous is not None:
                allowed = float(np.max(np.abs(recorded - previous_recorded))) + 0.08
                if float(np.max(np.abs(solution - previous))) > allowed:
                    raise MotionError("The moved grasp is not reachable without a jump of the arm")
            table[row] = solution
            previous, previous_recorded = solution, recorded
        return table

    def object_transform(self, phase):
        """Transform that carries the object's pose in the original run onto its pose now."""
        pos, quat = self.pose(phase.object)
        full = relative_transform(phase.grasp_pose[:3], phase.grasp_pose[3:], pos, quat)
        if phase.symmetry_axis is None:
            return full
        # A symmetric object (a plate) may have spun about its own axis; that spin does not
        # change the grasp, so it is dropped when it is what makes the rotation large.
        swing = relative_transform(
            phase.grasp_pose[:3], phase.grasp_pose[3:], pos, quat, symmetry_axis=phase.symmetry_axis
        )
        return swing if full.angle() > swing.angle() + math.radians(10.0) else full

    def placement_transform(self, phase):
        """Where to put the object down: follow its support if that is where it should be."""
        goal = phase.goal
        support = goal.get("support")
        if (
            not support
            or self.task is None
            or not self.task.goal_met(self, self.task.phase_for(support))
        ):
            return Transform.identity()
        pos, _ = self.pose(support)
        shift = np.array([pos[0] - goal["support_pos"][0], pos[1] - goal["support_pos"][1], 0.0])
        return Transform(pos=shift)

    def retry_phase(self, phase, lead_s=4.0, grasp_transform=None, place_transform=None):
        """Run one grasp of the demonstration again, moved to where the object is now.

        The recorded approach, grasp and lift are replayed in the frame of the
        object's current pose; the carry blends back to the recorded path so the
        object is put down where the demonstration puts it (or on its support, if
        the support is in place); after the release the arm returns to the recorded
        path, so the demonstration can simply continue at `phase.check_s`.
        """
        if self.task is None:
            raise MotionError("retry_phase needs the task model")
        if isinstance(phase, int):
            phase = self.task.phases[phase]
        arm = phase.arm
        other = "right" if arm == "left" else "left"
        grasp = self.object_transform(phase) if grasp_transform is None else grasp_transform
        place = self.placement_transform(phase) if place_transform is None else place_transform
        origin = np.asarray(phase.grasp_pose[:3])
        shift = float(np.linalg.norm(grasp.apply(origin) - origin))
        if shift > RETARGET_MAX_SHIFT_M or grasp.angle() > RETARGET_MAX_ANGLE_RAD:
            raise MotionError(
                f"{phase.object} is {1000 * shift:.0f} mm and {math.degrees(grasp.angle()):.0f} deg from "
                "where the demonstration grasps it; too far to reuse the recorded grasp"
            )
        start = max(phase.window_start_s, phase.close_s - lead_s)
        first, last = self.demo_index(start), self.demo_index(phase.check_s)
        blend0 = phase.lift_s + 0.3
        blend1 = max(blend0 + 0.6, min(blend0 + 2.5, phase.lower_s - 0.3))
        back0 = phase.open_s + 0.2
        back1 = max(back0 + 0.3, phase.check_s - 0.1)
        times = self.demo_times

        def pose_map(sample, position, rotation):
            quat = matrix_to_quat(rotation)
            pos_g, quat_g = grasp.apply_pose(position, quat)
            pos_p, quat_p = place.apply_pose(position, quat)
            w = smoothstep((times[sample] - blend0) / (blend1 - blend0))
            v = smoothstep((times[sample] - back0) / (back1 - back0))
            pos = (1 - w) * pos_g + w * pos_p
            q = slerp(quat_g, quat_p, w)
            pos = (1 - v) * pos + v * position
            q = slerp(q, quat, v)
            return pos, quat_to_matrix(q)

        table = self.retarget_commands(arm, first, last, pose_map)
        self.event(
            "retry_" + phase.object,
            arm=arm,
            shift_mm=round(1000 * shift, 1),
            turn_deg=round(math.degrees(grasp.angle()), 1),
            from_s=float(times[first]),
        )
        self.open_gripper(
            arm,
            seconds=0.4,
            opening=2.0 * float(self.demo_controls[first, self.gripper_column[arm]]),
        )
        self.raise_arm(arm)
        other_goal = self.demo_controls[first, self.arm_columns[other]]
        if float(np.max(np.abs(self.d.qpos[self.ik[other].qadr] - other_goal))) > 0.03:
            self.joint_move(
                other, other_goal, joint_speed=0.6, settle=0.2, event=f"return_{other}_arm"
            )
        self.joint_move(arm, table[0], joint_speed=0.6, settle=0.4, event=f"rewind_{arm}_arm")
        self.seek_demo(float(times[first]))
        self._override = (first, last, self.arm_columns[arm], table)
        try:
            self.event("replay_" + phase.object)
            self.play_demo(phase.check_s)
        finally:
            self._override = None

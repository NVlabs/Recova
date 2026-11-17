# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack the Pencil Box: place the Apple Pencil in its tray (left arm).

The scene is the accepted pencil-box twin: YAM Ultra arms with Linear 4310
grippers, the Apple Pencil, a tray with a recess, and the sleeve parked
beside it. The task policy picks the pencil from its observed pose, aligns
its axis with the tray, releases it, and checks that it rests seated on the
recess floor.
"""

from __future__ import annotations

import mujoco
import numpy as np

from ..core import TABLE_Z, MotionError, SkillEnvironment, align_axis, down_rotation

PEN_HALF_LENGTH = 0.083  # m (166 mm Apple Pencil)
PEN_RADIUS = 0.00445  # m

# Nominal object layout: (position m, yaw rad) of each free body.
NOMINAL = {
    "apple_pencil": ([0.30, 0.18, TABLE_Z + 0.0039], -0.84),
    "pencil_tray": ([0.32, -0.035, TABLE_Z + 0.0001], -1.35),
    "pencil_sleeve": ([0.35, -0.285, TABLE_Z + 0.0001], -1.35),
}

RANDOM_XY = 0.025  # half-width of the uniform XY perturbation of each object (m)
RANDOM_YAW = np.deg2rad(12)  # half-width of the uniform yaw perturbation (rad)
GRIPPER_START = 0.03  # initial finger offset from the jaw centre (m)


def seating_metrics(model, data):
    """Where the pencil sits relative to the tray recess, and whether it is seated.

    Seated means both pencil ends lie within the recess footprint (|x| < 96 mm,
    |y| < 6 mm), the centre is 4.8-7.5 mm above the tray origin, the axis is
    within 1 degree of horizontal, and the pencil touches the recess floor.
    """
    pen, tray = data.body("apple_pencil"), data.body("pencil_tray")
    R = tray.xmat.reshape(3, 3)
    rel = R.T @ (pen.xpos - tray.xpos)
    axis = R.T @ pen.xmat.reshape(3, 3)[:, 0]
    ends = np.array([rel - axis * PEN_HALF_LENGTH, rel + axis * PEN_HALF_LENGTH])
    floor = model.geom("tray_floor").id
    support = any(
        floor in (c.geom1, c.geom2)
        and pen.id in (model.geom_bodyid[c.geom1], model.geom_bodyid[c.geom2])
        for c in data.contact
    )
    contained = bool(
        np.max(abs(ends[:, 0])) < 0.096
        and np.max(abs(ends[:, 1])) < 0.006
        and 0.0048 < rel[2] < 0.0075
        and abs(axis[2]) < 0.0175
    )
    return {
        "relative_position_m": rel.tolist(),
        "relative_axis": axis.tolist(),
        "floor_support": bool(support),
        "contained": contained,
        "seated": contained and bool(support),
    }


class PencilEnvironment(SkillEnvironment):
    """Pencil-box twin with the left arm placing and the right arm assisting.

    `randomize` perturbs the nominal (or given) layout by up to 25 mm and 12
    degrees per object; `layout` replaces the nominal poses. Candidates whose
    objects interpenetrate by more than 0.1 mm are rejected and resampled
    before any physics step, and every rejection is recorded.
    """

    def __init__(self, model_path, seed=0, randomize=False, layout=None):
        if layout is not None:
            if set(layout) != set(NOMINAL):
                raise ValueError("Layout must specify the pen, tray and sleeve")
            for position, yaw in layout.values():
                if (
                    np.asarray(position).shape != (3,)
                    or not np.isfinite(position).all()
                    or not np.isscalar(yaw)
                    or not np.isfinite(yaw)
                ):
                    raise ValueError("Layout poses must contain a finite XYZ position and yaw")
        super().__init__(model_path, seed)
        rng = np.random.default_rng(seed)
        self.reset_arms(GRIPPER_START)
        self.layout_rejections = []
        for attempt in range(100):
            self.initial_poses = {}
            for name, (position, yaw) in (NOMINAL if layout is None else layout).items():
                pos = np.array(position, dtype=float)
                if randomize:
                    pos[:2] += rng.uniform(-RANDOM_XY, RANDOM_XY, 2)
                    yaw += rng.uniform(-RANDOM_YAW, RANDOM_YAW)
                adr = self.m.joint(name + "_free").qposadr[0]
                self.d.qpos[adr : adr + 7] = [*pos, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
                self.initial_poses[name] = {"position": pos.tolist(), "yaw": float(yaw)}
            mujoco.mj_forward(self.m, self.d)
            overlaps = self.initial_overlaps()
            if not overlaps:
                break
            self.layout_rejections.append(
                {"candidate": attempt, "poses": self.initial_poses, "overlaps": overlaps}
            )
            if not randomize:
                raise MotionError("Nominal layout has initial intersections")
        else:
            raise MotionError("Could not sample a collision-free initial layout")
        self.initial_qpos = self.d.qpos.copy()

    def finger_contacts(self):
        """Finger bodies of either arm touching the pencil."""
        fingers = set()
        pen_id = self.m.body("apple_pencil").id
        for c in self.d.contact:
            bodies = [self.m.geom_bodyid[g] for g in (c.geom1, c.geom2)]
            if pen_id in bodies:
                for bid in bodies:
                    name = self.m.body(bid).name
                    if "finger" in name:
                        fingers.add(name)
        return sorted(fingers)

    def final_metrics(self):
        return seating_metrics(self.m, self.d)

    def reset_record(self):
        return {"rejected_layout_candidates": self.layout_rejections}


def pick(env, position=None, yaw=None, depth_offset=-0.003):
    """Grasp the pencil from above with the left hand and lift it 8.5 cm.

    Targets the observed pose unless a (possibly stale) `position`/`yaw` is
    given. Returns True when the pencil is >5 cm above the table and held by
    both fingers; otherwise the hand is left empty and the caller recovers.
    """
    pos, R = env.observe("apple_pencil")
    target = pos.copy() if position is None else np.array(position).copy()
    yaw = np.arctan2(R[1, 0], R[0, 0]) if yaw is None else yaw
    orientation = down_rotation(yaw + np.pi)
    env.event("approach_pen", target=target.tolist(), yaw=float(yaw))
    env.hold(0.15, opening=0.045)
    env.move(target + [0, 0, 0.10], orientation)
    env.event("descend_to_pen")
    env.move(target + [0, 0, depth_offset], orientation, speed=0.025)
    env.event("close_gripper")
    env.hold(0.8, opening=0)
    env.event("lift_check")
    point, _ = env.site()
    env.move(point + [0, 0, 0.085], orientation, speed=0.04)
    env.hold(0.4)
    pen, _ = env.observe("apple_pencil")
    contacts = env.finger_contacts()
    ok = bool(pen[2] > TABLE_Z + 0.05 and len(contacts) >= 2)
    env.event(
        "grasp_verified" if ok else "empty_grasp", contacts=contacts, pencil_z_m=float(pen[2])
    )
    return ok


def place(env, position=None, yaw=None):
    """Lower the held pencil into the tray recess, release, and check seating.

    The goal accounts for the measured pencil-in-hand transform, so contact
    induced slip inside the grasp is compensated. Returns `seated`.
    """
    tray, Rt = env.observe("pencil_tray")
    target = tray.copy() if position is None else np.array(position).copy()
    yaw = np.arctan2(Rt[1, 0], Rt[0, 0]) if yaw is None else yaw
    # Observe the actual rigid grasp transform, including any contact-induced
    # recentering. No weld, grasp equality, mocap body or object force is used.
    sp, Rs = env.site()
    pp, Rp = env.observe("apple_pencil")
    offset = Rs.T @ (pp - sp)
    axis_in_hand = Rs.T @ Rp[:, 0]
    Rgoal = down_rotation(yaw + np.pi)
    Rgoal = align_axis(Rgoal @ axis_in_hand, np.array([np.cos(yaw), np.sin(yaw), 0])) @ Rgoal
    goal = target + [0, 0, 0.025] - Rgoal @ offset
    env.event("carry_to_tray")
    env.move(goal + [0, 0, 0.02], Rgoal)
    env.event("lower_to_tray")
    env.move(goal, Rgoal, speed=0.025)
    env.event("release_pen")
    env.hold(0.65, opening=0.06)
    sp, Rs = env.site()
    retreat = sp + [0, 0, 0.07]
    retreat[2] = min(retreat[2], 0.82)
    env.move(retreat, down_rotation(yaw + np.pi), speed=0.045)
    env.event("verify_seating")
    env.hold(1.4)
    result = seating_metrics(env.m, env.d)
    env.event("task_success" if result["seated"] else "placement_failed", **result)
    return result["seated"]

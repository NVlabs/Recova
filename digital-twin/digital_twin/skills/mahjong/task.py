# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Draw a Tile and Discard a Tile on the mahjong twin (legacy YAM + Linear 4310 station).

Discard: pick the third hand tile, stand it in the discard area, tip it face
up with the right hand, then slide the left end of the hand so the row closes
the gap. Draw: pick the exposed wall tile, lay it face down, pivot it upright
against the table, and insert it at the end of the hand row.

Policies read ground-truth tile poses and contacts; every tile is a free
rigid body moved only through finger contact.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from ..core import READY, MotionError, SkillEnvironment

SURFACE = 0.751  # height of the green mat surface (m)
HALF = np.array([0.0195, 0.015, 0.012])  # tile half extents: height, width, thickness (m)
STAND = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])  # upright, facing the robot
FACEUP = np.eye(3)
TILE_PITCH = 0.0305  # centre spacing of tiles in a row (m)
DISCARD_SPOT = [0.625, 0, SURFACE + 0.0205]  # where the discard is stood up before tipping
DRAW_STAGING = [0.40, -0.15, SURFACE + 0.014]  # where the drawn tile is laid down to pivot
RANDOM_XY = 0.006  # half-width of the rigid hand-group and wall-group translations (m)
GRIPPER_START = 0.04  # initial finger offset from the jaw centre (m)
MAX_GRIPPER_CONTROL = 0.041


def rotation(axis, angle):
    """Rotation matrix about `axis` by `angle` rad (via MuJoCo's quaternion helpers)."""
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    q, r = np.empty(4), np.empty(9)
    mujoco.mju_axisAngle2Quat(q, axis, angle)
    mujoco.mju_quat2Mat(r, q)
    return r.reshape(3, 3)


def grasp_rotation(closing, tilt=0.0):
    """Top-down grasp frame whose jaws close along `closing`, tilted by `tilt` rad.

    On this gripper, site Y is the closing direction and site Z points to the tips.
    """
    c = np.asarray(closing, dtype=float).copy()
    c[2] = 0
    c /= np.linalg.norm(c)
    down = np.array([0.0, 0.0, -1.0])
    r = np.column_stack((np.cross(c, down), c, down))
    return rotation(c, tilt) @ r


class MahjongEnvironment(SkillEnvironment):
    """Mahjong twin for `task` "draw" or "discard".

    `randomize` translates the hand group and the wall group rigidly (each
    XY uniform in +/-6 mm), which preserves the dense tile topology.
    `offsets` optionally moves or rotates individual tiles. An initial
    interpenetration deeper than 0.1 mm raises MotionError.
    """

    default_arm = "right"
    move_speed = 0.08
    move_settle = 0.45

    def __init__(self, model_path, task, seed=0, randomize=False, offsets=None):
        super().__init__(model_path, seed)
        self.task = task
        self.layout_rejections = []
        # The hand row (hand_0 .. hand_N) plus the tile being drawn or discarded.
        self.names = [
            self.m.body(i).name
            for i in range(self.m.nbody)
            if self.m.body(i).name
            and (self.m.body(i).name.startswith("hand_") or self.m.body(i).name == "target_tile")
        ]
        self.tiles = [
            self.m.body(self.m.jnt_bodyid[j]).name
            for j in range(self.m.njnt)
            if self.m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
        ]
        self.reset_arms(GRIPPER_START)
        rng = np.random.default_rng(seed)
        self.randomization = {
            "hand_xy": rng.uniform(-RANDOM_XY, RANDOM_XY, 2).tolist() if randomize else [0.0, 0.0],
            "wall_xy": rng.uniform(-RANDOM_XY, RANDOM_XY, 2).tolist() if randomize else [0.0, 0.0],
        }
        for name in self.tiles:
            adr = self.m.joint(name + "_free").qposadr[0]
            in_hand = name.startswith("hand_") or name == "target_tile" and task == "discard"
            group = "hand_xy" if in_hand else "wall_xy"
            self.d.qpos[adr : adr + 2] += self.randomization[group]
            if offsets and name in offsets:
                off = offsets[name]
                self.d.qpos[adr : adr + 3] += off.get("xyz", [0, 0, 0])
                if "quat" in off:
                    self.d.qpos[adr + 3 : adr + 7] = off["quat"]
        mujoco.mj_forward(self.m, self.d)
        self.initial_poses = {
            name: {
                "position": self.observe(name)[0].tolist(),
                "rotation": self.observe(name)[1].tolist(),
            }
            for name in self.tiles
        }
        self.initial_qpos = self.d.qpos.copy()
        bad = [
            {
                "geoms": [self.m.geom(c.geom1).name, self.m.geom(c.geom2).name],
                "depth": -float(c.dist),
            }
            for c in self.d.contact
            if c.dist < -0.0001
        ]
        if bad:
            self.layout_rejections.append(bad)
            raise MotionError("Initial layout intersects: " + str(bad[:3]))

    def gear(self, arm):
        return float(self.m.actuator(arm + "_gripper").gear[0])

    def gripper_command(self, arm, finger_opening):
        return finger_opening * self.gear(arm)

    def hold(self, seconds, opening=None, arm="right"):
        if opening is not None:
            self.d.ctrl[self.m.actuator(arm + "_gripper").id] = np.clip(
                opening / 2 * self.gear(arm), 0, MAX_GRIPPER_CONTROL
            )
        self.step(seconds)

    def close(self, opening, arm="right"):
        """Close the jaws to `opening` (m) over 0.8 s with smooth-step timing, then wait 0.6 s."""
        aid = self.m.actuator(arm + "_gripper").id
        start = float(self.d.ctrl[aid])
        goal = opening / 2 * self.gear(arm)
        for u in np.linspace(0, 1, 41):
            self.d.ctrl[aid] = start + (3 * u * u - 2 * u * u * u) * (goal - start)
            self.step(0.02)
        self.step(0.6)

    def transit(self, target, orientation, arm="right"):
        """Joint-space move to the IK solution of a pose above the work surface."""
        ik = self.ik[arm]
        start = self.d.qpos[ik.qadr].copy()
        goal = ik.multistart(np.asarray(target), orientation, start)
        duration = max(1.0, np.max(abs(goal - start)) / 0.45 * 1.5)
        for u in np.linspace(0, 1, math.ceil(duration / 0.02)):
            self.d.ctrl[ik.aids] = start + (3 * u * u - 2 * u * u * u) * (goal - start)
            self.step(0.02)
        self.step(0.8)

    def home(self, arm="right"):
        """Joint-space move back to the READY posture."""
        ik = self.ik[arm]
        start = self.d.qpos[ik.qadr].copy()
        goal = READY[arm]
        duration = max(1.0, np.max(abs(goal - start)) / 0.45 * 1.5)
        for u in np.linspace(0, 1, math.ceil(duration / 0.02)):
            self.d.ctrl[ik.aids] = start + (3 * u * u - 2 * u * u * u) * (goal - start)
            self.step(0.02)
        self.step(0.6)

    def finger_contacts(self, name="target_tile", arm="right"):
        """Names of `arm`'s finger bodies touching tile `name`."""
        return self.body_finger_contacts(name, arm)

    def supported(self, name):
        """Whether tile `name` touches the mat or the table."""
        bid = self.m.body(name).id
        return any(
            bid in [self.m.geom_bodyid[c.geom1], self.m.geom_bodyid[c.geom2]]
            and any(
                self.m.geom(g).name in ("green_mat_collision", "table") for g in (c.geom1, c.geom2)
            )
            for c in self.d.contact
        )

    def metrics(self):
        """Task success and its components.

        Success needs: the target tile done (discard: face up and supported in
        the discard zone x 0.59-0.73 m, |y| < 75 mm; draw: upright at the row
        end); a hand row that is upright, supported and compact (gaps -1..4 mm,
        x spread < 6 mm); no finger contact; settled tiles (speed < 0.015);
        and every other tile within 6 mm and 10 degrees of its reset pose.
        """
        p, r = self.observe("target_tile")
        row = sorted([n for n in self.names if n.startswith("hand_")], key=lambda n: int(n[5:]))
        if self.task == "draw":
            row.append("target_tile")
        poses = [self.observe(n) for n in row]
        ys = np.array([p[1] for p, r in poses])
        xs = np.array([p[0] for p, r in poses])
        upright = all(r[2, 0] > 0.995 and r[0, 2] < -0.995 for p, r in poses)
        supported = all(self.supported(n) for n in row)
        gaps = (ys[:-1] - ys[1:] - 0.030).tolist()
        compact = bool(all(-0.001 < g < 0.004 for g in gaps) and np.ptp(xs) < 0.006)
        if self.task == "discard":
            target_ok = bool(
                0.59 < p[0] < 0.73
                and abs(p[1]) < 0.075
                and r[2, 2] > 0.98
                and self.supported("target_tile")
            )
        else:
            target_ok = bool(r[2, 0] > 0.98 and r[0, 2] < -0.96 and self.supported("target_tile"))
        released = not self.finger_contacts() and not self.finger_contacts(arm="left")
        background = []
        for name in self.tiles:
            if name in self.names:
                continue
            pos, rot = self.observe(name)
            original = self.initial_poses[name]
            displacement = float(np.linalg.norm(pos - original["position"]))
            angle = float(
                np.arccos(
                    np.clip((np.trace(np.asarray(original["rotation"]).T @ rot) - 1) / 2, -1, 1)
                )
            )
            background.append((displacement, angle, name))
        intact = all(
            distance < 0.006 and angle < np.deg2rad(10) for distance, angle, name in background
        )
        settled = all(
            np.linalg.norm(self.d.body(name).cvel) < 0.015 for name in row + ["target_tile"]
        )
        return {
            "success": bool(
                target_ok and upright and compact and supported and released and intact and settled
            ),
            "target_ok": target_ok,
            "row_upright": bool(upright),
            "row_compact": compact,
            "row_supported": bool(supported),
            "row_gaps_m": gaps,
            "row_x_spread_m": float(np.ptp(xs)),
            "released": released,
            "settled": bool(settled),
            "background_intact": bool(intact),
            "background_max_displacement_m": max(d for d, a, n in background),
            "background_max_angle_deg": float(np.rad2deg(max(a for d, a, n in background))),
            "target_position": p.tolist(),
            "target_rotation": r.tolist(),
        }

    def final_metrics(self):
        return self.metrics()

    def reset_record(self):
        return {"task": self.task, "randomization": self.randomization}


# ----- motions -------------------------------------------------------------------


def pick(env, name="target_tile", arm="right", closing=None, height=None, tilt=0.0, cached=None):
    """Grasp a tile from above and lift it; returns True if it is lifted and held.

    Upright tiles are pinched across their faces, flat tiles across their
    width. `height` overrides the grasp height offset and `cached` replaces
    the observed position (both used to induce faults).
    """
    p, r = env.observe(name)
    upright = abs(r[2, 0]) > 0.8
    if closing is None:
        closing = (
            np.array([1.0 if arm == "left" else -1.0, 0.0, 0.0]) if upright else r[:, 0].copy()
        )
        if not upright and abs(closing[0]) > 0.2 and (closing[0] > 0) == (arm == "right"):
            closing = -closing
    orient = grasp_rotation(closing, tilt)
    target = (p if cached is None else np.asarray(cached)).copy()
    target[2] += (0.010 if upright else 0.002) if height is None else height
    env.event("approach_tile", body=name, arm=arm, position=target.tolist(), upright=bool(upright))
    env.hold(0.25, opening=0.085, arm=arm)
    env.transit(target + [0, 0, 0.095], orient, arm)
    env.move(target, orient, arm, speed=0.035, settle=0.8)
    env.event("close_on_tile", site=env.site(arm)[0].tolist())
    width = float(2 * np.abs(r.T @ np.asarray(closing) / np.linalg.norm(closing)) @ HALF)
    env.close(0.003 if upright else max(0.002, width - 0.010), arm)
    env.event("lift_tile", contacts=env.finger_contacts(name, arm))
    sp, sr = env.site(arm)
    env.move(sp + [-0.035, 0, 0.085], sr, arm, speed=0.045)
    env.hold(0.5)
    pos, _ = env.observe(name)
    ok = bool(pos[2] > SURFACE + 0.065 and len(env.finger_contacts(name, arm)) >= 2)
    env.event(
        "grasp_verified" if ok else "grasp_failed",
        body=name,
        position=pos.tolist(),
        contacts=env.finger_contacts(name, arm),
    )
    return ok


def place(env, position, orientation, name="target_tile", arm="right", lift=0.055):
    """Carry the held tile to `position`/`orientation`, servo its XY error, and release.

    Up to three corrections move the hand by the remaining tile position error
    (stopping below 0.8 mm or if the grasp is lost).
    """
    sp, sr = env.site(arm)
    p, r = env.observe(name)
    offset = sr.T @ (p - sp)
    relative = sr.T @ r
    goalr = np.asarray(orientation) @ relative.T
    goalp = np.asarray(position) - goalr @ offset
    env.event("carry_tile", body=name, goal=list(position))
    env.move(goalp + [0, 0, lift], goalr, arm, speed=0.06, settle=0.6)
    env.move(goalp, goalr, arm, speed=0.022, settle=0.5)
    servo_point = goalp.copy()
    for _ in range(3):
        actual, _ = env.observe(name)
        error = np.asarray(position) - actual
        error[2] = 0
        if np.linalg.norm(error[:2]) < 0.0008 or len(env.finger_contacts(name, arm)) < 2:
            break
        if np.linalg.norm(error) > 0.025:
            raise MotionError("Placement lost its grasp")
        servo_point += error
        env.event("placement_servo", body=name, correction=error.tolist())
        env.move(servo_point, goalr, arm, speed=0.015, settle=0.5)
    env.event("release_tile", body=name)
    env.hold(0.6, opening=0.085, arm=arm)
    sp, sr = env.site(arm)
    env.move(sp + [-0.035, 0, 0.085], sr, arm, speed=0.045)
    env.hold(0.8)
    env.event(
        "placement_observed",
        body=name,
        position=env.observe(name)[0].tolist(),
        rotation=env.observe(name)[1].tolist(),
    )


def stand_up(env, name="target_tile", arm="right", arc=np.pi / 2):
    """Pinch a flat tile across its width and pivot it upright about its far edge.

    The pivot stays table-supported. A grasp sign, lean angle and hover pose
    are searched until the whole approach and `arc` rad pivot have IK
    solutions. Returns True if the tile ends upright and supported.
    """
    p, r = env.observe(name)
    g = r[:, 0].copy()
    g[2] = 0
    g /= np.linalg.norm(g)
    axis = np.cross(g, [0, 0, 1.0])
    axis /= np.linalg.norm(axis)
    if (rotation(axis, np.pi / 2) @ g)[2] < 0:
        axis = -axis
    start = p + 0.009 * g + [0, 0, 0.002]
    pivot = p - 0.0195 * g
    pivot[2] = SURFACE
    ik = env.ik[arm]
    selected = None
    for sign in [1, -1]:
        for lean in [-0.9, -0.8, -1.0]:
            candidate = rotation(axis, lean) @ grasp_rotation(sign * axis)
            for hover in [
                start + [0, 0, 0.08],
                start + [0, 0, 0.045],
                start - candidate[:, 2] * 0.06,
            ]:
                try:
                    q = ik.multistart(hover, candidate, env.d.qpos[ik.qadr])
                except MotionError:
                    continue
                valid = True
                for u in np.linspace(0, 1, 16):
                    new = ik.solve((1 - u) * hover + u * start, candidate, q)
                    if new is None:
                        valid = False
                        break
                    q = new
                if not valid:
                    continue
                for a in np.linspace(0, arc, 32):
                    rr = rotation(axis, a)
                    new = ik.solve(pivot + rr @ (start - pivot), rr @ candidate, q)
                    if new is None:
                        valid = False
                        break
                    q = new
                if valid:
                    selected = (candidate, hover, sign, lean)
                    break
            if selected:
                break
        if selected:
            break
    if selected is None:
        raise MotionError("No feasible stand-up grasp and pivot")
    R0, hover, sign, lean = selected
    env.event("stand_approach", body=name, pivot=pivot.tolist())
    env.hold(0.3, opening=0.070, arm=arm)
    env.event("pivot_plan", closing_sign=sign, lean_rad=lean, face_up=bool(r[2, 2] > 0))
    env.transit(hover, R0, arm)
    env.move(start, R0, arm, speed=0.025, settle=0.6)
    env.close(0.015, arm)
    env.event("supported_pivot", body=name, contacts=env.finger_contacts(name, arm))
    # Recompute the actual contact frame to avoid commanding a discontinuity.
    start, R0 = env.site(arm)
    steps = int(np.ceil(arc / 0.3 / 0.02))
    q = env.d.qpos[env.ik[arm].qadr].copy()
    for a in np.linspace(0, arc, steps):
        rr = rotation(axis, a)
        point = pivot + rr @ (start - pivot)
        orient = rr @ R0
        q1 = env.ik[arm].solve(point, orient, q)
        if q1 is None or np.max(abs(q1 - q)) > 0.06:
            raise MotionError("Unreachable supported pivot")
        q = q1
        env.d.ctrl[env.ik[arm].aids] = q
        env.step(0.02)
    env.hold(0.4)
    env.event("stand_release")
    env.hold(0.6, opening=0.08, arm=arm)
    sp, _ = env.site(arm)
    retreat = sp + [0.045 if r[2, 2] > 0 else -0.045, 0, 0.065]
    env.move(retreat, grasp_rotation(sign * axis), arm, speed=0.035)
    env.hold(0.8)
    p, r = env.observe(name)
    ok = bool(r[2, 0] > 0.98 and env.supported(name))
    env.event(
        "stand_verified" if ok else "stand_failed",
        body=name,
        position=p.tolist(),
        rotation=r.tolist(),
    )
    return ok


def tip_face_up(env, name="target_tile", arm="right", stroke=0.073):
    """Push an upright tile over onto its back with a horizontal finger stroke of `stroke` m."""
    p, r = env.observe(name)
    if r[2, 2] > 0.98:
        return True
    if r[2, 0] < 0.95:
        raise MotionError("Tip requires an upright tile")
    orient = grasp_rotation([1 if arm == "left" else -1, 0, 0], -0.15)
    start = p + [-0.04, 0, 0.010]
    env.event("tip_face_up", body=name)
    env.hold(0.3, opening=0.002, arm=arm)
    env.transit(start + [0, 0, 0.085], orient, arm)
    env.move(start, orient, arm, speed=0.03)
    env.move(start + [stroke, 0, 0], orient, arm, speed=0.025)
    env.hold(0.6)
    sp, sr = env.site(arm)
    env.move(sp + [-0.065, 0, 0.075], sr, arm, speed=0.06)
    env.hold(0.8)
    ok = bool(env.observe(name)[1][2, 2] > 0.98 and env.supported(name))
    env.event("face_up_verified" if ok else "tip_failed", body=name)
    return ok


def compact_discard_row(env, fraction=1.0, feedback=True):
    """Close the hand gap: the left hand slides hand_0, which pushes hand_1 into the empty slot.

    `fraction` < 1 stops the slide early (used to induce a split row);
    `feedback` adds up to four servo corrections.
    """
    env.home("right")
    p, _ = env.observe("hand_0")
    anchor, _ = env.observe("hand_3")
    destination = anchor[1] + 2 * 0.0303
    delta = (destination - p[1]) * fraction
    orient = grasp_rotation([1, 0, 0], -0.15)
    start = p + [0, 0, 0.009]
    env.event("compact_hand_row", translation_y_m=float(delta))
    env.hold(0.3, opening=0.075, arm="left")
    env.transit(start + [0, 0, 0.11], orient, "left")
    env.move(start, orient, "left", speed=0.03)
    env.close(0.003, "left")
    actual, sr = env.site("left")
    slide_target = actual + [0, delta, 0]
    env.move(slide_target, sr, "left", speed=0.014)
    for _ in range(4 if feedback else 0):
        p, _ = env.observe("hand_0")
        error = destination - p[1]
        if abs(error) < 0.001:
            break
        slide_target[1] += error
        env.event("row_slide_servo", translation_y_m=float(error))
        env.move(slide_target, sr, "left", speed=0.01, settle=0.5)
    env.hold(0.5, opening=0.08, arm="left")
    actual, sr = env.site("left")
    env.move(actual + [0, 0, 0.09], sr, "left", speed=0.04)
    env.hold(1.0)
    env.event("row_compaction_observed", metrics=env.metrics())
    return env.metrics()["row_compact"] and env.metrics()["row_upright"]


# ----- task policies -------------------------------------------------------------


def discard_task(env):
    """Discard the target tile face up, then close the hand row."""
    if not pick(env, tilt=-0.15):
        return False
    place(env, DISCARD_SPOT, STAND)
    if not tip_face_up(env):
        return False
    compact_discard_row(env)
    env.hold(1.0)
    return env.metrics()["success"]


def insert_drawn_tile(env):
    """Pick the upright drawn tile and stand it at the end of the hand row."""
    if not pick(env, tilt=-0.15):
        return False
    anchor, _ = env.observe("hand_4")
    place(env, [anchor[0], anchor[1] - 0.0307, SURFACE + 0.0205], STAND)
    env.hold(1.0)
    env.event("draw_task_observed", metrics=env.metrics())
    return env.metrics()["success"]


def draw_task(env):
    """Draw the wall tile, lay it face down, stand it up, and add it to the hand."""
    if not pick(env):
        return False
    place(env, DRAW_STAGING, rotation([0, 1, 0], np.pi))
    if not stand_up(env):
        return False
    return insert_drawn_tile(env)

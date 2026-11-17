# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stack the Rings: insert the green ring onto the peg so it rests on the blue ring.

The scene is the accepted ring twin: YAM Ultra arms with Linear 4310
grippers, hollow rings and a movable peg stand carrying the purple and blue
rings. The right arm grasps the green ring with a tilted grasp, levels its
bore over the peg tip, lowers it with contact checks and releases it.
"""

from __future__ import annotations

import json

import mujoco
import numpy as np

from ..core import READY, TABLE_Z, MotionError, SkillEnvironment, align_axis, down_rotation

OBJECTS = ("purple_ring", "blue_ring", "orange_ring", "green_ring", "peg_stand")
TARGET = "green_ring"
PEG_GROUP = ("peg_stand", "purple_ring", "blue_ring")  # these move together
PEG_TOP = 0.179  # peg tip height above the stand origin, along the peg axis (m)
GRIPPER_START = 0.04  # initial finger offset from the jaw centre (m)
RIM_FORCE_LIMIT = 0.55  # ring/peg contact force that stops an unthreaded descent (N)


def tilted_grasp(yaw=-2.8, pitch=-0.4):
    """Grasp frame pitched 0.4 rad from vertical, which keeps the ring reachable at peg height."""
    c, s = np.cos(pitch), np.sin(pitch)
    return down_rotation(yaw) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def clear_idle_arm(env):
    """Move the unoccupied left hand out of the right arm's approach corridor."""
    goal = READY["left"].copy()
    goal[0] = 0.65
    env.joint_move("left", goal, joint_speed=0.4, settle=0.4, event="clear_idle_left_arm")


def interarm_contacts(env):
    """Contacts between left- and right-arm bodies with a normal force above 0.02 N."""
    contacts = []
    for i, contact in enumerate(env.d.contact):
        names = [env.m.body(int(env.m.geom_bodyid[g])).name for g in (contact.geom1, contact.geom2)]
        if any(n.startswith("left_") for n in names) and any(n.startswith("right_") for n in names):
            force = np.zeros(6)
            mujoco.mj_contactForce(env.m, env.d, i, force)
            if force[0] > 0.02:
                contacts.append({"bodies": names, "normal_force_n": float(force[0])})
    return contacts


def insertion_metrics(model, data):
    """Whether the green ring is threaded on the peg and seated on the blue ring.

    Threaded: the shaft passes through the 8 mm-radius, 11 mm straight bore
    (0.15 mm contact tolerance) with the ring below the tip and tilted less
    than 12 degrees. Seated: threaded, released, touching the blue ring,
    12.5-17.5 mm above it, and both ring and peg within 5 degrees of upright.
    """
    ring, peg, blue = data.body(TARGET), data.body("peg_stand"), data.body("blue_ring")
    axis = peg.xmat.reshape(3, 3)[:, 2]
    normal = ring.xmat.reshape(3, 3)[:, 2]
    cosine = abs(float(normal @ axis))
    axial = float(axis @ (ring.xpos - peg.xpos))
    # Intersect the shaft centreline with the ring's central plane.
    denom = float(normal @ axis)
    distance = float(normal @ (ring.xpos - peg.xpos)) / denom if abs(denom) > 1e-6 else 1e6
    radial = float(np.linalg.norm(peg.xpos + distance * axis - ring.xpos))
    supported, held = False, False
    for contact in data.contact:
        bodies = [int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2)]
        if ring.id in bodies:
            supported |= blue.id in bodies
            held |= any("finger" in model.body(b).name for b in bodies)
    relative_height = float(axis @ (ring.xpos - blue.xpos))
    tilt = float(np.rad2deg(np.arccos(np.clip(cosine, 0, 1))))
    peg_tilt = float(np.rad2deg(np.arccos(np.clip(axis[2], -1, 1))))
    # The straight bore is 11 mm tall between its two 2 mm bevels. Bound the
    # shaft's oblique section and offset at both ends of that straight part.
    required_radius = radial + 0.0055 * np.tan(np.deg2rad(tilt)) + 0.006 / max(cosine, 1e-6)
    clearance = 0.008 - float(required_radius)
    threaded = bool(0.025 < axial < PEG_TOP - 0.004 and clearance >= -0.00015 and tilt < 12)
    seated = bool(
        threaded
        and supported
        and not held
        and 0.0125 < relative_height < 0.0175
        and tilt < 5
        and peg_tilt < 5
    )
    return {
        "seated": seated,
        "threaded": threaded,
        "blue_support": bool(supported),
        "held": bool(held),
        "shaft_offset_m": radial,
        "height_along_peg_m": axial,
        "shaft_clearance_m": clearance,
        "height_above_blue_m": relative_height,
        "ring_tilt_deg": tilt,
        "peg_tilt_deg": peg_tilt,
        "ring_position": ring.xpos.tolist(),
    }


class RingEnvironment(SkillEnvironment):
    """Ring twin with the right arm inserting and the left arm idle or assisting.

    `layout` maps each of OBJECTS to a 7-vector pose (XYZ, unit quaternion);
    without it the model's own poses are used. An initial interpenetration
    deeper than 0.1 mm raises MotionError before any physics step.
    """

    default_arm = "right"
    move_speed = 0.05

    def __init__(self, model_path, seed=0, layout=None):
        super().__init__(model_path, seed)
        self.last_failure = None
        self.layout_rejections = []
        self.initial_poses = {}
        self.reset_arms(GRIPPER_START)
        if layout is not None and set(layout) != set(OBJECTS):
            raise ValueError("Circle layout must specify all four rings and the peg stand")
        for name in OBJECTS:
            body = self.m.body(name)
            pose = (
                np.r_[body.pos, body.quat]
                if layout is None
                else np.asarray(layout[name], dtype=float)
            )
            if (
                pose.shape != (7,)
                or not np.isfinite(pose).all()
                or abs(np.linalg.norm(pose[3:]) - 1) > 1e-6
            ):
                raise ValueError("Object pose must have finite XYZ and a unit quaternion")
            adr = self.m.joint(name + "_free").qposadr[0]
            self.d.qpos[adr : adr + 7] = pose
            self.initial_poses[name] = pose.tolist()
        mujoco.mj_forward(self.m, self.d)
        overlaps = self.initial_overlaps()
        if overlaps:
            raise MotionError("Initial circle layout intersects: " + json.dumps(overlaps[:5]))
        self.initial_qpos = self.d.qpos.copy()

    def finger_contacts(self, body=TARGET, arm="right"):
        """Names of `arm`'s finger bodies touching `body` (default: the green ring)."""
        return self.body_finger_contacts(body, arm)

    def contact_force(self, first=TARGET, second="peg_stand"):
        """Total contact force between two bodies (default: green ring and peg), N."""
        return super().contact_force(first, second)

    def final_metrics(self):
        return insertion_metrics(self.m, self.d)


def pick_ring(env, position=None, rotation=None):
    """Grasp the green ring with the right hand and lift it 23 cm.

    Targets the observed ring position unless a (possibly stale) `position` is
    given. Returns True when the ring is >15 cm above the table and both
    fingers touch it.
    """
    ring, _ = env.observe(TARGET)
    point = ring.copy() if position is None else np.asarray(position).copy()
    R = tilted_grasp() if rotation is None else rotation
    env.event("approach_ring", target=point.tolist())
    env.hold(0.2, opening=0.080)
    env.move(point + [0, 0, 0.085], R)
    env.event("descend_to_ring")
    env.move(point + [0, 0, -0.002], R, speed=0.025)
    env.event("grasp_ring")
    env.hold(0.8, opening=0.030)
    env.event("lift_ring")
    site, _ = env.site()
    env.move(site + [0, 0, 0.23], R, speed=0.04)
    env.hold(0.4)
    ring, _ = env.observe(TARGET)
    contacts = env.finger_contacts()
    ok = bool(ring[2] > TABLE_Z + 0.15 and len(contacts) == 2)
    env.event(
        "ring_grasp_verified" if ok else "ring_pickup_failed",
        contacts=contacts,
        position=ring.tolist(),
        metrics=insertion_metrics(env.m, env.d),
    )
    return ok


def insert_ring(env, peg_position=None, level=True, release=True, guarded=False):
    """Level the held ring over the peg tip, lower it, release and check seating.

    `guarded` adds the failure detectors used during evaluation: inter-arm
    contact before descent, a ring/peg force above 0.55 N before the shaft is
    threaded, and an unthreaded ring at the bottom of the descent. A detected
    failure stops before release and is stored in `env.last_failure`.
    """
    env.last_failure = None
    peg, Rp = env.observe("peg_stand")
    target = peg.copy() if peg_position is None else np.asarray(peg_position).copy()
    axis = Rp[:, 2]
    site, Rs = env.site()
    ring, Rg = env.observe(TARGET)
    offset = Rs.T @ (ring - site)
    rotation = align_axis(Rg[:, 2], axis) @ Rs if level else Rs
    tip = target + PEG_TOP * axis
    env.event("align_ring_above_peg", target=tip.tolist(), level=level)
    env.move(tip + 0.026 * axis - rotation @ offset, rotation, speed=0.04)
    if guarded:
        contacts = interarm_contacts(env)
        if contacts:
            env.last_failure = "idle_arm_blocks_insertion"
            env.event(env.last_failure, contacts=contacts, metrics=insertion_metrics(env.m, env.d))
            return False
    env.event("lower_ring_over_tip")
    if guarded:
        for height in np.linspace(0.024, -0.014, 20):
            env.move(tip + height * axis - rotation @ offset, rotation, speed=0.014, settle=0.08)
            metrics = insertion_metrics(env.m, env.d)
            force = env.contact_force()
            if force > RIM_FORCE_LIMIT and not metrics["threaded"]:
                env.last_failure = "ring_caught_on_peg_rim"
                env.event(env.last_failure, metrics=metrics, peg_contact_force_n=force)
                return False
        metrics = insertion_metrics(env.m, env.d)
        if not metrics["threaded"]:
            env.last_failure = "ring_not_threaded"
            env.event(env.last_failure, metrics=metrics, peg_contact_force_n=env.contact_force())
            return False
    else:
        env.move(tip - 0.014 * axis - rotation @ offset, rotation, speed=0.014)
    env.hold(0.3)
    env.event(
        "insertion_depth_checked",
        metrics=insertion_metrics(env.m, env.d),
        peg_contact_force_n=env.contact_force(),
    )
    if release:
        env.event("release_ring")
        env.hold(0.7, opening=0.09)
        site, R = env.site()
        env.move(site - 0.07 * R[:, 2], R, speed=0.04)
        env.event("verify_ring_seating")
        env.hold(1.5)
    metrics = insertion_metrics(env.m, env.d)
    if not metrics["seated"]:
        env.last_failure = "released_ring_not_seated"
    env.event(
        "circle_task_success" if metrics["seated"] else "circle_insertion_failed", metrics=metrics
    )
    return metrics["seated"]


def sample_layout(model_path, seed, ring_xy=0.025, peg_xy=0.010, orange_xy=0.006):
    """Seeded layout: green and orange rings moved independently, the peg group together.

    Each XY offset is uniform in +/- the given half-width (m). Candidates with
    initial interpenetration are rejected (and returned) before any physics
    step. Returns (layout, rejected candidates).
    """
    checker = RingEnvironment(model_path, seed)
    rng = np.random.default_rng(seed)
    rejected = []
    for attempt in range(100):
        layout = {
            name: np.r_[checker.m.body(name).pos, checker.m.body(name).quat] for name in OBJECTS
        }
        layout[TARGET][:2] += rng.uniform(-ring_xy, ring_xy, 2)
        delta = rng.uniform(-peg_xy, peg_xy, 2)
        for name in PEG_GROUP:
            layout[name][:2] += delta
        layout["orange_ring"][:2] += rng.uniform(-orange_xy, orange_xy, 2)
        for name, pose in layout.items():
            adr = checker.m.joint(name + "_free").qposadr[0]
            checker.d.qpos[adr : adr + 7] = pose
        mujoco.mj_forward(checker.m, checker.d)
        overlaps = checker.initial_overlaps()
        if not overlaps:
            return layout, rejected
        rejected.append(
            {
                "candidate": attempt,
                "poses": {n: p.tolist() for n, p in layout.items()},
                "overlaps": overlaps,
            }
        )
    raise MotionError("Could not generate a valid randomized circle layout")

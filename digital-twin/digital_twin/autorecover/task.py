# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What the demonstration does, read from its unperturbed run, and how a run is judged.

`derive_task` watches the original layout being replayed and writes down one
phase per grasp: which arm closes on which object and when, where the object
is put down, and what it rests on. The result (`recovery/task.json`) is the
yardstick for every other run: a phase succeeds when its object ends where the
original run puts it, and a failed phase is labelled by how far it got
(`classify`). Thresholds are plain numbers in the file and can be edited.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import mujoco
import numpy as np

from ..skills.core import ARMS, TABLE_Z
from .geometry import quat_angle, quat_to_matrix, rotate

__all__ = ["DEFAULT_STATE", "Outcome", "Phase", "TaskModel", "derive_task"]

CLOSE_BELOW, OPEN_ABOVE = 0.4, 0.6  # normalised gripper command, as in inspect-recording
PRE_CARRY = ("missed_grasp", "obstructed", "failed_lift")
POST_CARRY = ("dropped", "not_released", "misplaced", "toppled")
# The object state a label normally leaves behind; other states become part of the mode name.
DEFAULT_STATE = {
    **dict.fromkeys(PRE_CARRY, "in_place"),
    **dict.fromkeys(POST_CARRY, "on_table"),
    "not_released": "held",
}

DEFAULT_SETTINGS = {
    "goal_tolerance_m": 0.040,  # object origin to its place in the original run
    "support_tolerance_m": 0.045,  # same, measured relative to the object it rests on
    "height_tolerance_m": 0.020,
    "tilt_tolerance_deg": 25.0,
    "carried_fraction": 0.3,  # of the original lift height
    "carried_min_m": 0.020,
    "in_place_m": 0.020,
    "in_place_deg": 15.0,
    "approach_window_s": 3.0,
    "check_after_open_s": 2.0,
}


@dataclass
class Phase:
    index: int
    arm: str
    object: str
    close_s: float
    open_s: float
    window_start_s: float  # nothing of this phase happens before this (previous check time)
    check_s: float  # when the phase is judged
    lift_s: float  # the object is clear of its support in the original run
    lower_s: float  # the object is about to be set down in the original run
    nominal_lift_m: float
    grasp_pose: list  # object pose (x y z, w x y z) when the gripper closes in the original run
    symmetry_axis: list | None  # body-frame axis the object is symmetric about, if any
    goal: dict

    @property
    def name(self):
        return f"{self.index + 1}: {self.object.replace('_', ' ')}"


@dataclass
class Outcome:
    phase: int
    object: str
    ok: bool
    label: str
    mode: str | None
    state: str
    blocker: str | None = None
    metrics: dict = field(default_factory=dict)

    def as_dict(self):
        return asdict(self)


@dataclass
class TaskModel:
    phases: list
    objects: list
    group_members: list
    pivot: str
    duration_s: float
    settings: dict = field(default_factory=lambda: dict(DEFAULT_SETTINGS))

    # ----- storage -----------------------------------------------------------------

    def as_dict(self):
        return {
            "duration_s": self.duration_s,
            "objects": self.objects,
            "group_members": self.group_members,
            "pivot": self.pivot,
            "settings": self.settings,
            "phases": [asdict(p) for p in self.phases],
        }

    @classmethod
    def from_dict(cls, data):
        return cls(
            phases=[Phase(**p) for p in data["phases"]],
            objects=list(data["objects"]),
            group_members=list(data["group_members"]),
            pivot=data["pivot"],
            duration_s=float(data["duration_s"]),
            settings={**DEFAULT_SETTINGS, **data.get("settings", {})},
        )

    def phase_for(self, name):
        for phase in self.phases:
            if phase.object == name:
                return phase
        return None

    # ----- goals -------------------------------------------------------------------

    def goal_error(self, env, phase):
        """How far the phase's object is from where the original run leaves it."""
        goal, s = phase.goal, self.settings
        pos, quat = env.pose(phase.object)
        up = rotate(quat, goal["up_axis"])
        tilt = math.degrees(math.acos(float(np.clip(up[2], -1.0, 1.0))))
        support = goal.get("support")
        on_support = None
        if support and self.goal_met(env, self.phase_for(support)):
            support_pos = env.pose(support)[0]
            offset = pos[:2] - support_pos[:2] - np.asarray(goal["offset"])
            distance, tolerance = float(np.linalg.norm(offset)), s["support_tolerance_m"]
            on_support = bool(env.touching(phase.object, support))
        else:
            distance = float(np.linalg.norm(pos[:2] - np.asarray(goal["pos"][:2])))
            tolerance = s["goal_tolerance_m"]
        height = abs(float(pos[2]) - goal["pos"][2])
        held = any(env.touching(phase.object, f"{arm}_fingers") for arm in ARMS)
        ok = (
            distance <= tolerance
            and tilt <= s["tilt_tolerance_deg"]
            and height <= s["height_tolerance_m"]
            and not held
            and on_support is not False
        )
        return {
            "ok": bool(ok),
            "distance_mm": round(1000 * distance, 1),
            "tolerance_mm": round(1000 * tolerance, 1),
            "tilt_deg": round(tilt, 1),
            "height_mm": round(1000 * height, 1),
            "on_support": on_support,
            "held": bool(held),
        }

    def goal_met(self, env, phase):
        return phase is not None and self.goal_error(env, phase)["ok"]

    def regressions(self, env, upto):
        """Objects of earlier, satisfied phases that are no longer where they belong."""
        return [p.object for p in self.phases[:upto] if not self.goal_met(env, p)]

    # ----- judging a phase ------------------------------------------------------------

    def classify(self, env, phase, since_frame=0):
        """Label what happened to `phase` in the frames recorded since `since_frame`."""
        s = self.settings
        times = np.array(env.frame_demo_times[since_frame:])
        qpos = np.array([f[1] for f in env.frames[since_frame:]])
        touch = np.array(env.touch_frames[since_frame:])
        adr = env._qadr[phase.object]
        obj = env.entity_index[phase.object]
        fingers = env.entity_index[f"{phase.arm}_fingers"]
        arm_links = env.entity_index[f"{phase.arm}_arm"]
        goal = self.goal_error(env, phase)

        window = (times >= phase.close_s - 0.5) & (times <= phase.check_s)
        carry = (times >= phase.close_s) & (times <= phase.open_s + 1.0)
        touched_frames = touch[window][:, fingers, obj] if window.any() else np.zeros(0, bool)
        touched = bool(touched_frames.any())
        start = qpos[np.argmax(times >= phase.close_s - 0.5)] if window.any() else qpos[0]
        z0 = float(start[adr + 2])
        lift = float(qpos[carry][:, adr + 2].max() - z0) if carry.any() else 0.0
        carried = lift >= max(s["carried_min_m"], s["carried_fraction"] * phase.nominal_lift_m)

        approach = (times >= phase.close_s - s["approach_window_s"]) & (
            times <= phase.close_s + 1.0
        )
        blockers = {}
        for name in env.objects:
            if name == phase.object:
                continue
            other = env.entity_index[name]
            count = int(
                (touch[approach][:, fingers, other] | touch[approach][:, arm_links, other]).sum()
            )
            if count:
                blockers[name] = count
        blocker = max(blockers, key=blockers.get) if blockers else None

        pos, quat = env.pose(phase.object)
        moved = float(np.linalg.norm(pos - start[adr : adr + 3]))
        turned = math.degrees(quat_angle(quat, start[adr + 3 : adr + 7]))
        if goal["held"]:
            state = "held"
        elif pos[2] < TABLE_Z - 0.05:
            state = "off_table"
        elif moved <= s["in_place_m"] and turned <= s["in_place_deg"]:
            state = "in_place"
        elif env.touching(phase.object, "table") and not any(
            env.touching(phase.object, name) for name in (self.pivot,) if name != phase.object
        ):
            state = "on_table"
        else:
            state = "shifted"

        if goal["ok"]:
            label = "ok"
        elif not carried:
            label = "failed_lift" if touched else "obstructed" if blocker else "missed_grasp"
        else:
            last_touch = times[window][touched_frames][-1] if touched else phase.close_s
            fell = (last_touch < phase.open_s - 1.0) and (
                float(qpos[np.argmax(times >= last_touch)][adr + 2]) > phase.goal["pos"][2] + 0.03
            )
            if goal["held"]:
                label = "not_released"
            elif fell:
                label = "dropped"
            elif goal["tilt_deg"] > s["tilt_tolerance_deg"]:
                label = "toppled"
            else:
                label = "misplaced"
        mode = None
        if label != "ok":
            mode = f"{label}:{phase.object}"
            if label == "obstructed":
                mode += f":{blocker}"
            if state != DEFAULT_STATE[label]:
                mode += f"@{state}"
        metrics = {
            "touched": touched,
            "lift_mm": round(1000 * lift, 1),
            "nominal_lift_mm": round(1000 * phase.nominal_lift_m, 1),
            "carried": bool(carried),
            "moved_mm": round(1000 * moved, 1),
            "turned_deg": round(turned, 1),
            "touched_others": blockers,
            "goal": goal,
        }
        return Outcome(
            phase=phase.index,
            object=phase.object,
            ok=label == "ok",
            label=label,
            mode=mode,
            state=state,
            blocker=blocker if label == "obstructed" else None,
            metrics=metrics,
        )


# ----- deriving the task from the original run ---------------------------------------


def _gripper_intervals(env):
    """(arm, close sample, open sample) for every close/open pair of the recorded commands."""
    intervals = []
    for arm in ARMS:
        column = env.gripper_column[arm]
        top = float(env.m.actuator_ctrlrange[env.actuator_ids[column]][1]) or 1.0
        command = env.demo_controls[:, column] / top
        closed, start = False, None
        for sample, value in enumerate(command):
            if not closed and value < CLOSE_BELOW:
                closed, start = True, sample
            elif closed and value > OPEN_ABOVE:
                closed = False
                intervals.append((arm, start, sample))
        if closed:
            intervals.append((arm, start, len(command) - 1))
    return sorted(intervals, key=lambda item: item[1])


def _symmetry_axis(model, body):
    """Body-frame axis of rotational symmetry, read from the inertia (None if there is none)."""
    moments = np.asarray(model.body_inertia[model.body(body).id], dtype=float)
    order = np.argsort(moments)
    low, mid, high = moments[order]
    if high <= 0:
        return None
    # Only disc-like bodies (a plate: two equal moments and a larger one about the axis)
    # are taken as symmetric. A thin stick also has two equal moments, but a fork is not
    # the same after a roll about its length, and a mug hangs by its handle.
    if abs(mid - low) <= 0.01 * high and (high - mid) > 0.1 * high:
        distinct = order[2]
    else:
        return None
    axis = np.zeros(3)
    axis[distinct] = 1.0
    axis = rotate(model.body_iquat[model.body(body).id], axis)
    return [float(v) for v in axis / np.linalg.norm(axis)]


def _assembly(env, pivot):
    """Free bodies connected to `pivot` through contacts in the resting initial state."""
    data = mujoco.MjData(env.m)
    data.qpos[:] = env.scene.initial_qpos
    mujoco.mj_forward(env.m, data)
    first = len(env.entities) - len(env.objects)
    linked = {name: set() for name in env.objects}
    pairs = (
        env._entity_of_geom[data.contact.geom[: data.ncon]] if data.ncon else np.zeros((0, 2), int)
    )
    for a, b in pairs:
        if a >= first and b >= first and a != b:
            linked[env.entities[a]].add(env.entities[b])
            linked[env.entities[b]].add(env.entities[a])
    members, frontier = {pivot}, [pivot]
    while frontier:
        for name in linked[frontier.pop()]:
            if name not in members:
                members.add(name)
                frontier.append(name)
    return [name for name in env.objects if name in members]


def derive_task(env, settings=None):
    """Build the task model from an environment that has played the original layout to the end."""
    settings = {**DEFAULT_SETTINGS, **(settings or {})}
    times = np.array(env.frame_demo_times)
    qpos = np.array([f[1] for f in env.frames])
    touch = np.array(env.touch_frames)
    demo = env.demo_times
    intervals = _gripper_intervals(env)
    phases = []
    for number, (arm, close, opened) in enumerate(intervals):
        close_s, open_s = float(demo[close]), float(demo[opened])
        fingers = env.entity_index[f"{arm}_fingers"]
        window = (times >= close_s - 0.5) & (times <= open_s)
        best, best_frames = None, 0
        for name in env.objects:
            frames = int(touch[window][:, fingers, env.entity_index[name]].sum())
            if frames > best_frames:
                best, best_frames = name, frames
        if best is None or best_frames < 5:
            continue
        adr = env._qadr[best]
        carry = (times >= close_s) & (times <= open_s + 1.0)
        at_close = qpos[np.argmax(times >= close_s)]
        z0 = float(at_close[adr + 2])
        lift = float(qpos[carry][:, adr + 2].max() - z0)
        if lift < 0.01:
            continue
        following = [float(demo[c]) for _, c, _ in intervals[number + 1 :]]
        check_s = min(
            [open_s + settings["check_after_open_s"], env.duration] + [t - 0.5 for t in following]
        )
        at_check = qpos[np.argmax(times >= check_s)] if (times >= check_s).any() else qpos[-1]
        z_end = float(at_check[adr + 2])
        clear = carry & (qpos[:, adr + 2] >= z0 + min(0.03, 0.5 * lift))
        lift_s = float(times[clear][0]) if clear.any() else close_s + 1.0
        high = carry & (qpos[:, adr + 2] >= z_end + 0.03)
        lower_s = float(times[high][-1]) if high.any() else open_s - 0.5
        rotation = quat_to_matrix(at_check[adr + 3 : adr + 7])
        world_up = rotation.T @ np.array([0.0, 0.0, 1.0])
        axis = int(np.argmax(np.abs(world_up)))
        up_axis = [0.0, 0.0, 0.0]
        up_axis[axis] = float(np.sign(world_up[axis]))
        goal = {
            "pos": [float(v) for v in at_check[adr : adr + 3]],
            "up_axis": up_axis,
            "support": None,
        }
        resting = (times >= check_s - 0.3) & (times <= check_s)
        for earlier in phases:
            other = env.entity_index[earlier.object]
            if resting.any() and touch[resting][:, env.entity_index[best], other].any():
                support_adr = env._qadr[earlier.object]
                goal["support"] = earlier.object
                goal["support_pos"] = [float(v) for v in at_check[support_adr : support_adr + 3]]
                goal["offset"] = [
                    float(at_check[adr] - at_check[support_adr]),
                    float(at_check[adr + 1] - at_check[support_adr + 1]),
                ]
                break
        phases.append(
            Phase(
                index=len(phases),
                arm=arm,
                object=best,
                close_s=close_s,
                open_s=open_s,
                window_start_s=phases[-1].check_s if phases else 0.0,
                check_s=float(check_s),
                lift_s=lift_s,
                lower_s=lower_s,
                nominal_lift_m=lift,
                grasp_pose=[float(v) for v in at_close[adr : adr + 7]],
                symmetry_axis=_symmetry_axis(env.m, best),
                goal=goal,
            )
        )
    if not phases:
        raise ValueError("The demonstration never lifts an object, so there is nothing to recover")
    masses = {name: float(env.m.body_mass[env.m.body(name).id]) for name in env.objects}
    supports = [name for name in env.objects if name not in {p.object for p in phases}]
    pivot = max(supports or env.objects, key=masses.get)
    return TaskModel(
        phases=phases,
        objects=list(env.objects),
        group_members=_assembly(env, pivot),
        pivot=pivot,
        duration_s=float(env.duration),
        settings=settings,
    )

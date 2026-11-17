# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grasp diagnostics at each recorded action sample.

Records commanded, simulated and observed gripper opening next to the
simulated finger contact forces on every diagnostic body. These are
simulation outputs for review; nothing here fits or changes actions.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from ..scene.hardware import gripper_scale
from ..storage import write_json

FINGER_BODY_SUFFIXES = ("_left_link_finger", "_right_link_finger")
CONTACT_FORCE_THRESHOLD_N = 1e-5
REPRESENTATIVE_SAMPLES = 16


def finger_body_ids(model):
    """Ids of every body inside a finger subtree (named *_left/right_link_finger)."""
    bodies = set()
    for body_id in range(model.nbody):
        ancestor = body_id
        while ancestor:
            if model.body(ancestor).name.endswith(FINGER_BODY_SUFFIXES):
                bodies.add(body_id)
                break
            ancestor = int(model.body_parentid[ancestor])
    return bodies


class GraspDiagnostics:
    def __init__(self, model, config, inputs, action_times):
        self.model, self.config, self.times = model, config, action_times
        self.bodies = {name: model.body(name).id for name in config.scene.diagnostic_bodies}
        self.rows = []
        self.sides = {}
        for side in ("left", "right"):
            actuator_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, side + "_gripper")
            if actuator_id >= 0:
                self.sides[side] = actuator_id
        self.observed = {}
        for side in self.sides:
            path = Path(inputs) / "source" / f"{side}-gripper_pos.npy"
            if path.exists():
                self.observed[side] = np.load(path, allow_pickle=False).reshape(-1)
        self.finger_bodies = finger_body_ids(model)

    def capture(self, data, sample_index):
        """Record grippers and finger contacts on diagnostic bodies at one action sample."""
        if not self.bodies:
            return
        model = self.model
        grippers = {}
        for side, actuator_id in self.sides.items():
            q = [
                float(data.joint(f"{side}_{finger}_finger").qpos[0]) for finger in ("left", "right")
            ]
            channel = next(
                c for c in self.config.replay.channels if c.actuator == side + "_gripper"
            )
            observed = self.observed.get(side)
            grippers[side] = {
                "commanded_opening": float(
                    (data.ctrl[actuator_id] - channel.offset) / channel.scale
                ),
                "simulated_opening": float(np.mean(np.abs(q)) / gripper_scale(self.config)),
                "observed_opening": float(observed[sample_index]) if observed is not None else None,
                "actuated_generalized_force_N": float(
                    data.actuator_force[actuator_id] * model.actuator_gear[actuator_id, 0]
                ),
            }
        objects = {}
        for name, body_id in self.bodies.items():
            force = np.zeros(6)
            contacts, vertical, normal = [], 0.0, 0.0
            for index in range(data.ncon):
                contact = data.contact[index]
                body1, body2 = (int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
                if body_id not in {body1, body2}:
                    continue
                other = body2 if body1 == body_id else body1
                if other not in self.finger_bodies:
                    continue
                mujoco.mj_contactForce(model, data, index, force)
                # Contact force in world coordinates, acting on the object.
                sign = -1 if body1 == body_id else 1
                on_object = contact.frame.reshape(3, 3).T @ force[:3] * sign
                vertical += float(on_object[2])
                normal += abs(float(force[0]))
                contacts.append(
                    {
                        "finger": model.body(other).name,
                        "normal_force_N": abs(float(force[0])),
                        "force_on_object_world_N": on_object.tolist(),
                        "contact_position_m": contact.pos.tolist(),
                        "sliding_friction": float(contact.friction[0]),
                    }
                )
            objects[name] = {
                "position_m": data.xpos[body_id].tolist(),
                "quaternion_wxyz": data.xquat[body_id].tolist(),
                "finger_vertical_force_N": vertical,
                "finger_normal_force_sum_N": normal,
                "weight_N": float(model.body_mass[body_id] * np.linalg.norm(model.opt.gravity)),
                "contacts": contacts,
            }
        self.rows.append(
            {
                "time_s": float(data.time),
                "action_sample": int(sample_index),
                "grippers": grippers,
                "objects": objects,
            }
        )

    def save(self, destination):
        """Write grasp_trace.json (all samples) and grasp_diagnostics.json (summary)."""
        report = {
            "available": bool(self.bodies),
            "sampling": "at original action timestamps",
            "method": "Recorded commands and observed openings alongside actual simulated contacts, object motion and world-space finger forces.",
            "limitations": [
                "Observed opening endpoints and sensor latency are uncalibrated.",
                "Contact-force traces are simulation outputs, not real force-sensor measurements.",
                "Positive world-Z finger force assists lifting; comparison with weight alone does not establish a stable grasp.",
            ],
            "objects": {},
            "representative_samples": [],
        }
        if self.rows:
            count = min(REPRESENTATIVE_SAMPLES, len(self.rows))
            selected = set(np.linspace(0, len(self.rows) - 1, count).astype(int).tolist())
            for name in self.bodies:
                heights = np.array([row["objects"][name]["position_m"][2] for row in self.rows])
                forces = np.array(
                    [row["objects"][name]["finger_normal_force_sum_N"] for row in self.rows]
                )
                contact = np.flatnonzero(forces > CONTACT_FORCE_THRESHOLD_N)
                if len(contact):
                    in_contact = min(REPRESENTATIVE_SAMPLES, len(contact))
                    selected.update(
                        np.linspace(contact[0], contact[-1], in_contact).astype(int).tolist()
                    )
                    selected.add(int(np.argmax(forces)))
                report["objects"][name] = {
                    "initial_height_m": float(heights[0]),
                    "max_height_m": float(heights.max()),
                    "peak_lift_m": float(heights.max() - heights[0]),
                    "final_height_m": float(heights[-1]),
                    "peak_normal_force_sum_N": float(forces.max()),
                    "first_contact_s": self.rows[contact[0]]["time_s"] if len(contact) else None,
                    "last_contact_s": self.rows[contact[-1]]["time_s"] if len(contact) else None,
                }
            report["representative_samples"] = [self.rows[i] for i in sorted(selected)]
        write_json(
            Path(destination) / "grasp_trace.json", {"summary": report, "samples": self.rows}
        )
        write_json(Path(destination) / "grasp_diagnostics.json", report)
        return report

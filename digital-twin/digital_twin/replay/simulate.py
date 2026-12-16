# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay the recorded controls in MuJoCo, exactly on the recorded time grid.

Physics steps land exactly on every action sample, video frame and evidence
time (shortening the last step before each event when needed). Recorded
controls are never clipped, smoothed or retimed; a control outside an
actuator's range aborts the replay instead.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image

from ..analysis.grasp import GraspDiagnostics, finger_body_ids
from ..scene.hardware import initial_qpos_for_profile
from ..scene.model import initialize
from ..scene.render import camera_for
from ..storage import write_json
from .inputs import load_trajectory

TIME_EPSILON = 1e-10
CONTROL_RANGE_TOLERANCE = 1e-10


def control_at(times, controls, time_s, interpolation):
    """The control vector in effect at `time_s` (zero-order hold or linear)."""
    if interpolation == "linear":
        return np.array(
            [np.interp(time_s, times, controls[:, i]) for i in range(controls.shape[1])]
        )
    index = np.searchsorted(times, time_s + 1e-12, side="right") - 1
    return controls[min(len(times) - 1, max(0, index))]


def _check_control_ranges(model, config, controls, actuator_ids):
    for column, actuator_id in enumerate(actuator_ids):
        if not model.actuator_ctrllimited[actuator_id]:
            continue
        low, high = model.actuator_ctrlrange[actuator_id]
        if np.any(controls[:, column] < low - CONTROL_RANGE_TOLERANCE) or np.any(
            controls[:, column] > high + CONTROL_RANGE_TOLERANCE
        ):
            actuator = config.replay.channels[column].actuator
            raise ValueError(
                f"Demonstrated control exceeds range for {actuator}; clipping is forbidden"
            )


class _ContactLog:
    """Deepest penetration plus finger/object contact intervals and peak normal forces."""

    def __init__(self, model, tracked_bodies):
        self.model = model
        self.finger_bodies = finger_body_ids(model)
        # A contact with any body below a tracked body (a tray's paper tab, a lid) is a
        # contact with that tracked object.
        self.tracked_ids = {}
        roots = {model.body(name).id: name for name in tracked_bodies}
        for body in range(model.nbody):
            ancestor = body
            while ancestor:
                if ancestor in roots:
                    self.tracked_ids[body] = roots[ancestor]
                    break
                ancestor = int(model.body_parentid[ancestor])
        self.pairs = {}
        self.max_penetration = 0.0
        self.deepest = None
        self._force = np.zeros(6)

    def record(self, data, step_start):
        """Update after one physics step that began at time `step_start`."""
        if not data.ncon:
            return
        model = self.model
        deepest_index = int(np.argmin(data.contact.dist))
        penetration = -float(data.contact[deepest_index].dist)
        if penetration > self.max_penetration:
            self.max_penetration = penetration
            contact = data.contact[deepest_index]
            self.deepest = {
                "time_s": float(data.time),
                "penetration_m": penetration,
                "geoms": [model.geom(g).name for g in (contact.geom1, contact.geom2)],
            }
        # Simulated finger/object contact forces at physics-step resolution;
        # diagnostics only, not real force measurements.
        seen_pairs = set()
        for index in range(data.ncon):
            contact = data.contact[index]
            body1, body2 = (int(model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
            if body2 in self.finger_bodies:
                body1, body2 = body2, body1
            if body1 not in self.finger_bodies or body2 not in self.tracked_ids:
                continue
            finger = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body1)
            key = finger + "/" + self.tracked_ids[body2]
            row = self.pairs.setdefault(
                key,
                {
                    "finger_body": finger,
                    "object": self.tracked_ids[body2],
                    "first_time_s": float(data.time),
                    "last_time_s": float(data.time),
                    "contact_duration_s": 0.0,
                    "max_normal_force_N": 0.0,
                },
            )
            row["last_time_s"] = float(data.time)
            mujoco.mj_contactForce(model, data, index, self._force)
            row["max_normal_force_N"] = max(row["max_normal_force_N"], abs(float(self._force[0])))
            if key not in seen_pairs:
                row["contact_duration_s"] += float(data.time - step_start)
                seen_pairs.add(key)


def replay(model, config, inspection, inputs, observations, output, *, render_rgb=True):
    """Replay the saved trajectory into `output`; return the replay result dictionary.

    Writes replay.mp4, frames/, states.npz (video-frame states), trajectory.npz,
    replay_config.json, grasp diagnostics and replay_result.json.

    Cycles renders replay.mp4 from the saved frame states. The keyframes used
    for numeric calibration keep the original MuJoCo appearance.
    With render_rgb=False skip the RGB renderer and video writer. Instead save
    event_states.npz at every original event for offline renderers. This leaves
    the physics timing, regular state samples and all diagnostics unchanged.
    """
    output = Path(output)
    times, controls = load_trajectory(inputs, inspection["trajectory_hash"])
    data, actuator_ids = initialize(model, config, inspection)
    diagnostics = GraspDiagnostics(model, config, inputs, times)
    action_indices = {float(t): i for i, t in enumerate(times)}
    _check_control_ranges(model, config, controls, actuator_ids)

    duration = inspection["duration_s"]
    frame_times = np.arange(0.0, duration, 1 / config.render.fps).tolist()
    if not frame_times or abs(frame_times[-1] - duration) > 1e-9:
        frame_times.append(duration)
    evidence_times = sorted(
        set(
            [float(f * duration) for f in config.render.keyframe_fractions]
            + [float(s["time_s"]) for s in observations["samples"]]
            + [0.0, duration]
        )
    )
    events = sorted(set(times.tolist() + frame_times + evidence_times))
    frame_set, evidence_set = set(frame_times), set(evidence_times)
    output.mkdir(exist_ok=True)

    qpos_frames, qvel_frames, samples, keyframes = [], [], [], []
    base_dt = config.scene.timestep_s
    peak_speed, steps = 0.0, 0
    contacts = _ContactLog(model, config.scene.tracked_bodies)
    writer = None
    renderer = None
    event_positions = None if render_rgb else np.empty((len(events), model.nq))
    try:
        if render_rgb:
            (output / "frames").mkdir(exist_ok=True)
            if config.render.engine == "mujoco":
                writer = imageio.get_writer(
                    str(output / "replay.mp4"),
                    fps=config.render.fps,
                    codec="libx264",
                    pixelformat="yuv420p",
                    macro_block_size=2,
                    ffmpeg_params=["-threads", "1"],
                    quality=7,
                )
            renderer = mujoco.Renderer(
                model, height=config.render.height, width=config.render.width
            )
        for event_index, target in enumerate(events):
            while data.time < target - TIME_EPSILON:
                data.ctrl[actuator_ids] = control_at(
                    times, controls, data.time, config.replay.interpolation
                )
                model.opt.timestep = min(base_dt, target - data.time)
                before = data.time
                mujoco.mj_step(model, data)
                steps += 1
                if (
                    data.time <= before
                    or not np.isfinite(data.qpos).all()
                    or not np.isfinite(data.qvel).all()
                ):
                    raise RuntimeError(
                        "Simulation became unstable; replay aborted without resetting state"
                    )
                peak_speed = max(peak_speed, float(np.abs(data.qvel).max(initial=0)))
                contacts.record(data, before)
            data.ctrl[actuator_ids] = control_at(
                times, controls, target, config.replay.interpolation
            )
            mujoco.mj_forward(model, data)
            if target in action_indices:
                diagnostics.capture(data, action_indices[target])
            if event_positions is not None:
                event_positions[event_index] = data.qpos
            if target in frame_set or target in evidence_set:
                if renderer is not None and (writer is not None or target in evidence_set):
                    renderer.update_scene(data, camera=camera_for(model, config.render))
                    frame = renderer.render().copy()
                if target in frame_set:
                    if writer is not None:
                        writer.append_data(frame)
                    qpos_frames.append(data.qpos.copy())
                    qvel_frames.append(data.qvel.copy())
                if target in evidence_set:
                    if renderer is not None:
                        name = f"frames/sim_{len(keyframes):03d}.png"
                        Image.fromarray(frame).save(output / name)
                        keyframes.append({"time_s": target, "image": name})
                    samples.append(
                        {
                            "time_s": target,
                            "bodies": {
                                body: {
                                    "position": data.body(body).xpos.tolist(),
                                    "quaternion": data.body(body).xquat.tolist(),
                                }
                                for body in config.scene.tracked_bodies
                            },
                        }
                    )
    finally:
        if renderer is not None:
            renderer.close()
        if writer is not None:
            writer.close()
        model.opt.timestep = base_dt

    warnings = {
        mujoco.mjtWarning(i).name: int(w.number) for i, w in enumerate(data.warning) if w.number
    }
    if warnings:
        raise RuntimeError(f"MuJoCo warnings invalidate this replay: {warnings}")
    if event_positions is not None:
        np.savez_compressed(
            output / "event_states.npz", times=np.asarray(events), qpos=event_positions
        )
    np.savez_compressed(
        output / "states.npz",
        times=np.asarray(frame_times),
        qpos=np.asarray(qpos_frames),
        qvel=np.asarray(qvel_frames),
        final_qpos=data.qpos.copy(),
        final_qvel=data.qvel.copy(),
    )
    shutil.copy2(Path(inputs) / "trajectory.npz", output / "trajectory.npz")
    device = None
    if render_rgb and config.render.engine == "cycles":
        from ..gallery.render import replay_movie

        device = replay_movie(
            model, config.render, output, np.asarray(frame_times), np.asarray(qpos_frames)
        )
    write_json(
        output / "replay_config.json",
        {
            "replay": config.replay.model_dump(exclude={"path"}),
            "inspection": inspection,
            "physics_timestep_s": base_dt,
            "mujoco_version": mujoco.__version__,
            "duration_s": duration,
            "video_fps": config.render.fps,
            "video_frame_times_s": frame_times,
            "video_duration_s": len(frame_times) / config.render.fps,
            "video_timing_note": "Constant-FPS video includes the endpoint frame; final display duration is rounded. states.npz retains exact simulation times.",
            "effective_initial_qpos": initial_qpos_for_profile(config, inspection),
            "no_hidden_settling": True,
            "action_hash": inspection["trajectory_hash"],
            "render_rgb": render_rgb,
            "video_engine": config.render.engine if render_rgb else None,
            "video_device": device,
            "evidence_engine": "mujoco" if render_rgb else None,
        },
    )
    grasp = diagnostics.save(output)
    result = {
        "grasp_diagnostics": grasp,
        "duration_s": duration,
        "steps": steps,
        "keyframes": keyframes,
        "samples": samples,
        "final_state": samples[-1]["bodies"],
        "max_contact_penetration_m": contacts.max_penetration,
        "peak_generalized_speed": peak_speed,
        "deepest_contact": contacts.deepest,
        "gripper_contacts": {
            "sampling": "every physics step",
            "pairs": list(contacts.pairs.values()),
            "limitations": "Simulated contact forces; not force-sensor measurements.",
        },
        "gravity_m_per_s2": model.opt.gravity.tolist(),
        "integrator": mujoco.mjtIntegrator(model.opt.integrator).name,
        "contact_cone": mujoco.mjtCone(model.opt.cone).name,
        "warnings": warnings,
        "action_hash": inspection["trajectory_hash"],
    }
    write_json(output / "replay_result.json", result)
    return result

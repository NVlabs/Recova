# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run directory orchestration: inspect inputs once, then run replay rounds.

Two execution modes share the same inputs and artifacts:

* ``local_replay`` (used for the paper's twins): one physics replay of the
  recorded actions, then wait for human review. Feedback is saved; no agent is
  called and no further replay starts automatically.
* ``api_refinement``: each round asks the configured agent for bounded
  parameter edits (optionally as up to two trial hypotheses that are replayed
  and compared), replays the selected scene and asks for an assessment.
  The configured number of initial rounds runs automatically; afterwards each
  feedback submission runs one more round.

Every run lives in ``<output_dir>/<run-id>/`` with immutable ``inputs/`` and one
folder per round; see README.md for the layout.
"""

from __future__ import annotations

import copy
import shutil
import threading
import uuid
from pathlib import Path

import imageio.v2 as imageio
import mujoco
from PIL import Image

from .agent import AgentClient, aggregate_usage
from .analysis.diagnostics import joint_tracking, recorded_kinematics
from .analysis.evaluation import evaluate, prepare_video_evidence
from .analysis.refinement import feedback_report, promote_replay, row_diagnostics
from .analysis.views import (
    compare_views,
    reference_frame_index,
    snapshot_views,
    view_initial_images,
)
from .config import (
    ROBOT_PROFILES,
    Assessment,
    ExperimentPlan,
    Proposal,
    RefinementAssessment,
    TrialSelection,
    load_config,
)
from .media import browser_video
from .replay.inputs import inspect_actions, inspect_observations, load_trajectory
from .replay.simulate import replay
from .scene.hardware import gripper_scale
from .scene.model import apply_proposal, build_scene, bundle_model, initialize
from .scene.render import render_image
from .storage import hashed_name, now, read_json, sha256, write_json

INITIAL_FEEDBACK = "Initial automatic refinement"
LOCAL_REVIEW_NOTICE = (
    "One local replay. Feedback is saved for review; no automatic refinement or "
    "additional replay will start."
)
TRIAL_SELECTION_RULE = (
    "Choose a tested candidate or baseline. Compare initial and final multi-view evidence, "
    "physics and contacts. A straighter simulated row alone cannot validate initial poses. "
    "Report uncertainty and tradeoffs; no new edits are allowed in selection."
)


def _round_kind(entry):
    """Rounds written before `kind` existed are classified by their feedback text."""
    default = "initial" if entry.get("feedback") == INITIAL_FEEDBACK else "feedback"
    return entry.get("kind", default)


class Runner:
    """Owns one run directory and runs its rounds on a background thread."""

    def __init__(self, config, *, resume=None, api_key=None):
        self.lock = threading.RLock()
        self.thread = None
        self.api_key = api_key
        if resume:
            self._load(Path(resume).resolve())
        else:
            self._create(config)
        self.state["execution_mode"] = self.config.execution_mode
        self._save()

    def _create(self, config):
        self.config = config
        stamp = now().replace(":", "").replace("-", "").replace("+", "_")[:21]
        run_id = stamp + "_" + uuid.uuid4().hex[:6]
        self.directory = Path(config.output_dir) / run_id
        self.directory.mkdir(parents=True)
        self.state = {
            "id": run_id,
            "task": config.task,
            "status": "running",
            "phase": "inspecting_inputs",
            "created_at": now(),
            "rounds": [],
            "usage": aggregate_usage([]),
            "error": None,
            "initial_rounds": config.initial_rounds,
            "feedback_ids": {},
            "agent": {
                "model": config.agent.model,
                "reasoning_effort": config.agent.reasoning_effort,
            },
            "events": [],
            "reference_available": config.video is not None,
        }
        self.inspection, self.observations, self.references = None, None, []
        self._save()

    def _load(self, directory):
        self.directory = directory
        self.config = load_config(directory / "config.json")
        self.state = read_json(directory / "state.json")
        self.inspection = read_json(directory / "inputs/inspection.json")
        self.observations = read_json(directory / "inputs/observations.json")
        self.references = sorted((directory / "inputs").glob("reference_*.png"))
        if self.config.video:
            browser_video(self.config.video.path, directory / "reference_playback.mp4")
        if self.state["status"] == "running":
            # The previous process stopped mid-round; saved rounds stay intact.
            self.state["status"] = "error"
            self.state["error"] = (
                "Previous process stopped during a round. Saved revisions are intact; use "
                "--continue-initial for unfinished automatic rounds, or submit feedback for one revision."
            )
            for entry in self.state["rounds"]:
                if entry["status"] == "running":
                    entry.update(status="error", error="Interrupted process")
                    write_json(
                        directory / entry["directory"] / "error.json",
                        {"error": "Interrupted process"},
                    )
        self._save()

    # ------------------------------------------------------------------ state

    def _initial_completed(self):
        return sum(
            entry["status"] == "completed" and _round_kind(entry) == "initial"
            for entry in self.state["rounds"]
        )

    def _save(self):
        self.state["initial_rounds_completed"] = self._initial_completed()
        self.state["updated_at"] = now()
        write_json(self.directory / "state.json", self.state)

    def snapshot(self):
        with self.lock:
            return copy.deepcopy(self.state)

    def _phase(self, phase):
        with self.lock:
            self.state["phase"] = phase
            self._save()

    def _last_success(self):
        completed = [r["number"] for r in self.state["rounds"] if r["status"] == "completed"]
        return completed[-1] if completed else None

    def _completed_rounds(self):
        return {r["number"] for r in self.state["rounds"] if r["status"] == "completed"}

    def _error(self, error):
        # Never store provider bodies or headers; redact the key if it leaked into a message.
        message = str(error)
        if self.api_key:
            message = message.replace(self.api_key, "[redacted]")
        with self.lock:
            self.state.update(status="error", phase="error", error=message)
            self._save()

    def _check_inputs(self):
        inputs = self.directory / "inputs"
        for relative, expected in read_json(inputs / "manifest.json").items():
            if sha256(inputs / relative) != expected:
                raise ValueError(f"Saved input changed: {relative}")

    # ------------------------------------------------------------- lifecycle

    def start(self, *, continue_initial=False):
        """Start the initial rounds (or, with continue_initial, the unfinished ones)."""
        with self.lock:
            if self.thread and self.thread.is_alive():
                raise RuntimeError("A revision is already running")
            if continue_initial:
                if not self.inspection or not (self.directory / "inputs/manifest.json").is_file():
                    raise ValueError(
                        "Input preparation was not completed; fix the configuration and start a new run"
                    )
                if self._initial_completed() >= self.config.initial_rounds:
                    raise ValueError(
                        "Initial rounds are already complete; submit feedback for one additional revision"
                    )
                self.state["events"].append(
                    {
                        "event": "initial_process_resumed",
                        "at": now(),
                        "remaining_rounds": self.config.initial_rounds - self._initial_completed(),
                    }
                )
                self.state.update(status="running", phase="resuming_initial", error=None)
                self._save()
            elif self.inspection is not None:
                raise ValueError("Use continue_initial to resume unfinished initial rounds")
            self.thread = threading.Thread(
                target=self._initial, args=(not continue_initial,), daemon=True, name="twin-worker"
            )
            self.thread.start()

    def _initial(self, prepare=True):
        try:
            if prepare:
                self._prepare()
            for _ in range(self.config.initial_rounds - self._initial_completed()):
                if self.config.execution_mode == "local_replay":
                    self._review_round()
                else:
                    self._round(INITIAL_FEEDBACK, self._last_success(), kind="initial")
            with self.lock:
                self.state["events"].append({"event": "initial_process_completed", "at": now()})
                self.state.update(status="waiting_for_feedback", phase="waiting_for_feedback")
                self._save()
        except Exception as error:
            self._error(error)

    # ---------------------------------------------------------------- inputs

    def _prepare(self):
        """Snapshot every input into `inputs/` and write the portable run config."""
        config = self.config
        inputs = self.directory / "inputs"
        self.inspection = inspect_actions(config, inputs)
        self.observations = inspect_observations(
            config.observations, self.inspection["duration_s"], config.scene.tracked_bodies
        )
        write_json(inputs / "observations.json", self.observations)
        bundle_model(config.scene.model, inputs / "base_scene")
        self._snapshot_object_assets(inputs / "object_assets")
        write_json(
            inputs / "parameter_catalog.json", [p.model_dump() for p in config.scene.parameters]
        )

        values = {p.name: p.initial for p in config.scene.parameters}
        model = build_scene(inputs / "base_scene", config, values, inputs / "preview")
        data, _ = initialize(model, config, self.inspection)
        Image.fromarray(render_image(model, data, config.render)).save(inputs / "initial_scene.png")
        times, _ = load_trajectory(inputs, self.inspection["trajectory_hash"])
        if config.video:
            self._snapshot_reference_video(inputs, times)
        if config.views:
            snapshot_views(config, inputs / "views", times, self.inspection["duration_s"])
        write_json(self.directory / "config.json", self._portable_config())
        manifest = {str(p.relative_to(inputs)): sha256(p) for p in inputs.rglob("*") if p.is_file()}
        write_json(inputs / "manifest.json", manifest)

    def _snapshot_object_assets(self, folder):
        """Copy object meshes/textures and surface textures into the run inputs."""
        folder.mkdir(exist_ok=True)
        config = self.config

        def snapshot(value):
            path = Path(value)
            target = folder / hashed_name(path)
            if not target.exists():
                shutil.copy2(path, target)
            return str(target.resolve())

        for obj in config.scene.objects:
            for attribute in ("visual_mesh", "visual_texture"):
                value = getattr(obj, attribute)
                if value:
                    setattr(obj, attribute, snapshot(value))
        for surface in config.scene.surfaces.values():
            for texture in surface.textures:
                if texture.file:
                    texture.file = snapshot(texture.file)

    def _snapshot_reference_video(self, inputs, times):
        """Copy the reference video, check its alignment and save keyframe references."""
        config = self.config
        shutil.copy2(Path(config.video.path), inputs / "reference.mp4")
        config.video.path = str((inputs / "reference.mp4").resolve())
        browser_video(config.video.path, self.directory / "reference_playback.mp4")
        reader = imageio.get_reader(config.video.path)
        try:
            count = reader.count_frames()
            fps = reader.get_meta_data()["fps"]
            if config.video.timing == "action_samples" and count != len(times):
                raise ValueError("Reference video and actions have different sample counts")
            write_json(
                inputs / "video_alignment.json",
                {
                    "timing": config.video.timing,
                    "action_times": times.tolist(),
                    "fps": fps,
                    "time_offset_s": config.video.time_offset_s,
                    "time_scale": config.video.time_scale,
                    "duration_s": count / fps,
                },
            )
            for i, fraction in enumerate(config.render.keyframe_fractions):
                t = fraction * self.inspection["duration_s"]
                index = reference_frame_index(config.video, fraction, t, times, count, fps)
                if not 0 <= index < count:
                    continue
                path = inputs / f"reference_{i:03d}_t{t:.3f}.png"
                Image.fromarray(reader.get_data(index)).save(path)
                self.references.append(path)
        finally:
            reader.close()

    def _portable_config(self):
        """The run configuration with every path pointing inside the run directory."""
        saved = self.config.model_dump()
        saved["scene"]["model"] = "inputs/base_scene/model.xml"
        for obj in saved["scene"]["objects"]:
            for attribute in ("visual_mesh", "visual_texture"):
                if obj[attribute]:
                    obj[attribute] = str(Path(obj[attribute]).relative_to(self.directory))
        saved["replay"]["path"] = "inputs/source"
        saved["metadata"] = None
        saved["observations"] = "inputs/observations.json"
        if saved["video"]:
            saved["video"]["path"] = "inputs/reference.mp4"
        for surface in saved["scene"]["surfaces"].values():
            for texture in surface["textures"]:
                if texture["file"]:
                    texture["file"] = str(Path(texture["file"]).relative_to(self.directory))
        for view in saved["views"].values():
            view["video"]["path"] = str(Path(view["video"]["path"]).relative_to(self.directory))
        return saved

    # ----------------------------------------------------- local review mode

    def _review_round(self):
        """One real baseline replay; no proposal/assessment call and no fabricated agent."""
        number = len(self.state["rounds"]) + 1
        directory = self.directory / f"round_{number:03d}"
        directory.mkdir()
        entry = {
            "number": number,
            "parent_round": None,
            "directory": directory.name,
            "status": "running",
            "feedback": "One local replay for human review",
            "created_at": now(),
            "kind": "initial",
            "initial_round": 1,
            "robot_profile": self.config.scene.robot_profile,
            "usage_records": [],
            "usage": aggregate_usage([]),
        }
        with self.lock:
            self.state["rounds"].append(entry)
            self.state.update(phase="replaying", notice=LOCAL_REVIEW_NOTICE)
            self._save()
        try:
            self._check_inputs()
            values = {p.name: p.initial for p in self.config.scene.parameters}
            times, _ = load_trajectory(
                self.directory / "inputs", self.inspection["trajectory_hash"]
            )
            write_json(directory / "parameters.json", values)
            write_json(directory / "changes.json", [])
            write_json(
                directory / "usage.json",
                {"records": [], "totals": aggregate_usage([]), "mode": "local_replay"},
            )
            evaluation, _ = self._local_replay(self.config, values, directory, times)
            evaluation["review"] = {
                "mode": "local_replay",
                "agent_called": False,
                "status": "awaiting_human_feedback",
            }
            evaluation["reason"] = (
                "Local physics replay completed. Visual agreement and task success await human review."
            )
            write_json(directory / "evaluation.json", evaluation)
            summary = "One local replay of the recorded episode; awaiting your review."
            (directory / "summary.md").write_text(self._review_summary(number, summary, evaluation))
            with self.lock:
                entry.update(
                    status="completed",
                    completed_at=now(),
                    summary=summary,
                    milestone=evaluation["real_world_milestone"],
                    outcome="awaiting_human_review",
                )
                self._save()
        except Exception as error:
            with self.lock:
                entry.update(status="error", error=str(error))
                write_json(
                    directory / "error.json", {"error": str(error), "phase": self.state["phase"]}
                )
                self._save()
            raise

    def _review_summary(self, number, summary, evaluation):
        assumptions = self.config.assumptions + self.inspection["assumptions"]
        return "\n".join(
            [
                "# Local replay " + str(number),
                "",
                summary,
                "",
                "The recorded actions and timestamps are preserved. No agent API was called and no automatic refinement loop was run.",
                "",
                "## Assumptions",
                *["- " + s for s in assumptions],
                "",
                "## Review",
                "Compare the saved simulation and reference videos. Feedback entered below is saved without starting another replay.",
                "",
                "## Limits",
                *["- " + s for s in evaluation["limitations"]],
                "",
            ]
        )

    def save_review_feedback(self, text, request_id, parent=None, robot_profile=None):
        """Store review feedback once per request id; never starts a replay."""
        with self.lock:
            if self.state["status"] != "waiting_for_feedback":
                raise RuntimeError("Wait for the local replay to finish")
            if parent is not None and parent not in self._completed_rounds():
                raise ValueError("Base revision must be a completed round")
            path = self.directory / "review_feedback.json"
            items = read_json(path) if path.exists() else []
            if not any(item["request_id"] == request_id for item in items):
                items.append(
                    {
                        "request_id": request_id,
                        "text": text,
                        "base_round": parent or self._last_success(),
                        "robot_profile": robot_profile,
                        "created_at": now(),
                    }
                )
                write_json(path, items)
                self.state["review_feedback_count"] = len(items)
                self._save()
            return {"feedback_saved": True, "request_id": request_id, "replay_started": False}

    # ------------------------------------------------------- refinement mode

    def feedback(self, text, request_id, parent=None, robot_profile=None):
        """Queue one refinement round for `text`; return the round number."""
        if self.config.execution_mode == "local_replay":
            raise ValueError("Local review saves feedback without starting another replay")
        if robot_profile not in {None, *ROBOT_PROFILES}:
            raise ValueError("Unsupported robot profile")
        with self.lock:
            if request_id in self.state["feedback_ids"]:
                return self.state["feedback_ids"][request_id]
            if self.state["status"] not in {"waiting_for_feedback", "error", "completed"}:
                raise RuntimeError("Wait for the current round to finish")
            if not self.inspection or not (self.directory / "inputs/manifest.json").exists():
                raise ValueError(
                    "Input preparation failed; fix the configuration and start a new run"
                )
            if parent is not None and parent not in self._completed_rounds():
                raise ValueError("Base revision must be a completed round")
            parent = self._last_success() if parent is None else parent
            number = len(self.state["rounds"]) + 1
            self.state["feedback_ids"][request_id] = number
            self.state.update(status="running", phase="feedback_queued", error=None)
            self._save()

            def work():
                try:
                    self._round(text, parent, robot_profile)
                    with self.lock:
                        self.state.update(
                            status="waiting_for_feedback", phase="waiting_for_feedback"
                        )
                        self._save()
                except Exception as error:
                    self._error(error)

            self.thread = threading.Thread(target=work, daemon=True, name="twin-feedback")
            self.thread.start()
            return number

    def _round(self, feedback, parent, robot_profile=None, *, kind="feedback"):
        """One refinement round: propose, replay, assess, summarize."""
        with self.lock:
            number = len(self.state["rounds"]) + 1
            directory = self.directory / f"round_{number:03d}"
            directory.mkdir()
            entry = {
                "number": number,
                "parent_round": parent,
                "directory": directory.name,
                "status": "running",
                "feedback": feedback,
                "created_at": now(),
                "kind": kind,
                "initial_round": self._initial_completed() + 1 if kind == "initial" else None,
                "usage_records": [],
                "usage": aggregate_usage([]),
            }
            self.state["rounds"].append(entry)
            self.state.update(status="running", error=None, phase="inspecting")
            self._save()
        write_json(
            directory / "feedback.json",
            {"text": feedback, "parent_round": parent, "robot_profile": robot_profile},
        )
        config = self.config.model_copy(deep=True)
        try:
            self._check_inputs()
            values, previous, previous_dir = self._restore_parent(config, parent)
            previous_profile = config.scene.robot_profile
            if robot_profile is not None:
                config.scene.robot_profile = robot_profile
            entry["robot_profile"] = config.scene.robot_profile
            current_model = build_scene(
                self.directory / "inputs/base_scene", config, values, directory
            )
            write_json(
                directory / "simulation_config.json",
                {
                    "scene": config.scene.model_dump(exclude={"model"}),
                    "render": config.render.model_dump(),
                },
            )
            write_json(directory / "observations.json", self.observations)
            write_json(directory / "usage.json", {"records": [], "totals": aggregate_usage([])})
            agent = AgentClient(config.agent, self._usage_recorder(entry, directory), self.api_key)
            action_times, _ = load_trajectory(
                self.directory / "inputs", self.inspection["trajectory_hash"]
            )
            kinematics = recorded_kinematics(
                current_model, self.directory / "inputs", action_times, gripper_scale(config)
            )
            write_json(directory / "recorded_kinematics.json", kinematics)
            context = self._proposal_context(
                config, number, feedback, values, previous, kinematics, directory
            )
            images = self._proposal_images(
                config,
                current_model,
                parent,
                previous_dir,
                previous_profile,
                directory,
                action_times,
                context,
            )

            self._phase("agent_proposing")
            plan = None
            if config.refinement.max_trials:
                plan = agent.call("proposal", context, images, ExperimentPlan, directory)
                proposal, values, changes = self._experiments(
                    config, values, plan, agent, context, directory, action_times
                )
            else:
                proposal = agent.call("proposal", context, images, Proposal, directory)
                values, changes = apply_proposal(config, values, proposal)
            if config.scene.robot_profile != previous_profile:
                changes.insert(
                    0,
                    {
                        "parameter": "robot_profile",
                        "before": previous_profile,
                        "after": config.scene.robot_profile,
                        "evidence": feedback,
                        "basis": "Explicit hardware correction from feedback; see hardware.json for source and conversion.",
                    },
                )
            write_json(directory / "changes.json", changes)
            if not (directory / "replay_result.json").exists():
                evaluation, assessment_images = self._local_replay(
                    config, values, directory, action_times
                )
            else:  # a selected trial replay was promoted into this round
                evaluation = read_json(directory / "evaluation.json")
                assessment_images = self._evaluation_images(directory, evaluation)

            self._phase("evaluating")
            assessment, resolution = self._assess(
                agent, config, number, feedback, plan, changes, evaluation, kinematics,
                assessment_images, directory,
            )  # fmt: skip
            write_json(directory / "evaluation.json", evaluation)
            summary = self._round_summary(
                number, parent, feedback, proposal, changes, resolution, assessment, evaluation
            )
            (directory / "summary.md").write_text(summary)
            with self.lock:
                entry.update(
                    status="completed",
                    completed_at=now(),
                    summary=proposal.summary,
                    milestone=evaluation["real_world_milestone"],
                    outcome=resolution["outcome"],
                    feedback_resolution=resolution,
                )
                streak = 0
                for earlier in reversed(self.state["rounds"]):
                    if earlier.get("outcome") != "no_scene_changes":
                        break
                    streak += 1
                self.state["unchanged_rounds"] = streak
                self.state["notice"] = (
                    f"{streak} consecutive rounds applied no scene edits. Review unresolved feedback, evidence and available controls before repeating."
                    if streak >= 2
                    else None
                )
                self._save()
        except Exception as error:
            with self.lock:
                entry.update(status="error", error=str(error))
                write_json(
                    directory / "error.json", {"error": str(error), "phase": self.state["phase"]}
                )
                self._save()
            raise

    def _restore_parent(self, config, parent):
        """Start from the parent round's parameters, hardware, physics and appearance."""
        values = {p.name: p.initial for p in config.scene.parameters}
        if not parent:
            return values, None, None
        previous_dir = self.directory / f"round_{parent:03d}"
        values.update(read_json(previous_dir / "parameters.json"))
        previous = read_json(previous_dir / "evaluation.json")
        saved_scene = read_json(previous_dir / "simulation_config.json")["scene"]
        config.scene.robot_profile = saved_scene.get("robot_profile", "as_supplied")
        # Rounds saved before an optional setting existed restore it as None.
        restored = config.scene.model_dump()
        restored["joint_limits"] = saved_scene.get("joint_limits", {})
        for field in ("surfaces", "row_diagnostics"):
            restored[field] = saved_scene.get(field, restored[field])
        for field in ("gripper_physics", "gripper_appearance", "solver"):
            restored[field] = saved_scene.get(field)
        config.scene = type(config.scene).model_validate(restored)
        return values, previous, previous_dir

    def _usage_recorder(self, entry, directory):
        """Callback that persists each usage receipt in the round and run totals."""

        def on_usage(record):
            with self.lock:
                call_id = record.get("call_id")
                existing = next(
                    (
                        i
                        for i, item in enumerate(entry["usage_records"])
                        if item.get("call_id") == call_id and call_id
                    ),
                    None,
                )
                if existing is None:
                    entry["usage_records"].append(copy.deepcopy(record))
                else:
                    entry["usage_records"][existing] = copy.deepcopy(record)
                entry["usage"] = aggregate_usage(entry["usage_records"])
                self.state["usage"] = aggregate_usage(
                    [u for r in self.state["rounds"] for u in r["usage_records"]]
                )
                write_json(
                    directory / "usage.json",
                    {"records": entry["usage_records"], "totals": entry["usage"]},
                )
                self._save()

        return on_usage

    def _proposal_context(self, config, number, feedback, values, previous, kinematics, directory):
        hardware = (
            read_json(directory / "hardware.json")
            if (directory / "hardware.json").exists()
            else {"profile": "as_supplied"}
        )
        history = [
            {
                "number": r["number"],
                "status": r["status"],
                "summary": r.get("summary"),
                "error": r.get("error"),
                "feedback": r.get("feedback"),
                "outcome": r.get("outcome"),
            }
            for r in self.state["rounds"][:-1]
        ]
        return {
            "hardware_revision": hardware,
            "recorded_kinematic_evidence": kinematics,
            "task": config.task,
            "round": number,
            "feedback": feedback,
            "input_inspection": self.inspection,
            "objects": [o.model_dump() for o in config.scene.objects],
            "parameter_catalog": [p.model_dump() for p in config.scene.parameters],
            "current_parameters": values,
            "pose_evidence": self.observations,
            "previous_evaluation": previous,
            "history": history,
            "reference_source": self._reference_source(config),
        }

    def _proposal_images(
        self,
        config,
        current_model,
        parent,
        previous_dir,
        previous_profile,
        directory,
        action_times,
        context,
    ):
        """Evidence images for the proposal; also adds view details to `context`."""
        images = [self.directory / "inputs/initial_scene.png", *self.references]
        if parent:
            previous_result = read_json(previous_dir / "replay_result.json")
            images = [
                previous_dir / k["image"] for k in previous_result["keyframes"]
            ] + self.references
        if config.scene.robot_profile != previous_profile:
            initial_data, _ = initialize(current_model, config, self.inspection)
            initial_image = directory / "current_initial_scene.png"
            Image.fromarray(render_image(current_model, initial_data, config.render)).save(
                initial_image
            )
            images.insert(0, initial_image)
        context.update(
            surface_catalog={n: v.model_dump() for n, v in config.scene.surfaces.items()},
            available_views={n: v.model_dump(exclude={"video"}) for n, v in config.views.items()},
            max_trials=config.refinement.max_trials,
        )
        images += view_initial_images(current_model, config, self.inspection, directory)
        if parent and config.views:
            parent_model = mujoco.MjModel.from_xml_path(str(previous_dir / "model.xml"))
            views, extra = compare_views(
                parent_model,
                config,
                previous_dir / "states.npz",
                directory / "prior_evidence",
                action_times,
            )
            context["previous_additional_views"] = views
            images += extra
        return images

    def _assess(
        self,
        agent,
        config,
        number,
        feedback,
        plan,
        changes,
        evaluation,
        kinematics,
        images,
        directory,
    ):
        """Ask for the assessment and fold it into `evaluation`; return (assessment, resolution)."""
        visual = evaluation["video_comparison"]
        assessment = agent.call(
            "assessment",
            {
                "task": config.task,
                "round": number,
                "feedback": feedback,
                "feedback_plan": [i.model_dump() for i in plan.feedback_plan] if plan else [],
                "changes": changes,
                "evaluation": evaluation,
                "hardware_revision": evaluation["hardware"],
                "parameter_catalog": [p.model_dump() for p in config.scene.parameters],
                "recorded_kinematic_evidence": kinematics,
                "reference_source": self._reference_source(config),
            },
            images,
            RefinementAssessment if plan else Assessment,
            directory,
        )
        visual_reports = [visual, *evaluation.get("additional_views", {}).values()]
        if not any(v.get("available") for v in visual_reports) or not config.agent.vision:
            assessment.visual_agreement = "unavailable"
        evaluation["agent_assessment"] = assessment.model_dump()
        if plan:
            resolution = feedback_report(plan, assessment, changes)
        else:
            resolution = {
                "scene_changed": bool(changes),
                "outcome": "changes_applied" if changes else "no_scene_changes",
                "items": [],
                "all_addressed": False,
                "note": "Per-item feedback assessment unavailable in legacy mode.",
            }
        evaluation["feedback_resolution"] = resolution
        write_json(directory / "feedback_resolution.json", resolution)
        real_reference = any(
            v.get("available") and v.get("source") == "real" for v in visual_reports
        )
        if evaluation["real_world_milestone"] == "unvalidated" and real_reference:
            evaluation["real_world_milestone"] = {
                "consistent": "visually_consistent_unmeasured",
                "mismatch": "visual_mismatch",
                "uncertain": "visually_uncertain",
                "unavailable": "unvalidated",
            }[assessment.visual_agreement]
            evaluation["reason"] = (
                "Qualitative agent comparison only; calibrated final object poses are unavailable."
            )
        return assessment, resolution

    def _round_summary(
        self, number, parent, feedback, proposal, changes, resolution, assessment, evaluation
    ):
        return "\n".join(
            [
                "# Revision " + str(number),
                "",
                proposal.summary,
                "",
                "Parent round: " + str(parent),
                "Feedback: " + feedback,
                "",
                "## Changes",
                *[
                    f"- {c['parameter']}: {c['before']} -> {c['after']}. Evidence: {c['evidence']}"
                    for c in changes
                ],
                "",
                "## Feedback outcome",
                resolution["outcome"],
                *[
                    f"- {item['request']}: {item['status']}. {item['evidence']} Remaining: {item['remaining']}"
                    for item in resolution["items"]
                ],
                "",
                "## Evaluation",
                assessment.summary,
                "",
                "Real-world milestone: " + evaluation["real_world_milestone"],
                "",
                "## Assumptions",
                *["- " + s for s in self.inspection["assumptions"] + proposal.assumptions],
                "",
                "## Remaining mismatches",
                *["- " + s for s in assessment.mismatches],
                "",
                "## Next steps",
                *["- " + s for s in assessment.next_steps],
                "",
                "## Uncertainty",
                *["- " + s for s in assessment.uncertainties + evaluation["limitations"]],
                "",
            ]
        )

    # ------------------------------------------------------------- replays

    @staticmethod
    def _reference_source(config):
        sources = [v.video.source for v in config.views.values()]
        if config.video:
            sources.append(config.video.source)
        if "real" in sources:
            return "real"
        return "synthetic" if "synthetic" in sources else "unavailable"

    def _evaluation_images(self, directory, evaluation):
        """Reference/simulation image pairs of a replay, or its keyframes if none."""
        directory = Path(directory)
        images = []
        for report in [
            evaluation["video_comparison"],
            *evaluation.get("additional_views", {}).values(),
        ]:
            for pair in report.get("pairs", []):
                if pair.get("available"):
                    images.extend([directory / pair["reference"], directory / pair["simulation"]])
        if not images:
            result = read_json(directory / "replay_result.json")
            images = [directory / k["image"] for k in result["keyframes"]]
        return images

    def _local_replay(self, config, values, directory, action_times):
        """Build, replay and evaluate one scene revision in `directory`."""
        directory = Path(directory)
        self._phase("replaying_trial" if "trials" in directory.parts else "replaying")
        model = build_scene(self.directory / "inputs/base_scene", config, values, directory)
        write_json(
            directory / "simulation_config.json",
            {
                "scene": config.scene.model_dump(exclude={"model"}),
                "render": config.render.model_dump(),
                "views": {n: v.model_dump() for n, v in config.views.items()},
            },
        )
        write_json(directory / "observations.json", self.observations)
        inputs = self.directory / "inputs"
        result = replay(model, config, self.inspection, inputs, self.observations, directory)
        evaluation = evaluate(result, self.observations, config.scene.tracked_bodies)
        evaluation["joint_tracking"] = joint_tracking(
            model, directory / "states.npz", inputs, action_times, gripper_scale(config)
        )
        write_json(directory / "joint_tracking.json", evaluation["joint_tracking"])
        evaluation["video_comparison"] = prepare_video_evidence(
            config.video, result["keyframes"], result["duration_s"], directory, action_times
        )
        write_json(directory / "video_comparison.json", evaluation["video_comparison"])
        evaluation["additional_views"], _ = compare_views(
            model, config, directory / "states.npz", directory, action_times
        )
        evaluation["hardware"] = (
            read_json(directory / "hardware.json")
            if (directory / "hardware.json").exists()
            else {"profile": "as_supplied"}
        )
        evaluation["gripper_contacts"] = result.get("gripper_contacts", {})
        evaluation["grasp_diagnostics"] = result.get("grasp_diagnostics", {})
        evaluation["row_diagnostics"] = row_diagnostics(result, config.scene.row_diagnostics)
        write_json(directory / "evaluation.json", evaluation)
        return evaluation, self._evaluation_images(directory, evaluation)

    def _experiments(self, config, original, plan, agent, context, directory, action_times):
        """Replay the baseline and each hypothesis, then let the agent select one."""
        if len(plan.hypotheses) > config.refinement.max_trials:
            raise ValueError("Agent exceeded configured trial limit")
        for item in plan.feedback_plan:
            if any(name not in original for name in item.editable_parameters):
                raise ValueError("Feedback plan refers to an unknown parameter")
        if not plan.feedback_plan and context["feedback"] != INITIAL_FEEDBACK:
            raise ValueError("Agent must account for the submitted feedback in feedback_plan")
        if not plan.hypotheses:
            write_json(
                directory / "experiments.json",
                {
                    "trials": [],
                    "selected": "baseline",
                    "reason": "Agent proposed no testable hypotheses.",
                },
            )
            unchanged = Proposal(
                summary=plan.summary,
                changes=[],
                assumptions=plan.assumptions,
                expected_effect="No change",
            )
            return unchanged, original, []

        baseline = Proposal(
            summary="Unchanged baseline", changes=[], assumptions=plan.assumptions,
            expected_effect="Comparison baseline",
        )  # fmt: skip
        candidates = [("baseline", baseline, None)] + [
            (
                f"trial_{i:02d}",
                Proposal(
                    summary=h.label,
                    changes=h.changes,
                    assumptions=plan.assumptions,
                    expected_effect=h.hypothesis,
                ),  # fmt: skip
                h,
            )
            for i, h in enumerate(plan.hypotheses, 1)
        ]
        reports, valid, selection_images = [], {}, []
        for name, proposal, hypothesis in candidates:
            folder = directory / "trials" / name
            folder.mkdir(parents=True)
            row = {"id": name, "hypothesis": hypothesis.model_dump() if hypothesis else None}
            try:
                values, changes = apply_proposal(config, original, proposal)
                if hypothesis and not changes:
                    raise ValueError("Trial does not change any parameter")
                write_json(folder / "changes.json", changes)
                evaluation, _ = self._local_replay(config, values, folder, action_times)
                row.update(
                    status="completed",
                    changes=changes,
                    physics=evaluation["physics"],
                    row_diagnostics=evaluation["row_diagnostics"],
                    comparisons=evaluation["comparisons"],
                    contact_objects=evaluation.get("grasp_diagnostics", {}).get("objects", {}),
                    action_hash=read_json(folder / "replay_result.json")["action_hash"],
                )
                valid[name] = (proposal, values, changes)
                # The first and last image pair of each view go to selection;
                # all intermediate evidence stays in the trial folder.
                for report in [
                    evaluation["video_comparison"],
                    *evaluation["additional_views"].values(),
                ]:
                    pairs = [p for p in report.get("pairs", []) if p.get("available")]
                    for pair in [pairs[0], pairs[-1]] if len(pairs) > 1 else pairs:
                        selection_images.extend(
                            [folder / pair["reference"], folder / pair["simulation"]]
                        )
            except Exception as error:
                row.update(status="rejected", error=str(error))
                write_json(folder / "error.json", row)
                if name == "baseline":
                    raise
            reports.append(row)
            write_json(directory / "experiments.json", {"trials": reports, "selected": None})

        self._phase("selecting_trial")
        selection = agent.call(
            "trial_selection",
            {
                "task": config.task,
                "feedback": context["feedback"],
                "feedback_plan": [i.model_dump() for i in plan.feedback_plan],
                "trials": reports,
                "valid_choices": list(valid),
                "rule": TRIAL_SELECTION_RULE,
            },
            selection_images,
            TrialSelection,
            directory,
        )
        if selection.selected not in valid:
            raise ValueError("Agent selected an unavailable or rejected trial")
        proposal, values, changes = valid[selection.selected]
        proposal.summary = (
            plan.summary + " Selected " + selection.selected + ": " + selection.reason
        )
        write_json(directory / "experiments.json", {"trials": reports, **selection.model_dump()})
        promote_replay(directory / "trials" / selection.selected, directory)
        return proposal, values, changes

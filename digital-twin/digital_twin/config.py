# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Task configuration contract and the JSON schemas of agent responses.

A task configuration is strict JSON: unknown fields are rejected, and paths
are relative to the configuration file. It declares the MJCF scene, how each
recorded action column drives an actuator, the evidence-bounded parameters a
refinement may edit, rendering, and (optionally) the refinement agent.
README.md gives an overview; every field is defined below.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .storage import read_json

ROBOT_PROFILES = ("as_supplied", "yam_linear_4310", "yam_ultra_linear_4310")
RobotProfile = Literal["as_supplied", "yam_linear_4310", "yam_ultra_linear_4310"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


# --------------------------------------------------------------------------- replay


class Channel(Strict):
    """Maps one recorded action column onto one model actuator."""

    actuator: str
    column: int = Field(ge=0)
    semantics: Literal["position", "velocity", "actuator_control"]
    unit: Literal["radian", "degree", "m", "mm", "normalized", "rad/s", "m/s", "control"]
    scale: float = 1.0
    offset: float = 0.0
    mapping_evidence: str = Field(min_length=1)


class Replay(Strict):
    """Where the recorded actions are and how their timing is interpreted."""

    format: Literal["json", "npz", "yam"]
    path: str
    timing: Literal["timestamps", "fixed_period"]
    timestamp_unit: Literal["s", "ms", "us"] = "s"
    sample_period_s: float | None = Field(default=None, gt=0)
    last_hold_s: float = Field(ge=0)
    interpolation: Literal["hold", "linear"] = "hold"
    channels: list[Channel] = Field(min_length=1)
    initial_state: Literal["provided", "recorded", "model_default"]
    initial_qpos: dict[str, list[float]] = Field(default_factory=dict)
    max_duration_s: float = Field(default=300, gt=0, le=3600)

    @model_validator(mode="after")
    def consistent(self):
        if self.timing == "fixed_period" and self.sample_period_s is None:
            raise ValueError("fixed_period needs sample_period_s; do not guess replay speed")
        if len({c.actuator for c in self.channels}) != len(self.channels):
            raise ValueError("Duplicate actuator mappings")
        if self.initial_state == "recorded" and self.format != "yam":
            raise ValueError("recorded initial state currently requires raw YAM observations")
        if self.initial_state == "provided" and not self.initial_qpos:
            raise ValueError("provided initial state needs initial_qpos")
        return self


# ---------------------------------------------------------------------------- scene


class ObjectSpec(Strict):
    """A primitive task object added to the scene (MuJoCo half-extents, metres)."""

    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]*$")
    shape: Literal["box", "sphere", "cylinder", "capsule", "ellipsoid"] = "box"
    size: list[float]
    position: list[float]
    quaternion: list[float] = Field(default_factory=lambda: [1, 0, 0, 0])
    mass: float = Field(gt=0)
    friction: list[float] = Field(default_factory=lambda: [0.6, 0.005, 0.0001])
    rgba: list[float] = Field(default_factory=lambda: [0.85, 0.75, 0.45, 1])
    free: bool = True
    visual_mesh: str | None = None
    visual_texture: str | None = None
    visual_half_size: list[float] | None = None
    evidence: str = Field(min_length=1)


EDITABLE_ATTRIBUTES = {
    "body": {"pos", "quat"},
    "geom": {"size", "pos", "quat", "mass", "density", "friction", "rgba", "solref", "solimp"},
    "joint": {"damping", "frictionloss", "armature"},
    "camera": {"pos", "quat", "fovy", "focal", "sensorsize"},
    "position": {"kp", "kv"},
    "velocity": {"kv"},
    "general": {"gainprm", "biasprm"},
    "mesh": {"scale"},
    "gripper": {"stiffness", "damping", "force_limit", "friction"},
    "surface": {"texture_index", "rgba", "texrepeat", "specular", "shininess", "reflectance"},
}


class Parameter(Strict):
    """A named, bounded edit of one model attribute; values are always vectors."""

    name: str
    element: Literal[
        "body",
        "geom",
        "joint",
        "camera",
        "position",
        "velocity",
        "general",
        "mesh",
        "gripper",
        "surface",
    ]
    target: str
    attribute: str
    initial: list[float]
    lower: list[float]
    upper: list[float]
    units: str
    evidence: str = Field(min_length=1)

    @model_validator(mode="after")
    def bounds(self):
        if self.attribute not in EDITABLE_ATTRIBUTES[self.element]:
            raise ValueError("Parameter is outside the supported physical/camera edit surface")
        if not self.initial or not (len(self.initial) == len(self.lower) == len(self.upper)):
            raise ValueError("initial/lower/upper must have the same nonzero length")
        if any(
            not lo <= value <= hi
            for lo, value, hi in zip(self.lower, self.initial, self.upper, strict=True)
        ):
            raise ValueError("Initial parameter value is outside its bounds")
        return self


class GripperPhysics(Strict):
    """Effective Linear 4310 finger servo and contact settings."""

    stiffness_N_per_m: float = Field(default=100, gt=0, le=500000)
    damping_Ns_per_m: float = Field(default=10, ge=0, le=10000)
    force_limit_N: float = Field(default=100, gt=0, le=200)
    friction: list[float] = Field(
        default_factory=lambda: [1.0, 0.005, 0.0001], min_length=3, max_length=3
    )
    condim: Literal[3, 4, 6] = 4
    collision_mode: Literal["single_hull", "decomposed"] = "single_hull"
    evidence: str = Field(min_length=1)

    @model_validator(mode="after")
    def physical_friction(self):
        if min(self.friction) < 0 or self.friction[0] > 2:
            raise ValueError("Gripper friction must be nonnegative and sliding friction at most 2")
        return self


class GripperAppearance(Strict):
    rgba: list[float] = Field(
        default_factory=lambda: [0.035, 0.035, 0.04, 1], min_length=4, max_length=4
    )
    specular: float = Field(default=0.25, ge=0, le=1)
    shininess: float = Field(default=0.35, ge=0, le=1)
    metallic: float | None = Field(default=None, ge=0, le=1)
    roughness: float | None = Field(default=None, ge=0, le=1)
    evidence: str = Field(min_length=1)

    @model_validator(mode="after")
    def color(self):
        if min(self.rgba) < 0 or max(self.rgba) > 1:
            raise ValueError("RGBA must lie in [0,1]")
        return self


class Solver(Strict):
    integrator: Literal["Euler", "implicitfast", "implicit", "RK4"] = "implicitfast"
    cone: Literal["pyramidal", "elliptic"] = "elliptic"
    iterations: int = Field(default=100, ge=20, le=500)
    tolerance: float = Field(default=1e-9, gt=0, le=1e-3)
    evidence: str = Field(min_length=1)


class JointLimits(Strict):
    range: list[float] = Field(min_length=2, max_length=2)
    actuator: str
    ctrlrange: list[float] = Field(min_length=2, max_length=2)
    unit: Literal["radian", "m"]
    evidence: str = Field(min_length=1)

    @model_validator(mode="after")
    def ordered(self):
        if self.range[0] >= self.range[1] or self.ctrlrange[0] >= self.ctrlrange[1]:
            raise ValueError("Joint and actuator limits must be increasing")
        return self


class SurfaceTexture(Strict):
    """A file texture or a MuJoCo procedural texture for a visual surface."""

    label: str
    file: str | None = None
    builtin: Literal["flat", "checker", "gradient"] = "flat"
    rgb1: list[float] = Field(default_factory=lambda: [0.5, 0.5, 0.5], min_length=3, max_length=3)
    rgb2: list[float] = Field(default_factory=lambda: [0.5, 0.5, 0.5], min_length=3, max_length=3)
    mark: Literal["none", "edge", "cross", "random"] = "none"
    markrgb: list[float] = Field(
        default_factory=lambda: [0.5, 0.5, 0.5], min_length=3, max_length=3
    )
    random: float = Field(default=0.1, ge=0, le=1)
    evidence: str = Field(min_length=1)

    @model_validator(mode="after")
    def colors(self):
        if any(v < 0 or v > 1 for v in self.rgb1 + self.rgb2 + self.markrgb):
            raise ValueError("Texture colors must lie in [0,1]")
        return self


class SurfaceAppearance(Strict):
    """Visual-only material binding for named geoms; collision and mass are untouched."""

    geoms: list[str] = Field(min_length=1)
    textures: list[SurfaceTexture] = Field(min_length=1, max_length=16)
    texture_index: int = Field(default=0, ge=0)
    rgba: list[float] = Field(default_factory=lambda: [1, 1, 1, 1], min_length=4, max_length=4)
    texrepeat: list[float] = Field(default_factory=lambda: [1, 1], min_length=2, max_length=2)
    specular: float = Field(default=0.05, ge=0, le=1)
    shininess: float = Field(default=0.1, ge=0, le=1)
    reflectance: float = Field(default=0, ge=0, le=1)
    evidence: str = Field(min_length=1)

    @model_validator(mode="after")
    def valid_surface(self):
        if (
            self.texture_index >= len(self.textures)
            or min(self.texrepeat) <= 0
            or min(self.rgba) < 0
            or max(self.rgba) > 1
        ):
            raise ValueError("Invalid surface texture choice, repeat or color")
        return self


class RowDiagnostics(Strict):
    """Bodies expected to form a straight row (e.g. a mahjong hand) for diagnostics."""

    bodies: list[str] = Field(min_length=3)
    initial_members: list[str] = Field(min_length=2)
    direction_xy: list[float] = Field(default_factory=lambda: [0, 1], min_length=2, max_length=2)
    evidence: str = Field(min_length=1)

    @model_validator(mode="after")
    def nonzero(self):
        if sum(v * v for v in self.direction_xy) < 1e-12 or not set(self.initial_members) <= set(
            self.bodies
        ):
            raise ValueError(
                "Row diagnostics require a nonzero direction and known initial members"
            )
        return self


class Scene(Strict):
    model: str
    robot_profile: RobotProfile = "as_supplied"
    gripper_physics: GripperPhysics | None = None
    gripper_appearance: GripperAppearance | None = None
    solver: Solver | None = None
    diagnostic_bodies: list[str] = Field(default_factory=list)
    joint_limits: dict[str, JointLimits] = Field(default_factory=dict)
    surfaces: dict[str, SurfaceAppearance] = Field(default_factory=dict)
    row_diagnostics: RowDiagnostics | None = None
    objects: list[ObjectSpec] = Field(default_factory=list)
    parameters: list[Parameter] = Field(default_factory=list)
    tracked_bodies: list[str] = Field(min_length=1)
    timestep_s: float = Field(default=0.002, gt=0, le=0.01)
    camera_calibration: dict[str, dict] = Field(default_factory=dict)

    @model_validator(mode="after")
    def unique(self):
        names = [p.name for p in self.parameters]
        targets = [(p.element, p.target, p.attribute) for p in self.parameters]
        if len(set(names)) != len(names) or len(set(targets)) != len(targets):
            raise ValueError("Parameter names and element/target/attribute tuples must be unique")
        if self.row_diagnostics and not set(self.row_diagnostics.bodies) <= set(
            self.tracked_bodies
        ):
            raise ValueError("Row diagnostic bodies must be tracked")
        if len(set(self.tracked_bodies)) != len(self.tracked_bodies):
            raise ValueError("tracked_bodies must be unique")
        return self


# ------------------------------------------------------------------- evidence/render


class Video(Strict):
    """A reference video and how its frames align with simulation time."""

    path: str
    source: Literal["real", "synthetic"]
    time_offset_s: float | None = None
    time_scale: float = Field(default=1, gt=0)
    timing: Literal["affine", "action_samples"] = "affine"
    alignment_evidence: str = "Timing alignment unavailable; use normalized progress only."


class EvidenceView(Strict):
    """An additional reference video paired with a named simulation camera."""

    video: Video
    camera: str
    evidence: str = Field(min_length=1)


class Refinement(Strict):
    max_trials: int = Field(default=0, ge=0, le=2)


class Render(Strict):
    # Delivery renderer. Sampling the physics clock and diagnostic images are independent.
    engine: Literal["cycles", "mujoco"] = "cycles"
    device: Literal["auto", "gpu", "cpu"] = "auto"
    blender: str | None = Field(default=None, exclude=True)
    width: int = Field(default=640, ge=160, le=1920, multiple_of=2)
    height: int = Field(default=480, ge=120, le=1080, multiple_of=2)
    fps: int = Field(default=20, ge=1, le=60)
    camera: str | None = None
    azimuth: float = 125
    elevation: float = -28
    distance: float = Field(default=1.2, gt=0)
    lookat: list[float] = Field(default_factory=lambda: [0, 0, 0.1])
    keyframe_fractions: list[float] = Field(default_factory=lambda: [0, 0.25, 0.5, 0.75, 1])


# ---------------------------------------------------------------------------- agent


class Pricing(Strict):
    """Per-million-token rates used to estimate API cost from reported usage."""

    model: str
    input_per_million: float = Field(ge=0)
    output_per_million: float = Field(ge=0)
    cached_input_per_million: float | None = Field(default=None, ge=0)
    cache_write_per_million: float | None = Field(default=None, ge=0)
    long_context_threshold: int | None = Field(default=None, gt=0)
    long_input_multiplier: float = Field(default=1, gt=0)
    long_output_multiplier: float = Field(default=1, gt=0)
    source: str
    as_of: str


class Agent(Strict):
    """Refinement agent endpoint. The API key is read from `api_key_env`, never stored."""

    protocol: Literal["responses", "chat_completions"] = "responses"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-6-astra"
    reasoning_effort: str | None = "max"
    api_key_env: str = "TWIN_API_KEY"
    require_api_key: bool = True
    vision: bool = True
    timeout_s: float = Field(default=3600, gt=0, le=3600)
    max_output_tokens: int = Field(default=64000, ge=256, le=128000)
    max_output_tokens_limit: int | None = Field(default=None, ge=256, le=128000)
    retries: int = Field(default=1, ge=0, le=3)
    pricing: Pricing | None = None

    @model_validator(mode="after")
    def endpoint(self):
        if (
            self.max_output_tokens_limit is not None
            and self.max_output_tokens_limit < self.max_output_tokens
        ):
            raise ValueError("max_output_tokens_limit must be at least max_output_tokens")
        url = urlparse(self.base_url)
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
        ):
            raise ValueError("Use a plain API base URL; credentials belong in api_key_env")
        if url.scheme == "http" and url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Remote API endpoints must use HTTPS")
        return self


# ----------------------------------------------------------------------- top level


class Config(Strict):
    task: str = Field(min_length=1)
    scene: Scene
    replay: Replay
    agent: Agent = Field(default_factory=Agent)
    render: Render = Field(default_factory=Render)
    metadata: str | None = None
    observations: str | None = None
    video: Video | None = None
    views: dict[str, EvidenceView] = Field(default_factory=dict)
    refinement: Refinement = Field(default_factory=Refinement)
    assumptions: list[str] = Field(default_factory=list)
    output_dir: str = "runs"
    initial_rounds: int = Field(default=3, ge=1, le=20)
    execution_mode: Literal["api_refinement", "local_replay"] = "api_refinement"

    @model_validator(mode="after")
    def render_values(self):
        if self.execution_mode == "local_replay" and (
            self.initial_rounds != 1 or self.refinement.max_trials
        ):
            raise ValueError(
                "Local review runs exactly one replay: initial_rounds=1 and max_trials=0"
            )
        if any(
            not re.fullmatch(r"[a-z][a-z0-9_]{0,31}", name)
            for name in [*self.views, *self.scene.surfaces]
        ):
            raise ValueError("View and surface names must be simple identifiers")
        if len(self.render.lookat) != 3 or any(
            not 0 <= f <= 1 for f in self.render.keyframe_fractions
        ):
            raise ValueError("Invalid rendering lookat/keyframe fractions")
        return self


def load_config(path):
    """Validate a configuration file and make every path in it absolute."""
    path = Path(path).resolve()
    config = Config.model_validate(read_json(path))

    def absolute(value):
        return str((path.parent / os.path.expanduser(value)).resolve())

    for owner, attribute in [
        (config.scene, "model"),
        (config.replay, "path"),
        (config, "metadata"),
        (config, "observations"),
        (config, "output_dir"),
    ]:
        value = getattr(owner, attribute)
        if value:
            setattr(owner, attribute, absolute(value))
    if config.video:
        config.video.path = absolute(config.video.path)
    for view in config.views.values():
        view.video.path = absolute(view.video.path)
    for surface in config.scene.surfaces.values():
        for texture in surface.textures:
            if texture.file:
                texture.file = absolute(texture.file)
    for obj in config.scene.objects:
        for attribute in ("visual_mesh", "visual_texture"):
            value = getattr(obj, attribute)
            if value:
                setattr(obj, attribute, absolute(value))
    return config


# ------------------------------------------------------- agent response schemas


class Change(Strict):
    parameter: str
    value: list[float]
    evidence: str = Field(min_length=1)


class Proposal(Strict):
    summary: str
    changes: list[Change]
    assumptions: list[str]
    expected_effect: str


class Assessment(Strict):
    summary: str
    visual_agreement: Literal["consistent", "mismatch", "uncertain", "unavailable"]
    mismatches: list[str]
    next_steps: list[str]
    uncertainties: list[str]


class FeedbackPlan(Strict):
    request: str
    approach: str
    editable_parameters: list[str]
    limitation: str


class Hypothesis(Strict):
    label: str
    changes: list[Change] = Field(min_length=1)
    hypothesis: str
    initial_evidence: str = Field(min_length=1)
    acceptance_criteria: str = Field(min_length=1)


class ExperimentPlan(Strict):
    summary: str
    hypotheses: list[Hypothesis] = Field(max_length=2)
    feedback_plan: list[FeedbackPlan]
    assumptions: list[str]


class TrialSelection(Strict):
    selected: str
    reason: str = Field(min_length=1)
    initial_evidence_consistency: str = Field(min_length=1)
    tradeoffs: list[str]


class FeedbackResolution(Strict):
    request: str
    status: Literal["addressed", "partial", "unresolved", "unsupported"]
    evidence: str = Field(min_length=1)
    remaining: str


class RefinementAssessment(Assessment):
    feedback_results: list[FeedbackResolution]

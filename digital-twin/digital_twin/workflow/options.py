# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validated options shared by the Python and shell interfaces."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..autobuild.defaults import DEFAULT_EFFORT, DEFAULT_MAX_ROUNDS, DEFAULT_PERMISSION_MODE
from ..autobuild.providers import select
from ..autorecover.perturb import parse_levels
from ..gallery.render import PRESETS, Settings


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    recording: str | Path | None = None
    twin: str | Path | None = None
    output: str | Path | None = None
    template: str | Path | None = None
    notes: str | None = None
    recordings_root: str | Path | None = None
    no_link: bool = False
    overwrite: bool = False
    instruction: str | None = None
    from_monitor: bool = False
    continue_: bool = False
    continue_recovery: bool = False
    fresh: bool = False
    rerun: bool = False
    runs: str | Path | None = None
    build_only: bool = False
    report_only: bool = False

    provider: Literal["auto", "openai", "codex", "claude", "command"] = "auto"
    model: str | None = None
    agent_command: str | None = Field(None, repr=False, exclude=True)
    effort: Literal["low", "medium", "high", "xhigh", "max"] = DEFAULT_EFFORT
    max_rounds: int = Field(DEFAULT_MAX_ROUNDS, ge=1)
    max_turns: int | None = Field(None, ge=1)
    max_budget_usd: float | None = Field(None, ge=0)
    fallback_model: str | None = None
    permission_mode: Literal["acceptEdits", "bypassPermissions"] = DEFAULT_PERMISSION_MODE
    quiet: bool = False
    no_agent: bool = False

    levels: str | None = None
    per_level: int = Field(6, ge=0)
    object_trials: int = Field(3, ge=0)
    seed: int = Field(0, ge=0)
    settle: float = Field(4.0, gt=0)
    force: bool = False
    workers: int | None = Field(None, ge=1)
    recovery_rounds: int = Field(8, ge=1)
    solve_rounds: int = Field(1, ge=1)
    modes_limit: int = Field(8, ge=1)
    try_limit: int = Field(20, ge=1)

    renderer: Literal["cycles", "blender", "mujoco"] | None = None
    device: Literal["auto", "cpu", "gpu"] = "auto"
    blender: str | Path | None = None
    quality: Literal["draft", "standard", "high"] = "standard"
    width: int | None = Field(None, ge=160, le=3840, multiple_of=2)
    fps: int | None = Field(None, ge=1, le=60)
    samples: int | None = Field(None, ge=1, le=4096)
    speed: int = Field(2, ge=1, le=4)
    views: str = "all"
    examples_per_mode: int = Field(1, ge=0)
    previews: bool = True
    port: int | None = Field(None, ge=0, le=65535)
    serve: bool = True
    title: str | None = None

    @model_validator(mode="after")
    def validate_run(self):
        if bool(self.recording) == bool(self.twin):
            raise ValueError("Provide exactly one of --recording or --twin")
        if self.recording and (
            self.no_agent
            or self.report_only
            or self.instruction
            or self.runs
            or self.from_monitor
            or self.continue_
            or self.rerun
            or self.continue_recovery
        ):
            raise ValueError("A new recording needs a build agent. For saved work use --twin.")
        if self.twin and (
            self.output
            or self.template
            or self.overwrite
            or self.notes
            or self.recordings_root
            or self.no_link
        ):
            raise ValueError("Use --recording for a new build or specify only the existing --twin")
        if self.report_only and (
            self.force
            or self.instruction
            or self.rerun
            or self.from_monitor
            or self.continue_
            or self.continue_recovery
        ):
            raise ValueError("--report-only cannot change a twin or run another sweep")
        if self.no_agent and (
            self.instruction or self.continue_ or self.from_monitor or self.continue_recovery
        ):
            raise ValueError("A build revision or agent continuation needs an agent")
        if self.build_only and (self.continue_recovery or self.force):
            raise ValueError("--build-only skips the entire recovery stage")
        if self.report_only and self.build_only:
            raise ValueError("Choose either --build-only or --report-only")
        if self.twin and self.runs and not self.rerun:
            raise ValueError("Use --runs with --rerun")
        if self.rerun:
            if self.instruction or self.from_monitor or self.continue_ or self.continue_recovery:
                raise ValueError("Use --rerun for replay without an agent or request a revision")
            self.no_agent = True
        if self.levels is not None:
            if any(
                not math.isfinite(n) or n < 0 for pair in parse_levels(self.levels) for n in pair
            ):
                raise ValueError("Perturbation sizes must be finite and non-negative")
        if not self.views.strip():
            raise ValueError("Use --views film, all, or a comma-separated camera list")
        self.provider, self.model = select(self.provider, self.model, self.agent_command)
        if self.provider != "claude" and (
            self.max_budget_usd is not None
            or self.max_turns
            or self.fallback_model
            or self.permission_mode != DEFAULT_PERMISSION_MODE
        ):
            raise ValueError(
                "Budget, turn, fallback model and permission flags require --provider claude"
            )
        return self

    def settings(self, render=None, draft=False):
        width, fps, samples = PRESETS[self.quality]
        width, fps, samples = self.width or width, self.fps or fps, self.samples or samples
        if draft:
            width, fps, samples = min(width, 640), min(fps, 8), min(samples, 4)
        engine = self.renderer or (render.engine if render else "cycles")
        device = self.device if "device" in self.model_fields_set or not render else render.device
        blender = self.blender or (render.blender if render else None)
        return Settings(
            engine="cycles" if engine == "blender" else engine,
            blender=str(blender) if blender else None,
            device=device,
            width=width,
            fps=fps,
            samples=samples,
            speed=self.speed,
        )

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared model settings and process adapters for building and solving."""

from __future__ import annotations

import dataclasses
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

from . import RUNS_DIR, TWIN_ROOT
from .defaults import (
    DEFAULT_EFFORT,
    DEFAULT_MAX_BUDGET_USD,
    DEFAULT_MAX_TURNS,
    DEFAULT_MODEL,
    DEFAULT_PERMISSION_MODE,
)

OPENAI_MODEL = "gpt-6.3-astra"
PROVIDERS = ("auto", "claude", "openai", "codex", "command")


@dataclass
class SessionSettings:
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    max_turns: int = DEFAULT_MAX_TURNS
    max_budget_usd: float | None = DEFAULT_MAX_BUDGET_USD
    fallback_model: str | None = None
    resume: str | None = None
    permission_mode: str = DEFAULT_PERMISSION_MODE
    provider: str = "claude"
    stage: str = "build"
    agent_command: str | None = field(default=None, repr=False)

    renderer: str | None = None
    blender: str | None = None
    device: str | None = None

    def video_env(self):
        env = {}
        if self.renderer:
            env["RECOVA_RENDERER"] = "cycles" if self.renderer == "blender" else self.renderer
        if self.blender:
            env["BLENDER_BIN"] = self.blender
        if self.device:
            env["RECOVA_BLENDER_DEVICE"] = self.device
        return env

    def as_dict(self):
        data = dataclasses.asdict(self)
        # A user-supplied command can contain machine-specific arguments.
        data.pop("agent_command")
        data.pop("blender")
        return data


@dataclass
class SessionResult:
    session_id: str | None = None
    subtype: str | None = None
    is_error: bool = True
    num_turns: int = 0
    total_cost_usd: float | None = None
    duration_s: float = 0.0
    result_text: str | None = None
    structured_output: dict | None = None
    errors: list = field(default_factory=list)
    permission_denials: list = field(default_factory=list)
    model_usage: dict | None = None
    failure: str | None = None

    def as_dict(self):
        return dataclasses.asdict(self)


def select(provider, model=None, agent_command=None):
    """Choose one driver for both stages. Never redirect an explicitly named model."""
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r}")
    if provider == "auto":
        if agent_command:
            provider = "command"
        elif model:
            provider = "claude" if model.startswith("claude") else "openai"
        else:
            provider = "openai" if shutil.which("codex") else "claude"
    if provider == "codex":
        provider = "openai"
    if provider == "command":
        if not agent_command or not shlex.split(agent_command):
            raise ValueError("--provider command requires --agent-command")
        return provider, model or ""
    if agent_command:
        raise ValueError("Use --agent-command with --provider command")
    return provider, model or (OPENAI_MODEL if provider == "openai" else DEFAULT_MODEL)


def check_driver(provider, agent_command=None):
    if provider == "claude":
        try:
            from . import session  # noqa: F401
        except ImportError as error:
            raise ValueError(
                "Claude needs the Agent SDK. Run uv sync --inexact --extra autobuild."
            ) from error
    else:
        executable = "codex" if provider == "openai" else shlex.split(agent_command)[0]
        if not shutil.which(executable):
            raise ValueError(f"Cannot find the {provider} agent executable {executable!r} on PATH")


def _command(settings, guard, schema_file, answer_file):
    if settings.provider == "command":
        # Split first so a model ID or a path with spaces always stays one argument.
        return [
            arg.replace("{model}", settings.model) for arg in shlex.split(settings.agent_command)
        ]

    argv = [
        "codex",
        "exec",
        "--ephemeral",
        "--sandbox",
        "workspace-write",
        "--cd",
        str(guard.output),
        "--model",
        settings.model,
        "-c",
        "model_reasoning_effort=" + json.dumps(settings.effort),
        "--output-schema",
        str(schema_file),
        "--output-last-message",
        str(answer_file),
    ]
    if settings.stage == "build":
        RUNS_DIR.mkdir(exist_ok=True)
        argv.extend(["--add-dir", str(RUNS_DIR)])
    return [*argv, "-"]


def _external(
    prompt,
    *,
    settings,
    guard,
    playbook_text,
    output_schema,
    transcript_path,
    log_path,
    on_session_id=None,
    quiet=False,
    **_,
):
    """Run a local agent CLI with the same playbook, output contract and post-run checks."""
    from jsonschema import Draft202012Validator

    result = SessionResult(session_id=f"{settings.provider}-{uuid.uuid4().hex}")
    started = time.monotonic()
    if on_session_id:
        on_session_id(result.session_id)
    stage = settings.stage
    with TemporaryDirectory(dir=log_path.parent) as scratch, log_path.open("a") as log:
        schema_file = Path(scratch) / "schema.json"
        answer_file = Path(scratch) / "report.json"
        # Structured output on Codex requires all fields, even nullable ones.
        schema = {**output_schema, "required": list(output_schema["properties"])}
        schema_file.write_text(json.dumps(schema, indent=2))
        argv = _command(settings, guard, schema_file, answer_file)
        env = os.environ.copy()
        env.update(settings.video_env())
        env.update(
            PATH=os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")]),
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUNBUFFERED="1",
            RECOVA_MODEL=settings.model,
            RECOVA_STAGE=stage,
            RECOVA_ROOT=str(TWIN_ROOT),
            RECOVA_OUTPUT=str(guard.output),
            RECOVA_SCHEMA=str(schema_file),
            RECOVA_REPORT=str(answer_file),
            RECOVA_EFFORT=settings.effort,
        )
        instructions = (
            f"{playbook_text}\n\n{prompt}\n\n"
            f"Use {TWIN_ROOT} as the working directory for commands and all relative paths. "
            f"Your output directory is {guard.output}. Use the Python on PATH. "
            "You are running inside the Recova workflow. Do not start another agent, "
            "workflow or server. Recova will render the videos and host the gallery. "
            "Return only a JSON object matching this schema. Use null for unused nullable fields.\n"
            + json.dumps(schema)
        )
        message = f"{stage} · {settings.provider} · {settings.model} · log {log_path}"
        print(message, file=log, flush=True)
        if not quiet:
            print(message, flush=True)
        try:
            output = subprocess.run(
                argv,
                input=instructions,
                cwd=TWIN_ROOT,
                env=env,
                text=True,
                stdout=subprocess.PIPE,
                stderr=log,
                check=False,
            )
            if output.returncode:
                raise RuntimeError(
                    f"{settings.provider} exited {output.returncode}. See {log_path}"
                )
            raw = answer_file.read_text() if answer_file.is_file() else output.stdout
            report = json.loads(raw)
            invalid = next(Draft202012Validator(output_schema).iter_errors(report), None)
            if invalid:
                raise ValueError(f"Invalid report at {invalid.json_path} ({invalid.validator})")
            result.structured_output = report
            result.result_text = report["summary"]
            result.is_error = False
            result.subtype = "success"
        except KeyboardInterrupt:
            result.failure = result.subtype = "interrupted"
        except (OSError, ValueError, RuntimeError) as error:
            result.failure = f"{type(error).__name__}: {error}"
            result.subtype = "error_during_execution"
            print(result.failure, file=log)
            print(result.failure, file=sys.stderr)
        result.duration_s = round(time.monotonic() - started, 1)
        with transcript_path.open("a") as journal:
            journal.write(
                json.dumps(
                    {
                        "provider": settings.provider,
                        "stage": stage,
                        "model": settings.model,
                        **result.as_dict(),
                    }
                )
                + "\n"
            )
    return result


def run_session(prompt, *, settings, **kwargs):
    if settings.provider == "claude":
        from .session import run_session as driver
    else:
        driver = _external
    return driver(prompt, settings=settings, **kwargs)

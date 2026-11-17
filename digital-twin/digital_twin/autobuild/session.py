# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drive one Claude Code session through the Claude Agent SDK.

The session gets the Claude Code tool set (files, shell, image reading) inside
the component root, the twin-builder playbook as system-prompt addition, the
guard hooks of `guard.py`, and a JSON schema for its final report. Everything
the session says and does is streamed to the terminal and appended to a
transcript file.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKError,
    HookMatcher,
    ResultError,
    ResultMessage,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
    get_session_info,
    query,
)

from ..storage import now
from . import TWIN_ROOT
from .defaults import (
    DEFAULT_EFFORT,
    DEFAULT_MAX_BUDGET_USD,
    DEFAULT_MAX_TURNS,
    DEFAULT_MODEL,
    DEFAULT_PERMISSION_MODE,
)
from .guard import ALLOWED_TOOLS, DISALLOWED_TOOLS, Guard

TRANSCRIPT_TEXT_LIMIT = 40_000
MAX_MESSAGE_BYTES = 64 * 1024 * 1024  # one CLI JSON message (a tool result with an image)
CONSOLE_WIDTH = 160
BASH_TIMEOUT_MS = str(60 * 60 * 1000)
WRITE_TOOLS = "Write|Edit|MultiEdit|NotebookEdit"

__all__ = ["Guard", "SessionResult", "SessionSettings", "run_session", "session_exists"]


@dataclass
class SessionSettings:
    model: str = DEFAULT_MODEL
    effort: str = DEFAULT_EFFORT
    max_turns: int = DEFAULT_MAX_TURNS
    max_budget_usd: float | None = DEFAULT_MAX_BUDGET_USD
    fallback_model: str | None = None
    resume: str | None = None
    permission_mode: str = DEFAULT_PERMISSION_MODE

    def as_dict(self):
        return dataclasses.asdict(self)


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


def _deny(reason):
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def make_hooks(guard, log):
    async def guard_bash(input_data, tool_use_id, context):
        command = (input_data.get("tool_input") or {}).get("command", "")
        reason = guard.bash_violation(command)
        if reason:
            log(f"denied Bash: {reason} :: {command[:200]}")
            return _deny(reason)
        return {}

    async def guard_write(input_data, tool_use_id, context):
        tool_input = input_data.get("tool_input") or {}
        path = (
            tool_input.get("file_path") or tool_input.get("notebook_path") or tool_input.get("path")
        )
        reason = guard.write_violation(path)
        if reason:
            log(f"denied {input_data.get('tool_name')}: {reason}")
            return _deny(reason)
        return {}

    return {
        "PreToolUse": [
            HookMatcher(matcher="Bash", hooks=[guard_bash]),
            HookMatcher(matcher=WRITE_TOOLS, hooks=[guard_write]),
        ]
    }


def session_exists(session_id):
    """Whether Claude Code still has the transcript of `session_id` on this machine."""
    try:
        if get_session_info(session_id, str(TWIN_ROOT)) is not None:
            return True
    except Exception:  # noqa: BLE001 - lookup helpers vary between SDK releases
        pass
    return _find_session_file(session_id) is not None


def _find_session_file(session_id):
    projects = Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")) / "projects"
    if not projects.is_dir():
        return None
    for path in projects.glob(f"*/{session_id}.jsonl"):
        return path
    return None


def _truncate(value, limit=TRANSCRIPT_TEXT_LIMIT):
    if isinstance(value, str) and len(value) > limit:
        omitted = len(value) - limit
        return (
            value[: limit // 2]
            + f"\n... [{omitted} characters omitted] ...\n"
            + value[-limit // 2 :]
        )
    if isinstance(value, list):
        return [_truncate(v, limit) for v in value]
    if isinstance(value, dict):
        return {k: _truncate(v, limit) for k, v in value.items()}
    return value


class Console:
    """Terminal rendering of the message stream plus the JSONL transcript."""

    def __init__(self, transcript_path, log_path, quiet=False):
        self.transcript = open(transcript_path, "a")  # noqa: SIM115 - closed in close()
        self.log_file = open(log_path, "a")  # noqa: SIM115
        self.quiet = quiet
        self.started = time.monotonic()
        self.turns = 0
        self.session_id = None

    def close(self):
        self.transcript.close()
        self.log_file.close()

    def stamp(self):
        elapsed = int(time.monotonic() - self.started)
        return f"[{elapsed // 3600:02d}:{elapsed % 3600 // 60:02d}:{elapsed % 60:02d}]"

    def log(self, text):
        line = f"{self.stamp()} {text}"
        self.log_file.write(line + "\n")
        self.log_file.flush()
        if not self.quiet:
            print(line, flush=True)

    def record(self, message):
        try:
            data = (
                dataclasses.asdict(message)
                if dataclasses.is_dataclass(message)
                else {"repr": repr(message)}
            )
        except Exception:  # noqa: BLE001
            data = {"repr": repr(message)}
        entry = {"at": now(), "type": type(message).__name__, "data": _truncate(data)}
        self.transcript.write(json.dumps(entry, default=str, allow_nan=False) + "\n")
        self.transcript.flush()

    def show(self, message):
        self.record(message)
        if isinstance(message, SystemMessage):
            if message.subtype == "init":
                data = message.data or {}
                self.session_id = data.get("session_id") or self.session_id
                self.log(
                    f"session {data.get('session_id')} · model {data.get('model')} · "
                    f"permission mode {data.get('permissionMode')} · tools {len(data.get('tools') or [])}"
                )
            elif message.subtype in {"api_retry", "permission_denied"}:
                self.log(f"{message.subtype}: {json.dumps(message.data, default=str)[:300]}")
        elif isinstance(message, AssistantMessage):
            if message.parent_tool_use_id:
                return
            self.turns += 1
            for block in message.content:
                if isinstance(block, TextBlock) and block.text.strip():
                    self.log("assistant: " + block.text.strip().replace("\n", "\n" + " " * 11))
                elif isinstance(block, ToolUseBlock):
                    self.log("· " + _describe_tool(block))
                elif isinstance(block, ThinkingBlock):
                    continue
        elif isinstance(message, UserMessage):
            if message.parent_tool_use_id or isinstance(message.content, str):
                return
            for block in message.content:
                if isinstance(block, ToolResultBlock):
                    text = _result_text(block.content)
                    first = text.strip().splitlines()[0] if text.strip() else ""
                    flag = " (error)" if block.is_error else ""
                    more = f" … [{len(text)} chars]" if len(text) > CONSOLE_WIDTH else ""
                    self.log(f"  ↳{flag} {first[:CONSOLE_WIDTH]}{more}")
        elif isinstance(message, ResultMessage):
            cost = (
                f"${message.total_cost_usd:.2f}"
                if message.total_cost_usd is not None
                else "cost n/a"
            )
            self.log(
                f"result: {message.subtype} · {message.num_turns} turns · {cost} · "
                f"{(message.duration_ms or 0) / 1000:.0f}s"
            )


def _describe_tool(block):
    name, inputs = block.name, block.input or {}
    if name == "Bash":
        return f"Bash  $ {str(inputs.get('command', ''))[:CONSOLE_WIDTH]}"
    if name in {"Read", "Write", "Edit", "MultiEdit", "NotebookEdit"}:
        return f"{name:<5} {inputs.get('file_path') or inputs.get('notebook_path') or ''}"
    if name in {"Glob", "Grep"}:
        return f"{name:<5} {inputs.get('pattern', '')} {inputs.get('path', '')}"
    summary = json.dumps(inputs, default=str)
    return f"{name} {summary[:CONSOLE_WIDTH]}"


def _result_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, dict) and item.get("type") == "image":
                parts.append("[image]")
        return "\n".join(parts)
    return "" if content is None else str(content)


def build_options(settings, playbook_text, add_dirs, hooks, output_schema):
    venv_bin = TWIN_ROOT / ".venv" / "bin"
    env = {
        "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl"),
        "PYTHONUNBUFFERED": "1",
        "BASH_DEFAULT_TIMEOUT_MS": BASH_TIMEOUT_MS,
        "BASH_MAX_TIMEOUT_MS": BASH_TIMEOUT_MS,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "PYTHONDONTWRITEBYTECODE": "1",  # no bytecode caches inside protected folders
    }
    if venv_bin.is_dir():
        env["PATH"] = f"{venv_bin}:{os.environ.get('PATH', '')}"
        env["VIRTUAL_ENV"] = str(venv_bin.parent)
    return ClaudeAgentOptions(
        model=settings.model,
        effort=settings.effort,
        fallback_model=settings.fallback_model,
        permission_mode=settings.permission_mode,
        # The SDK's default 1 MB message buffer is too small for a Read of a large
        # comparison image (base64 in one JSON message); the session died on one.
        max_buffer_size=MAX_MESSAGE_BYTES,
        allowed_tools=list(ALLOWED_TOOLS),
        disallowed_tools=list(DISALLOWED_TOOLS),
        extra_args={"permission-prompts": "none"},
        cwd=str(TWIN_ROOT),
        add_dirs=[str(Path(p)) for p in add_dirs],
        # snapshot=False: a resumed session gets the current playbook, not the one
        # recorded when the conversation started.
        system_prompt={
            "type": "preset",
            "preset": "claude_code",
            "append": playbook_text,
            "snapshot": False,
        },
        hooks=hooks,
        output_format={"type": "json_schema", "schema": output_schema},
        max_turns=settings.max_turns,
        max_budget_usd=settings.max_budget_usd,
        env=env,
        setting_sources=[],
        resume=settings.resume,
        include_partial_messages=False,
    )


async def _drive(prompt, options, console, on_session_id):
    result = SessionResult()
    started = time.monotonic()
    try:
        async for message in query(prompt=prompt, options=options):
            console.show(message)
            if isinstance(message, SystemMessage) and message.subtype == "init":
                session_id = (message.data or {}).get("session_id")
                if session_id and result.session_id != session_id:
                    result.session_id = session_id
                    if on_session_id:
                        on_session_id(session_id)
            elif isinstance(message, ResultMessage):
                result.session_id = message.session_id or result.session_id
                result.subtype = message.subtype
                result.is_error = bool(message.is_error)
                result.num_turns = message.num_turns or 0
                result.total_cost_usd = message.total_cost_usd
                result.result_text = message.result
                result.structured_output = message.structured_output
                result.errors = list(message.errors or [])
                result.permission_denials = list(message.permission_denials or [])
                result.model_usage = message.model_usage
    except ResultError as error:
        result.failure = f"{error.__class__.__name__}: {error}"
        if result.subtype is None:
            result.subtype = "error_during_execution"
        result.is_error = True
    except ClaudeSDKError as error:
        result.failure = f"{error.__class__.__name__}: {error}"
        result.is_error = True
    except asyncio.CancelledError:
        result.failure = "interrupted"
        result.is_error = True
    result.duration_s = round(time.monotonic() - started, 1)
    return result


def run_session(
    prompt,
    *,
    settings,
    guard,
    playbook_text,
    output_schema,
    transcript_path,
    log_path,
    add_dirs=(),
    on_session_id=None,
    quiet=False,
):
    """Run one session to completion; return a SessionResult (never raises for agent errors)."""
    console = Console(transcript_path, log_path, quiet=quiet)
    started = time.monotonic()
    try:
        hooks = make_hooks(guard, console.log)
        options = build_options(settings, playbook_text, add_dirs, hooks, output_schema)
        budget = f"${settings.max_budget_usd:.0f}" if settings.max_budget_usd else "unlimited"
        console.log(
            f"starting session · model {settings.model} · effort {settings.effort} · "
            f"max turns {settings.max_turns} · permissions {settings.permission_mode} · "
            f"budget {budget}" + (f" · resume {settings.resume}" if settings.resume else "")
        )
        try:
            result = asyncio.run(_drive(prompt, options, console, on_session_id))
        except KeyboardInterrupt:
            result = SessionResult(
                session_id=console.session_id,
                subtype="interrupted",
                is_error=True,
                num_turns=console.turns,
                duration_s=round(time.monotonic() - started, 1),
                failure="interrupted",
            )
            console.log("interrupted; resume with --continue (the session transcript is kept)")
        if result.failure and result.failure != "interrupted":
            console.log("session failure: " + result.failure)
        return result
    finally:
        console.close()


def print_err(text):
    print(text, file=sys.stderr, flush=True)

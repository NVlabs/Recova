# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check that this machine can run twin sessions: rendering, SDK, credentials, recordings."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from pathlib import Path

from . import RECORDINGS_DIR, TWIN_ROOT
from .recordings import KNOWN_RECORDINGS

AUTH_TIMEOUT_S = 30


def _check_render():
    import mujoco

    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><light pos="0 0 1"/><geom type="box" size=".1 .1 .1"/></worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, 32, 32) as renderer:
        renderer.update_scene(data)
        renderer.render()
    return f"mujoco {mujoco.__version__}, MUJOCO_GL={os.environ.get('MUJOCO_GL', '(unset)')}"


def _bundled_cli():
    import claude_agent_sdk

    package = Path(claude_agent_sdk.__file__).parent
    for candidate in (package / "_bundled" / "claude", package / "_bundled" / "claude.exe"):
        if candidate.is_file():
            return candidate
    return None


def _check_sdk():
    import importlib.metadata as metadata

    version = metadata.version("claude-agent-sdk")
    cli = _bundled_cli()
    if cli is None:
        return f"claude-agent-sdk {version}; bundled CLI not found (uses `claude` on PATH)"
    out = subprocess.run(
        [str(cli), "--version"], capture_output=True, text=True, timeout=AUTH_TIMEOUT_S
    )
    return f"claude-agent-sdk {version}; bundled Claude Code {out.stdout.strip() or out.stderr.strip()}"


def _check_credentials():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "ANTHROPIC_API_KEY is set (used instead of the Claude Code login)"
    cli = _bundled_cli()
    command = [str(cli)] if cli else ["claude"]
    try:
        out = subprocess.run(
            [*command, "auth", "status"], capture_output=True, text=True, timeout=AUTH_TIMEOUT_S
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"could not run `claude auth status`: {error}") from None
    text = out.stdout.strip() or out.stderr.strip()
    try:
        info = json.loads(text)
    except ValueError:
        info = {}
    if info.get("loggedIn"):
        who = info.get("email") or info.get("orgName") or "logged in"
        return f"Claude Code login: {who} ({info.get('authMethod', 'unknown method')})"
    raise RuntimeError(
        "no credentials: run `claude login` (or `claude setup-token`) or export ANTHROPIC_API_KEY"
    )


def _check_recordings():
    present = [name for name in KNOWN_RECORDINGS if (RECORDINGS_DIR / name).is_dir()]
    missing = [name for name in KNOWN_RECORDINGS if name not in present]
    note = f"{len(present)}/{len(KNOWN_RECORDINGS)} paper recordings linked in data/recordings"
    if missing:
        note += "; missing: " + ", ".join(m.split("/")[0] for m in missing)
    return note


def _check_ffmpeg():
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _check_grounding():
    """The optional segmentation backend behind the alignment metrics (docs/building.md)."""
    try:
        import torch
        import transformers
    except ImportError:
        raise RuntimeError(
            "no segmentation backend: `uv sync --extra grounding` installs torch and SAM 2 "
            "(builds then score themselves against the real videos)"
        ) from None
    device = "cuda" if torch.cuda.is_available() else "cpu (slow)"
    return f"torch {torch.__version__}, transformers {transformers.__version__}, SAM 2 on {device}"


def run_doctor():
    """Print one line per check; return 0 when every required check passes."""
    checks = [
        ("python", True, lambda: f"{sys.executable} ({sys.version.split()[0]})"),
        ("rendering", True, _check_render),
        ("ffmpeg", True, _check_ffmpeg),
        ("agent sdk", True, _check_sdk),
        ("credentials", True, _check_credentials),
        ("recordings", False, _check_recordings),
        ("grounding", False, _check_grounding),
        (
            "gpu",
            False,
            lambda: (
                subprocess.run(
                    ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                ).stdout.strip()
                or "no NVIDIA GPU reported"
            ),
        ),
    ]
    failed = False
    for name, required, check in checks:
        try:
            detail = check()
            print(f"ok    {name:<12} {detail}")
        except Exception as error:  # noqa: BLE001 - every failure is reported, not raised
            mark = "FAIL" if required else "warn"
            failed |= required
            print(f"{mark:<5} {name:<12} {error}")
    print(f"      component    {TWIN_ROOT}")
    for module in ("numpy", "imageio", "fastapi"):
        try:
            importlib.import_module(module)
        except ImportError as error:
            print(f"FAIL  {module:<12} {error}")
            failed = True
    return 1 if failed else 0

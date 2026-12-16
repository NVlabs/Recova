# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a task configuration's initial replay round(s) without serving the monitor.

`python -m digital_twin --config ...` replays once and then serves the review
monitor forever. Automated builds need the replay as a plain command that
returns when the round is finished, leaves the run folder behind, and
reports success or failure; the monitor is served separately afterwards.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from ..config import load_config
from ..runner import Runner

POLL_S = 5.0
COMPLETED_STATUS = "waiting_for_feedback"


def round_entries(state):
    return [
        {
            "number": entry["number"],
            "status": entry["status"],
            "directory": entry["directory"],
            "kind": entry.get("kind"),
            "summary": entry.get("summary"),
            "outcome": entry.get("outcome"),
            "error": entry.get("error"),
        }
        for entry in state["rounds"]
    ]


def configure_video(config, *, renderer=None, blender=None, device=None):
    """Apply the invoking workflow's video choices to a replay, leaving the file untouched."""
    options = config.render.model_dump()
    options["engine"] = renderer or os.getenv("RECOVA_RENDERER") or config.render.engine
    if options["engine"] == "blender":
        options["engine"] = "cycles"
    options["blender"] = str(blender) if blender else config.render.blender
    options["device"] = device or os.getenv("RECOVA_BLENDER_DEVICE") or config.render.device
    config.render = type(config.render).model_validate(options)


def run_headless(
    config_path,
    runs_dir=None,
    progress=None,
    api_key=None,
    *,
    renderer=None,
    blender=None,
    device=None,
):
    """Create a run for `config_path`, run its initial rounds and return a summary dict."""
    config_path = Path(config_path).resolve()
    config = load_config(config_path)
    configure_video(config, renderer=renderer, blender=blender, device=device)
    if runs_dir:
        config.output_dir = str(Path(runs_dir).expanduser().resolve())
    if config.execution_mode != "local_replay" and progress:
        progress(
            f"execution_mode={config.execution_mode}: this run calls the configured "
            f"refinement agent ({config.agent.model})"
        )
    runner = Runner(config, api_key=api_key)
    started = time.monotonic()
    if progress:
        progress(f"run directory {runner.directory}")
    runner.start()
    last_phase = None
    while runner.thread.is_alive():
        runner.thread.join(POLL_S)
        phase = runner.snapshot().get("phase")
        if progress and phase != last_phase:
            progress(f"{phase} ({time.monotonic() - started:.0f}s)")
            last_phase = phase
    state = runner.snapshot()
    rounds = round_entries(state)
    completed = state["status"] == COMPLETED_STATUS and all(
        r["status"] == "completed" for r in rounds
    )
    return {
        "run_directory": str(runner.directory),
        "run_id": state["id"],
        "config": str(config_path),
        "task": state["task"],
        "status": state["status"],
        "completed": completed,
        "error": state.get("error"),
        "rounds": rounds,
        "elapsed_s": round(time.monotonic() - started, 1),
    }


def stderr_progress(message):
    print(f"[replay] {message}", file=sys.stderr, flush=True)

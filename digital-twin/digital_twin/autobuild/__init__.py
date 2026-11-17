# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Automated twin builds: a Claude Code session builds, reviews and revises a twin.

The paper twins were built interactively: a coding agent wrote the builders,
replayed each revision once and a human reviewed the monitor. This package
turns that loop into commands:

    build_digital_twin.sh --recording <episode folder>        # build a new twin
    build_digital_twin.sh --twin <task folder> --instruction "The box is too large"
    build_digital_twin.sh --twin <task folder> --rerun        # replay again, no agent
    serve_digital_twin.sh --twin <task folder> --port 8765    # host the review monitor

`python -m digital_twin.autobuild --help` lists the underlying subcommands,
including the helpers the agent itself uses (inspect-recording, preview,
replay, compare, review). See README.md.
"""

from __future__ import annotations

from pathlib import Path

TWIN_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = TWIN_ROOT / "runs"
TASKS_DIR = TWIN_ROOT / "tasks"
RECORDINGS_DIR = TWIN_ROOT / "data" / "recordings"
BUILD_DIRNAME = "build"
WORK_DIRNAME = "work"

__all__ = [
    "BUILD_DIRNAME",
    "RECORDINGS_DIR",
    "RUNS_DIR",
    "TASKS_DIR",
    "TWIN_ROOT",
    "WORK_DIRNAME",
]

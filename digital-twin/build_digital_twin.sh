#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build, improve or replay a digital twin with a Claude Code session.
#
#   ./build_digital_twin.sh --recording /path/to/<task>/<episode-id> [--model claude-sonnet-5-5] [--effort max]
#   ./build_digital_twin.sh --twin tasks/<task>/<episode-id> --instruction "The box is too large"
#   ./build_digital_twin.sh --twin tasks/<task>/<episode-id> --continue    # resume a stopped session
#   ./build_digital_twin.sh --twin tasks/<task>/<episode-id> --rerun       # replay again, no agent
#   ./build_digital_twin.sh --twin tasks/<task>/<episode-id> --status
#   ./build_digital_twin.sh --twin tasks/<task>/<episode-id> --curve       # sim-vs-real alignment curve of the build
#   ./build_digital_twin.sh --doctor                                       # check the environment
#
# Every flag of `python -m digital_twin.autobuild build|improve` is accepted
# (--effort low|medium|high|xhigh|max, --max-rounds, --max-turns,
# --max-budget-usd, --output, --template, --notes, --fresh, --overwrite,
# --from-monitor, --permission-mode ...). Relative paths are taken from the
# directory you run the script in; twin folders may be given relative to the
# component root (tasks/...). Authentication: the Claude Code login on this
# machine, or ANTHROPIC_API_KEY.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$HERE/.venv/bin/python"

if [ ! -x "$PYTHON" ] || ! "$PYTHON" -c "import claude_agent_sdk, mujoco" >/dev/null 2>&1; then
    if ! command -v uv >/dev/null 2>&1; then
        echo "uv is required to prepare the environment (https://docs.astral.sh/uv/)" >&2
        exit 4
    fi
    echo "[build_digital_twin] preparing the environment (uv sync --extra autobuild --extra test)" >&2
    # --inexact keeps an installed `grounding` extra (torch, SAM 2) in place; see README.md.
    uv sync --project "$HERE" --inexact --extra autobuild --extra test >&2
fi

export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec "$PYTHON" -m digital_twin.autobuild run "$@"

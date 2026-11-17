#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Host the review monitor of a built twin on a local port.
#
#   ./serve_digital_twin.sh --twin tasks/<task>/<episode-id> [--port 8765] [--host 127.0.0.1]
#   ./serve_digital_twin.sh --run runs/<run-id> --port 8766
#
# The monitor shows the replay next to the reference videos, keyframe
# comparisons, a 3D view of any saved state and the physics diagnostics
# (README.md). It binds to loopback only.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$HERE/.venv/bin/python"

if [ ! -x "$PYTHON" ] || ! "$PYTHON" -c "import mujoco, uvicorn" >/dev/null 2>&1; then
    if ! command -v uv >/dev/null 2>&1; then
        echo "uv is required to prepare the environment (https://docs.astral.sh/uv/)" >&2
        exit 4
    fi
    echo "[serve_digital_twin] preparing the environment (uv sync --extra autobuild --extra test)" >&2
    uv sync --project "$HERE" --inexact --extra autobuild --extra test >&2
fi

export MUJOCO_GL="${MUJOCO_GL:-egl}"
exec "$PYTHON" -m digital_twin.autobuild serve "$@"

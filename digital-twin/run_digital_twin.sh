#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The complete recording → MuJoCo → recovery → Cycles gallery workflow.
#   ./run_digital_twin.sh --recording "$EPISODE" --provider openai --model gpt-6.3-astra
#   ./run_digital_twin.sh --twin "$TWIN" --no-agent --quality draft
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="$HERE/.venv/bin/python"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYTHONUNBUFFERED=1
export PATH="$HERE/.venv/bin:$PATH"

# Reuse the local installation, including optional vision models if present.
extras=()
modules="import mujoco, imageio, imageio_ffmpeg, jsonschema, pydantic, PIL"
provider=auto
model=
custom=
previous=
needs_agent=1
for arg in "$@"; do
    case "$previous" in
        --provider) provider="$arg" ;;
        --model) model="$arg" ;;
        --agent-command) custom="$arg" ;;
    esac
    case "$arg" in
        --provider=*) provider="${arg#*=}" ;;
        --model=*) model="${arg#*=}" ;;
        --agent-command=*) custom="${arg#*=}" ;;
        --status|--curve|--serve-only|--stop|--report|--report-only|--no-agent|--rerun|--help|-h)
            needs_agent=0 ;;
        hf://datasets/*|--recording=hf://datasets/*)
            extras+=(--extra hf)
            modules+=", huggingface_hub" ;;
    esac
    previous="$arg"
done
if [[ "$provider" == auto && -z "$custom" ]]; then
    if [[ "$model" == claude* ]] || { [[ -z "$model" ]] && ! command -v codex >/dev/null 2>&1; }; then
        provider=claude
    fi
fi
if [[ "$provider" == claude && "$needs_agent" == 1 ]]; then
    modules+=", claude_agent_sdk"
    extras+=(--extra autobuild)
fi
if [[ ! -x "$PYTHON" ]] || ! "$PYTHON" -c "$modules" >/dev/null 2>&1; then
    if ! command -v uv >/dev/null 2>&1; then
        echo "Install uv or prepare the environment as described in README.md." >&2
        exit 4
    fi
    uv sync --project "$HERE" --locked --inexact "${extras[@]}" >&2
fi

entry="${RECOVA_ENTRYPOINT:-run}"
unset RECOVA_ENTRYPOINT
case "$entry" in
    build) exec "$PYTHON" -m digital_twin.autobuild run "$@" ;;
    recover) exec "$PYTHON" -m digital_twin.autorecover run "$@" ;;
    run) exec "$PYTHON" -m digital_twin.workflow "$@" ;;
esac
echo "Unknown Recova entry point" >&2
exit 4

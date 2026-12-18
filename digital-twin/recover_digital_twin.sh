#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Continue from a built twin with the same gallery and model drivers as run_digital_twin.sh.
# ./recover_digital_twin.sh --twin tasks/<task>/<episode> [--no-agent|--report|--status]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RECOVA_ENTRYPOINT=recover
exec "$HERE/run_digital_twin.sh" "$@"

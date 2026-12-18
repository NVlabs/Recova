#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Build, explore recoveries and serve the live gallery. Use --build-only to skip exploration.
# --status and --curve still inspect earlier diagnostic builds.
# Claude sessions accept --permission-mode (default acceptEdits). See README.md.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export RECOVA_ENTRYPOINT=build
exec "$HERE/run_digital_twin.sh" "$@"

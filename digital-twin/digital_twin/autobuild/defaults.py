# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Session defaults shared by the command line and the session driver (no SDK import)."""

from __future__ import annotations

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_EFFORT = "max"
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")
DEFAULT_MAX_TURNS = 600
DEFAULT_MAX_BUDGET_USD = 150.0
DEFAULT_MAX_ROUNDS = 4
PERMISSION_MODES = ("acceptEdits", "bypassPermissions")
DEFAULT_PERMISSION_MODE = "acceptEdits"

EXIT_OK = 0
EXIT_FAILED = 2
EXIT_SESSION_ERROR = 3
EXIT_USAGE = 4

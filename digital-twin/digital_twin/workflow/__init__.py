# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run a Recova build, recovery sweep and live Cycles gallery together."""

from .options import Options
from .pipeline import Result, execute

__all__ = ["Options", "Result", "run"]


def run(*, recording=None, twin=None, **options) -> Result:
    """Build from a recording or continue from a twin. See Options for named settings."""
    return execute(Options(recording=recording, twin=twin, **options))

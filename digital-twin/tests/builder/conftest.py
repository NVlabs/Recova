# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixtures for the twin-building tests."""

import pytest
from builder_helpers import SYNTHETIC

from digital_twin.config import load_config


@pytest.fixture
def config(tmp_path):
    """The synthetic task, rendering small and writing runs into tmp_path."""
    cfg = load_config(SYNTHETIC)
    cfg.output_dir = str(tmp_path / "runs")
    cfg.render.width = 160
    cfg.render.height = 120
    cfg.render.fps = 5
    return cfg

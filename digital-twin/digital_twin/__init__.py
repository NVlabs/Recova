# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""MuJoCo digital twins of recorded YAM demonstrations, and the skills developed in them.

Subpackages:
  workflow  one command and API for building, recovery and live reporting
  gallery   Blender Cycles movies and the shared local HTML template
  scene     build and edit MJCF scenes, robot hardware profiles, rendering
  replay    inspect recordings and replay their controls faithfully
  analysis  compare replays with reference video, poses and diagnostics
  monitor   local web monitor for human review
  builders  per-task twin builders (one recording -> task config + scene)
  skills    task policies and recovery skills developed in accepted twins
"""

import os
import sys

if sys.platform.startswith("linux"):
    # Headless rendering by default; set MUJOCO_GL before importing to override.
    os.environ.setdefault("MUJOCO_GL", "egl")

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Numeric sim-vs-real alignment of a twin: real-side masks, a metric scorecard, and
the tools that use the scorecard inside the build loop (layout fitting, divergence
localisation, windowed re-simulation, bounded parameter search, oracle replays).

Metrics come in three groups, each with one primary number:

* static (before replay): object position error on the table plane in mm,
  yaw error in degrees, silhouette IoU and size ratio against the real first frame;
* dynamic (after replay): per-phase object displacement error in mm, end-pose
  error, timing lag between the real and simulated object motion;
* robot: end-effector error between forward kinematics of the recorded joints
  and the simulated grasp site, and gripper/contact timing.

Real-side masks come from a segmentation model (SAM 2 through `transformers`)
prompted by the twin's own rendered masks; they are cached under
`<twin>/build/work/grounding/`. Scorecards and the per-iteration curve live in
`<twin>/build/alignment/`. The robot group needs no vision and is always available.
"""

from __future__ import annotations

GROUNDING_DIRNAME = "grounding"  # under <twin>/build/work
ALIGNMENT_DIRNAME = "alignment"  # under <twin>/build
HISTORY_FILENAME = "history.jsonl"

# Starting thresholds (README.md, Sim-vs-real alignment). `calibrate-thresholds` can replace them
# with values measured on the accepted twins (digital_twin/grounding/thresholds.json).
DEFAULT_THRESHOLDS = {
    "static_position_mm": 5.0,
    "static_yaw_deg": 3.0,
    "static_iou": 0.8,
    "static_size_ratio": 0.05,
    "reference_px": 2.0,
    "phase_displacement_mm": 10.0,
    "end_position_mm": 10.0,
    "end_yaw_deg": 10.0,
    "lag_s": 0.3,
    # The six accepted twins measure 12.5-18.9 mm RMS on their own recordings (the YAM arms'
    # command tracking), so a phase is flagged only above what accepted twins live with.
    "ee_mm": 20.0,
    "gripper_timing_s": 0.2,
    # Mask metrics are computed only when the simulated object is mostly unoccluded
    # and large enough in the image; otherwise the frame is skipped (coverage drops).
    "min_visible_fraction": 0.9,
    "min_mask_pixels": 150,
    "min_elongation_for_yaw": 1.5,
    "min_extent_for_shape_px": 15,
    "partial_ratio_tolerance": 0.3,
    "arm_margin_px": 30,
    "near_arm_fraction": 0.1,
}

__all__ = ["ALIGNMENT_DIRNAME", "DEFAULT_THRESHOLDS", "GROUNDING_DIRNAME", "HISTORY_FILENAME"]

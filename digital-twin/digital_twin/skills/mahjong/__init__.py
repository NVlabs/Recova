# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Draw a Tile / Discard a Tile: task policies and twelve recovery skills
(scenes: scenes/mahjong_draw, scenes/mahjong_discard)."""

from .episodes import CASES, run_case
from .recoveries import (
    recover_complete_supported_pivot,
    recover_lever_top_edge,
    recover_lower_regrasp,
    recover_regrasp_and_square,
    recover_repack_two_tiles,
    recover_restore_toppled_neighbor,
    recover_retrieve_early_release,
    recover_retrieve_table_spill,
    recover_return_wrong_tile,
    recover_slide_end_to_contact,
)
from .task import MahjongEnvironment, discard_task, draw_task

# The draw-task names of the two skills shared with the discard task.
recover_lower_wall_regrasp = recover_lower_regrasp
recover_restore_wrong_wall_pick = recover_return_wrong_tile

__all__ = [
    "CASES",
    "MahjongEnvironment",
    "discard_task",
    "draw_task",
    "recover_complete_supported_pivot",
    "recover_lever_top_edge",
    "recover_lower_regrasp",
    "recover_lower_wall_regrasp",
    "recover_regrasp_and_square",
    "recover_repack_two_tiles",
    "recover_restore_toppled_neighbor",
    "recover_restore_wrong_wall_pick",
    "recover_retrieve_early_release",
    "recover_retrieve_table_spill",
    "recover_return_wrong_tile",
    "recover_slide_end_to_contact",
    "run_case",
]

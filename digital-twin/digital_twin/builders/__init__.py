# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-task twin builders: one real recording plus evidence -> task folder.

Each builder writes a task folder (scene model, assets, config.json and the
evidence it used) without running a replay. The paper's twins were built in
this order, each later task reusing an accepted earlier one as its template:

  rings          tasks/rings/insert_green        (recording + calibration + reconstruction)
  ring_replay    tasks/rings/{push,take}         (template: insert_green)
  pencil_box     tasks/pencil_box/assemble_pen   (template: rings/take)
  pencil_replay  tasks/pencil_box/reinsert_pen   (template: assemble_pen)
  box_replay     tasks/pencil_box/reinsert_box   (template: reinsert_pen)
  mahjong        tasks/mahjong/{draw,discard}    (legacy YAM station)
  synthetic      tasks/synthetic                 (self-contained test task)

Run any of them with `python -m digital_twin.builders.<name> --help`.
"""

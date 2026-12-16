<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Paper tasks

[Digital twins](../README.md) · [Skill registry](../digital_twin/skills/__init__.py) · [Discover recoveries](recovery.md)

The bundled MuJoCo scenes run without recordings, policy servers or a model
account. Each controller uses simulated poses, forces and contacts. Recovery
continues from the failed state by commanding the arm and gripper actuators.

## Evaluate a suite

Run from `digital-twin/` after [installation](../README.md#installation).
Choose a fresh output folder for each run.

```bash
.venv/bin/python -m digital_twin.skills.evaluate rings_recoveries \
  --workers 4 --output runs/rings --check
```

| Task | Scene | Evaluation suites |
| --- | --- | --- |
| Pack the Pencil Box | [Pencil and tray](../scenes/pencil_box/) | `pencil_box_task`, `pencil_box_recoveries`, `pencil_box_more_recoveries` |
| Stack the Rings | [Rings and peg](../scenes/rings/) | `rings_task`, `rings_recoveries` |
| Draw a Tile | [Mahjong draw](../scenes/mahjong_draw/) | `mahjong_draw` |
| Discard a Tile | [Mahjong discard](../scenes/mahjong_discard/) | `mahjong_discard` |

`--check` compares motion and commands with the [reference checksums](../digital_twin/skills/frozen_digests.json).
Inspect `summary.json` for outcomes and `episodes/` for individual trials.
Use `--modes` to select conditions and `--count` to limit seeds.

## Inspect a controller

The [registry](../digital_twin/skills/__init__.py) maps the paper's skill
names to functions. Each task family keeps its policy in `task.py`, failure
cases in `episodes.py` and recovery controllers in `recoveries.py`.

- [Pencil box](../digital_twin/skills/pencil_box/)
- [Rings](../digital_twin/skills/rings/)
- [Mahjong draw and discard](../digital_twin/skills/mahjong/)

The [motion library](../digital_twin/skills/core.py) handles inverse kinematics,
motion and logging. To render an evaluation from saved states, run
`.venv/bin/python -m digital_twin.skills.render runs/rings`. For the live
Blender Cycles gallery of a new episode, use the [combined workflow](../WORKFLOW.md).

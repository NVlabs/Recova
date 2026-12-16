<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Building and reviewing a twin

[Digital twins](../README.md) · [Workflow and API](../WORKFLOW.md) · [Recovery](recovery.md)

## From recording to replay

Run commands in `digital-twin/` after [installation](../README.md#installation).
Set `EPISODE` to a [YAM recording](../data/README.md#episode-format).

```bash
./run_digital_twin.sh --recording "$EPISODE" --build-only \
  --provider openai --model gpt-6.3-astra
```

The [builder](../digital_twin/autobuild/PLAYBOOK.md) checks the hardware
and cameras, estimates the initial layout from the first frames, and replays
the original commands at their recorded times. Omit `--build-only` to continue
into failure discovery and recovery.

## Reuse a station

The [reference scenes](../scenes/) contain the models used for paper evaluations.
They work independently of the recordings. For a new episode, these
[builders](../digital_twin/builders/) provide starting points.

| Hardware | Builder | Inputs |
| --- | --- | --- |
| YAM Ultra | `rings` | Camera and object estimates in [reconstruction.json](../scenes/rings/reconstruction.json) |
| YAM Ultra | `pencil_box` | Pencil, tray and sleeve poses in [layout.json](../scenes/pencil_box/layout.json) |
| Legacy YAM | `mahjong draw` or `mahjong discard` | [Station model](../digital_twin/scene/assets/legacy_yam/station.xml) and recorded joint state |

Adapt camera poses and layout to the new episode. To reuse an accepted local
station, pass `--template` to the workflow. The hardware, controller settings and
camera intrinsics must match. Store task-specific code in `builder.py` inside
the generated task folder and temporary work in `build/work/`.

## Sim-vs-real alignment

Set `TWIN` to a built task folder. Inspect `build/REPORT.md` and the replay
beside the original views. Check the initial poses, grasp timing, object motion
and final placement. A successful replay alone cannot establish fidelity.

```bash
./build_digital_twin.sh --twin "$TWIN" --curve
./serve_digital_twin.sh --twin "$TWIN" --port 8765
```

Robot alignment uses the recorded joint observations. For object masks,
install `uv sync --locked --inexact --extra grounding`. The scorer compares
the available views and flags occlusions. The [thresholds](../digital_twin/grounding/__init__.py)
can be calibrated from accepted local runs.

Use the first visible mismatch to guide a revision. For example, after
checking the initial frame, run

```bash
./run_digital_twin.sh --twin "$TWIN" --build-only \
  --instruction "Move the tray left to match the first frame."
```

Use `--continue` to resume a build or `--rerun` to replay a saved configuration
locally. Keep the best supported scene and its original recording together.

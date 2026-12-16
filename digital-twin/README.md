<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Digital twins

[Recova](../README.md) · [Paper tasks](docs/skills.md) · [Workflow and API](WORKFLOW.md) · [Alignment](docs/building.md) · [Recovery](docs/recovery.md)

Build a twin from a YAM demonstration and test how it recovers when objects
move. MuJoCo replays the recorded commands. Blender Cycles renders the result.

## Installation

Run these commands in `digital-twin/` on Linux with Python 3.10 or newer,
[uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com/).

The optional grounding backend can download SAM 2.1 and Grounding DINO from Hugging Face on first use. See the [model licenses](../third_party_dependency.LICENSE).

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

```bash
git lfs pull
uv sync --locked
```

The [paper evaluations](docs/skills.md) are ready to run. For videos,
install Blender 4.4+ with Cycles and FFmpeg with `ffprobe`. Set `BLENDER_BIN`
if Blender is outside your `PATH`.

## Build and watch

Set `EPISODE` to a [YAM episode](data/README.md#episode-format) and sign in to
your coding agent. One command builds the scene, tests failures and recoveries,
and serves the report locally.

```bash
./run_digital_twin.sh --recording "$EPISODE" --provider openai --model gpt-6.3-astra
```

Open the localhost link printed at startup. The gallery shows the twin first.
Each verified recovery adds a short instruction and paired failure and recovery
videos. Review the [alignment checks](docs/building.md#sim-vs-real-alignment)
before relying on the simulation.

Use `--provider claude --model claude-sonnet-5-5` for Claude. The
[workflow guide](WORKFLOW.md) covers other agents, Hugging Face, the Python
API and rendering options.

### Agent permissions

The Claude driver supports the following permission setting.

| Option | Default | Meaning |
| --- | --- | --- |
| `--permission-mode` | `acceptEdits` | Auto-approve edits inside the component and an allowlist of shell commands; `bypassPermissions` runs every tool call. |

The [asset inventory](ASSETS.md) lists the provenance and license status of every bundled mesh and texture.

## Reopen a result

Set `TWIN` to the task folder printed by the build.

```bash
./run_digital_twin.sh --twin "$TWIN" --serve-only
```

The report lives in `build/gallery/` inside the task folder. Git ignores
recordings, generated tasks, local calibration and runs.

## Check the build

```bash
uv run --locked --extra test python -m pytest -q
```

The checks generate a temporary episode. The video check requires Blender
and FFmpeg. No model account is needed.

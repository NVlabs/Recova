<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Rollout harness

[Recova](../README.md) · [Robot integration](REAL_ROBOT.md) · [Episode format](../digital-twin/data/README.md#episode-format)

Monitor policy rollouts, intervene when a task goes wrong, and collect
demonstrations for training. The simulated station includes a toy policy and
a scripted operator so you can try the controls without robot hardware.

## Start the simulated station

From the repository root, use Python 3.10+ and [uv](https://docs.astral.sh/uv/).

```bash
cd harness
uv venv
uv pip install -e .
.venv/bin/python -m failrecover --task-name mahjong_draw --no-vlm
```

Open [localhost:8890](http://localhost:8890) and press **Start**. Use
**Intervene** to adjust the scene or demonstrate a task or recovery. Press
**Stop rollout** to end the run. The simulation exercises the operator
controls and recording process with a fixed scene.

## Review a session

```bash
.venv/bin/python -m failrecover.replay.browse
```

Open [localhost:8895](http://localhost:8895) to replay sessions. Rollouts,
human recoveries, demonstrations and logs stay under `data/failrecover/`.
The harness logs autonomous recoveries and saves human recovery trajectories.

## Configure a rollout

- The harness copies the [task templates](failrecover/tasks/) to `data/tasks/`
  on first use. Edit the local copies to change instructions and learned
  recovery skills. Use `--meta-dir` or `--data-root` for other locations.
- For vision-language monitoring, set `GEMINI_API_KEY` and omit `--no-vlm`.
- Connect policies with `--policy-server` and `--recover-policy-server`.
  See the [policy protocol](REAL_ROBOT.md#policy-servers) and
  `.venv/bin/python -m failrecover --help`.

Git ignores local task files, session logs and recordings.

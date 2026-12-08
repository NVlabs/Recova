<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

<div align="center">

# Recova: Agent-Guided Failure Recovery for Autonomous Robotic Manipulation

[![Website](https://img.shields.io/badge/Website-recova--bot.github.io-4b8bbe?style=for-the-badge&labelColor=555555)](https://recova-bot.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2610.01178-b31b1b?style=for-the-badge&labelColor=555555)](https://arxiv.org/abs/2610.01178)
[![Video](https://img.shields.io/badge/Video-teaser-0a9396?style=for-the-badge&labelColor=555555)](https://recova-bot.github.io/assets/media/teaser/recova-agent-teaser.mp4)

<img src="assets/recova_teaser.png" alt="Overview of Recova: a coding agent builds a digital twin and develops recovery skills in it, four real-robot stations run parallel automated DAgger data collection, and the learned recovery skills run on real robots">
</div>

## 💡 Introduction

Recova helps robots recover through an agent-guided loop between simulation and the real world. A coding agent builds a MuJoCo digital twin of a real workstation from one recorded demonstration, discovers recovery skills inside the twin, and the resulting policies run on real robots under a VLM monitor that invokes a learned recovery when one fits, checks that the scene was restored, and asks a human operator for help when no recovery fits. Real-world experience then becomes training data for the next round. This release ships the twin-building code with the recovery skills, and the rollout harness running on a simulated station, with a guide for porting it to a real robot.

This repository holds two independent Python projects:

```
Recova/
├── digital-twin/      # MuJoCo digital twins, the agent loop that builds them, the recovery skills
│   ├── digital_twin/  # Python package: builders, replay, autobuild, grounding, skills
│   ├── tasks/         # Per-twin configs, assets and the evidence behind every estimate
│   ├── scenes/        # Accepted twin scenes the recovery skills run in
│   ├── data/          # Source recordings go here (not included)
│   ├── build_digital_twin.sh, serve_digital_twin.sh
│   └── tests/
└── harness/           # Rollout loop: VLM monitor, recovery, human takeover; simulated station, real-robot guide
    ├── failrecover/   # Python package: rollout session, VLM monitor, robot interface, simulation, operator UI
    ├── tasks/         # Task instructions and the registry of learned recoveries
    ├── REAL_ROBOT.md  # Running the harness on a real robot
    └── tests/
```

Each project has its own environment and README: [`digital-twin/README.md`](digital-twin/README.md) and [`harness/README.md`](harness/README.md).

The bundled robot meshes require [Git LFS](https://git-lfs.com/). After cloning,
run `git lfs install` and `git lfs pull` before using the digital twins.

## 🚀 Digital twins

### Installation

Requires [`uv`](https://docs.astral.sh/uv/) and a GPU or software EGL for headless rendering. The package pins `mujoco==3.13.0` and `numpy==2.2.6`; saved replays and skill evaluations reproduce bit for bit only with these versions.

The optional grounding backend can download SAM 2.1 and Grounding DINO from Hugging Face on first use. See the [model licenses](third_party_dependency.LICENSE).

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

```bash
cd digital-twin
uv sync --extra test                   # twins, replays and the recovery skills
uv sync --extra test --extra autobuild # + Claude Code sessions that build twins
uv sync --extra test --extra autobuild --extra grounding  # + SAM 2 for the sim-vs-real metrics (several GB)
export MUJOCO_GL=egl
```

Claude Code sessions use the Claude Code login on the machine or `ANTHROPIC_API_KEY`. Run `./build_digital_twin.sh --doctor` once to check rendering, the SDK, credentials, recordings and the segmentation backend.

### Recovery skills (no robot or recordings needed)

```bash
cd digital-twin
uv run python -m digital_twin.skills.evaluate rings_recoveries --output runs/rings --check
```

The 24 skills and their frozen evaluations are described in [`digital-twin/README.md`](digital-twin/README.md#-recovery-skills).

### Data

Recordings are raw YAM episode folders, one per demonstration, and are not included (see [`data/README.md`](digital-twin/data/README.md)). Place or link them as:

```graphql
digital-twin/data/recordings/
└── <task>/<episode-id>/
    ├── action-left-pos.npy, action-right-pos.npy     # T x 7 commanded joints and gripper
    ├── left-joint_pos.npy, right-joint_pos.npy       # T x 6 measured joints
    ├── left-gripper_pos.npy, right-gripper_pos.npy   # T x 1 measured opening
    ├── timestamp.npy, metadata.json
    └── {top,bottom,left,right}_camera-images-rgb.mp4 # one frame per sample
```

### Build a twin from one recording

A Claude Code session inspects the recording, picks a template, fits the initial object poses to the real first frame, replays, reviews the replay against the four camera videos and revises with evidence ([`digital-twin/README.md`](digital-twin/README.md#-build-a-twin-with-a-claude-code-session)):

```bash
cd digital-twin
./build_digital_twin.sh --recording /path/to/assemble_pen/<episode-id>
./serve_digital_twin.sh --twin tasks/assemble_pen/<episode-id> --port 8765          # review monitor
./build_digital_twin.sh --twin tasks/assemble_pen/<episode-id> --instruction "The box is too large"
```

The twin lands in `tasks/<task>/<episode-id>/` with `build/REPORT.md`, the structured report, the session record and costs. The default session is `claude-sonnet-5-5` at effort `max`; pass `--model` and `--effort` to change it.

### Sim-vs-real alignment curve

Every preview and replay of a build is scored against the real videos ([`digital-twin/README.md`](digital-twin/README.md#-sim-vs-real-alignment)): object position and yaw errors against the real first frame, per-phase object displacement errors and timing lags of the replay, and the robot's end-effector error from the recorded joints. The scores of a build form its alignment curve, appended to `build/REPORT.md`:

```bash
cd digital-twin
./build_digital_twin.sh --twin tasks/assemble_pen/<episode-id> --curve
python -m digital_twin.autobuild score --run runs/<run-id> --twin tasks/assemble_pen/<episode-id>
python -m digital_twin.autobuild fit-layout --config tasks/assemble_pen/<episode-id>/config.json --write
python -m digital_twin.autobuild divergence runs/<run-id>
```

Inside the loop the agent fits poses numerically, localises the first divergence, tests a hypothesis on a few re-simulated seconds before spending a replay, and keeps the best replay. A finished example is [`tasks/assemble_pen/20260919T225734798480-da43d0cd-aligned/build/REPORT.md`](digital-twin/tasks/assemble_pen/20260919T225734798480-da43d0cd-aligned/build/REPORT.md).

## 🤖 Fail-recover harness

### Installation

```bash
cd harness
uv venv && uv pip install -e ".[test]"
uv run python -m pytest tests          # a few minutes, entirely in simulation
```

### Running in simulation

The harness runs the task policy at 30 Hz on a bimanual station, queries the VLM monitor for completion and intervention, attempts known recoveries with a time budget, and hands over to a human through the leader arms when needed. Each round is saved as Success, Recover or Expand data for the next DAgger round (paper Sec. 3.3, Alg. 1). The release runs it on a simulated station with a toy policy server and a scripted operator:

```bash
cd harness
python -m failrecover --task-name mahjong_draw --no-vlm     # UI at http://localhost:8890
```

Export a VLM API key and drop `--no-vlm` to run the monitor; `--policy-server` points the simulated robot at a real policy server. See [`harness/README.md`](harness/README.md) for the code map against Alg. 1, the operator interface and the data layout.

### Running on a real robot

The robot behind the loop is a small backend interface (`failrecover/robot.py`): a robot environment, an optional leader-arm device and a backend class that builds them. The simulation implements it; [`harness/REAL_ROBOT.md`](harness/REAL_ROBOT.md) explains how to implement it for a real station and how to bring one up.

____

## License and contributions

The original Recova source code is licensed under the [Apache License 2.0](LICENSE).
Separately identified third-party software and assets retain their original
licenses; see the [third-party notices](third_party_dependency.LICENSE) and
[asset licenses](third_party_asset.LICENSE), with provenance in the
[asset inventory](digital-twin/ASSETS.md).

The bundled i2rt components and assets carry these MIT license notices:

- [i2rt linear 4310](digital-twin/digital_twin/scene/assets/i2rt_linear_4310/LICENSE)
- [i2rt YAM Ultra](digital-twin/digital_twin/scene/assets/i2rt_yam_ultra/LICENSE)
- [Linear 4310 collision assets](digital-twin/digital_twin/scene/assets/linear4310_collision/LICENSE)
- [Pencil-box scene i2rt assets](digital-twin/scenes/pencil_box/assets/i2rt_LICENSE)
- [Rings scene i2rt assets](digital-twin/scenes/rings/assets/i2rt_LICENSE)

This release contains no model checkpoints or source recordings. Separately
obtained software, models, datasets, and services remain subject to their own
terms; this source-code license does not relicense them.

This project is currently not accepting contributions.

## 📜 Citation

```bibtex
@misc{liu2026recovaagentguidedfailurerecovery,
  title={Recova: Agent-Guided Failure Recovery for Autonomous Robotic Manipulation},
  author={Isabella Liu and An-Chieh Cheng and Johan Bjorck and Zhiding Yu and Hongxu Yin and Jan Kautz and Linxi Fan and Yuke Zhu and Sifei Liu},
  year={2026},
  eprint={2610.01178},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2610.01178},
}
```

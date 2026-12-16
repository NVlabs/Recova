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

**[Build a twin](digital-twin/README.md)** · **[Run a paper task](digital-twin/docs/skills.md)** · **[Use the rollout harness](harness/README.md)**

## 🚀 Try a recovery

Start at the repository root with [uv](https://docs.astral.sh/uv/) and
[Git LFS](https://git-lfs.com/). This example uses a bundled scene and runs
without a robot, recording or model account.

The optional grounding backend can download SAM 2.1 and Grounding DINO from Hugging Face on first use. See the [model licenses](third_party_dependency.LICENSE).

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.

```bash
git lfs pull
cd digital-twin
uv sync --locked
.venv/bin/python -m digital_twin.skills.evaluate pencil_box_more_recoveries \
  --count 1 --output runs/pencil --check
```

The pencil catches on the tray. The robot tilts the tray to free it. The
evaluator compares the simulated motion and commands with the reference run.

## 📋 Paper tasks

| Task | 3D scene | Task policy | Recovery skills |
| --- | --- | --- | --- |
| Pack the Pencil Box | [Model](digital-twin/scenes/pencil_box/model.xml) | [Policy](digital-twin/digital_twin/skills/pencil_box/task.py) | [Recoveries](digital-twin/digital_twin/skills/pencil_box/recoveries.py) |
| Stack the Rings | [Model](digital-twin/scenes/rings/model.xml) | [Policy](digital-twin/digital_twin/skills/rings/task.py) | [Recoveries](digital-twin/digital_twin/skills/rings/recoveries.py) |
| Draw a Tile | [Model](digital-twin/scenes/mahjong_draw/model.xml) | [Policy](digital-twin/digital_twin/skills/mahjong/task.py) | [Recoveries](digital-twin/digital_twin/skills/mahjong/recoveries.py) |
| Discard a Tile | [Model](digital-twin/scenes/mahjong_discard/model.xml) | [Policy](digital-twin/digital_twin/skills/mahjong/task.py) | [Recoveries](digital-twin/digital_twin/skills/mahjong/recoveries.py) |

## 🤖 Using your own demonstration

The [digital twin workflow](digital-twin/README.md#build-and-watch) runs
MuJoCo physics, renders videos with Blender Cycles and updates a local gallery
with each failure, recovery instruction and verified recovery.

The [rollout harness](harness/README.md) lets an operator monitor a policy,
intervene and record demonstrations. It includes a simulated station and a
[robot integration guide](harness/REAL_ROBOT.md).

See the [project notice](NOTICE) for copyright and third-party attribution.

## ⚖️ License and contributions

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

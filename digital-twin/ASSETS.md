<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Bundled assets: provenance and license status

Everything below ships in this folder. Third-party assets retain their own
licenses; the project-wide Apache-2.0 license does not replace them. Full
license texts and copy coverage are in
[`third_party_asset.LICENSE`](../third_party_asset.LICENSE).

## Shared asset locations

The reference scenes now load one shared copy of each mesh and texture.
The original inventory, provenance records and third-party notices below
retain the original source and copy paths. Use this table to locate the
same assets in this checkout.

| Original asset | Current location |
| --- | --- |
| Ultra arm and Linear 4310 gripper | [YAM Ultra](digital_twin/scene/assets/i2rt_yam_ultra/), [Linear 4310](digital_twin/scene/assets/i2rt_linear_4310/) and [collision meshes](digital_twin/scene/assets/linear4310_collision/) |
| D405 camera | [Wrist camera](digital_twin/scene/assets/wrist_d405/) |
| Legacy YAM station, arm and station frame | [Station model](digital_twin/scene/assets/legacy_yam/station.xml) and [meshes](digital_twin/scene/assets/legacy_yam/assets/) |
| Mahjong tile meshes and face art | [Tiles](digital_twin/scene/assets/mahjong_tiles/) |
| Worktop | [Texture](digital_twin/scene/assets/worktop/table_wood.png) |

## Original asset inventory

| Asset | Where | Source | License |
| --- | --- | --- | --- |
| YAM Ultra arm (MJCF `yam_ultra.xml`, `ultra_base.stl`, `link1-5.stl`, `linear_4310_mount.yml`) | `digital_twin/scene/assets/i2rt_yam_ultra/`; copies in `tasks/{rings,pencil_box}/*/assets/` and `scenes/{rings,pencil_box}/assets/` | [i2rt-robotics/i2rt](https://github.com/i2rt-robotics/i2rt) `i2rt/robot_models/arm/yam_ultra` at `a9892e62`, the revision named in the recordings | MIT (`LICENSE` included) |
| Linear 4310 gripper (MJCF `linear_4310.xml`, `gripper.stl`, `tip_left.stl`, `tip_right.stl`) | `digital_twin/scene/assets/i2rt_linear_4310/`; copies in every built scene (`assets/*gripper.stl`, `*tip_*.stl`, `i2rt_LICENSE`) | i2rt `i2rt/robot_models/gripper/linear_4310` at `5b72c472` | MIT (`LICENSE` included) |
| Finger-tip collision parts (`tip_{left,right}_NNN.obj`, 32 convex parts each) | `digital_twin/scene/assets/linear4310_collision/`; copies in every built scene | Convex decomposition (CoACD 1.0.14) of the i2rt finger meshes; settings and hashes in `manifest.json`; regenerate with `python -m digital_twin.scene.collision_assets` | Derived from MIT meshes (`LICENSE` included) |
| Intel RealSense D405 visual mesh (`d405.stl`) | `digital_twin/scene/assets/wrist_d405/`, `tasks/mahjong/station/assets/`, `tasks/{rings,pencil_box}/*/assets/`, `tasks/assemble_pen/*/assets/`, all `scenes/*/assets/` | Byte-identical to [MuJoCo Menagerie ALOHA `d405_solid.stl`](https://github.com/google-deepmind/mujoco_menagerie/blob/4a7015530bd7a4161103ae8f0905a96481e4cc1a/aloha/assets/d405_solid.stl) | BSD-3-Clause, Trossen Robotics |
| Legacy YAM arm and original finger meshes (`model2.stl`, `model2__2..17.stl`) | `tasks/mahjong/station/assets/`; copies in `scenes/mahjong_*/assets/` | Byte-identical to [MuJoCo Menagerie `i2rt_yam/assets`](https://github.com/google-deepmind/mujoco_menagerie/tree/4a7015530bd7a4161103ae8f0905a96481e4cc1a/i2rt_yam/assets) | MIT, i2rt robotics |
| Legacy YAM station frame (`base_visual_gate.stl`) | `tasks/mahjong/station/assets/`; copies in `scenes/mahjong_*/assets/` | Byte-identical to the [NVIDIA-owned ASPIRE station asset](https://github.com/NVlabs/ASPIRE/blob/7ba73d3bcac8f6b6d4a7d67ed4040988f768d282/aspire/real/robot/models/station/assets/README.md) | Apache-2.0, NVIDIA |
| Legacy YAM station XML and derived mahjong scenes | `tasks/mahjong/station/station.xml`; `scenes/mahjong_{draw,discard}/model.xml` | Adapted from [Robosuite YAM station XML](https://github.com/uynitsuj/robosuite/blob/97292732ed909ac3ae116579fb768607034a4dbd/robosuite/models/assets/robots/yam/station.xml); Recova adds the bottom camera and builds the mahjong scenes | MIT, with retained DeepMind MuJoCo Apache-2.0 attribution; Recova modifications Apache-2.0 |
| Mahjong tiles (`<Tile>.obj` box meshes, `<Tile>.png` texture atlases) | `tasks/mahjong/tiles/`; copies in `scenes/mahjong_*/assets/` | Generated 39 x 30 x 24 mm meshes; face art from [FluffyStuff/riichi-mahjong-tiles](https://github.com/FluffyStuff/riichi-mahjong-tiles) at `26e127ba` | Face art CC0 1.0; meshes and atlases are project-generated |
| Wooden worktop texture (`table_wood.png`) | `tasks/{rings,pencil_box}/*/assets/`, `scenes/{rings,pencil_box}/assets/` | Crop of the first top-camera frame of the `insert_circle_green` recording, written by the rings builder | Project data |
| Rings, peg, pencil, tray, sleeve, paper tab, synthetic pusher | generated into `station.xml` | Procedural geometry written by the builders | Project code |

Notes:

- The pencil-box and ring scenes use the i2rt YAM Ultra arm. The mahjong scenes
  use the legacy YAM arm and station. All D405 mesh copies use the same
  BSD-3-Clause asset identified above.
- The vendored i2rt files are checked against the hashes in each
  `provenance.json` whenever a hardware profile is applied.
- Source recordings are not bundled; see `data/README.md`.
